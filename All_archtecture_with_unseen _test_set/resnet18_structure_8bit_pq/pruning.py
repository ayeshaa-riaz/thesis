import torch
import torch.nn as nn
import torch.nn.functional as F


class StructuralPruner:
    """
    Layer-wise structured pruning (filter/channel pruning)
    with BatchNorm + bias masking support.
    Supports learnable pruning ratio.
    """

    def __init__(self, model, pruning_ratio=0.3, min_channels=4, learnable_ratio=False):
        self.model = model
        self.min_channels = min_channels
        self.learnable_ratio = learnable_ratio
        
        # Learnable pruning ratio parameter (using sigmoid to keep in [0, 1])
        if learnable_ratio:
            # Initialize to desired pruning ratio using inverse sigmoid
            initial_value = torch.tensor(pruning_ratio, requires_grad=True)
            # Use logit to initialize: logit(p) = log(p / (1-p))
            # Clamp to avoid extreme values
            initial_logit = torch.logit(torch.clamp(initial_value, 0.01, 0.99))
            self.pruning_ratio_param = nn.Parameter(initial_logit)
            self.pruning_ratio = None  # Will be computed from parameter
        else:
            self.pruning_ratio = pruning_ratio
            self.pruning_ratio_param = None

        # store masks per conv layer
        self.masks = {}
        self.forward_hooks = []  # Store hooks for learnable pruning
        self.use_soft_mask = False

        # map conv → batchnorm automatically
        self.bn_map = self._build_bn_map()
        
        # Register forward hooks for learnable pruning (apply mask during forward pass)
        if learnable_ratio:
            self._register_forward_hooks()
    
    def get_pruning_ratio(self):
        """Get current pruning ratio (learnable or fixed)"""
        if self.learnable_ratio:
            # Apply sigmoid to keep in [0, 1]
            return torch.sigmoid(self.pruning_ratio_param).item()
        else:
            return self.pruning_ratio

    def _build_bn_map(self):
        """Find BN layers that directly follow Conv2D layers."""
        bn_map = {}
        prev = None
        for module in self.model.modules():
            if isinstance(module, nn.Conv2d):
                prev = module
            elif isinstance(module, nn.BatchNorm2d) and prev is not None:
                bn_map[prev] = module
                prev = None
        return bn_map
    
    def _register_forward_hooks(self):
        """Register forward hooks to apply masks during forward pass (for gradients)"""
        def make_mask_hook(layer):
            def hook(module, input, output):
                if layer in self.masks and self.use_soft_mask:
                    # Apply mask during forward pass (gradients flow through)
                    mask = self.masks[layer]
                    # Expand mask to match output shape
                    if len(output.shape) == 4:  # Conv2d output
                        return output * mask
                    else:
                        return output * mask.view(-1)
                return output
            return hook
        
        # Register hooks for all Conv2d layers
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                hook = module.register_forward_hook(make_mask_hook(module))
                self.forward_hooks.append(hook)
    
    def remove_hooks(self):
        """Remove forward hooks"""
        for hook in self.forward_hooks:
            hook.remove()
        self.forward_hooks = []

    def prune(self, use_soft_mask=False, temperature=1.0):
        """
        Layer-wise percentile pruning based on per-layer thresholds.
        
        Args:
            use_soft_mask: If True, use differentiable soft mask (for learnable ratio)
            temperature: Temperature for soft mask (lower = sharper, higher = softer)
        """
        self.use_soft_mask = use_soft_mask  # Store for forward hooks
        actual_ratios = {}
        total_filters = 0
        total_pruned = 0
        
        # Get current pruning ratio (this is differentiable if learnable_ratio=True)
        if self.learnable_ratio:
            # Get ratio as tensor (for gradient flow)
            current_ratio = torch.sigmoid(self.pruning_ratio_param)
        else:
            current_ratio = self.pruning_ratio

        for layer in self.model.modules():
            if not isinstance(layer, nn.Conv2d):
                continue

            weight = layer.weight
            out_channels = weight.shape[0]

            # compute L1 norm per filter (keep as tensor for soft mask)
            weight_flat = weight.view(out_channels, -1)
            norms = weight_flat.abs().sum(dim=1)

            # compute layer-wise threshold
            # Convert to float for k calculation (detach if tensor)
            ratio_val = current_ratio.item() if isinstance(current_ratio, torch.Tensor) else current_ratio
            k = int(ratio_val * out_channels)

            # enforce minimum channels to prevent collapse
            k = min(k, out_channels - self.min_channels)
            if k <= 0:
                continue

            # Get threshold value
            if k < out_channels:
                threshold = norms.kthvalue(k).values
            else:
                threshold = norms.min()

            # Build mask - use soft mask if learnable, hard mask otherwise
            if use_soft_mask and self.learnable_ratio:
                # Soft differentiable mask using sigmoid
                # Distance from threshold determines mask value
                # Positive distance = keep (mask ~1), negative = prune (mask ~0)
                # Normalize distance for better gradient flow
                norm_range = norms.max() - norms.min()
                if norm_range > 1e-8:
                    distance = (norms - threshold) / norm_range
                else:
                    distance = (norms - threshold)
                mask = torch.sigmoid(distance / temperature).view(-1, 1, 1, 1)
                # Store mask for forward hook (will be applied during forward pass)
                self.masks[layer] = mask.detach().requires_grad_(False)  # Mask itself doesn't need grad
                # Don't modify weights directly - let forward hook apply mask
            else:
                # Hard mask (non-differentiable but more aggressive)
                mask = (norms > threshold).float().view(-1, 1, 1, 1)
                self.masks[layer] = mask
                # Apply hard mask directly to weights
                layer.weight.data.mul_(mask)

            # For hard mask, also zero bias and BN parameters
            if not (use_soft_mask and self.learnable_ratio):
                # Hard mask: apply to bias and BN
                if layer.bias is not None:
                    layer.bias.data.mul_(mask.view(-1))
                if layer in self.bn_map:
                    bn = self.bn_map[layer]
                    bn.weight.data.mul_(mask.view(-1))
                    bn.bias.data.mul_(mask.view(-1))
            # For soft mask, bias/BN masking happens via forward hooks if needed

            actual_ratios[layer] = k / out_channels
            total_filters += out_channels
            total_pruned += k

        # Calculate overall statistics
        overall_ratio = total_pruned / total_filters if total_filters > 0 else 0.0
        # Return average threshold (approximate) and overall ratio
        # For compatibility with training code that expects (threshold, ratio)
        avg_threshold = current_ratio  # Approximate, since we use per-layer thresholds
        
        return avg_threshold, overall_ratio

    def apply_masks(self):
        """Re-enforce masks after optimizer update."""
        for layer, mask in self.masks.items():
            layer.weight.data.mul_(mask)
            if layer.bias is not None:
                layer.bias.data.mul_(mask.view(-1))
            if layer in self.bn_map:
                bn = self.bn_map[layer]
                bn.weight.data.mul_(mask.view(-1))
                bn.bias.data.mul_(mask.view(-1))
    
    def get_pruning_stats(self):
        """
        Get statistics about current pruning state.
        
        In filter pruning (structured pruning), pruned filters are zeroed out.
        This method counts filters with mask == 0 as pruned (zeroed out = pruned).
        """
        if not self.masks:
            return None
        
        stats = {}
        total_filters = 0
        pruned_filters = 0
        
        for layer, mask in self.masks.items():
            num_filters = mask.shape[0]
            # Count filters with mask == 0 as pruned (zeroed out filters)
            # In filter pruning: mask == 0 means the filter is pruned (zeroed out)
            num_pruned = int((mask == 0).sum().item())
            num_remaining = num_filters - num_pruned
            
            # Get layer name for stats
            layer_name = None
            for name, module in self.model.named_modules():
                if module is layer:
                    layer_name = name
                    break
            
            if layer_name:
                stats[layer_name] = {
                    'total': num_filters,
                    'pruned': num_pruned,
                    'remaining': num_remaining,
                    'ratio': num_pruned / num_filters if num_filters > 0 else 0.0
                }
            
            total_filters += num_filters
            pruned_filters += num_pruned
        
        stats['overall'] = {
            'total_filters': total_filters,
            'pruned_filters': pruned_filters,
            'remaining_filters': total_filters - pruned_filters,
            'pruning_ratio': pruned_filters / total_filters if total_filters > 0 else 0.0,
            'permanent_pruning_ratio': 0.0  # Not used in this version, but needed for compatibility
        }
        
        return stats
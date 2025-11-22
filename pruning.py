import torch
import torch.nn as nn
import numpy as np


class StructuralPruner:
    """
    Structural Pruner using L1 norm-based channel/filter pruning.
    Masks filters or channels based on L1 norm threshold.
    Tracks consecutive mask epochs and permanently masks filters after 20 consecutive epochs.
    """
    
    def __init__(self, model, pruning_ratio=0.3, threshold=None, permanent_mask_epochs=20):
        """
        Args:
            model: ResNet model
            pruning_ratio: Target ratio of filters to prune (0.0 to 1.0)
            threshold: Optional fixed threshold. If None, calculated from pruning_ratio
            permanent_mask_epochs: Number of consecutive epochs before permanent masking (default: 20)
        """
        self.model = model
        self.pruning_ratio = pruning_ratio
        self.threshold = threshold
        self.permanent_mask_epochs = permanent_mask_epochs
        self.masks = {}
        self.permanent_masks = {}  # Filters permanently masked after 20 consecutive epochs
        self.consecutive_mask_counts = {}  # Track consecutive epochs each filter is masked
        self.conv_layers = []
        
        # Collect all convolutional layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                self.conv_layers.append((name, module))
                # Initialize tracking for each layer
                num_filters = module.weight.data.shape[0]
                self.consecutive_mask_counts[name] = torch.zeros(num_filters, dtype=torch.long)
                self.permanent_masks[name] = torch.ones(num_filters, dtype=torch.float32).to(module.weight.device)
    
    def compute_l1_norms(self):
        """Compute L1 norms for all filters/channels in convolutional layers"""
        l1_norms = {}
        
        for name, layer in self.conv_layers:
            # For each filter, compute L1 norm across all channels
            # Shape: (out_channels, in_channels, kernel_h, kernel_w)
            weight = layer.weight.data
            
            # Compute L1 norm per filter (sum over in_channels, kernel_h, kernel_w)
            filter_norms = torch.sum(torch.abs(weight), dim=(1, 2, 3))
            l1_norms[name] = filter_norms.cpu().numpy()
        
        return l1_norms
    
    def compute_threshold(self, l1_norms):
        """Compute threshold based on pruning ratio"""
        if self.threshold is not None:
            return self.threshold
        
        # Collect all norms
        all_norms = []
        for norms in l1_norms.values():
            all_norms.extend(norms.tolist())
        
        all_norms = np.array(all_norms)
        # Calculate threshold to prune pruning_ratio of filters
        threshold = np.percentile(all_norms, self.pruning_ratio * 100)
        return threshold
    
    def create_masks(self, threshold):
        """Create binary masks for filters based on L1 norm threshold"""
        masks = {}
        l1_norms = self.compute_l1_norms()
        
        for name, layer in self.conv_layers:
            filter_norms = l1_norms[name]
            # Create mask: 1 for filters to keep, 0 for filters to prune
            mask = (filter_norms >= threshold).astype(np.float32)
            mask_tensor = torch.from_numpy(mask).to(layer.weight.device)
            
            # Update consecutive mask counts
            # If filter is masked (mask == 0), increment count; otherwise reset to 0
            is_masked = (mask_tensor == 0).long()
            self.consecutive_mask_counts[name] = self.consecutive_mask_counts[name].to(layer.weight.device)
            # Increment if masked, reset to 0 if not masked
            self.consecutive_mask_counts[name] = (self.consecutive_mask_counts[name] + 1) * is_masked
            
            # Check if any filters have reached permanent mask threshold
            should_permanently_mask = (self.consecutive_mask_counts[name] >= self.permanent_mask_epochs)
            if should_permanently_mask.any():
                # Update permanent masks: set to 0 for filters that should be permanently masked
                self.permanent_masks[name] = self.permanent_masks[name].to(layer.weight.device)
                self.permanent_masks[name] = self.permanent_masks[name] * (~should_permanently_mask).float()
                print(f"  Layer {name}: {should_permanently_mask.sum().item()} filters permanently masked")
            
            masks[name] = mask_tensor
        
        self.masks = masks
        return masks
    
    def apply_masks(self):
        """Apply masks to convolutional layers (both temporary and permanent masks)"""
        for name, layer in self.conv_layers:
            permanent_mask = self.permanent_masks[name].to(layer.weight.device)
            
            if name in self.masks:
                # Combine temporary mask with permanent mask
                # Permanent mask takes precedence (if permanently masked, always keep it masked)
                mask = self.masks[name]
                # Combined mask: use minimum (0 if either mask is 0, 1 only if both are 1)
                combined_mask = torch.minimum(mask, permanent_mask)
            else:
                # If no temporary mask exists, just apply permanent mask
                combined_mask = permanent_mask
            
            # Expand mask to match weight dimensions
            # Weight shape: (out_channels, in_channels, kernel_h, kernel_w)
            mask_expanded = combined_mask.view(-1, 1, 1, 1)
            # Zero out pruned filters
            layer.weight.data *= mask_expanded
    
    def prune(self):
        """Main pruning function: compute threshold and apply masks"""
        l1_norms = self.compute_l1_norms()
        threshold = self.compute_threshold(l1_norms)
        masks = self.create_masks(threshold)
        self.apply_masks()
        
        # Calculate actual pruning ratio
        total_filters = sum(len(norms) for norms in l1_norms.values())
        pruned_filters = sum((mask == 0).sum().item() for mask in masks.values())
        actual_ratio = pruned_filters / total_filters
        
        return threshold, actual_ratio
    
    def get_pruning_stats(self):
        """Get statistics about current pruning state"""
        if not self.masks:
            return None
        
        stats = {}
        total_filters = 0
        pruned_filters = 0
        permanently_pruned_filters = 0
        
        for name, mask in self.masks.items():
            num_filters = len(mask)
            num_pruned = (mask == 0).sum().item()
            permanent_mask = self.permanent_masks[name]
            num_permanently_pruned = (permanent_mask == 0).sum().item()
            
            stats[name] = {
                'total': num_filters,
                'pruned': num_pruned,
                'permanently_pruned': num_permanently_pruned,
                'remaining': num_filters - num_pruned,
                'ratio': num_pruned / num_filters,
                'permanent_ratio': num_permanently_pruned / num_filters
            }
            total_filters += num_filters
            pruned_filters += num_pruned
            permanently_pruned_filters += num_permanently_pruned
        
        stats['overall'] = {
            'total_filters': total_filters,
            'pruned_filters': pruned_filters,
            'permanently_pruned_filters': permanently_pruned_filters,
            'remaining_filters': total_filters - pruned_filters,
            'pruning_ratio': pruned_filters / total_filters,
            'permanent_pruning_ratio': permanently_pruned_filters / total_filters
        }
        
        return stats


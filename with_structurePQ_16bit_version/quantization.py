import torch
import torch.nn as nn
import torch.nn.functional as F


class FakeQuantize16Bit(nn.Module):
    """
    Fake 16-bit quantization module.
    Quantizes weights and activations to 16-bit during forward pass,
    but maintains full precision for gradient computation.
    """
    
    def __init__(self, num_bits=16, symmetric=False):
        """
        Args:
            num_bits: Number of bits for quantization (default 16)
            symmetric: If True, use symmetric quantization around zero
        """
        super(FakeQuantize16Bit, self).__init__()
        self.num_bits = num_bits
        self.symmetric = symmetric
        self.quant_max = 2 ** (num_bits - 1) - 1
        self.quant_min = -(2 ** (num_bits - 1))
    
    def forward(self, x):
        """
        Quantize input to 16-bit and dequantize back to float.
        This allows gradients to flow through during backpropagation.
        """
        # Compute scale
        if self.symmetric:
            # Symmetric quantization: scale based on max absolute value
            scale = torch.max(torch.abs(x)) / self.quant_max
        else:
            # Asymmetric quantization: scale based on min and max
            x_min = torch.min(x)
            x_max = torch.max(x)
            scale = (x_max - x_min) / (self.quant_max - self.quant_min)
        
        # Avoid division by zero
        scale = torch.clamp(scale, min=1e-8)
        
        # Quantize with straight-through estimator
        # Use round in forward but gradients pass through as identity
        if self.symmetric:
            x_scaled = x / scale
            x_quantized = torch.clamp(
                torch.round(x_scaled),
                self.quant_min,
                self.quant_max
            )
            # Straight-through estimator: use quantized for forward, but gradient uses original
            x_quantized = x_quantized + x_scaled - x_scaled.detach()
        else:
            x_scaled = (x - x_min) / scale + self.quant_min
            x_quantized = torch.clamp(
                torch.round(x_scaled),
                self.quant_min,
                self.quant_max
            )
            # Straight-through estimator
            x_quantized = x_quantized + x_scaled - x_scaled.detach()
        
        # Dequantize
        if self.symmetric:
            x_dequantized = x_quantized * scale
        else:
            x_dequantized = (x_quantized - self.quant_min) * scale + x_min
        
        return x_dequantized


class QuantizationAwareTraining:
    """
    Quantization-Aware Training wrapper for ResNet.
    Applies fake quantization to weights and activations using forward hooks.
    """
    
    def __init__(self, model, quantize_weights=True, quantize_activations=True):
        """
        Args:
            model: ResNet model
            quantize_weights: Whether to quantize weights
            quantize_activations: Whether to quantize activations
        """
        self.model = model
        self.quantize_weights = quantize_weights
        self.quantize_activations = quantize_activations
        self.quantizers = {}
        self.hooks = []
        self.enabled = True
        
        # Create quantizers for each convolutional layer
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                if quantize_weights:
                    self.quantizers[f'{name}_weight'] = FakeQuantize16Bit(symmetric=True).to(next(module.parameters()).device)
                if quantize_activations:
                    self.quantizers[f'{name}_activation'] = FakeQuantize16Bit(symmetric=False).to(next(module.parameters()).device)
        
        # Register forward hooks to quantize weights during forward pass
        self._register_hooks()
    
    def _quantize_activation_hook(self, name):
        """Create a hook function to quantize activations"""
        def hook(module, input, output):
            if self.enabled and self.quantize_activations:
                quantizer_key = f'{name}_activation'
                if quantizer_key in self.quantizers:
                    quantizer = self.quantizers[quantizer_key]
                    # Quantize output activations
                    return quantizer(output)
            return output
        return hook
    
    def _register_hooks(self):
        """Register forward hooks for quantization"""
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                # For weight quantization, we need to replace the forward pass
                # We'll use a forward hook that intercepts and replaces the output
                if self.quantize_weights:
                    # Create a wrapper that quantizes weights during forward
                    original_forward = module.forward
                    
                    # Capture variables by value using default arguments (fixes closure issue)
                    def make_quantized_forward(layer_name, layer_module, orig_forward):
                        def quantized_forward(x):
                            if self.enabled:
                                quantizer_key = f'{layer_name}_weight'
                                if quantizer_key in self.quantizers:
                                    quantizer = self.quantizers[quantizer_key]
                                    # Quantize weights for this forward pass
                                    quantized_weight = quantizer(layer_module.weight)
                                    
                                    # Use functional convolution with quantized weights
                                    return F.conv2d(
                                        x,
                                        quantized_weight,
                                        layer_module.bias,
                                        layer_module.stride,
                                        layer_module.padding,
                                        layer_module.dilation,
                                        layer_module.groups
                                    )
                            # Fallback to original forward if quantization disabled
                            return orig_forward(x)
                        return quantized_forward
                    
                    # Create the quantized forward with captured variables
                    quantized_forward = make_quantized_forward(name, module, original_forward)
                    
                    # Replace the forward method
                    module.forward = quantized_forward
                    # Store original forward for potential restoration
                    module._original_forward = original_forward
                
                # Hook to quantize activations after convolution
                if self.quantize_activations:
                    hook = module.register_forward_hook(self._quantize_activation_hook(name))
                    self.hooks.append(hook)
    
    def enable(self):
        """Enable quantization"""
        self.enabled = True
    
    def disable(self):
        """Disable quantization"""
        self.enabled = False
    
    def remove_hooks(self):
        """Remove all registered hooks and restore original forward methods"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
        # Restore original forward methods for weight quantization
        if self.quantize_weights:
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d) and hasattr(module, '_original_forward'):
                    module.forward = module._original_forward
                    delattr(module, '_original_forward')
    
    def quantize_model_weights(self):
        """
        Quantize all convolutional layer weights.
        This is a fallback method - hooks are preferred for proper gradient flow.
        """
        if not self.quantize_weights or not self.enabled:
            return
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                quantizer_key = f'{name}_weight'
                if quantizer_key in self.quantizers:
                    quantizer = self.quantizers[quantizer_key]
                    # Apply quantization (this will be called by hooks during forward pass)
                    # But we can also call it directly if needed
                    with torch.enable_grad():
                        module.weight.data = quantizer(module.weight.data)


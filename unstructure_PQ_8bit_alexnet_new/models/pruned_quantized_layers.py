import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from typing import Optional, Callable


class PrunedQuantizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, quant_config=None):
        super(PrunedQuantizedLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Real learnable weights
        self.weight = Parameter(torch.Tensor(out_features, in_features))
        self.register_buffer('mask', torch.ones_like(self.weight))

        # Bias
        if bias:
            self.bias = Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        # Fake quantization for QAT
        self.weight_fake_quant = torch.quantization.FakeQuantize() if quant_config is None else quant_config

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass: Apply pruning mask, then fake quantization.
        
        During training:
        - Mask is applied to weights (pruning)
        - Fake quantization simulates INT8 quantization
        - All weights remain trainable (including masked ones)
        
        Args:
            input: Input tensor
            
        Returns:
            Output tensor after linear transformation
        """
        # Apply mask then quantize - only during forward pass
        masked_weight = self.weight * self.mask
        quantized_weight = self.weight_fake_quant(masked_weight)
        return F.linear(input, quantized_weight, self.bias)

    def prune(self, threshold: float):
        """Prune weights based on threshold, allowing recovery of previously pruned weights.
        
        This method checks the raw weight values (not masked weights) to allow
        pruned weights to recover if they grow large enough during training.
        
        Args:
            threshold: Magnitude threshold for pruning
        """
        with torch.no_grad():
            # Check raw weights (not masked) to allow recovery of pruned weights
            # If a pruned weight grows large enough, it can be unpruned
            new_mask = (torch.abs(self.weight) >= threshold).float()
            self.mask.copy_(new_mask)
            # Don't zero out weights - keep them trainable

    def get_sparsity(self) -> float:
        return 1.0 - (self.mask.sum().item() / self.mask.numel())

    def __repr__(self):
        return (f'{self.__class__.__name__}(in_features={self.in_features}, '
                f'out_features={self.out_features}, '
                f'bias={self.bias is not None}, '
                f'sparsity={self.get_sparsity():.3f})')


class PrunedQuantizedConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1,
                 groups: int = 1, bias: bool = True, quant_config=None):
        super(PrunedQuantizedConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # Weights and mask
        self.weight = Parameter(torch.Tensor(out_channels, in_channels // groups, *self.kernel_size))
        self.register_buffer('mask', torch.ones_like(self.weight))

        # Bias
        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        # Fake quant
        self.weight_fake_quant = torch.quantization.FakeQuantize() if quant_config is None else quant_config

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass: Apply pruning mask, then fake quantization.
        
        During training:
        - Mask is applied to weights (pruning)
        - Fake quantization simulates INT8 quantization
        - All weights remain trainable (including masked ones)
        
        Args:
            input: Input tensor
            
        Returns:
            Output tensor after convolution
        """
        # Apply mask then quantize - only during forward pass
        masked_weight = self.weight * self.mask
        quantized_weight = self.weight_fake_quant(masked_weight)
        return F.conv2d(input, quantized_weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def prune(self, threshold: float):
        """Prune weights based on threshold, allowing recovery of previously pruned weights.
        
        This method checks the raw weight values (not masked weights) to allow
        pruned weights to recover if they grow large enough during training.
        
        Args:
            threshold: Magnitude threshold for pruning
        """
        with torch.no_grad():
            # Check raw weights (not masked) to allow recovery of pruned weights
            # If a pruned weight grows large enough, it can be unpruned
            new_mask = (torch.abs(self.weight) >= threshold).float()
            self.mask.copy_(new_mask)
            # Don't zero out weights - keep them trainable

    def get_sparsity(self) -> float:
        return 1.0 - (self.mask.sum().item() / self.mask.numel())

    def __repr__(self):
        return (f'{self.__class__.__name__}(in_channels={self.in_channels}, '
                f'out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, '
                f'sparsity={self.get_sparsity():.3f})')


class PruningModule(nn.Module):
    """
    Base class for models that support pruning operations.
    
    Provides utilities for pruning layers based on various strategies.
    """
    
    def get_prunable_layers(self):
        """Return list of layers that can be pruned."""
        prunable_layers = []
        for name, module in self.named_modules():
            if isinstance(module, (PrunedQuantizedLinear, PrunedQuantizedConv2d)):
                prunable_layers.append((name, module))
        return prunable_layers

    def prune_by_percentile(self, percentile: float = 5.0):
        """
        Prune weights by percentile across all prunable layers.
        
        Args:
            percentile: Percentile threshold (e.g., 5.0 means prune bottom 5% of weights)
        """
        all_weights = []
        for name, layer in self.get_prunable_layers():
            # Use raw weights (not masked) to allow recovery
            all_weights.append(layer.weight.detach().cpu().numpy().flatten())

        if not all_weights:
            print("No prunable layers found!")
            return

        all_weights = np.concatenate(all_weights)
        # Include all weights (including previously pruned ones) to allow recovery
        threshold = np.percentile(np.abs(all_weights), percentile)

        print(f'Pruning with threshold: {threshold:.6f}')

        for name, layer in self.get_prunable_layers():
            layer.prune(threshold)

    def prune_by_std(self, sensitivity: float = 0.25):
        """
        Prune weights by standard deviation within each layer.
        
        Uses raw weights (not masked) for threshold calculation to allow recovery.
        This ensures that if pruned weights grow large enough, they can be unpruned.
        
        Args:
            sensitivity: Multiplier for standard deviation threshold
        """
        for name, layer in self.get_prunable_layers():
            # Use raw weights (not masked) for threshold calculation
            # This allows pruned weights to recover if they grow large enough
            std = torch.std(layer.weight).item()
            threshold = std * sensitivity
            print(f'Pruning layer {name} with threshold: {threshold:.6f} (allows weight recovery)')
            layer.prune(threshold)

    def get_model_sparsity(self) -> dict:
        """Return sparsity statistics for the model."""
        layer_sparsities = {}
        total_params = 0
        total_pruned = 0

        for name, layer in self.get_prunable_layers():
            sparsity = layer.get_sparsity()
            layer_sparsities[name] = sparsity

            layer_params = layer.mask.numel()
            layer_pruned = int(layer_params * sparsity)

            total_params += layer_params
            total_pruned += layer_pruned

        overall_sparsity = total_pruned / total_params if total_params > 0 else 0.0

        return {
            'overall_sparsity': overall_sparsity,
            'layer_sparsities': layer_sparsities,
            'total_parameters': total_params,
            'pruned_parameters': total_pruned
        }

    def print_sparsity_info(self):
        """Print detailed sparsity information."""
        info = self.get_model_sparsity()
        print(f"\nModel Sparsity Information:")
        print(f"Overall sparsity: {info['overall_sparsity']:.3f}")
        print(f"Total parameters: {info['total_parameters']:,}")
        print(f"Pruned parameters: {info['pruned_parameters']:,}")
        print(f"Remaining parameters: {info['total_parameters'] - info['pruned_parameters']:,}")

        print(f"\nPer-layer sparsity:")
        for layer_name, sparsity in info['layer_sparsities'].items():
            print(f"  {layer_name}: {sparsity:.3f}")


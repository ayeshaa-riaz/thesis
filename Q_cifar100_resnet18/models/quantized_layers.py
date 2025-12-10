import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from typing import Optional


class QuantizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, quant_config=None):
        super(QuantizedLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Real learnable weights
        self.weight = Parameter(torch.Tensor(out_features, in_features))

        # Bias
        if bias:
            self.bias = Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        # Fake quantization for QAT
        self.weight_fake_quant = torch.quantization.FakeQuantize() if quant_config is None else quant_config
        
        # For permanent quantization
        self.is_permanently_quantized = False
        self.register_buffer('weight_scale', None)
        self.register_buffer('weight_zero_point', None)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def convert_to_permanent_quantization(self):
        """Convert fake quantization to permanent INT8 quantization."""
        if self.is_permanently_quantized:
            return
        
        # Get quantization parameters from FakeQuantize
        fake_quant = self.weight_fake_quant
        scale = None
        zero_point = None
        
        # Try to get from observer (PyTorch's FakeQuantize structure)
        if hasattr(fake_quant, 'activation_post_process'):
            observer = fake_quant.activation_post_process
            if hasattr(observer, 'scale') and hasattr(observer, 'zero_point'):
                scale = observer.scale
                zero_point = observer.zero_point
        elif hasattr(fake_quant, 'observer'):
            observer = fake_quant.observer
            if hasattr(observer, 'scale') and hasattr(observer, 'zero_point'):
                scale = observer.scale
                zero_point = observer.zero_point
        elif hasattr(fake_quant, 'scale') and hasattr(fake_quant, 'zero_point'):
            scale = fake_quant.scale
            zero_point = fake_quant.zero_point
        
        # Fallback: calculate from current weight range
        if scale is None or zero_point is None:
            w_min = self.weight.data.min().item()
            w_max = self.weight.data.max().item()
            # Use symmetric quantization for weights (common practice)
            w_absmax = max(abs(w_min), abs(w_max))
            scale = w_absmax / 127.0 if w_absmax > 0 else 1.0
            zero_point = 128  # Center at 128 for symmetric quantization
        
        # Quantize weights to INT8
        with torch.no_grad():
            # Ensure scale and zero_point are tensors
            if not isinstance(scale, torch.Tensor):
                scale = torch.tensor(scale, dtype=torch.float32)
            if not isinstance(zero_point, torch.Tensor):
                zero_point = torch.tensor(zero_point, dtype=torch.float32)
            
            # Quantize: q = round(w / scale + zero_point)
            quantized_weight = torch.round(self.weight.data / scale + zero_point)
            # Clamp to INT8 range [0, 255] for uint8
            quantized_weight = torch.clamp(quantized_weight, 0, 255).to(torch.uint8)
            
            # Store as INT8 buffer
            self.register_buffer('weight_int8', quantized_weight)
            self.register_buffer('weight_scale', scale)
            self.register_buffer('weight_zero_point', zero_point)
            
            # Remove fake quant (no longer needed)
            self.weight_fake_quant = None
            self.is_permanently_quantized = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.is_permanently_quantized:
            # Dequantize INT8 weights to FP32 for computation
            weight_fp32 = (self.weight_int8.float() - self.weight_zero_point.float()) * self.weight_scale
            return F.linear(input, weight_fp32, self.bias)
        else:
            # Apply fake quantization during QAT
            quantized_weight = self.weight_fake_quant(self.weight)
            return F.linear(input, quantized_weight, self.bias)

    def __repr__(self):
        return (f'{self.__class__.__name__}(in_features={self.in_features}, '
                f'out_features={self.out_features}, '
                f'bias={self.bias is not None})')


class QuantizedConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1,
                 groups: int = 1, bias: bool = True, quant_config=None):
        super(QuantizedConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # Weights
        self.weight = Parameter(torch.Tensor(out_channels, in_channels // groups, *self.kernel_size))

        # Bias
        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        # Fake quant
        self.weight_fake_quant = torch.quantization.FakeQuantize() if quant_config is None else quant_config
        
        # For permanent quantization
        self.is_permanently_quantized = False
        self.register_buffer('weight_scale', None)
        self.register_buffer('weight_zero_point', None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def convert_to_permanent_quantization(self):
        """Convert fake quantization to permanent INT8 quantization."""
        if self.is_permanently_quantized:
            return
        
        # Get quantization parameters from FakeQuantize
        fake_quant = self.weight_fake_quant
        scale = None
        zero_point = None
        
        # Try to get from observer (PyTorch's FakeQuantize structure)
        if hasattr(fake_quant, 'activation_post_process'):
            observer = fake_quant.activation_post_process
            if hasattr(observer, 'scale') and hasattr(observer, 'zero_point'):
                scale = observer.scale
                zero_point = observer.zero_point
        elif hasattr(fake_quant, 'observer'):
            observer = fake_quant.observer
            if hasattr(observer, 'scale') and hasattr(observer, 'zero_point'):
                scale = observer.scale
                zero_point = observer.zero_point
        elif hasattr(fake_quant, 'scale') and hasattr(fake_quant, 'zero_point'):
            scale = fake_quant.scale
            zero_point = fake_quant.zero_point
        
        # Fallback: calculate from current weight range
        if scale is None or zero_point is None:
            w_min = self.weight.data.min().item()
            w_max = self.weight.data.max().item()
            # Use symmetric quantization for weights (common practice)
            w_absmax = max(abs(w_min), abs(w_max))
            scale = w_absmax / 127.0 if w_absmax > 0 else 1.0
            zero_point = 128  # Center at 128 for symmetric quantization
        
        # Quantize weights to INT8
        with torch.no_grad():
            # Ensure scale and zero_point are tensors
            if not isinstance(scale, torch.Tensor):
                scale = torch.tensor(scale, dtype=torch.float32)
            if not isinstance(zero_point, torch.Tensor):
                zero_point = torch.tensor(zero_point, dtype=torch.float32)
            
            # Quantize: q = round(w / scale + zero_point)
            quantized_weight = torch.round(self.weight.data / scale + zero_point)
            # Clamp to INT8 range [0, 255] for uint8
            quantized_weight = torch.clamp(quantized_weight, 0, 255).to(torch.uint8)
            
            # Store as INT8 buffer
            self.register_buffer('weight_int8', quantized_weight)
            self.register_buffer('weight_scale', scale)
            self.register_buffer('weight_zero_point', zero_point)
            
            # Remove fake quant (no longer needed)
            self.weight_fake_quant = None
            self.is_permanently_quantized = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.is_permanently_quantized:
            # Dequantize INT8 weights to FP32 for computation
            weight_fp32 = (self.weight_int8.float() - self.weight_zero_point.float()) * self.weight_scale
            return F.conv2d(input, weight_fp32, self.bias, self.stride,
                          self.padding, self.dilation, self.groups)
        else:
            # Apply fake quantization during QAT
            quantized_weight = self.weight_fake_quant(self.weight)
            return F.conv2d(input, quantized_weight, self.bias, self.stride,
                          self.padding, self.dilation, self.groups)

    def __repr__(self):
        return (f'{self.__class__.__name__}(in_channels={self.in_channels}, '
                f'out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size})')

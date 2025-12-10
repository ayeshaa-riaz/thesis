import torch
import torch.nn as nn
from torch import Tensor
from typing import Type, Callable, Optional, List

from .quantized_layers import QuantizedLinear, QuantizedConv2d

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> QuantizedConv2d:
    return QuantizedConv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                                 padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> QuantizedConv2d:
    return QuantizedConv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class QuantizedBasicBlock(nn.Module):
    expansion: int = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None, groups: int = 1,
                 base_width: int = 64, dilation: int = 1,
                 norm_layer: Optional[Callable[..., nn.Module]] = None) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu2(out)
        return out

class QuantizedResNet(nn.Module):
    def __init__(self, block: Type[QuantizedBasicBlock], layers: List[int], num_classes: int = 10,
                 zero_init_residual: bool = False, groups: int = 1, width_per_group: int = 64,
                 replace_stride_with_dilation: Optional[List[bool]] = None,
                 norm_layer: Optional[Callable[..., nn.Module]] = None) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        self.groups = groups
        self.base_width = width_per_group

        self.conv1 = QuantizedConv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = QuantizedLinear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, QuantizedConv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, QuantizedBasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block: Type[QuantizedBasicBlock], planes: int, blocks: int,
                    stride: int = 1, dilate: bool = False) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class QuantizedResNetWrapper(nn.Module):
    def __init__(self, model_fp32: QuantizedResNet):
        super().__init__()
        self.model_fp32 = model_fp32

    def forward(self, x):
        x = self.model_fp32(x)
        return x

def create_quantized_resnet18(num_classes: int = 10, pretrained: bool = False) -> QuantizedResNet:
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for quantized ResNet")
    model = QuantizedResNet(QuantizedBasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    return model

def create_quantized_resnet18_cifar(num_classes: int = 100, pretrained: bool = False) -> QuantizedResNet:
    """Create ResNet-18 optimized for CIFAR-100 (32x32 images)."""
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for quantized ResNet")
    
    # Create model with CIFAR-optimized first layer
    model = QuantizedResNet(QuantizedBasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    
    # Replace the first conv layer to be more suitable for 32x32 images
    # Use 3x3 conv instead of 7x7, and no maxpool
    model.conv1 = QuantizedConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # Remove maxpool for CIFAR
    
    return model

def prepare_model_for_qat(model: QuantizedResNet, backend: str = "fbgemm") -> QuantizedResNetWrapper:
    """
    Prepare model for Quantization-Aware Training
    
    Note: Custom quantized layers (QuantizedLinear, QuantizedConv2d) already have
    fake quantization built in, so we don't need to use PyTorch's prepare_qat.
    This function just wraps the model for training.
    
    Args:
        model: The FP32 model with quantization support
        backend: Quantization backend (not used, kept for API compatibility)
    
    Returns:
        Model prepared for QAT training with quantization
    """
    # Custom layers already have fake quantization, so we don't need prepare_qat
    # Just ensure model is in training mode
    model.train()
    print("Model prepared for QAT - custom layers have built-in fake quantization")
    
    return QuantizedResNetWrapper(model)

def convert_qat_to_quantized(model_qat: QuantizedResNetWrapper) -> torch.nn.Module:
    """
    Convert QAT model to fully quantized INT8 model.
    Call this AFTER training is complete.
    
    This function replaces fake quantization with permanent INT8 quantization
    by converting weights in all custom quantized layers.
    """
    # Must be in eval mode for conversion
    model_qat.eval()
    model = model_qat.model_fp32
    
    # Convert all custom quantized layers to permanent quantization
    from .quantized_layers import QuantizedLinear, QuantizedConv2d
    
    converted_layers = 0
    for module in model.modules():
        if isinstance(module, (QuantizedLinear, QuantizedConv2d)):
            module.convert_to_permanent_quantization()
            converted_layers += 1
    
    # Calculate model size reduction
    def _calculate_model_size_bytes(model: torch.nn.Module) -> float:
        """Calculate model size in bytes."""
        total_bytes = 0.0
        for param in model.parameters():
            num_elements = param.numel()
            if param.dtype in [torch.int8, torch.uint8]:
                total_bytes += num_elements * 1
            elif param.dtype == torch.float32:
                total_bytes += num_elements * 4
            elif param.dtype == torch.float16:
                total_bytes += num_elements * 2
            else:
                total_bytes += num_elements * 4
        
        # Add INT8 weight buffers
        for buffer_name, buffer in model.named_buffers():
            if 'weight_int8' in buffer_name:
                total_bytes += buffer.numel() * 1
        
        return total_bytes
    
    # Calculate sizes
    fp32_size_bytes = sum(p.numel() * 4 for p in model.parameters() if p.requires_grad or not p.is_leaf)
    int8_size_bytes = _calculate_model_size_bytes(model)
    fp32_size_mb = fp32_size_bytes / (1024 * 1024)
    int8_size_mb = int8_size_bytes / (1024 * 1024)
    reduction_percent = ((fp32_size_bytes - int8_size_bytes) / fp32_size_bytes) * 100 if fp32_size_bytes > 0 else 0
    
    print(f"Model converted to permanent INT8 quantization")
    print(f"  Converted {converted_layers} layers to permanent INT8")
    print(f"  FP32 Model Size: {fp32_size_mb:.2f} MB")
    print(f"  INT8 Model Size: {int8_size_mb:.2f} MB")
    print(f"  Model size reduction: {reduction_percent:.1f}% (FP32 -> INT8)")
    
    return model

def fuse_model_layers(model: QuantizedResNet) -> QuantizedResNet:
    print("Layer fusion is skipped for quantized custom layers.")
    return model

import torch
import torch.nn as nn
from torch import Tensor
from typing import Type, Callable, Optional, List

from .pruned_quantized_layers import PruningModule, PrunedQuantizedLinear, PrunedQuantizedConv2d

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> PrunedQuantizedConv2d:
    return PrunedQuantizedConv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                                 padding=dilation, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> PrunedQuantizedConv2d:
    return PrunedQuantizedConv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class PrunedQuantizedBasicBlock(nn.Module):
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
        """Forward pass through the basic block with residual connection.
        
        The forward pass applies:
        1. Pruning mask (in PrunedQuantizedConv2d layers)
        2. Fake quantization 
        3. Standard ResNet operations with residual connection
        """
        identity = x
        out = self.conv1(x)  # Applies mask -> quantize -> conv
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)  # Applies mask -> quantize -> conv
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu2(out)
        return out

class PrunedQuantizedResNet(PruningModule):
    def __init__(self, block: Type[PrunedQuantizedBasicBlock], layers: List[int], num_classes: int = 10,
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

        self.conv1 = PrunedQuantizedConv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = PrunedQuantizedLinear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, PrunedQuantizedConv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, PrunedQuantizedBasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block: Type[PrunedQuantizedBasicBlock], planes: int, blocks: int,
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
        """Forward pass through the ResNet architecture.
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
            
        Note:
            All PrunedQuantizedConv2d and PrunedQuantizedLinear layers
            apply pruning mask and quantization during forward pass.
        """
        x = self.conv1(x)  # Pruned + Quantized
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # Identity for CIFAR
        x = self.layer1(x)  # Pruned + Quantized blocks
        x = self.layer2(x)  # Pruned + Quantized blocks
        x = self.layer3(x)  # Pruned + Quantized blocks
        x = self.layer4(x)  # Pruned + Quantized blocks
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)  # Pruned + Quantized
        return x

class QuantizedPrunedResNet(nn.Module):
    def __init__(self, model_fp32: PrunedQuantizedResNet):
        super().__init__()
        self.model_fp32 = model_fp32

    def forward(self, x):
        x = self.model_fp32(x)
        return x

    def get_prunable_layers(self):
        return self.model_fp32.get_prunable_layers()

    def prune_by_percentile(self, percentile: float = 5.0):
        return self.model_fp32.prune_by_percentile(percentile)

    def prune_by_std(self, sensitivity: float = 0.25):
        return self.model_fp32.prune_by_std(sensitivity)

    def get_model_sparsity(self):
        return self.model_fp32.get_model_sparsity()

    def print_sparsity_info(self):
        return self.model_fp32.print_sparsity_info()

def create_pruned_quantized_resnet18(num_classes: int = 10, pretrained: bool = False) -> PrunedQuantizedResNet:
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for pruned-quantized ResNet")
    model = PrunedQuantizedResNet(PrunedQuantizedBasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    return model

def create_pruned_quantized_resnet18_cifar(num_classes: int = 100, pretrained: bool = False) -> PrunedQuantizedResNet:
    """Create ResNet-18 optimized for CIFAR-100 (32x32 images).
    
    The standard ResNet-18 uses a 7x7 conv with stride 2 followed by maxpool,
    which is designed for ImageNet (224x224 images). For CIFAR-100 (32x32 images),
    we optimize by:
    - Using a 3x3 conv with stride 1 instead of 7x7 with stride 2
    - Removing the maxpool layer (replaced with Identity)
    
    This preserves more spatial information for the smaller input size.
    
    Args:
        num_classes: Number of output classes (100 for CIFAR-100)
        pretrained: Whether to use pretrained weights (not supported)
        
    Returns:
        ResNet-18 model optimized for CIFAR-100 with pruning and quantization support
    """
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for pruned-quantized ResNet")
    
    # Create model with standard ResNet-18 architecture
    model = PrunedQuantizedResNet(PrunedQuantizedBasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    
    # Optimize first layer for CIFAR-100 (32x32 images)
    # Replace 7x7 conv (stride 2) with 3x3 conv (stride 1) to preserve spatial resolution
    model.conv1 = PrunedQuantizedConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # Remove maxpool to avoid excessive downsampling on small images
    model.maxpool = nn.Identity()
    
    return model


def prepare_model_for_qat(model: PrunedQuantizedResNet, backend: str = "fbgemm") -> QuantizedPrunedResNet:
    """Prepare model for Quantization-Aware Training.
    
    IMPORTANT: Our custom layers (PrunedQuantizedConv2d, PrunedQuantizedLinear) 
    already have built-in weight_fake_quant. We prevent prepare_qat from adding
    additional fake quantizers by setting qconfig=None on custom layers.
    
    Args:
        model: The FP32 model with pruning support
        backend: Quantization backend ("fbgemm" for x86, "qnnpack" for ARM)
    
    Returns:
        Model prepared for QAT training with pruning
    """
    if backend == "fbgemm":
        qconfig = torch.quantization.get_default_qat_qconfig("fbgemm")
    elif backend == "qnnpack":
        qconfig = torch.quantization.get_default_qat_qconfig("qnnpack")
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    
    # Import custom layers
    from models.pruned_quantized_layers import PrunedQuantizedConv2d, PrunedQuantizedLinear
    
    # Apply qconfig to model root
    model.qconfig = qconfig
    
    # CRITICAL: Set qconfig=None on custom layers to prevent prepare_qat 
    # from adding additional fake quantizers (we already have weight_fake_quant)
    for module in model.modules():
        if isinstance(module, (PrunedQuantizedConv2d, PrunedQuantizedLinear)):
            module.qconfig = None  # Prevent prepare_qat from modifying these layers
    
    # Set to training mode for QAT
    model.train()
    
    # Prepare model for QAT - this will only add fake quantizers to standard PyTorch layers
    # Our custom layers are skipped because qconfig=None
    torch.quantization.prepare_qat(model, inplace=True)
    
    # Restore qconfig on custom layers for tracking (but they won't be modified)
    # The custom layers use their built-in weight_fake_quant, not PyTorch's fake quantizers
    for module in model.modules():
        if isinstance(module, (PrunedQuantizedConv2d, PrunedQuantizedLinear)):
            module.qconfig = qconfig  # Set for reference, but not used by prepare_qat
    
    # Ensure model is in training mode for QAT training
    model.train()
    print("Model prepared for QAT")
    print("  - Custom layers use built-in weight_fake_quant (no additional layers added)")
    print("  - Standard PyTorch layers have fake quantizers added by prepare_qat")
    print("  - Pruning functionality preserved")
    
    return QuantizedPrunedResNet(model)

def convert_qat_to_quantized(model_qat: QuantizedPrunedResNet) -> torch.nn.Module:
    """
    Convert QAT model to fully quantized INT8 model.
    Call this AFTER training is complete.
    """
    # Must be in eval mode for conversion
    model_qat.eval()
    
    # Convert fake quantization to real quantization
    model_int8 = torch.quantization.convert(model_qat.model_fp32, inplace=False)
    
    print("Model converted to INT8 quantization")
    print("Model size reduction: ~75% (FP32 -> INT8)")
    
    return model_int8

def fuse_model_layers(model: PrunedQuantizedResNet) -> PrunedQuantizedResNet:
    print("Layer fusion is skipped for pruned-quantized custom layers.")
    return model

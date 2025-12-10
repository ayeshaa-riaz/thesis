import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional

from .pruned_quantized_layers import PruningModule, PrunedQuantizedLinear, PrunedQuantizedConv2d


class PrunedQuantizedAlexNet(PruningModule):
    """
    AlexNet architecture with pruning and quantization support.
    Optimized for CIFAR-100 (32x32 images).
    """
    
    def __init__(self, num_classes: int = 100):
        super().__init__()
        
        # Feature extraction layers
        # Conv1: 3 -> 64, kernel 11x11 -> changed to 3x3 for CIFAR-100
        self.conv1 = PrunedQuantizedConv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv2: 64 -> 192, kernel 5x5 -> changed to 3x3 for CIFAR-100
        self.conv2 = PrunedQuantizedConv2d(64, 192, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(192)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv3: 192 -> 384
        self.conv3 = PrunedQuantizedConv2d(192, 384, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(384)
        self.relu3 = nn.ReLU(inplace=True)
        
        # Conv4: 384 -> 256
        self.conv4 = PrunedQuantizedConv2d(384, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU(inplace=True)
        
        # Conv5: 256 -> 256
        self.conv5 = PrunedQuantizedConv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(256)
        self.relu5 = nn.ReLU(inplace=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Adaptive average pooling to handle variable input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Fully connected layers
        # After pooling: 256 * 4 * 4 = 4096
        self.fc1 = PrunedQuantizedLinear(256 * 4 * 4, 4096)
        self.relu6 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = PrunedQuantizedLinear(4096, 4096)
        self.relu7 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.5)
        
        self.fc3 = PrunedQuantizedLinear(4096, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization for ReLU."""
        for m in self.modules():
            if isinstance(m, PrunedQuantizedConv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, PrunedQuantizedLinear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through AlexNet architecture.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32) for CIFAR-100
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
            
        Note:
            All PrunedQuantizedConv2d and PrunedQuantizedLinear layers
            apply pruning mask and quantization during forward pass.
        """
        # Feature extraction
        x = self.conv1(x)  # Pruned + Quantized
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.maxpool1(x)  # 32x32 -> 16x16
        
        x = self.conv2(x)  # Pruned + Quantized
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.maxpool2(x)  # 16x16 -> 8x8
        
        x = self.conv3(x)  # Pruned + Quantized
        x = self.bn3(x)
        x = self.relu3(x)
        
        x = self.conv4(x)  # Pruned + Quantized
        x = self.bn4(x)
        x = self.relu4(x)
        
        x = self.conv5(x)  # Pruned + Quantized
        x = self.bn5(x)
        x = self.relu5(x)
        x = self.maxpool3(x)  # 8x8 -> 4x4
        
        # Adaptive pooling to ensure consistent size
        x = self.avgpool(x)  # 4x4
        
        # Flatten
        x = torch.flatten(x, 1)
        
        # Fully connected layers
        x = self.fc1(x)  # Pruned + Quantized
        x = self.relu6(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)  # Pruned + Quantized
        x = self.relu7(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)  # Pruned + Quantized
        
        return x


class QuantizedPrunedAlexNet(nn.Module):
    """Wrapper for QAT-prepared AlexNet model."""
    
    def __init__(self, model_fp32: PrunedQuantizedAlexNet):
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


def create_pruned_quantized_alexnet_cifar(num_classes: int = 100, pretrained: bool = False) -> PrunedQuantizedAlexNet:
    """Create AlexNet optimized for CIFAR-100 (32x32 images).
    
    The standard AlexNet uses large kernels (11x11, 5x5) designed for ImageNet (224x224 images).
    For CIFAR-100 (32x32 images), we optimize by:
    - Using 3x3 convolutions instead of large kernels
    - Using stride 1 instead of stride 4
    - Adding BatchNorm for better training stability
    - Using adaptive pooling for consistent feature map sizes
    
    Args:
        num_classes: Number of output classes (100 for CIFAR-100)
        pretrained: Whether to use pretrained weights (not supported)
        
    Returns:
        AlexNet model optimized for CIFAR-100 with pruning and quantization support
    """
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for pruned-quantized AlexNet")
    
    model = PrunedQuantizedAlexNet(num_classes=num_classes)
    return model


def prepare_model_for_qat(model: PrunedQuantizedAlexNet, backend: str = "fbgemm") -> QuantizedPrunedAlexNet:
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
    from .pruned_quantized_layers import PrunedQuantizedConv2d, PrunedQuantizedLinear
    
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
    
    return QuantizedPrunedAlexNet(model)


def convert_qat_to_quantized(model_qat: QuantizedPrunedAlexNet) -> torch.nn.Module:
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


def fuse_model_layers(model: PrunedQuantizedAlexNet) -> PrunedQuantizedAlexNet:
    print("Layer fusion is skipped for pruned-quantized custom layers.")
    return model


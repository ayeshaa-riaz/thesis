import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional


class BaselineAlexNet(nn.Module):
    """
    Standard AlexNet architecture optimized for CIFAR-100 (32x32 images).
    No pruning or quantization - baseline model for comparison.
    """
    
    def __init__(self, num_classes: int = 100):
        super().__init__()
        
        # Feature extraction layers
        # Conv1: 3 -> 64, kernel 11x11 -> changed to 3x3 for CIFAR-100
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv2: 64 -> 192, kernel 5x5 -> changed to 3x3 for CIFAR-100
        self.conv2 = nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(192)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv3: 192 -> 384
        self.conv3 = nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(384)
        self.relu3 = nn.ReLU(inplace=True)
        
        # Conv4: 384 -> 256
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.relu4 = nn.ReLU(inplace=True)
        
        # Conv5: 256 -> 256
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(256)
        self.relu5 = nn.ReLU(inplace=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Adaptive average pooling to handle variable input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Fully connected layers
        # After pooling: 256 * 4 * 4 = 4096
        self.fc1 = nn.Linear(256 * 4 * 4, 4096)
        self.relu6 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(4096, 4096)
        self.relu7 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.5)
        
        self.fc3 = nn.Linear(4096, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization for ReLU."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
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
        """
        # Feature extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.maxpool1(x)  # 32x32 -> 16x16
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.maxpool2(x)  # 16x16 -> 8x8
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        
        x = self.conv5(x)
        x = self.bn5(x)
        x = self.relu5(x)
        x = self.maxpool3(x)  # 8x8 -> 4x4
        
        # Adaptive pooling to ensure consistent size
        x = self.avgpool(x)  # 4x4
        
        # Flatten
        x = torch.flatten(x, 1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.relu6(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.relu7(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x


def create_baseline_alexnet_cifar(num_classes: int = 100, pretrained: bool = False) -> BaselineAlexNet:
    """Create baseline AlexNet optimized for CIFAR-100 (32x32 images).
    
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
        Baseline AlexNet model optimized for CIFAR-100 (no pruning/quantization)
    """
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for baseline AlexNet")
    
    model = BaselineAlexNet(num_classes=num_classes)
    return model


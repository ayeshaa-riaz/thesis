import torch
import torch.nn as nn
import torch.nn.functional as F


class AlexNet(nn.Module):
    """AlexNet architecture for CIFAR-100 with structured pruning support"""
    
    def __init__(self, num_classes=100):
        super(AlexNet, self).__init__()
        
        # Feature extraction layers
        # Conv1: 3 -> 64, kernel 3x3 for CIFAR-100 (instead of 11x11 for ImageNet)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv2: 64 -> 192, kernel 3x3 for CIFAR-100 (instead of 5x5 for ImageNet)
        self.conv2 = nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(192)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv3: 192 -> 384
        self.conv3 = nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(384)
        
        # Conv4: 384 -> 256
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Conv5: 256 -> 256
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn5 = nn.BatchNorm2d(256)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Adaptive average pooling to handle variable input sizes
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Fully connected layers
        # After pooling: 256 * 4 * 4 = 4096
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(256 * 4 * 4, 4096)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(4096, 4096)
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
    
    def forward(self, x):
        """Forward pass through AlexNet architecture."""
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool1(x)  # 32x32 -> 16x16
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.maxpool2(x)  # 16x16 -> 8x8
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.maxpool3(x)  # 8x8 -> 4x4
        
        # Adaptive pooling to ensure consistent size
        x = self.avgpool(x)  # 4x4
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
    
    def get_conv_layers(self):
        """Get all convolutional layers for pruning"""
        conv_layers = []
        for name, module in self.named_modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append((name, module))
        return conv_layers


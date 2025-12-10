"""
Models module for baseline ResNet-18 training.

This module contains standard neural network architectures without pruning or quantization.
"""

from .baseline_resnet import (
    create_baseline_resnet18_cifar,
    ResNet,
    BasicBlock
)

__all__ = [
    'create_baseline_resnet18_cifar',
    'ResNet',
    'BasicBlock'
]

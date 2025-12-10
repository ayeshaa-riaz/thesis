"""
Baseline AlexNet models without pruning and quantization.
"""

from .baseline_alexnet import (
    create_baseline_alexnet_cifar,
    BaselineAlexNet
)

__all__ = [
    'create_baseline_alexnet_cifar',
    'BaselineAlexNet'
]


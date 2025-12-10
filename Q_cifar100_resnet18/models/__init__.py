"""
Quantized ResNet-18 models for CIFAR-100.

This module provides quantized ResNet-18 implementations optimized for CIFAR-100.
"""

from .quantized_resnet import (
    create_quantized_resnet18,
    create_quantized_resnet18_cifar,
    prepare_model_for_qat,
    convert_qat_to_quantized,
    QuantizedResNet,
    QuantizedResNetWrapper
)

from .quantized_layers import (
    QuantizedLinear,
    QuantizedConv2d
)

__all__ = [
    'create_quantized_resnet18',
    'create_quantized_resnet18_cifar',
    'prepare_model_for_qat',
    'convert_qat_to_quantized',
    'QuantizedResNet',
    'QuantizedResNetWrapper',
    'QuantizedLinear',
    'QuantizedConv2d'
]



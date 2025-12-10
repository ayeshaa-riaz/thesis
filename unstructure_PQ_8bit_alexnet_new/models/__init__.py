"""
Models module for combined compression.

This module contains custom neural network layers and architectures that support
both pruning and quantization-aware training simultaneously.
"""

from .pruned_quantized_layers import (
    PrunedQuantizedLinear,
    PrunedQuantizedConv2d,
    PruningModule
)

from .pruned_quantized_alexnet import (
    create_pruned_quantized_alexnet_cifar,
    prepare_model_for_qat,
    QuantizedPrunedAlexNet,
    PrunedQuantizedAlexNet
)

__all__ = [
    'PrunedQuantizedLinear',
    'PrunedQuantizedConv2d',
    'PruningModule',
    'create_pruned_quantized_alexnet_cifar',
    'prepare_model_for_qat',
    'QuantizedPrunedAlexNet',
    'PrunedQuantizedAlexNet'
]


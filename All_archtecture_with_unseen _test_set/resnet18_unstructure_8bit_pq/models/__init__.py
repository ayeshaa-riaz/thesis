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

from .pruned_quantized_resnet import (
    create_pruned_quantized_resnet18,
    prepare_model_for_qat,
    QuantizedPrunedResNet,
    PrunedQuantizedResNet,
    PrunedQuantizedBasicBlock
)

__all__ = [
    'PrunedQuantizedLinear',
    'PrunedQuantizedConv2d',
    'PruningModule',
    'create_pruned_quantized_resnet18',
    'prepare_model_for_qat',
    'QuantizedPrunedResNet',
    'PrunedQuantizedResNet',
    'PrunedQuantizedBasicBlock'
]

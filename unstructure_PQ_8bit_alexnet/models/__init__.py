"""
AlexNet models with pruning and quantization support.
"""

from .pruned_quantized_alexnet import (
    create_pruned_quantized_alexnet_cifar,
    prepare_model_for_qat,
    convert_qat_to_quantized,
    QuantizedPrunedAlexNet
)

__all__ = [
    'create_pruned_quantized_alexnet_cifar',
    'prepare_model_for_qat',
    'convert_qat_to_quantized',
    'QuantizedPrunedAlexNet'
]


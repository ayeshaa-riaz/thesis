"""
CIFAR-100 ResNet-18 Quantization: Quantization Aware Training

This package provides a framework for neural network quantization-aware training (QAT) 
for ResNet-18 on CIFAR-100.

Key Features:
- Quantization aware training: Apply quantization during forward pass
- All weights updated: All weights receive gradients and can be updated
- models: Custom quantized layers and ResNet-18 implementation
- training: Simplified training strategy and utilities

Example Usage:
    from models.quantized_resnet import create_quantized_resnet18_cifar
    from training.trainer import QuantizedTrainer
    
    # Create model
    model = create_quantized_resnet18_cifar(num_classes=100)
    
    # Train with quantization aware training
    trainer = QuantizedTrainer(model, train_loader, test_loader, device)
    history = trainer.train()
"""

__version__ = "1.0.0"
__author__ = "Quantization Team"
__email__ = "team@quantization.ai"

# Import key classes for easy access
from models.quantized_resnet import (
    create_quantized_resnet18_cifar,
    prepare_model_for_qat,
    QuantizedResNetWrapper
)

from training.trainer import QuantizedTrainer, create_data_loaders

from training.utils import (
    plot_training_history,
    visualize_weight_distribution,
    compare_models,
    print_model_comparison,
    print_model_info
)

__all__ = [
    # Model creation
    'create_quantized_resnet18_cifar',
    'prepare_model_for_qat',
    'QuantizedResNetWrapper',
    
    # Training
    'QuantizedTrainer',
    'create_data_loaders',
    
    # Utilities
    'plot_training_history',
    'visualize_weight_distribution',
    'compare_models',
    'print_model_comparison',
    'print_model_info'
]



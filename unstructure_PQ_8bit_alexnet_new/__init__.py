"""
CIFAR-100 AlexNet Compression: Pruning and Quantization Aware Training

This package provides a framework for combining neural network pruning
and quantization-aware training (QAT) for AlexNet on CIFAR-100.

Key Features:
- Pruning and quantization aware training: Apply pruning mask and quantization during forward pass
- All weights updated: Even pruned weights receive gradients and can be updated
- Periodic pruning: Apply pruning periodically during training
- Consistent architecture: Same model type throughout training (no fine-tuning needed)
- models: Custom pruned-quantized layers and AlexNet implementation
- training: Simplified training strategy and utilities

Example Usage:
    from models.pruned_quantized_alexnet import create_pruned_quantized_alexnet_cifar
    from training.trainer import PrunedQuantizedTrainer
    
    # Create model
    model = create_pruned_quantized_alexnet_cifar(num_classes=100)
    
    # Train with pruning and quantization aware training
    trainer = PrunedQuantizedTrainer(model, train_loader, test_loader, device, 
                                    prune_interval=10, prune_sensitivity=0.25)
    history = trainer.train()
    
    # Convert to INT8 for deployment
    int8_model = convert_qat_to_quantized(model)
"""

__version__ = "2.0.0"
__author__ = "Combined Compression Team"
__email__ = "team@combined-compression.ai"

# Import key classes for easy access
from models.pruned_quantized_alexnet import (
    create_pruned_quantized_alexnet_cifar,
    prepare_model_for_qat,
    QuantizedPrunedAlexNet
)

from training.trainer import PrunedQuantizedTrainer, create_data_loaders

from training.utils import (
    plot_training_history,
    visualize_weight_distribution,
    compare_models,
    print_model_comparison,
    print_model_info
)

__all__ = [
    # Model creation
    'create_pruned_quantized_alexnet_cifar',
    'prepare_model_for_qat',
    'QuantizedPrunedAlexNet',
    
    # Training
    'PrunedQuantizedTrainer',
    'create_data_loaders',
    
    # Utilities
    'plot_training_history',
    'visualize_weight_distribution',
    'compare_models',
    'print_model_comparison',
    'print_model_info'
]


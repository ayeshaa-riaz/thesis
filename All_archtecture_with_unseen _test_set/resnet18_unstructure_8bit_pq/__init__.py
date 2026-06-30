"""
CIFAR-100 ResNet-18 Compression: Pruning and Quantization Aware Training
WITH PROPER TRAIN/VAL/TEST SPLIT - Test set is truly unseen until final evaluation.

This package provides a framework for combining neural network pruning
and quantization-aware training (QAT) for ResNet-18 on CIFAR-100.

Key Features:
- Pruning and quantization aware training: Apply pruning mask and quantization during forward pass
- All weights updated: Even pruned weights receive gradients and can be updated
- Periodic pruning: Apply pruning periodically during training
- Consistent architecture: Same model type throughout training (no fine-tuning needed)
- Proper data split: Train/Val/Test split with truly unseen test set
- models: Custom pruned-quantized layers and ResNet-18 implementation
- training: Simplified training strategy and utilities

Data Split:
- Training set: 80% of CIFAR-100 training data (40,000 samples)
- Validation set: 20% of CIFAR-100 training data (10,000 samples) - used during training
- Test set: CIFAR-100 test set (10,000 samples) - truly unseen until final evaluation

Example Usage:
    from models.pruned_quantized_resnet import create_pruned_quantized_resnet18_cifar
    from training.trainer import PrunedQuantizedTrainer, create_data_loaders
    
    # Create data loaders with proper split
    train_loader, val_loader, test_loader, num_classes = create_data_loaders()
    
    # Create model
    model = create_pruned_quantized_resnet18_cifar(num_classes=num_classes)
    
    # Train with pruning and quantization aware training
    trainer = PrunedQuantizedTrainer(
        model, train_loader, val_loader, test_loader, device,
        prune_interval=10, prune_sensitivity=0.25
    )
    history = trainer.train()
    
    # Test set is truly unseen - only evaluated at final evaluation
    # Convert to INT8 for deployment
    int8_model = convert_qat_to_quantized(model)
"""

__version__ = "2.1.0"
__author__ = "Combined Compression Team"
__email__ = "team@combined-compression.ai"

# Import key classes for easy access
from models.pruned_quantized_resnet import (
    create_pruned_quantized_resnet18_cifar,
    prepare_model_for_qat,
    QuantizedPrunedResNet
)

from training.trainer import PrunedQuantizedTrainer, create_data_loaders

from training.utils import (
    plot_training_history,
    print_model_info
)

__all__ = [
    # Model creation
    'create_pruned_quantized_resnet18_cifar',
    'prepare_model_for_qat',
    'QuantizedPrunedResNet',
    
    # Training
    'PrunedQuantizedTrainer',
    'create_data_loaders',  # Returns train_loader, val_loader, test_loader
    
    # Utilities
    'plot_training_history',
    'print_model_info'
]

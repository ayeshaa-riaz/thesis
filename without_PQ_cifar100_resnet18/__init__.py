"""
CIFAR-100 ResNet-18 Baseline Training

This package provides a baseline ResNet-18 training framework for CIFAR-100
without any pruning or quantization techniques.

Key Features:
- Standard ResNet-18 architecture: No compression techniques applied
- Baseline training: Standard forward and backward passes
- models: Standard ResNet-18 implementation
- training: Baseline training utilities

Example Usage:
    from models.baseline_resnet import create_baseline_resnet18_cifar
    from training.baseline_trainer import BaselineTrainer
    
    # Create model
    model = create_baseline_resnet18_cifar(num_classes=100)
    
    # Train with standard training
    trainer = BaselineTrainer(model, train_loader, test_loader, device, optimizer, scheduler)
    history = trainer.train(num_epochs=100)
"""

__version__ = "1.0.0"
__author__ = "Baseline Training Team"
__email__ = "team@baseline-training.ai"

# Import key classes for easy access
from models.baseline_resnet import (
    create_baseline_resnet18_cifar,
    ResNet,
    BasicBlock
)

from training.baseline_trainer import BaselineTrainer, create_data_loaders

from training.utils import (
    plot_training_history,
    print_model_info,
    measure_inference_time,
    calculate_model_size
)

__all__ = [
    # Model creation
    'create_baseline_resnet18_cifar',
    'ResNet',
    'BasicBlock',
    
    # Training
    'BaselineTrainer',
    'create_data_loaders',
    
    # Utilities
    'plot_training_history',
    'print_model_info',
    'measure_inference_time',
    'calculate_model_size'
]

"""
Training module for combined compression framework.
WITH PROPER TRAIN/VAL/TEST SPLIT - Test set is truly unseen until final evaluation.
"""

from .trainer import PrunedQuantizedTrainer, create_data_loaders
# Note: create_data_loaders now returns (train_loader, val_loader, test_loader, num_classes)
# with proper train/val/test split for research rigor

from .utils import (
    plot_training_history,
    print_model_info,
    measure_inference_time,
    calculate_model_size
)

from .size_calculator import (
    calculate_model_size_correct,
    print_size_analysis,
    compare_model_sizes
)

__all__ = [
    'PrunedQuantizedTrainer',
    'create_data_loaders',  # Returns train_loader, val_loader, test_loader, num_classes
    'plot_training_history',
    'print_model_info',
    'measure_inference_time',
    'calculate_model_size',
    'calculate_model_size_correct',
    'print_size_analysis',
    'compare_model_sizes'
]

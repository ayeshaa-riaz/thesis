#!/usr/bin/env python3
"""
Utility functions for training and evaluation.
"""

import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Optional
import os


def print_model_info(model: nn.Module, model_name: str = "Model"):
    """Print model information."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{model_name} Information:")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    
    # Get model size and sparsity info
    try:
        size_info = calculate_model_size(model)
        print(f"Current Sparsity: {size_info['sparsity']:.3f}")
    except Exception as e:
        print(f"Size calculation: {e}")
        size_info = {'sparsity': 0.0}
    
    # Get sparsity if available
    if hasattr(model, 'get_model_sparsity'):
        try:
            sparsity_info = model.get_model_sparsity()
            if isinstance(sparsity_info, dict):
                overall_sparsity = sparsity_info['overall_sparsity']
            else:
                overall_sparsity = float(sparsity_info)
            
            print(f"Sparsity: {overall_sparsity:.3f}") 
            effective_params = int(total_params * (1 - overall_sparsity))
            print(f"Effective Parameters: {effective_params:,}")
        except Exception as e:
            print(f"Sparsity calculation: {e}")


def calculate_model_size(model):
    """Calculate model size with proper FP32/INT8 and pruning handling.
    
    Args:
        model: The model to analyze
        
    Returns:
        dict: Model size information including compression ratios
    """
    try:
        from .size_calculator import calculate_model_size_correct
        
        # Use the correct size calculation
        size_info = calculate_model_size_correct(model)
        
        # Return in expected format for backward compatibility
        return {
            'size_mb': size_info['base_size_mb'],
            'total_parameters': size_info['total_parameters'],
            'effective_parameters': size_info['effective_parameters'],
            'effective_size_mb': size_info['effective_size_mb'],
            'compression_ratio': size_info['total_compression_ratio'],
            'sparsity': size_info['sparsity']
        }
    except Exception as e:
        print(f"Warning: Size calculation failed: {e}")
        # Return basic size info
        total_params = sum(p.numel() for p in model.parameters())
        return {
            'size_mb': total_params * 4 / (1024 * 1024),  # Assume FP32
            'total_parameters': total_params,
            'effective_parameters': total_params,
            'effective_size_mb': total_params * 4 / (1024 * 1024),
            'compression_ratio': 1.0,
            'sparsity': 0.0
        }



def measure_inference_time(model: nn.Module, input_shape: Tuple[int, ...], 
                          device: torch.device, num_samples: int = 100) -> float:
    """Measure inference time in milliseconds."""
    model.eval()
    model.to(device)
    
    # Create dummy input
    dummy_input = torch.randn(input_shape).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # Measure inference time
    times = []
    with torch.no_grad():
        for _ in range(num_samples):
            start_time = time.time()
            _ = model(dummy_input)
            torch.cuda.synchronize() if device.type == 'cuda' else None
            end_time = time.time()
            times.append((end_time - start_time) * 1000)  # Convert to ms
    
    return np.mean(times)


def plot_training_history(history: Dict[str, List[float]], save_path: Optional[str] = None):
    """Plot training history."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Training and validation loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['test_loss'], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Training and validation accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
    ax2.plot(epochs, history['test_acc'], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    # Sparsity over time
    ax3.plot(epochs, history['sparsity'], 'g-', label='Model Sparsity')
    ax3.set_title('Model Sparsity Over Time')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Sparsity')
    ax3.legend()
    ax3.grid(True)
    
    # Loss vs Accuracy
    ax4.scatter(history['train_loss'], history['train_acc'], alpha=0.6, label='Training')
    ax4.scatter(history['test_loss'], history['test_acc'], alpha=0.6, label='Validation')
    ax4.set_title('Loss vs Accuracy')
    ax4.set_xlabel('Loss')
    ax4.set_ylabel('Accuracy (%)')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training plot saved to {save_path}")
    
    plt.show()


#!/usr/bin/env python3
"""
Reproducibility utilities for research-standard training.
Ensures deterministic and reproducible results.
"""

import random
import numpy as np
import torch
import os


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility.
    
    This function sets seeds for:
    - Python's random module
    - NumPy
    - PyTorch (CPU and CUDA)
    
    Args:
        seed: Random seed value (default: 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    print(f"Random seed set to: {seed}")
    print("Reproducibility enabled")


def set_deterministic():
    """Set PyTorch to deterministic mode for reproducibility.
    
    WARNING: Deterministic mode may reduce performance.
    Use only when reproducibility is required for research.
    """
    # Set deterministic algorithms (may reduce performance)
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    # Disable CUDNN benchmarking for reproducibility
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # Set environment variable for additional determinism
    os.environ['PYTHONHASHSEED'] = '0'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    print("Deterministic training mode enabled")
    print("Note: This may reduce performance but ensures reproducibility")


def set_deterministic_light():
    """Set light deterministic mode (better performance, still reproducible).
    
    This is a compromise between reproducibility and performance.
    Uses deterministic CUDNN but allows some non-deterministic operations.
    """
    # Disable CUDNN benchmarking for reproducibility
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    
    # Set environment variable
    os.environ['PYTHONHASHSEED'] = '0'
    
    print("Light deterministic mode enabled (CUDNN deterministic, some ops may vary)")


def setup_reproducibility(seed: int = 42, full_deterministic: bool = False):
    """Complete reproducibility setup.
    
    Args:
        seed: Random seed value
        full_deterministic: If True, use full deterministic mode (slower but more reproducible)
                          If False, use light deterministic mode (faster, still reproducible)
    """
    set_seed(seed)
    
    if full_deterministic:
        set_deterministic()
    else:
        set_deterministic_light()
    
    print("Reproducibility setup complete")


def get_reproducibility_info() -> dict:
    """Get information about current reproducibility settings.
    
    Returns:
        Dictionary with reproducibility settings
    """
    return {
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'python_hashseed': os.environ.get('PYTHONHASHSEED', 'Not set'),
        'cublas_workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG', 'Not set'),
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None
    }


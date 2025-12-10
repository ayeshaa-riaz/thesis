#!/usr/bin/env python3
"""
Configuration file for the combined compression framework.
Centralizes dataset paths, model settings, and training parameters.
"""

import os
from pathlib import Path


class Config:
    """Configuration class for the combined compression framework"""
    
    # Dataset paths
    CIFAR_PATH = os.getenv('CIFAR_PATH', './data')
    
    # Model configurations
    DEFAULT_NUM_CLASSES = 100  # CIFAR-100  
    
    # Training configurations (standard settings for CIFAR-100 ResNet-18)
    DEFAULT_BATCH_SIZE = 128
    DEFAULT_NUM_EPOCHS = 100
    DEFAULT_LEARNING_RATE = 0.1  # Standard initial learning rate for CIFAR-100
    DEFAULT_WEIGHT_DECAY = 5e-4  # Standard weight decay for CIFAR-100
    DEFAULT_SCHEDULER_MILESTONES = [50, 75]  # Standard milestones for 100 epochs
    
    # Pruning configurations
    DEFAULT_PRUNE_INTERVAL = 10
    DEFAULT_PRUNE_SENSITIVITY = 0.25
    
    # Reproducibility configurations
    DEFAULT_RANDOM_SEED = 42
    USE_DETERMINISTIC = False  # Set to True for full reproducibility (slower)
    
    # Hardware configurations
    DEFAULT_NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Model save paths
    CHECKPOINT_DIR = './checkpoints'
    RESULTS_DIR = './results'
    
    @classmethod
    def get_cifar_path(cls):
        """Get the CIFAR dataset path"""
        return cls.CIFAR_PATH
    
    @classmethod
    def check_cifar_available(cls):
        """Check if CIFAR dataset is available"""
        cifar_path = Path(cls.CIFAR_PATH) / "cifar-100-python"
        return cifar_path.exists()
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        Path(cls.CHECKPOINT_DIR).mkdir(exist_ok=True)
        Path(cls.RESULTS_DIR).mkdir(exist_ok=True)
    
    @classmethod
    def print_config(cls):
        """Print current configuration"""
        print("="*50)
        print("CIFAR-100 RESNET-18 COMPRESSION FRAMEWORK CONFIGURATION")
        print("="*50)
        print(f"CIFAR Path: {cls.CIFAR_PATH}")
        print(f"CIFAR Available: {cls.check_cifar_available()}")
        print(f"Num Classes: {cls.DEFAULT_NUM_CLASSES} (CIFAR-100)")
        print(f"Batch Size: {cls.DEFAULT_BATCH_SIZE}")
        print(f"Epochs: {cls.DEFAULT_NUM_EPOCHS}")
        print(f"Learning Rate: {cls.DEFAULT_LEARNING_RATE}")
        print(f"Weight Decay: {cls.DEFAULT_WEIGHT_DECAY}")
        print(f"Scheduler Milestones: {cls.DEFAULT_SCHEDULER_MILESTONES}")
        print(f"Prune Interval: {cls.DEFAULT_PRUNE_INTERVAL}")
        print(f"Prune Sensitivity: {cls.DEFAULT_PRUNE_SENSITIVITY}")
        print(f"Random Seed: {cls.DEFAULT_RANDOM_SEED}")
        print(f"Deterministic Mode: {cls.USE_DETERMINISTIC}")
        print(f"Checkpoint Directory: {cls.CHECKPOINT_DIR}")
        print(f"Results Directory: {cls.RESULTS_DIR}")
        print("="*50)


# Environment variable overrides
def load_from_env():
    """Load configuration from environment variables"""
    if os.getenv('CIFAR_PATH'):
        Config.CIFAR_PATH = os.getenv('CIFAR_PATH')
    if os.getenv('BATCH_SIZE'):
        Config.DEFAULT_BATCH_SIZE = int(os.getenv('BATCH_SIZE'))
    if os.getenv('NUM_EPOCHS'):
        Config.DEFAULT_NUM_EPOCHS = int(os.getenv('NUM_EPOCHS'))
    if os.getenv('LEARNING_RATE'):
        Config.DEFAULT_LEARNING_RATE = float(os.getenv('LEARNING_RATE'))


# Load environment variables on import
load_from_env()

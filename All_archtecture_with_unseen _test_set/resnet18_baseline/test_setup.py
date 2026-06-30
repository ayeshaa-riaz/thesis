#!/usr/bin/env python3
"""
Test script to verify the setup is working correctly.
Run this before training to check for any issues.
"""

import torch
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """Test if all imports work correctly"""
    print("Testing imports...")
    
    try:
        from models.baseline_resnet import create_baseline_resnet18_cifar
        print("SUCCESS: Model imports successful")
    except ImportError as e:
        print(f"ERROR: Model import failed: {e}")
        return False
    
    try:
        from training.baseline_trainer import BaselineTrainer, create_data_loaders
        print("SUCCESS: Trainer imports successful")
    except ImportError as e:
        print(f"ERROR: Trainer import failed: {e}")
        return False
    
    try:
        from training.utils import plot_training_history, print_model_info
        print("SUCCESS: Utils imports successful")
    except ImportError as e:
        print(f"ERROR: Utils import failed: {e}")
        return False
    
    try:
        from config import Config
        print("SUCCESS: Config import successful")
    except ImportError as e:
        print(f"ERROR: Config import failed: {e}")
        return False
    
    return True

def test_model_creation():
    """Test if model can be created"""
    print("\nTesting model creation...")
    
    try:
        from models.baseline_resnet import create_baseline_resnet18_cifar
        
        # Create model
        model = create_baseline_resnet18_cifar(num_classes=100)
        print(f"SUCCESS: Model created: {type(model).__name__}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"SUCCESS: Forward pass successful: output shape {output.shape}")
        
        return True
    except Exception as e:
        print(f"ERROR: Model creation failed: {e}")
        return False

def test_data_loading():
    """Test if data loading works"""
    print("\nTesting data loading...")
    
    try:
        from training.baseline_trainer import create_data_loaders
        
        # Try to load data (will download if not available)
        train_loader, test_loader, num_classes = create_data_loaders(batch_size=32, num_workers=0)
        print(f"SUCCESS: Data loading successful: {num_classes} classes")
        print(f"   Train batches: {len(train_loader)}")
        print(f"   Test batches: {len(test_loader)}")
        
        # Test one batch
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            print(f"   Sample batch shape: {inputs.shape}, labels: {labels.shape}")
            break
            
        return True
    except Exception as e:
        print(f"ERROR: Data loading failed: {e}")
        return False

def test_device():
    """Test device availability"""
    print("\nTesting device...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"SUCCESS: Using device: {device}")
    
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name()}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    return True

def main():
    """Run all tests"""
    print("Running setup tests...")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_model_creation,
        test_data_loading,
        test_device
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("SUCCESS: All tests passed! Ready for training.")
        print("\nYou can now run:")
        print("  python train_baseline.py")
    else:
        print("ERROR: Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    main()

"""
Quick test script to verify the implementation works correctly.
"""
import torch
from resnet18 import ResNet18
from pruning import StructuralPruner
from quantization import QuantizationAwareTraining

def test_resnet():
    """Test ResNet-18 creation and forward pass"""
    print("Testing ResNet-18...")
    model = ResNet18(num_classes=100)
    x = torch.randn(2, 3, 32, 32)
    output = model(x)
    print(f"✓ ResNet-18 forward pass: input {x.shape} -> output {output.shape}")
    assert output.shape == (2, 100), "Output shape mismatch!"
    return model

def test_pruning(model):
    """Test structural pruning"""
    print("\nTesting Structural Pruning...")
    pruner = StructuralPruner(model, pruning_ratio=0.3)
    threshold, actual_ratio = pruner.prune()
    stats = pruner.get_pruning_stats()
    print(f"✓ Pruning applied: threshold={threshold:.4f}, actual_ratio={actual_ratio:.4f}")
    print(f"  Total filters: {stats['overall']['total_filters']}")
    print(f"  Pruned filters: {stats['overall']['pruned_filters']}")
    print(f"  Remaining filters: {stats['overall']['remaining_filters']}")
    assert actual_ratio > 0, "No pruning occurred!"
    return pruner

def test_quantization(model):
    """Test quantization"""
    print("\nTesting Quantization...")
    quantizer = QuantizationAwareTraining(model, quantize_weights=True, quantize_activations=True)
    x = torch.randn(2, 3, 32, 32)
    quantizer.enable()
    output = model(x)
    print(f"✓ Quantization applied: input {x.shape} -> output {output.shape}")
    assert output.shape == (2, 100), "Output shape mismatch!"
    return quantizer

def test_combined(model, pruner, quantizer):
    """Test combined pruning and quantization"""
    print("\nTesting Combined Pruning + Quantization...")
    # Apply pruning
    threshold, ratio = pruner.prune()
    # Enable quantization
    quantizer.enable()
    # Forward pass
    x = torch.randn(2, 3, 32, 32)
    output = model(x)
    loss = output.sum()
    # Backward pass
    loss.backward()
    # Apply masks again
    pruner.apply_masks()
    print(f"✓ Combined approach works: pruning ratio={ratio:.4f}, loss={loss.item():.4f}")
    print("✓ Gradients computed successfully")

if __name__ == '__main__':
    print("=" * 60)
    print("Testing ResNet-18 with Pruning and Quantization")
    print("=" * 60)
    
    # Test individual components
    model = test_resnet()
    pruner = test_pruning(model)
    quantizer = test_quantization(model)
    
    # Test combined approach
    test_combined(model, pruner, quantizer)
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


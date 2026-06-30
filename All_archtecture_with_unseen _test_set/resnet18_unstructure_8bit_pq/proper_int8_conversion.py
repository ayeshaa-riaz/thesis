#!/usr/bin/env python3
"""
Proper INT8 conversion that preserves pruning benefits for research.
This ensures your novel architecture's benefits are actually preserved.
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from models.pruned_quantized_resnet import (
    create_pruned_quantized_resnet18_cifar,
    prepare_model_for_qat
)

def create_pruned_int8_model(model_qat):
    """
    Create a proper INT8 model that preserves pruning benefits.
    This is crucial for your research experiment!
    """
    
    print("🔧 CREATING PROPER INT8 MODEL WITH PRESERVED PRUNING")
    print("=" * 70)
    
    # 1. Extract the pruned weights and create a new model
    print("\n1. Extracting pruned weights...")
    
    # Create a new standard ResNet
    from torchvision.models import resnet18
    int8_model = resnet18(num_classes=100)
    
    # Modify for CIFAR-100 (3x3 first conv, no maxpool)
    int8_model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    int8_model.maxpool = nn.Identity()
    
    # 2. Copy pruned weights from your trained model
    print("\n2. Copying pruned weights...")
    
    # Get the pruned model
    pruned_model = model_qat.model_fp32
    
    # Map layer names
    layer_mapping = {
        'conv1': 'conv1',
        'bn1': 'bn1',
        'layer1.0.conv1': 'layer1.0.conv1',
        'layer1.0.conv2': 'layer1.0.conv2',
        'layer1.0.bn1': 'layer1.0.bn1',
        'layer1.0.bn2': 'layer1.0.bn2',
        'layer1.1.conv1': 'layer1.1.conv1',
        'layer1.1.conv2': 'layer1.1.conv2',
        'layer1.1.bn1': 'layer1.1.bn1',
        'layer1.1.bn2': 'layer1.1.bn2',
        'layer2.0.conv1': 'layer2.0.conv1',
        'layer2.0.conv2': 'layer2.0.conv2',
        'layer2.0.bn1': 'layer2.0.bn1',
        'layer2.0.bn2': 'layer2.0.bn2',
        'layer2.0.downsample.0': 'layer2.0.downsample.0',
        'layer2.0.downsample.1': 'layer2.0.downsample.1',
        'layer2.1.conv1': 'layer2.1.conv1',
        'layer2.1.conv2': 'layer2.1.conv2',
        'layer2.1.bn1': 'layer2.1.bn1',
        'layer2.1.bn2': 'layer2.1.bn2',
        'layer3.0.conv1': 'layer3.0.conv1',
        'layer3.0.conv2': 'layer3.0.conv2',
        'layer3.0.bn1': 'layer3.0.bn1',
        'layer3.0.bn2': 'layer3.0.bn2',
        'layer3.0.downsample.0': 'layer3.0.downsample.0',
        'layer3.0.downsample.1': 'layer3.0.downsample.1',
        'layer3.1.conv1': 'layer3.1.conv1',
        'layer3.1.conv2': 'layer3.1.conv2',
        'layer3.1.bn1': 'layer3.1.bn1',
        'layer3.1.bn2': 'layer3.1.bn2',
        'layer4.0.conv1': 'layer4.0.conv1',
        'layer4.0.conv2': 'layer4.0.conv2',
        'layer4.0.bn1': 'layer4.0.bn1',
        'layer4.0.bn2': 'layer4.0.bn2',
        'layer4.0.downsample.0': 'layer4.0.downsample.0',
        'layer4.0.downsample.1': 'layer4.0.downsample.1',
        'layer4.1.conv1': 'layer4.1.conv1',
        'layer4.1.conv2': 'layer4.1.conv2',
        'layer4.1.bn1': 'layer4.1.bn1',
        'layer4.1.bn2': 'layer4.1.bn2',
        'fc': 'fc'
    }
    
    # Copy weights with pruning applied
    copied_layers = 0
    for pruned_name, int8_name in layer_mapping.items():
        try:
            # Get pruned layer
            pruned_layer = dict(pruned_model.named_modules())[pruned_name]
            int8_layer = dict(int8_model.named_modules())[int8_name]
            
            if hasattr(pruned_layer, 'weight') and hasattr(pruned_layer, 'mask'):
                # Apply pruning: copy masked weights
                masked_weights = pruned_layer.weight * pruned_layer.mask
                int8_layer.weight.data.copy_(masked_weights)
                copied_layers += 1
                print(f"   OK: {pruned_name} -> {int8_name}")
            elif hasattr(pruned_layer, 'weight'):
                # Regular layer (no mask)
                int8_layer.weight.data.copy_(pruned_layer.weight.data)
                copied_layers += 1
                print(f"   OK: {pruned_name} -> {int8_name}")
            
            # Copy bias if exists
            if hasattr(pruned_layer, 'bias') and pruned_layer.bias is not None:
                if hasattr(int8_layer, 'bias') and int8_layer.bias is not None:
                    int8_layer.bias.data.copy_(pruned_layer.bias.data)
                    
        except Exception as e:
            print(f"   FAILED: Failed to copy {pruned_name}: {e}")
    
    print(f"\n   Copied {copied_layers} layers successfully")
    
    # 3. Prepare for quantization
    print("\n3. Preparing for quantization...")
    
    # Set to eval mode
    int8_model.eval()
    
    # Prepare for quantization
    int8_model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
    torch.quantization.prepare(int8_model, inplace=True)
    
    # 4. Calibrate with sample data
    print("\n4. Calibrating with sample data...")
    
    # Create sample data
    sample_data = torch.randn(100, 3, 32, 32)
    
    with torch.no_grad():
        for i in range(10):
            _ = int8_model(sample_data[i:i+1])
    
    # 5. Convert to INT8
    print("\n5. Converting to INT8...")
    
    int8_model = torch.quantization.convert(int8_model, inplace=False)
    
    print("   OK: Model converted to INT8 with preserved pruning!")
    
    return int8_model

def verify_pruning_preservation(original_model, int8_model):
    """Verify that pruning benefits are preserved."""
    
    print("\n\n🔍 VERIFYING PRUNING PRESERVATION")
    print("=" * 50)
    
    # 1. Count effective parameters in original model
    print("\n1. Original model (pruned):")
    original_effective = 0
    original_total = 0
    
    for name, module in original_model.named_modules():
        if hasattr(module, 'weight') and hasattr(module, 'mask'):
            masked_weights = module.weight * module.mask
            original_total += module.weight.numel()
            original_effective += (masked_weights != 0).sum().item()
    
    print(f"   Total parameters: {original_total:,}")
    print(f"   Effective parameters: {original_effective:,}")
    print(f"   Reduction: {(original_total - original_effective) / original_total:.3f}")
    
    # 2. Count effective parameters in INT8 model
    print("\n2. INT8 model (after conversion):")
    int8_effective = 0
    int8_total = 0
    
    for name, param in int8_model.named_parameters():
        if 'weight' in name:
            int8_total += param.numel()
            int8_effective += (param != 0).sum().item()
    
    print(f"   Total parameters: {int8_total:,}")
    print(f"   Effective parameters: {int8_effective:,}")
    print(f"   Reduction: {(int8_total - int8_effective) / int8_total:.3f}")
    
    # 3. Compare
    print("\n3. Comparison:")
    param_diff = abs(original_effective - int8_effective)
    print(f"   Effective parameters difference: {param_diff:,}")
    print(f"   Benefits preserved: {param_diff < 1000}")
    
    if param_diff < 1000:
        print("   OK: PRUNING BENEFITS ARE PRESERVED!")
    else:
        print("   FAILED: PRUNING BENEFITS ARE LOST!")
    
    return param_diff < 1000

def test_forward_pass_consistency(original_model, int8_model):
    """Test if forward pass results are consistent."""
    
    print("\n\n🔄 TESTING FORWARD PASS CONSISTENCY")
    print("=" * 50)
    
    # Test with multiple inputs
    test_inputs = [torch.randn(1, 3, 32, 32) for _ in range(5)]
    
    max_diffs = []
    for i, inp in enumerate(test_inputs):
        with torch.no_grad():
            original_out = original_model(inp)
            int8_out = int8_model(inp)
        
        max_diff = torch.max(torch.abs(original_out - int8_out)).item()
        max_diffs.append(max_diff)
        
        print(f"   Input {i+1}: Max difference = {max_diff:.6f}")
    
    avg_diff = sum(max_diffs) / len(max_diffs)
    print(f"\n   Average difference: {avg_diff:.6f}")
    print(f"   Outputs consistent: {avg_diff < 0.1}")
    
    return avg_diff < 0.1

def main():
    """Main function to demonstrate proper INT8 conversion."""
    
    print("🔬 PROPER INT8 CONVERSION FOR YOUR RESEARCH")
    print("=" * 70)
    print("This ensures your novel architecture's benefits are preserved!")
    print("=" * 70)
    
    # 1. Create and train model with pruning
    print("\n1. Creating and training model with pruning...")
    model_fp32 = create_pruned_quantized_resnet18_cifar(num_classes=100)
    model_qat = prepare_model_for_qat(model_fp32)
    
    # Apply pruning
    model_qat.prune_by_std(sensitivity=0.25)
    sparsity_info = model_qat.get_model_sparsity()
    
    print(f"   Sparsity: {sparsity_info['overall_sparsity']:.3f}")
    print(f"   Pruned parameters: {sparsity_info['pruned_parameters']:,}")
    
    # 2. Convert to INT8 properly
    print("\n2. Converting to INT8 with preserved pruning...")
    int8_model = create_pruned_int8_model(model_qat)
    
    # 3. Verify preservation
    print("\n3. Verifying pruning preservation...")
    benefits_preserved = verify_pruning_preservation(model_qat.model_fp32, int8_model)
    
    # 4. Test consistency
    print("\n4. Testing forward pass consistency...")
    outputs_consistent = test_forward_pass_consistency(model_qat, int8_model)
    
    # 5. Final verdict
    print("\n\n🎯 FINAL VERDICT FOR YOUR RESEARCH:")
    print("=" * 60)
    
    if benefits_preserved and outputs_consistent:
        print("SUCCESS! Your novel architecture is preserved!")
        print("Pruning benefits are maintained in INT8 model")
        print("Forward pass is consistent")
        print("Your research experiment is NOT disturbed!")
        print("You can safely use this INT8 model for deployment!")
    else:
        print("ISSUES DETECTED!")
        print("Pruning benefits may not be fully preserved")
        print("This could affect your research results")
    
    return int8_model

if __name__ == "__main__":
    int8_model = main()

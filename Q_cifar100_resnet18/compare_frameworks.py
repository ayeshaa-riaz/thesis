#!/usr/bin/env python3
"""
Comparison script to demonstrate the differences between 
PQ_cifar100_resnet18 (Pruning + Quantization) and Q_cifar100_resnet18 (Quantization only).
"""

import torch
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def compare_models():
    """Compare the model architectures."""
    print("="*80)
    print("FRAMEWORK COMPARISON: PQ vs Q")
    print("="*80)
    
    try:
        # Import quantized-only model
        from models.quantized_resnet import create_quantized_resnet18_cifar as create_q_model
        from models.quantized_resnet import prepare_model_for_qat as prepare_q_model
        
        # Create quantized-only model
        print("\n1. QUANTIZATION-ONLY MODEL (Q_cifar100_resnet18)")
        print("-" * 50)
        
        q_model = create_q_model(num_classes=100)
        q_model_qat = prepare_q_model(q_model)
        
        print(f"Model type: {type(q_model).__name__}")
        print(f"QAT wrapper type: {type(q_model_qat).__name__}")
        
        # Count parameters
        total_params = sum(p.numel() for p in q_model.parameters())
        print(f"Total parameters: {total_params:,}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            output = q_model_qat(dummy_input)
        print(f"Output shape: {output.shape}")
        
        # Check for pruning capabilities
        has_pruning = hasattr(q_model, 'get_model_sparsity')
        print(f"Has pruning capabilities: {has_pruning}")
        
        # Check for quantization capabilities
        has_quantization = any(hasattr(module, 'weight_fake_quant') for module in q_model.modules())
        print(f"Has quantization capabilities: {has_quantization}")
        
    except Exception as e:
        print(f"Error with quantized-only model: {e}")
    
    print("\n" + "="*80)
    print("KEY DIFFERENCES SUMMARY")
    print("="*80)
    
    print("\nQUANTIZATION-ONLY FRAMEWORK (Q_cifar100_resnet18):")
    print("   + Quantization-aware training (QAT)")
    print("   + Custom QuantizedLinear and QuantizedConv2d layers")
    print("   + Fake quantization during forward pass")
    print("   + INT8 conversion after training")
    print("   + Fine-tuning support")
    print("   - No pruning functionality")
    print("   - No sparsity tracking")
    print("   - No pruning masks")
    
    print("\nCOMBINED FRAMEWORK (PQ_cifar100_resnet18):")
    print("   + Quantization-aware training (QAT)")
    print("   + Pruning + Quantization combined")
    print("   + Custom PrunedQuantizedLinear and PrunedQuantizedConv2d layers")
    print("   + Pruning masks + fake quantization")
    print("   + Sparsity tracking and pruning methods")
    print("   + Periodic pruning during training")
    print("   + INT8 conversion after training")
    print("   + Fine-tuning support")
    
    print("\nUSE CASES:")
    print("\nUse Q_cifar100_resnet18 when:")
    print("   • You only need quantization (no pruning)")
    print("   • You want simpler model architecture")
    print("   • You don't need sparsity tracking")
    print("   • You want faster training (no pruning overhead)")
    
    print("\nUse PQ_cifar100_resnet18 when:")
    print("   • You need both pruning and quantization")
    print("   • You want maximum model compression")
    print("   • You need sparsity analysis")
    print("   • You want to experiment with different pruning strategies")

def compare_layer_implementations():
    """Compare the layer implementations."""
    print("\n" + "="*80)
    print("LAYER IMPLEMENTATION COMPARISON")
    print("="*80)
    
    print("\nQUANTIZATION-ONLY LAYERS:")
    print("   QuantizedLinear:")
    print("   - weight: Parameter")
    print("   - bias: Parameter (optional)")
    print("   - weight_fake_quant: FakeQuantize")
    print("   - forward(): quantize(weight) -> linear()")
    
    print("\n   QuantizedConv2d:")
    print("   - weight: Parameter")
    print("   - bias: Parameter (optional)")
    print("   - weight_fake_quant: FakeQuantize")
    print("   - forward(): quantize(weight) -> conv2d()")
    
    print("\nCOMBINED LAYERS (for reference):")
    print("   PrunedQuantizedLinear:")
    print("   - weight: Parameter")
    print("   - mask: Buffer (pruning mask)")
    print("   - bias: Parameter (optional)")
    print("   - weight_fake_quant: FakeQuantize")
    print("   - forward(): quantize(weight * mask) -> linear()")
    
    print("\n   PrunedQuantizedConv2d:")
    print("   - weight: Parameter")
    print("   - mask: Buffer (pruning mask)")
    print("   - bias: Parameter (optional)")
    print("   - weight_fake_quant: FakeQuantize")
    print("   - forward(): quantize(weight * mask) -> conv2d()")

def main():
    """Run the comparison."""
    compare_models()
    compare_layer_implementations()
    
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    print("The Q_cifar100_resnet18 framework provides a clean, focused")
    print("implementation for quantization-only training, removing all")
    print("pruning complexity while maintaining full quantization capabilities.")
    print("="*80)

if __name__ == "__main__":
    main()



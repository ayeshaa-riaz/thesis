#!/usr/bin/env python3
"""
Proper model size calculation for pruned and quantized models.
Handles both FP32 and INT8 models correctly.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Tuple
import numpy as np


def calculate_model_size_correct(model: nn.Module, model_name: str = "Model") -> Dict[str, Any]:
    """
    CORRECT: Calculate model size with proper handling of FP32 vs INT8 models.
    
    Args:
        model: The model to analyze
        model_name: Name for logging
        
    Returns:
        dict: Complete model size information
    """
    print(f"\n📊 Analyzing {model_name}...")
    
    # 1. Detect model type
    is_quantized = _is_quantized_model(model)
    is_pruned = _is_pruned_model(model)
    
    print(f"   Model Type: {'INT8 Quantized' if is_quantized else 'FP32'}")
    print(f"   Pruning: {'Yes' if is_pruned else 'No'}")
    
    # 2. Calculate basic parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 3. Calculate sparsity (if applicable)
    sparsity_info = _calculate_sparsity(model, is_pruned)
    
    # 4. Calculate sizes based on model type
    if is_quantized:
        # INT8 model: 1 byte per parameter
        base_size_mb = total_params * 1 / (1024 * 1024)
        effective_size_mb = sparsity_info['effective_parameters'] * 1 / (1024 * 1024)
    else:
        # FP32 model: 4 bytes per parameter
        base_size_mb = total_params * 4 / (1024 * 1024)
        effective_size_mb = sparsity_info['effective_parameters'] * 4 / (1024 * 1024)
    
    # 5. Calculate compression ratios
    fp32_equivalent_size = total_params * 4 / (1024 * 1024)  # What it would be in FP32
    quantization_ratio = fp32_equivalent_size / base_size_mb if base_size_mb > 0 else 1.0
    pruning_ratio = base_size_mb / effective_size_mb if effective_size_mb > 0 else 1.0
    total_compression_ratio = fp32_equivalent_size / effective_size_mb if effective_size_mb > 0 else 1.0
    
    # 6. Calculate memory footprint (including activations)
    memory_footprint = _calculate_memory_footprint(model, is_quantized)
    
    result = {
        'model_name': model_name,
        'is_quantized': is_quantized,
        'is_pruned': is_pruned,
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'effective_parameters': sparsity_info['effective_parameters'],
        'sparsity': sparsity_info['overall_sparsity'],
        'base_size_mb': base_size_mb,
        'effective_size_mb': effective_size_mb,
        'fp32_equivalent_size_mb': fp32_equivalent_size,
        'quantization_ratio': quantization_ratio,
        'pruning_ratio': pruning_ratio,
        'total_compression_ratio': total_compression_ratio,
        'memory_footprint_mb': memory_footprint,
        'layer_sparsities': sparsity_info.get('layer_sparsities', {}),
        'bytes_per_param': 1 if is_quantized else 4
    }
    
    return result


def _is_quantized_model(model: nn.Module) -> bool:
    """Check if model is quantized (INT8)."""
    for module in model.modules():
        # Check for quantized modules by looking for quantization attributes
        if hasattr(module, 'scale') and hasattr(module, 'zero_point'):
            return True
        # Check for quantized module types by string matching (safer approach)
        module_type_str = str(type(module))
        if 'QuantizedConv2d' in module_type_str or 'QuantizedLinear' in module_type_str:
            return True
        # Check for fake quantization modules
        if 'FakeQuantize' in module_type_str:
            return True
    return False


def _is_pruned_model(model: nn.Module) -> bool:
    """Check if model has pruning capabilities."""
    return hasattr(model, 'get_model_sparsity') and hasattr(model, 'get_prunable_layers')


def _calculate_sparsity(model: nn.Module, is_pruned: bool) -> Dict[str, Any]:
    """Calculate sparsity information."""
    if not is_pruned:
        return {
            'overall_sparsity': 0.0,
            'effective_parameters': sum(p.numel() for p in model.parameters()),
            'layer_sparsities': {}
        }
    
    try:
        sparsity_info = model.get_model_sparsity()
        if isinstance(sparsity_info, dict):
            overall_sparsity = sparsity_info.get('overall_sparsity', 0.0)
            total_params = sparsity_info.get('total_parameters', sum(p.numel() for p in model.parameters()))
            effective_parameters = int(total_params * (1 - overall_sparsity))
            
            return {
                'overall_sparsity': overall_sparsity,
                'effective_parameters': effective_parameters,
                'layer_sparsities': sparsity_info.get('layer_sparsities', {})
            }
        else:
            # Fallback if sparsity_info is not a dict
            return {
                'overall_sparsity': float(sparsity_info),
                'effective_parameters': int(sum(p.numel() for p in model.parameters()) * (1 - float(sparsity_info))),
                'layer_sparsities': {}
            }
    except Exception as e:
        print(f"Warning: Could not calculate sparsity: {e}")
        return {
            'overall_sparsity': 0.0,
            'effective_parameters': sum(p.numel() for p in model.parameters()),
            'layer_sparsities': {}
        }


def _calculate_memory_footprint(model: nn.Module, is_quantized: bool) -> float:
    """Calculate approximate memory footprint including activations."""
    # This is a simplified calculation
    # In practice, you'd need to trace through the model with sample inputs
    
    # Model parameters
    param_memory = sum(p.numel() for p in model.parameters()) * (1 if is_quantized else 4)
    
    # Approximate activation memory (very rough estimate)
    # For CIFAR-100: 32x32x3 input, typical ResNet-18 activations
    activation_memory = 50 * 1024 * 1024  # ~50MB rough estimate
    
    total_memory = (param_memory + activation_memory) / (1024 * 1024)
    return total_memory


def print_size_analysis(size_info: Dict[str, Any]):
    """Print detailed size analysis."""
    print(f"\n{'='*60}")
    print(f"📊 SIZE ANALYSIS: {size_info['model_name']}")
    print(f"{'='*60}")
    
    print(f"Model Type: {'INT8 Quantized' if size_info['is_quantized'] else 'FP32'}")
    print(f"Pruning: {'Yes' if size_info['is_pruned'] else 'No'}")
    print(f"Bytes per Parameter: {size_info['bytes_per_param']}")
    
    print(f"\n📈 Parameters:")
    print(f"  Total Parameters: {size_info['total_parameters']:,}")
    print(f"  Trainable Parameters: {size_info['trainable_parameters']:,}")
    print(f"  Effective Parameters: {size_info['effective_parameters']:,}")
    print(f"  Sparsity: {size_info['sparsity']:.3f}")
    
    print(f"\n💾 Size Information:")
    print(f"  Current Size: {size_info['base_size_mb']:.2f} MB")
    print(f"  Effective Size: {size_info['effective_size_mb']:.2f} MB")
    print(f"  FP32 Equivalent: {size_info['fp32_equivalent_size_mb']:.2f} MB")
    print(f"  Memory Footprint: {size_info['memory_footprint_mb']:.2f} MB")
    
    print(f"\n🗜️  Compression Ratios:")
    print(f"  Quantization: {size_info['quantization_ratio']:.2f}x")
    print(f"  Pruning: {size_info['pruning_ratio']:.2f}x")
    print(f"  Total Compression: {size_info['total_compression_ratio']:.2f}x")
    
    # Size reduction percentages
    if size_info['fp32_equivalent_size_mb'] > 0:
        size_reduction = (1 - size_info['effective_size_mb'] / size_info['fp32_equivalent_size_mb']) * 100
        print(f"  Size Reduction: {size_reduction:.1f}%")
    
    if size_info['layer_sparsities']:
        print(f"\n📋 Per-Layer Sparsity:")
        for layer_name, sparsity in size_info['layer_sparsities'].items():
            print(f"  {layer_name}: {sparsity:.3f}")


def compare_model_sizes(models: Dict[str, nn.Module]):
    """Compare multiple models."""
    print(f"\n{'='*80}")
    print("📊 MODEL SIZE COMPARISON")
    print(f"{'='*80}")
    
    results = {}
    for name, model in models.items():
        results[name] = calculate_model_size_correct(model, name)
    
    # Print comparison table
    print(f"\n{'Model':<20} {'Type':<12} {'Params':<12} {'Size (MB)':<10} {'Sparsity':<10} {'Compression':<12}")
    print("-" * 80)
    
    for name, info in results.items():
        model_type = "INT8" if info['is_quantized'] else "FP32"
        compression = f"{info['total_compression_ratio']:.1f}x"
        
        print(f"{name:<20} {model_type:<12} {info['total_parameters']:<12,} "
              f"{info['base_size_mb']:<10.2f} {info['sparsity']:<10.3f} {compression:<12}")
    
    return results


# Backward compatibility
def calculate_model_size(model: nn.Module) -> Dict[str, Any]:
    """Backward compatible wrapper."""
    size_info = calculate_model_size_correct(model)
    
    # Return in old format for compatibility
    return {
        'size_mb': size_info['base_size_mb'],
        'total_parameters': size_info['total_parameters'],
        'effective_parameters': size_info['effective_parameters'],
        'effective_size_mb': size_info['effective_size_mb'],
        'compression_ratio': size_info['total_compression_ratio'],
        'sparsity': size_info['sparsity']
    }

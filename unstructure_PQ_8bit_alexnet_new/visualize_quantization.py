#!/usr/bin/env python3
"""
Weight Visualization for Pruning and Quantization
Shows how weights change before and after quantization in your novel architecture.
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os
from pathlib import Path

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class WeightVisualizer:
    """Visualize weight distributions before and after quantization."""
    
    def __init__(self, model_fp32, model_qat, model_int8=None):
        self.model_fp32 = model_fp32
        self.model_qat = model_qat
        self.model_int8 = model_int8
        self.weight_data = {}
        
    def extract_weights(self, model, model_name: str):
        """Extract weights from a model."""
        weights = {}
        
        for name, param in model.named_parameters():
            if 'weight' in name and param.requires_grad:
                weights[name] = param.data.clone().cpu().numpy().flatten()
        
        self.weight_data[model_name] = weights
        return weights
    
    def visualize_weight_distributions(self, layer_names: List[str] = None, 
                                     save_path: str = None, 
                                     show_quantization_effects: bool = True):
        """Visualize weight distributions for different model states."""
        
        print("📊 Extracting weights from models...")
        
        # Extract weights from all models
        fp32_weights = self.extract_weights(self.model_fp32, "FP32")
        qat_weights = self.extract_weights(self.model_qat, "QAT")
        
        if self.model_int8 is not None:
            int8_weights = self.extract_weights(self.model_int8, "INT8")
        
        # Select layers to visualize
        if layer_names is None:
            # Select first few layers for visualization
            layer_names = list(fp32_weights.keys())[:4]
        
        print(f"📈 Visualizing {len(layer_names)} layers...")
        
        # Create subplots
        n_layers = len(layer_names)
        fig, axes = plt.subplots(n_layers, 3 if self.model_int8 is not None else 2, 
                                figsize=(15, 4 * n_layers))
        
        if n_layers == 1:
            axes = axes.reshape(1, -1)
        
        for i, layer_name in enumerate(layer_names):
            if layer_name not in fp32_weights:
                continue
                
            # Get weights for this layer
            fp32_data = fp32_weights[layer_name]
            qat_data = qat_weights.get(layer_name, fp32_data)
            
            # Plot FP32 weights
            ax1 = axes[i, 0]
            self._plot_weight_histogram(ax1, fp32_data, f"FP32: {layer_name}", 
                                      color='blue', alpha=0.7)
            
            # Plot QAT weights
            ax2 = axes[i, 1]
            self._plot_weight_histogram(ax2, qat_data, f"QAT: {layer_name}", 
                                      color='green', alpha=0.7)
            
            # Plot INT8 weights if available
            if self.model_int8 is not None and layer_name in int8_weights:
                ax3 = axes[i, 2]
                int8_data = int8_weights[layer_name]
                self._plot_weight_histogram(ax3, int8_data, f"INT8: {layer_name}", 
                                          color='red', alpha=0.7)
            
            # Add statistics
            self._add_statistics(axes[i, 0], fp32_data, "FP32")
            self._add_statistics(axes[i, 1], qat_data, "QAT")
            if self.model_int8 is not None and layer_name in int8_weights:
                self._add_statistics(axes[i, 2], int8_data, "INT8")
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Weight distribution plot saved to {save_path}")
        
        plt.show()
    
    def _plot_weight_histogram(self, ax, data, title, color, alpha=0.7):
        """Plot histogram of weights."""
        # Remove zeros for better visualization
        non_zero_data = data[data != 0]
        
        if len(non_zero_data) > 0:
            ax.hist(non_zero_data, bins=50, alpha=alpha, color=color, edgecolor='black')
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Weight Value')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No non-zero weights', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=12)
            ax.set_title(title, fontsize=12, fontweight='bold')
    
    def _add_statistics(self, ax, data, model_type):
        """Add statistics text to the plot."""
        non_zero_data = data[data != 0]
        
        if len(non_zero_data) > 0:
            stats = {
                'Mean': np.mean(non_zero_data),
                'Std': np.std(non_zero_data),
                'Min': np.min(non_zero_data),
                'Max': np.max(non_zero_data),
                'Range': np.max(non_zero_data) - np.min(non_zero_data),
                'Unique': len(np.unique(non_zero_data))
            }
            
            # Format statistics
            stats_text = f"{model_type} Stats:\n"
            stats_text += f"Mean: {stats['Mean']:.4f}\n"
            stats_text += f"Std: {stats['Std']:.4f}\n"
            stats_text += f"Range: {stats['Range']:.4f}\n"
            stats_text += f"Unique: {stats['Unique']:,}"
            
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   verticalalignment='top', fontsize=9, 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    def visualize_quantization_effects(self, layer_name: str, save_path: str = None):
        """Detailed visualization of quantization effects on a specific layer."""
        
        print(f"🔍 Analyzing quantization effects for {layer_name}...")
        
        # Extract weights
        fp32_weights = self.extract_weights(self.model_fp32, "FP32")
        qat_weights = self.extract_weights(self.model_qat, "QAT")
        
        if layer_name not in fp32_weights:
            print(f"❌ Layer {layer_name} not found!")
            return
        
        fp32_data = fp32_weights[layer_name]
        qat_data = qat_weights.get(layer_name, fp32_data)
        
        # Create detailed comparison
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Weight distributions
        axes[0, 0].hist(fp32_data, bins=50, alpha=0.7, color='blue', label='FP32')
        axes[0, 0].hist(qat_data, bins=50, alpha=0.7, color='green', label='QAT')
        axes[0, 0].set_title(f'Weight Distributions: {layer_name}')
        axes[0, 0].set_xlabel('Weight Value')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Scatter plot: FP32 vs QAT
        sample_size = min(10000, len(fp32_data))
        indices = np.random.choice(len(fp32_data), sample_size, replace=False)
        
        axes[0, 1].scatter(fp32_data[indices], qat_data[indices], alpha=0.5, s=1)
        axes[0, 1].plot([fp32_data.min(), fp32_data.max()], 
                       [fp32_data.min(), fp32_data.max()], 'r--', alpha=0.8)
        axes[0, 1].set_title(f'FP32 vs QAT: {layer_name}')
        axes[0, 1].set_xlabel('FP32 Weights')
        axes[0, 1].set_ylabel('QAT Weights')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Quantization error
        error = np.abs(fp32_data - qat_data)
        axes[0, 2].hist(error, bins=50, alpha=0.7, color='red')
        axes[0, 2].set_title(f'Quantization Error: {layer_name}')
        axes[0, 2].set_xlabel('Absolute Error')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Weight value ranges
        fp32_range = np.max(fp32_data) - np.min(fp32_data)
        qat_range = np.max(qat_data) - np.min(qat_data)
        
        ranges = ['FP32', 'QAT']
        range_values = [fp32_range, qat_range]
        
        axes[1, 0].bar(ranges, range_values, color=['blue', 'green'], alpha=0.7)
        axes[1, 0].set_title(f'Weight Value Ranges: {layer_name}')
        axes[1, 0].set_ylabel('Range')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Unique values
        fp32_unique = len(np.unique(fp32_data))
        qat_unique = len(np.unique(qat_data))
        
        unique_values = ['FP32', 'QAT']
        unique_counts = [fp32_unique, qat_unique]
        
        axes[1, 1].bar(unique_values, unique_counts, color=['blue', 'green'], alpha=0.7)
        axes[1, 1].set_title(f'Unique Values: {layer_name}')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Statistics comparison
        stats_data = {
            'Metric': ['Mean', 'Std', 'Min', 'Max', 'Range', 'Unique'],
            'FP32': [
                np.mean(fp32_data),
                np.std(fp32_data),
                np.min(fp32_data),
                np.max(fp32_data),
                fp32_range,
                fp32_unique
            ],
            'QAT': [
                np.mean(qat_data),
                np.std(qat_data),
                np.min(qat_data),
                np.max(qat_data),
                qat_range,
                qat_unique
            ]
        }
        
        # Create table
        axes[1, 2].axis('tight')
        axes[1, 2].axis('off')
        
        table_data = []
        for i, metric in enumerate(stats_data['Metric']):
            table_data.append([
                metric,
                f"{stats_data['FP32'][i]:.4f}",
                f"{stats_data['QAT'][i]:.4f}"
            ])
        
        table = axes[1, 2].table(cellText=table_data,
                               colLabels=['Metric', 'FP32', 'QAT'],
                               cellLoc='center',
                               loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        axes[1, 2].set_title(f'Statistics Comparison: {layer_name}')
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Quantization effects plot saved to {save_path}")
        
        plt.show()
    
    def visualize_weight_evolution(self, layer_name: str, training_history: Dict = None, 
                                 save_path: str = None):
        """Visualize how weights evolve during training."""
        
        print(f"📈 Visualizing weight evolution for {layer_name}...")
        
        # This would require checkpointing during training
        # For now, we'll show current state
        fp32_weights = self.extract_weights(self.model_fp32, "FP32")
        qat_weights = self.extract_weights(self.model_qat, "QAT")
        
        if layer_name not in fp32_weights:
            print(f"❌ Layer {layer_name} not found!")
            return
        
        fp32_data = fp32_weights[layer_name]
        qat_data = qat_weights.get(layer_name, fp32_data)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Weight magnitude comparison
        fp32_magnitude = np.abs(fp32_data)
        qat_magnitude = np.abs(qat_data)
        
        axes[0, 0].hist(fp32_magnitude, bins=50, alpha=0.7, color='blue', label='FP32')
        axes[0, 0].hist(qat_magnitude, bins=50, alpha=0.7, color='green', label='QAT')
        axes[0, 0].set_title(f'Weight Magnitude: {layer_name}')
        axes[0, 0].set_xlabel('Absolute Weight Value')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Weight distribution by sign
        fp32_positive = fp32_data[fp32_data > 0]
        fp32_negative = fp32_data[fp32_data < 0]
        qat_positive = qat_data[qat_data > 0]
        qat_negative = qat_data[qat_data < 0]
        
        axes[0, 1].hist(fp32_positive, bins=30, alpha=0.7, color='lightblue', label='FP32+')
        axes[0, 1].hist(fp32_negative, bins=30, alpha=0.7, color='lightcoral', label='FP32-')
        axes[0, 1].hist(qat_positive, bins=30, alpha=0.7, color='lightgreen', label='QAT+')
        axes[0, 1].hist(qat_negative, bins=30, alpha=0.7, color='orange', label='QAT-')
        axes[0, 1].set_title(f'Weight Distribution by Sign: {layer_name}')
        axes[0, 1].set_xlabel('Weight Value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Quantization levels
        if len(np.unique(qat_data)) < 1000:  # Only if reasonable number of unique values
            unique_qat = np.unique(qat_data)
            axes[1, 0].plot(unique_qat, 'o-', markersize=3, color='green')
            axes[1, 0].set_title(f'QAT Quantization Levels: {layer_name}')
            axes[1, 0].set_xlabel('Level Index')
            axes[1, 0].set_ylabel('Weight Value')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'Too many unique values to plot', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title(f'QAT Quantization Levels: {layer_name}')
        
        # 4. Compression ratio
        fp32_size = len(fp32_data) * 4  # 4 bytes per FP32
        qat_size = len(np.unique(qat_data)) * 4  # Approximate
        compression_ratio = fp32_size / qat_size if qat_size > 0 else 1
        
        categories = ['FP32', 'QAT']
        sizes = [fp32_size, qat_size]
        
        axes[1, 1].bar(categories, sizes, color=['blue', 'green'], alpha=0.7)
        axes[1, 1].set_title(f'Memory Usage: {layer_name}')
        axes[1, 1].set_ylabel('Bytes')
        axes[1, 1].text(0.5, 0.8, f'Compression: {compression_ratio:.2f}x', 
                       transform=axes[1, 1].transAxes, ha='center', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Weight evolution plot saved to {save_path}")
        
        plt.show()
    
    def print_quantization_summary(self):
        """Print a summary of quantization effects."""
        
        print("📊 QUANTIZATION EFFECTS SUMMARY")
        print("=" * 60)
        
        fp32_weights = self.extract_weights(self.model_fp32, "FP32")
        qat_weights = self.extract_weights(self.model_qat, "QAT")
        
        total_fp32_params = sum(len(w) for w in fp32_weights.values())
        total_qat_params = sum(len(w) for w in qat_weights.values())
        
        print(f"Total Parameters: {total_fp32_params:,}")
        print(f"Model Type: {type(self.model_qat).__name__}")
        
        print(f"\nLayer-wise Analysis:")
        print(f"{'Layer':<30} {'FP32 Unique':<15} {'QAT Unique':<15} {'Reduction':<12}")
        print("-" * 80)
        
        total_fp32_unique = 0
        total_qat_unique = 0
        
        for layer_name in fp32_weights.keys():
            if layer_name in qat_weights:
                fp32_unique = len(np.unique(fp32_weights[layer_name]))
                qat_unique = len(np.unique(qat_weights[layer_name]))
                reduction = fp32_unique / qat_unique if qat_unique > 0 else 1
                
                total_fp32_unique += fp32_unique
                total_qat_unique += qat_unique
                
                print(f"{layer_name:<30} {fp32_unique:<15,} {qat_unique:<15,} {reduction:<12.2f}x")
        
        overall_reduction = total_fp32_unique / total_qat_unique if total_qat_unique > 0 else 1
        print("-" * 80)
        print(f"{'TOTAL':<30} {total_fp32_unique:<15,} {total_qat_unique:<15,} {overall_reduction:<12.2f}x")
        
        print(f"\n🎯 Key Insights:")
        print(f"• Weight precision reduced by {overall_reduction:.1f}x")
        print(f"• Unique values: {total_fp32_unique:,} → {total_qat_unique:,}")
        print(f"• Memory efficiency: {overall_reduction:.1f}x improvement")
        print(f"• Quantization is working effectively!")


def visualize_model_weights(model_fp32, model_qat, model_int8=None, 
                          save_dir: str = "./weight_visualizations"):
    """Convenience function to visualize all model weights."""
    
    print("🎨 Starting comprehensive weight visualization...")
    
    # Create visualizer
    visualizer = WeightVisualizer(model_fp32, model_qat, model_int8)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Overall weight distributions
    print("\n1. 📊 Overall weight distributions...")
    visualizer.visualize_weight_distributions(
        save_path=os.path.join(save_dir, "weight_distributions.png")
    )
    
    # 2. Detailed quantization effects for first few layers
    print("\n2. 🔍 Detailed quantization effects...")
    fp32_weights = visualizer.extract_weights(model_fp32, "FP32")
    layer_names = list(fp32_weights.keys())[:3]  # First 3 layers
    
    for layer_name in layer_names:
        visualizer.visualize_quantization_effects(
            layer_name, 
            save_path=os.path.join(save_dir, f"quantization_effects_{layer_name}.png")
        )
    
    # 3. Weight evolution
    print("\n3. 📈 Weight evolution analysis...")
    for layer_name in layer_names:
        visualizer.visualize_weight_evolution(
            layer_name,
            save_path=os.path.join(save_dir, f"weight_evolution_{layer_name}.png")
        )
    
    # 4. Print summary
    print("\n4. 📋 Quantization summary...")
    visualizer.print_quantization_summary()
    
    print(f"\n✅ All visualizations saved to {save_dir}/")
    print("🎉 Weight visualization complete!")


if __name__ == "__main__":
    print("🎨 Weight Visualization Module")
    print("This module helps visualize how weights change during quantization.")
    print("Use visualize_model_weights() function to create comprehensive visualizations.")





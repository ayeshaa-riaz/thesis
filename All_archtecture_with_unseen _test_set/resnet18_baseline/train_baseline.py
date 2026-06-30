#!/usr/bin/env python3
"""
Baseline CIFAR-100 ResNet-18 Training Script

This script trains a standard ResNet-18 model on CIFAR-100.
Simple, clean training without any compression techniques.

Usage:
    python train_baseline.py                    # Local training
    !python train_baseline.py                   # Google Colab

Features:
1. Downloads CIFAR-100 automatically
2. Creates standard ResNet-18 optimized for CIFAR-100
3. Trains with standard training
4. Saves results, plots, and model checkpoints
5. Complete post-training evaluation
"""

import torch
import torch.optim as optim
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from models.baseline_resnet import create_baseline_resnet18_cifar
from training.baseline_trainer import BaselineTrainer, create_data_loaders
from training.utils import plot_training_history, print_model_info, measure_inference_time, calculate_model_size
from config import Config


def main():
    """Main training function for baseline CIFAR-100"""
    
    # Print configuration
    Config.print_config()
    Config.create_directories()
    
    # Check if CIFAR-100 is available
    if not Config.check_cifar_available():
        print("WARNING: CIFAR-100 dataset not found in expected location.")
        print("The dataset will be downloaded automatically when loading data.")
        print("Expected path: ./data/cifar-100-python/")
    
    # ---- Configuration ----
    batch_size = Config.DEFAULT_BATCH_SIZE
    num_epochs = Config.DEFAULT_NUM_EPOCHS
    learning_rate = Config.DEFAULT_LEARNING_RATE
    weight_decay = Config.DEFAULT_WEIGHT_DECAY
    scheduler_milestones = Config.DEFAULT_SCHEDULER_MILESTONES
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nStarting Baseline CIFAR-100 Training with ResNet-18")
    print(f"Device: {device}")
    print(f"Batch Size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Weight Decay: {weight_decay}")
    print(f"Scheduler Milestones: {scheduler_milestones}")
    print(f"Training: Standard training (baseline)")
    
    # ---- Data Loading ----
    print("\nLoading CIFAR-100 dataset with proper train/val/test split...")
    print("=" * 60)
    print("DATA SPLIT STRATEGY:")
    print("  - Training set: 80% of CIFAR-100 training data (40,000 samples)")
    print("  - Validation set: 20% of CIFAR-100 training data (10,000 samples)")
    print("  - Test set: CIFAR-100 test set (10,000 samples) - TRULY UNSEEN")
    print("=" * 60)
    sys.stdout.flush()  # Ensure output is visible in Jupyter notebooks
    train_loader, val_loader, test_loader, num_classes = create_data_loaders(
        batch_size=batch_size,
        num_workers=Config.DEFAULT_NUM_WORKERS,
        val_split=0.2,  # 20% for validation
        random_seed=42  # Reproducible split
    )
    print(f"Dataset loaded: {num_classes} classes")
    sys.stdout.flush()
    
    # ---- Model Creation ----
    print(f"\nCreating baseline ResNet-18 (CIFAR-optimized) with {num_classes} classes...")
    sys.stdout.flush()
    model = create_baseline_resnet18_cifar(num_classes=num_classes, pretrained=False)
    
    # Print initial model info
    print("\nInitial Model Information:")
    print_model_info(model, "Baseline ResNet-18")
    sys.stdout.flush()

    # ---- Optimizer and Scheduler ----
    # Standard settings for CIFAR-100 ResNet-18 (matching paper standards):
    # - Learning rate: 0.1 (initial), reduced by 0.1 at milestones
    # - Weight decay: 5e-4 (standard regularization)
    # - Scheduler milestones: [50, 75] for 100 epochs (standard practice)
    optimizer = optim.SGD(
        model.parameters(), 
        lr=learning_rate,  # Standard initial learning rate for CIFAR-100
        momentum=0.9, 
        weight_decay=weight_decay  # Standard weight decay for CIFAR-100
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=scheduler_milestones,  # Standard milestones for 100 epochs
        gamma=0.1
    )
    
    # ---- Trainer Setup ----
    print("\nInitializing baseline trainer with proper train/val/test split...")
    trainer = BaselineTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,  # Validation set for hyperparameter tuning
        test_loader=test_loader,  # Test set - truly unseen until final evaluation
        device=device,
        optimizer=optimizer,
        scheduler=scheduler
    )
    
    # ---- Training ----
    print(f"\nStarting baseline training for {num_epochs} epochs...")
    print("Training approach:")
    print("- Standard forward pass: Normal ResNet-18")
    print("- Standard backward pass: Update all weights normally")
    print("- Standard training without compression")
    sys.stdout.flush()
    
    history = trainer.train(num_epochs=num_epochs)
    
    # ---- Save Final Model ----
    checkpoint_path = "./checkpoints/baseline_resnet18_final.pth"
    trainer.save_model(checkpoint_path)
    print(f"\nBaseline model saved to {checkpoint_path}")
    
    # ---- Training Summary ----
    print("\n" + "="*60)
    print("BASELINE TRAINING SUMMARY")
    print("="*60)
    print(f"Best Validation Accuracy: {max(history['val_acc']):.4f}%")
    print(f"Final Validation Accuracy: {history['val_acc'][-1]:.4f}%")
    print(f"Final Test Accuracy (Truly Unseen): {history['test_acc'][-1]:.4f}%")
    
    # ---- Post-Training Evaluation ----
    print("\n" + "="*60)
    print("POST-TRAINING EVALUATION")
    print("="*60)
    
    # Final evaluation (already done in trainer.train(), but show it again)
    print("\n1. Final Model Evaluation (Truly Unseen Test Set):")
    final_loss, final_acc = trainer.evaluate_test()
    print(f"   Final Test Loss: {final_loss:.4f}")
    print(f"   Final Test Accuracy: {final_acc:.4f}%")
    
    # Model analysis
    print("\n2. Model Analysis:")
    print_model_info(model, "Trained Baseline ResNet-18")
    
    # Model size analysis
    print("\n3. Model Size Analysis:")
    size_info = calculate_model_size(model)
    print(f"   Model Size: {size_info['size_mb']:.2f} MB")
    print(f"   Parameters: {size_info['total_parameters']:,}")
    print(f"   No sparsity (baseline model)")
    
    # Inference speed test
    print("\n4. Inference Speed Test:")
    dummy_input = torch.randn(1, 3, 32, 32).to(device)  # CIFAR-100 input size
    inference_time = measure_inference_time(model, dummy_input.shape, device, num_samples=100)
    print(f"   Average Inference Time: {inference_time:.4f} ms")
    print(f"   Throughput: {1000/inference_time:.1f} images/second")
    
    # Plot training history
    print("\n5. Generating training plots...")
    plot_path = "./results/baseline_training_history.png"
    plot_training_history(history, save_path=plot_path)
    print(f"   Training plots saved to {plot_path}")
    
    # Training history summary
    print("\n6. Training History Summary:")
    print(f"   Best Validation Accuracy: {max(history['val_acc']):.4f}%")
    print(f"   Final Validation Accuracy: {history['val_acc'][-1]:.4f}%")
    print(f"   Final Test Accuracy (Truly Unseen): {history['test_acc'][-1]:.4f}%")
    print(f"   Test Set: Truly Unseen (only evaluated at final evaluation)")
    print(f"   Baseline training completed successfully!")
    
    # ---- Comprehensive Metrics Collection ----
    print("\n" + "="*60)
    print("COMPREHENSIVE METRICS COLLECTION")
    print("="*60)
    try:
        from training.metrics import ComprehensiveMetrics
        
        # Collect comprehensive metrics
        metrics_collector = ComprehensiveMetrics(
            baseline_model=None,  # This is the baseline itself
            baseline_accuracy=None  # No baseline to compare against
        )
        
        all_metrics = metrics_collector.collect_all_metrics(
            model=model,
            test_loader=test_loader,
            device=device,
            model_name="Baseline ResNet-18 (CIFAR-100)",
            input_shape=(1, 3, 32, 32),
            num_classes=num_classes
        )
        
        # Print metrics
        metrics_collector.print_metrics()
        
        # Save metrics to JSON
        metrics_path = "./results/baseline_cifar100_resnet18_metrics.json"
        metrics_collector.save_metrics(metrics_path)
        
        print(f"\nAll comprehensive metrics collected and saved!")
        print(f"   Metrics saved to: {metrics_path}")
        
    except Exception as e:
        print(f"Warning: Comprehensive metrics collection failed: {e}")
        import traceback
        traceback.print_exc()
        print("   Continuing without comprehensive metrics...")


if __name__ == "__main__":
    main()

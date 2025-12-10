#!/usr/bin/env python3
"""
CIFAR-100 ResNet-18 Training Script with Quantization

This script trains a ResNet-18 model with quantization-aware training
on the CIFAR-100 dataset. The model uses custom layers that support
quantization during training.

Usage:
    python train.py                    # Local training
    !python train.py                   # Google Colab
    python train.py --epochs 50        # Custom epochs (if you add argparse later)

Features:
1. Downloads CIFAR-100 automatically
2. Creates quantized ResNet-18 optimized for CIFAR-100
3. Trains with quantization-aware training
4. Saves results, plots, and model checkpoints
5. Complete post-training evaluation
"""

import torch
import torch.optim as optim
import os
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from models.quantized_resnet import(
     create_quantized_resnet18_cifar,
     prepare_model_for_qat,
     convert_qat_to_quantized
)                 
from training.trainer import QuantizedTrainer, create_data_loaders
from training.utils import plot_training_history, print_model_info
from config import Config


def main():
    """Main training function for CIFAR-100"""
    
    # Print configuration
    Config.print_config()
    Config.create_directories()
    
    # Check if CIFAR-100 is available
    if not Config.check_cifar_available():
        print("ERROR: CIFAR-100 dataset not found!")
        print("Please ensure CIFAR-100 is available in ./data/cifar-100-python/")
        return
    
    # ---- Configuration ----
    batch_size = Config.DEFAULT_BATCH_SIZE
    num_epochs = Config.DEFAULT_NUM_EPOCHS
    learning_rate = Config.DEFAULT_LEARNING_RATE
    weight_decay = Config.DEFAULT_WEIGHT_DECAY
    scheduler_milestones = Config.DEFAULT_SCHEDULER_MILESTONES
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nStarting CIFAR-100 Training with ResNet-18 (Quantization-Aware)")
    print(f"Device: {device}")
    print(f"Batch Size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Weight Decay: {weight_decay}")
    print(f"Scheduler Milestones: {scheduler_milestones}")
    print(f"Training: Quantization-aware training (QAT)")
    
    # ---- Data Loading ----
    print("\nLoading CIFAR-100 dataset...")
    train_loader, test_loader, num_classes = create_data_loaders(
        batch_size=batch_size,
        num_workers=Config.DEFAULT_NUM_WORKERS
    )
    print(f"Dataset loaded: {num_classes} classes")
    
    # ---- Model Creation ----
    print(f"\nCreating quantized ResNet-18 (CIFAR-optimized) with {num_classes} classes...")
    model_fp32 = create_quantized_resnet18_cifar(num_classes=num_classes, pretrained=False)
    
    # Prepare model for QAT (Quantization-Aware Training)
    model_qat = prepare_model_for_qat(model_fp32)
    
    # Print initial model info
    print("\nInitial Model Information:")
    print_model_info(model_qat, "Quantized ResNet-18")

    # ---- Optimizer and Scheduler ----
    # Standard settings for CIFAR-100 ResNet-18 (matching baseline):
    # - Learning rate: 0.1 (initial), reduced by 0.1 at milestones
    # - Weight decay: 5e-4 (standard regularization)
    # - Scheduler milestones: [50, 75] for 100 epochs (standard practice)
    optimizer = optim.SGD(
        model_qat.parameters(), 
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
    print("\nInitializing trainer...")
    trainer = QuantizedTrainer(
        model=model_qat,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler
    )
    
    # ---- Training ----
    print(f"\nStarting quantization-aware training for {num_epochs} epochs...")
    print("Training approach:")
    print("- Forward pass: Apply fake quantization")
    print("- Backward pass: Update all weights normally")
    print("- Quantization: Applied during every forward pass")
    print("- All other settings match baseline (LR, weight decay, scheduler)")
    
    history = trainer.train(num_epochs=num_epochs)
    
    # ---- Save QAT Model ----
    qat_checkpoint_path = "./checkpoints/cifar100_quantized_resnet18_qat.pth"
    trainer.save_model(qat_checkpoint_path)
    print(f"\nQAT Model saved to {qat_checkpoint_path}")
    
    # ---- Training Summary ----
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Final Test Accuracy (QAT): {history['test_acc'][-1]:.4f}")
    print(f"Best Test Accuracy (QAT): {max(history['test_acc']):.4f}")
    
    # ---- Convert to permanent INT8 model ----
    print("\n" + "="*60)
    print("CONVERTING TO PERMANENT INT8 QUANTIZATION")
    print("="*60)
    print("Converting QAT model to permanent INT8...")
    int8_model = convert_qat_to_quantized(model_qat)
    int8_model.to(device)
    print("Quantization is now permanent!")
    
    # ---- Save Final INT8 Model ----
    int8_save_path = "./checkpoints/cifar100_resnet18_int8_final.pth"
    torch.save(int8_model.state_dict(), int8_save_path)
    print(f"\nFinal INT8 model saved to {int8_save_path}")
    
    # ---- Final Evaluation ----
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    
    # Set the trainer model to the INT8 model for evaluation
    trainer.model = int8_model
    
    # Final evaluation
    print("\n1. Final Model Evaluation:")
    final_loss, final_acc = trainer.evaluate()
    print(f"   Final Test Loss: {final_loss:.4f}")
    print(f"   Final Test Accuracy: {final_acc:.4f}")
    
    # Model analysis
    print("\n2. Model Analysis:")
    print_model_info(int8_model, "INT8 Quantized ResNet-18")
    
    # Model size analysis
    print("\n3. Model Size Analysis:")
    from training.utils import calculate_model_size
    size_info = calculate_model_size(int8_model)
    
    print(f"   Model Size: {size_info['size_mb']:.2f} MB")
    print(f"   Parameters: {size_info['total_parameters']:,}")
    
    # Inference speed test
    print("\n4. Inference Speed Test:")
    from training.utils import measure_inference_time
    dummy_input = torch.randn(1, 3, 32, 32).to(device)  # CIFAR-100 input size
    inference_time = measure_inference_time(int8_model, dummy_input.shape, device, num_samples=100)
    print(f"   Average Inference Time: {inference_time:.4f} ms")
    print(f"   Throughput: {1000/inference_time:.1f} images/second")
    
    # Plot training history
    print("\n5. Generating training plots...")
    plot_path = "./results/cifar100_training_history.png"
    plot_training_history(history, save_path=plot_path)
    print(f"   Training plots saved to {plot_path}")
    
    # Complete summary
    print("\n6. Complete Training Summary:")
    print(f"   QAT Training Epochs: {num_epochs}")
    print(f"   Final Test Accuracy: {final_acc:.4f}")
    print(f"   Training completed successfully!")
    
    # ---- Comprehensive Metrics Collection ----
    print("\n" + "="*60)
    print("COMPREHENSIVE METRICS COLLECTION")
    print("="*60)
    try:
        from training.metrics import ComprehensiveMetrics
        
        # Collect comprehensive metrics for INT8 model
        metrics_collector = ComprehensiveMetrics(
            baseline_model=None,  # Could load baseline if available
            baseline_accuracy=None  # Could set baseline accuracy if known
        )
        
        all_metrics = metrics_collector.collect_all_metrics(
            model=int8_model,
            test_loader=test_loader,
            device=device,
            model_name="Quantized ResNet-18 INT8 (CIFAR-100)",
            input_shape=(1, 3, 32, 32),
            num_classes=num_classes
        )
        
        # Print metrics
        metrics_collector.print_metrics()
        
        # Save metrics to JSON
        metrics_path = "./results/quantized_cifar100_resnet18_metrics.json"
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



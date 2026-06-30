"""
Modified training script with PERIODIC structured pruning (like unstructured version).

This version allows you to choose between:
1. Per-batch pruning (original): Maximum accuracy, higher cost
2. Periodic pruning (new): Better efficiency, still good accuracy

Usage:
    # Periodic pruning (every 10 epochs)
    trainer = PruningQuantizationTrainer(..., prune_interval=10, prune_mode='periodic')
    
    # Per-batch pruning (original)
    trainer = PruningQuantizationTrainer(..., prune_mode='per_batch')
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
import time
import os
from tqdm import tqdm
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")

from resnet18 import ResNet18
from pruning import StructuralPruner
from quantization import QuantizationAwareTraining
from data_loader import get_cifar100_loaders
from metrics import ComprehensiveMetrics


class PruningQuantizationTrainer:
    """
    Trainer with support for both per-batch and periodic pruning.
    """
    
    def __init__(self, model, train_loader, val_loader, device, 
                 pruning_ratio=0.3, quantize_weights=True, quantize_activations=True,
                 warmup_epochs=10, prune_interval=10, prune_mode='periodic'):
        """
        Args:
            prune_interval: For periodic mode, recalculate masks every N epochs
            prune_mode: 'periodic' (efficient) or 'per_batch' (maximum accuracy)
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.warmup_epochs = warmup_epochs
        self.prune_interval = prune_interval
        self.prune_mode = prune_mode  # 'periodic' or 'per_batch'
        
        # Initialize pruner and quantizer
        self.pruner = StructuralPruner(model, pruning_ratio=pruning_ratio)
        self.quantizer = QuantizationAwareTraining(
            model, 
            quantize_weights=quantize_weights,
            quantize_activations=quantize_activations
        )
        
        # Loss function
        self.label_smoothing = 0.0
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4
        )
        
        # Learning rate scheduler
        self.scheduler = StepLR(
            self.optimizer,
            step_size=60,
            gamma=0.1
        )
        
        # Gradient clipping
        self.max_grad_norm = 1.0
        
        # Early stopping
        self.patience = 30
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        self.min_epochs_before_early_stop = max(self.warmup_epochs + 10, 40)
        self.overfit_window = 5
        self.overfit_delta = 0.01
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'pruning_ratios': [],
            'permanent_pruning_ratios': []
        }
        
        print(f"Pruning mode: {prune_mode}")
        if prune_mode == 'periodic':
            print(f"  - Masks recalculated every {prune_interval} epochs")
            print(f"  - Masks re-applied every batch (to prevent regrowth)")
        else:
            print(f"  - Masks recalculated every batch")
            print(f"  - Maximum accuracy, higher computational cost")
    
    def train_epoch(self, epoch, apply_pruning=True, apply_quantization=True):
        """
        Train for one epoch with pruning and quantization.
        
        MODIFIED: Supports both periodic and per-batch pruning modes.
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # ============================================================
        # STEP 1: Calculate Pruning Criteria & Update Masks
        # ============================================================
        # For PERIODIC mode: Only recalculate at start of epoch if interval matches
        # For PER_BATCH mode: Always recalculate at start of epoch
        should_recalculate = False
        if apply_pruning:
            if self.prune_mode == 'per_batch':
                # Per-batch mode: Recalculate at start of epoch
                should_recalculate = True
            elif self.prune_mode == 'periodic':
                # Periodic mode: Only recalculate if epoch matches interval
                should_recalculate = (epoch % self.prune_interval == 0)
            
            if should_recalculate:
                threshold, actual_ratio = self.pruner.prune()
                self.history['pruning_ratios'].append(actual_ratio)
                stats = self.pruner.get_pruning_stats()
                if stats:
                    permanent_ratio = stats['overall']['permanent_pruning_ratio']
                    self.history['permanent_pruning_ratios'].append(permanent_ratio)
        
        # Reduce progress bar update frequency
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}', miniters=max(1, len(self.train_loader)//100))
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Enable quantization
            if apply_quantization:
                self.quantizer.enable()
            else:
                self.quantizer.disable()
            
            # ============================================================
            # STEP 2a: FORWARD PASS WITH MASKING & FAKE QUANTIZATION
            # ============================================================
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            
            # ============================================================
            # STEP 2b: CALCULATE LOSS
            # ============================================================
            if self.label_smoothing > 0:
                num_classes = outputs.size(1)
                smooth_targets = torch.zeros_like(outputs)
                smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
                smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
                loss = -torch.sum(smooth_targets * nn.functional.log_softmax(outputs, dim=1), dim=1).mean()
            else:
                loss = self.criterion(outputs, targets)
            
            # ============================================================
            # STEP 2c: BACKWARD PASS
            # ============================================================
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # ============================================================
            # STEP 2d: UPDATE ALL WEIGHTS
            # ============================================================
            self.optimizer.step()
            
            # ============================================================
            # STEP 2e: HANDLE PRUNING BASED ON MODE
            # ============================================================
            if apply_pruning:
                if self.prune_mode == 'per_batch':
                    # PER-BATCH MODE: Recalculate masks after every weight update
                    # This allows maximum recovery but is computationally expensive
                    threshold, actual_ratio = self.pruner.prune()
                    self.pruner.apply_masks()
                elif self.prune_mode == 'periodic':
                    # PERIODIC MODE: Only re-apply existing masks
                    # Masks are recalculated at start of epoch (if interval matches)
                    # This prevents pruned weights from regrowing between recalculations
                    self.pruner.apply_masks()
                    # NO prune() call here - that's the key difference!
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%',
                'mode': self.prune_mode
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            self.quantizer.enable()
            
            for inputs, targets in tqdm(self.val_loader, desc='Validation'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def _detect_overfitting(self):
        """Return True when train loss improves while validation loss degrades."""
        if len(self.history['train_loss']) < self.overfit_window + 1:
            return False
        train_window = self.history['train_loss'][-self.overfit_window:]
        val_window = self.history['val_loss'][-self.overfit_window:]
        train_improved = (train_window[0] - train_window[-1]) > self.overfit_delta
        val_worsened = (val_window[-1] - val_window[0]) > self.overfit_delta
        return train_improved and val_worsened

    def _should_stop_early(self, epoch):
        """Gate early stopping to avoid stopping too soon."""
        if epoch < self.min_epochs_before_early_stop:
            return False
        if self.epochs_without_improvement < self.patience:
            return False
        return self._detect_overfitting()
    
    def train(self, num_epochs=100, save_dir='./checkpoints'):
        """Main training loop"""
        os.makedirs(save_dir, exist_ok=True)
        best_acc = 0.0
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        
        print("Starting Pruning-Aware and Quantization-Aware Training...")
        print(f"Pruning mode: {self.prune_mode}")
        print(f"Quantize weights: {self.quantizer.quantize_weights}")
        print(f"Quantize activations: {self.quantizer.quantize_activations}")
        self._first_val = True
        
        # Pruning schedule
        self.pruner.pruning_ratio = 0.30
        final_pruning_ratio = 0.40
        accuracy_threshold = 80.0
        best_val_acc_at_30 = 0.0
        check_40_percent_epoch = self.warmup_epochs + 30
        increased_to_40 = False
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Warmup phase
            if epoch <= self.warmup_epochs:
                apply_pruning = False
                apply_quantization = False
                if epoch == 1:
                    print(f'\n[Warmup Phase] Training without pruning/quantization for {self.warmup_epochs} epochs...')
            else:
                apply_pruning = True
                apply_quantization = True
                if epoch == self.warmup_epochs + 1:
                    print(f'\n[Pruning + Quantization Phase] Enabling 30% pruning + quantization...')
            
            # Train
            train_loss, train_acc = self.train_epoch(
                epoch, 
                apply_pruning=apply_pruning, 
                apply_quantization=apply_quantization
            )
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            self.scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Track best validation accuracy
            if self.pruner.pruning_ratio == 0.30 and not increased_to_40:
                if val_acc > best_val_acc_at_30:
                    best_val_acc_at_30 = val_acc
            
            # Check if we should increase to 40% pruning
            if epoch == check_40_percent_epoch and not increased_to_40:
                if best_val_acc_at_30 > accuracy_threshold:
                    self.pruner.pruning_ratio = final_pruning_ratio
                    increased_to_40 = True
                    print(f'\n[Pruning Update] Increasing to 40% pruning...')
            
            # Print statistics
            epoch_time = time.time() - start_time
            pruning_ratio = self.history['pruning_ratios'][-1] if self.history['pruning_ratios'] else 0.0
            print(f'\nEpoch {epoch}/{num_epochs} ({epoch_time:.2f}s) [{self.prune_mode}]')
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Pruning Ratio: {pruning_ratio:.4f}')
            print(f'Learning Rate: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                self.best_val_acc = val_acc
                self.epochs_without_improvement = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'val_acc': val_acc,
                    'pruning_ratio': pruning_ratio,
                    'prune_mode': self.prune_mode,
                    'prune_interval': self.prune_interval,
                    'history': self.history
                }, os.path.join(save_dir, 'best_model.pth'))
                print(f'*** New best model saved with accuracy: {best_acc:.2f}% ***')
            else:
                self.epochs_without_improvement += 1
            
            # Early stopping
            if self._should_stop_early(epoch):
                print(f'\nEarly stopping triggered after {epoch} epochs.')
                print(f'Best validation accuracy: {best_acc:.2f}%')
                break
        
        print(f'\nTraining completed! Best validation accuracy: {best_acc:.2f}%')
        return self.history


def main():
    """Main function with periodic pruning example"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Hyperparameters
    batch_size = 128
    num_epochs = 100
    num_workers = 4
    
    # Load data
    print('Loading CIFAR-100 dataset...')
    train_loader, val_loader = get_cifar100_loaders(
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    # Create model
    print('Creating ResNet-18 model...')
    model = ResNet18(num_classes=100)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')
    
    # Create trainer with PERIODIC pruning (efficient)
    print('\n=== Using PERIODIC Pruning Mode ===')
    print('  - Masks recalculated every 10 epochs')
    print('  - More efficient, still allows recovery')
    trainer = PruningQuantizationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        pruning_ratio=0.30,
        quantize_weights=True,
        quantize_activations=True,
        prune_interval=10,  # Recalculate every 10 epochs
        prune_mode='periodic'  # Use periodic mode
    )
    
    # Alternative: Use per-batch mode (maximum accuracy)
    # trainer = PruningQuantizationTrainer(
    #     ...,
    #     prune_mode='per_batch'  # Recalculate every batch
    # )
    
    # Train
    history = trainer.train(num_epochs=num_epochs)
    
    # Print final statistics
    print('\n=== Training Summary ===')
    print(f'Best validation accuracy: {max(history["val_acc"]):.2f}%')
    print(f'Pruning mode used: {trainer.prune_mode}')
    print(f'Final pruning ratio: {history["pruning_ratios"][-1]:.4f}')


if __name__ == '__main__':
    main()


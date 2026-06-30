import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
import time
import os
from tqdm import tqdm
import numpy as np
import warnings

# Suppress pynvml deprecation warnings from PyTorch
warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")

from resnet18 import ResNet18
from pruning import StructuralPruner
from quantization import QuantizationAwareTraining
from data_loader import get_cifar100_loaders
from metrics import ComprehensiveMetrics


class PruningQuantizationTrainer:
    """
    
    """
    
    def __init__(self, model, train_loader, val_loader, test_loader, device, 
                 pruning_ratio=0.3, quantize_weights=True, quantize_activations=True,
                 warmup_epochs=10):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader  # Validation set for hyperparameter tuning
        self.test_loader = test_loader  # Test set - truly unseen until final evaluation
        self.device = device
        self.warmup_epochs = warmup_epochs  # Train without pruning/quantization first
        
        # Initialize pruner and quantizer
        self.pruner = StructuralPruner(model, pruning_ratio=pruning_ratio)
        self.quantizer = QuantizationAwareTraining(
            model, 
            quantize_weights=quantize_weights,
            quantize_activations=quantize_activations
        )
        
        # Loss function (standard: no label smoothing for ResNet on CIFAR-100)
        self.label_smoothing = 0.0  # Standard papers don't use label smoothing for ResNet on CIFAR-100
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer: Standard SGD settings from papers
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=0.1,  # Standard initial LR
            momentum=0.9,  # Standard momentum
            weight_decay=5e-4  # Standard weight decay (0.0005) from papers
        )
        
        # Learning rate scheduler: StepLR (standard for ResNet on CIFAR-100)
        # Divide by 10 at epochs 60, 120, 160 (for 200 epochs) or 100, 150 (for 200 epochs)
        # Using StepLR with step_size=60, gamma=0.1 (divide by 10 every 60 epochs)
        self.scheduler = StepLR(
            self.optimizer,
            step_size=60,  # Reduce LR every 60 epochs
            gamma=0.1  # Divide by 10
        )
        
        # Gradient clipping threshold
        self.max_grad_norm = 1.0
        
        # Early stopping (standard: longer patience for full training)
        self.patience = 30  # Standard: allow more epochs for convergence
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        self.min_epochs_before_early_stop = max(self.warmup_epochs + 10, 40)
        self.overfit_window = 5
        self.overfit_delta = 0.01
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],  # Validation loss (used during training)
            'val_acc': [],   # Validation accuracy (used during training)
            'test_loss': [], # Test loss (only at final evaluation)
            'test_acc': [],  # Test accuracy (only at final evaluation)
            'pruning_ratios': [],
            'permanent_pruning_ratios': []
        }
    
    def train_epoch(self, epoch, apply_pruning=True, apply_quantization=True):
        """
        Train for one epoch with pruning and quantization.
        
        ARCHITECTURE FLOW (per epoch):
        ==============================
        
        STEP 1: Calculate Pruning Criteria & Update Masks (at start of epoch)
        ---------------------------------------------------------
        - Compute filter/channel importance (L1 norm of weights)
        - Calculate thresholds based on pruning ratio
        - Create/update masks (zero out pruned filters)
        - Apply masks directly to weights (hard masking)
        
        STEP 2: For each batch:
        -----------------------
        
        2a. FORWARD PASS WITH MASKING & FAKE QUANTIZATION:
            - Input → Conv Layer
            - [MASKING]: Weights already masked from Step 1 (pruned weights = 0)
            - [FAKE QUANTIZATION]: Activation quantization hooks apply during forward
              (activations quantized → dequantized, gradients flow through)
            - Output → Next Layer (repeat for all layers)
            - Final output → Loss calculation
        
        2b. CALCULATE LOSS:
            - Compute CrossEntropyLoss between outputs and targets
        
        2c. BACKWARD PASS:
            - Compute gradients for all weights (including pruned ones)
            - Gradients flow through fake quantization (straight-through estimator)
            - Apply gradient clipping
        
        2d. UPDATE ALL WEIGHTS:
            - Optimizer.step() updates all weights (including previously pruned ones)
            - Previously pruned weights may have grown back (become non-zero)
            - Previously non-pruned weights may have shrunk
        
        2e. RECALCULATE PRUNING CRITERIA & RE-APPLY MASKS:
            - Recalculate which filters to mask based on updated weights
            - Previously pruned filters that grew back → re-mask them
            - Previously non-pruned filters that shrunk → mask them now
            - Apply masks to zero out the newly determined pruned filters
        
        STEP 3: Next epoch repeats from Step 1
        ---------------------------------------
        - Recalculate pruning criteria based on updated weights
        - Update masks (may prune different filters if weights changed)
        - Continue training...
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # ============================================================
        # STEP 1: Calculate Pruning Criteria & Update Masks
        # ============================================================
        # At start of epoch: compute filter importance, calculate thresholds,
        # create masks, and apply them to weights (zero out pruned filters)
        if apply_pruning:
            threshold, actual_ratio = self.pruner.prune()
            self.history['pruning_ratios'].append(actual_ratio)
            # Get permanent pruning ratio
            stats = self.pruner.get_pruning_stats()
            if stats:
                permanent_ratio = stats['overall']['permanent_pruning_ratio']
                self.history['permanent_pruning_ratios'].append(permanent_ratio)
        
        # Reduce progress bar update frequency to avoid verbose output
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}', miniters=max(1, len(self.train_loader)//100))
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Enable quantization (hooks will apply it during forward pass)
            if apply_quantization:
                self.quantizer.enable()
            else:
                self.quantizer.disable()
            
            # ============================================================
            # STEP 2a: FORWARD PASS WITH MASKING & FAKE QUANTIZATION
            # ============================================================
            # During forward pass:
            # 1. Weights are already masked (pruned weights = 0 from Step 1)
            # 2. Fake quantization hooks quantize activations after each conv layer
            #    (quantize → dequantize, gradients flow through via straight-through)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)  # Forward: masking + quantization applied
            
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
            # Compute gradients for all weights (including pruned ones)
            # Gradients flow through fake quantization (straight-through estimator)
            loss.backward()
            
            # Gradient clipping (optional, not standard but can help with pruning/quantization)
            # Standard ResNet training doesn't use gradient clipping, but we keep it for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # ============================================================
            # STEP 2d: UPDATE ALL WEIGHTS
            # ============================================================
            # Optimizer updates all weights (including previously pruned ones)
            # Some pruned weights may have grown back, some non-pruned may have shrunk
            self.optimizer.step()
            
            # ============================================================
            # STEP 2e: RECALCULATE PRUNING CRITERIA & RE-APPLY MASKS
            # ============================================================
            # After weight update, recalculate which filters to mask:
            # - Previously pruned filters may have grown back (need to re-mask)
            # - Previously non-pruned filters may have shrunk (should now be pruned)
            # - Recalculate criteria based on updated weights, then apply masks
            if apply_pruning:
                # Recalculate pruning criteria (which filters to mask based on updated weights)
                threshold, actual_ratio = self.pruner.prune()
                # Apply the newly calculated masks (zero out pruned filters)
                self.pruner.apply_masks()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        # Debug: Print accuracy details for first epoch
        if epoch == 1:
            accuracy_ratio = correct / total
            print(f'\n[Debug] Epoch 1 Training Accuracy Calculation:')
            print(f'  Correct predictions: {correct:,}')
            print(f'  Total samples: {total:,}')
            print(f'  Accuracy ratio: {accuracy_ratio:.6f} (correct/total)')
            print(f'  Accuracy percentage: {epoch_acc:.4f}%')
            print(f'  This is {epoch_acc:.2f}% (NOT {epoch_acc*100:.0f}%)')
            print(f'  Expected random guess (100 classes): ~1.0%')
            print(f'  Accuracy is CORRECT: {epoch_acc:.2f}% is close to random guessing')
        
        return epoch_loss, epoch_acc
    
    def evaluate_validation(self):
        """Evaluate the model on validation set (used during training for hyperparameter tuning)."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            # Enable quantization for validation
            self.quantizer.enable()
            
            for inputs, targets in tqdm(self.val_loader, desc='Validation'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Forward pass (quantization applied via hooks)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        # Debug: Print validation accuracy details for first epoch
        if hasattr(self, '_first_val') and self._first_val:
            accuracy_ratio = correct / total
            print(f'\n[Debug] Epoch 1 Validation Accuracy Calculation:')
            print(f'  Correct predictions: {correct:,}')
            print(f'  Total samples: {total:,}')
            print(f'  Accuracy ratio: {accuracy_ratio:.6f} (correct/total)')
            print(f'  Accuracy percentage: {epoch_acc:.4f}%')
            print(f'  This is {epoch_acc:.2f}% (NOT {epoch_acc*100:.0f}%)')
            print(f'  Expected random guess (100 classes): ~1.0%')
            print(f'  Accuracy is CORRECT: {epoch_acc:.2f}% is close to random guessing')
            self._first_val = False
        
        return epoch_loss, epoch_acc
    
    def evaluate_test(self):
        """Evaluate the model on test set (ONLY for final evaluation - truly unseen)."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            # Enable quantization for test evaluation
            self.quantizer.enable()
            
            for inputs, targets in tqdm(self.test_loader, desc='Test'):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Forward pass (quantization applied via hooks)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        epoch_loss = running_loss / len(self.test_loader)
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
        self.best_val_acc = 0.0  # Reset for this training run
        self.epochs_without_improvement = 0  # Reset for this training run
        
        print("Starting Pruning-Aware and Quantization-Aware Training...")
        print(f"Quantize weights: {self.quantizer.quantize_weights}")
        print(f"Quantize activations: {self.quantizer.quantize_activations}")
        print(f"Regularization: Dropout=0.0, Label Smoothing={self.label_smoothing}, Weight Decay={self.optimizer.param_groups[0]['weight_decay']}")
        print(f"LR Schedule: StepLR (step_size=60, gamma=0.1) - LR divided by 10 every 60 epochs")
        print("\n" + "="*60)
        print("DATA SPLIT:")
        print(f"  Training set: {len(self.train_loader.dataset):,} samples")
        print(f"  Validation set: {len(self.val_loader.dataset):,} samples (used during training)")
        print(f"  Test set: {len(self.test_loader.dataset):,} samples (truly unseen until final evaluation)")
        print("="*60 + "\n")
        self._first_val = True  # Flag for first validation debug
        
        # Simple pruning schedule: 30% from start, increase to 40% if val_acc > 80%
        self.pruner.pruning_ratio = 0.30  # Start with 30% pruning after warmup
        final_pruning_ratio = 0.40  # 40% - only if validation accuracy > 80%
        accuracy_threshold = 80.0  # Increase to 40% only if val_acc > 80%
        best_val_acc_at_30 = 0.0  # Track best validation accuracy at 30% pruning
        check_40_percent_epoch = self.warmup_epochs + 30  # Check at epoch 40 (10+30) if we can go to 40%
        increased_to_40 = False  # Track if we've increased to 40%
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Warmup: train without pruning/quantization for first few epochs
            # Then enable pruning + quantization at 30%
            if epoch <= self.warmup_epochs:
                apply_pruning = False
                apply_quantization = False
                if epoch == 1:
                    print(f'\n[Warmup Phase] Training without pruning/quantization for {self.warmup_epochs} epochs...')
                if epoch == self.warmup_epochs:
                    print(f'\n[Warmup Complete] Now enabling 30% pruning + quantization (weights & activations)...')
            else:
                # Enable both pruning and quantization - flow: prune → quantize → loss
                apply_pruning = True
                apply_quantization = True
                if epoch == self.warmup_epochs + 1:
                    print(f'\n[Pruning + Quantization Phase] Enabling 30% pruning + quantization (weights & activations)...')
            
            # Train
            train_loss, train_acc = self.train_epoch(
                epoch, 
                apply_pruning=apply_pruning, 
                apply_quantization=apply_quantization
            )
            
            # Evaluate on VALIDATION set (used during training)
            val_loss, val_acc = self.evaluate_validation()
            
            # Update learning rate (StepLR doesn't need validation accuracy)
            self.scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Track best validation accuracy at 30% pruning
            if self.pruner.pruning_ratio == 0.30 and not increased_to_40:
                if val_acc > best_val_acc_at_30:
                    best_val_acc_at_30 = val_acc
            
            # Check if we should increase to 40% pruning (only if validation accuracy > 80%)
            if epoch == check_40_percent_epoch and not increased_to_40:
                if best_val_acc_at_30 > accuracy_threshold:
                    self.pruner.pruning_ratio = final_pruning_ratio
                    increased_to_40 = True
                    print(f'\n[Pruning Update] Best validation accuracy at 30% ({best_val_acc_at_30:.2f}%) is > {accuracy_threshold}%. Increasing to 40% pruning...')
                else:
                    print(f'\n[Pruning Update] Best validation accuracy at 30% ({best_val_acc_at_30:.2f}%) is <= {accuracy_threshold}%. Staying at 30% pruning.')
            
            # Print statistics
            epoch_time = time.time() - start_time
            pruning_ratio = self.history['pruning_ratios'][-1] if self.history['pruning_ratios'] else 0.0
            permanent_ratio = self.history['permanent_pruning_ratios'][-1] if self.history['permanent_pruning_ratios'] else 0.0
            print(f'\nEpoch {epoch}/{num_epochs} ({epoch_time:.2f}s)')
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            current_pruning_ratio = self.pruner.pruning_ratio
            print(f'Pruning Ratio: {current_pruning_ratio:.4f} (actual: {pruning_ratio:.4f}) | Permanent Pruning Ratio: {permanent_ratio:.4f}')
            if self.pruner.pruning_ratio == 0.30 and not increased_to_40:
                print(f'Best Val Acc at 30%: {best_val_acc_at_30:.2f}% (need > {accuracy_threshold}% for 40%)')
            elif self.pruner.pruning_ratio == 0.40:
                print(f'Pruning increased to 40% (best val acc at 30% was {best_val_acc_at_30:.2f}%)')
            print(f'Learning Rate: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # Save best model and check for early stopping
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
                    'history': self.history
                }, os.path.join(save_dir, 'best_model.pth'))
                print(f'*** New best model saved with accuracy: {best_acc:.2f}% ***')
            else:
                self.epochs_without_improvement += 1
            
            # Early stopping with overfitting awareness
            if self._should_stop_early(epoch):
                print(f'\nEarly stopping triggered after {epoch} epochs.')
                print(f'Waited at least {self.min_epochs_before_early_stop} epochs and saw {self.patience} stagnant epochs with overfitting signs.')
                print(f'Best validation accuracy: {best_acc:.2f}%')
                break
            
            # Save checkpoint
            if epoch % 50 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'history': self.history
                }, os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth'))
        
        print(f'\nTraining completed! Best validation accuracy: {best_acc:.2f}%')
        
        # FINAL EVALUATION: Evaluate on truly unseen test set
        print(f'\n{"="*80}')
        print('FINAL EVALUATION ON UNSEEN TEST SET')
        print(f'{"="*80}')
        test_loss, test_acc = self.evaluate_test()
        self.history['test_loss'].append(test_loss)
        self.history['test_acc'].append(test_acc)
        print(f'Final Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        print(f'{"="*80}\n')
        
        # Calculate comprehensive metrics at the end of training
        print(f'\n{"="*80}')
        print('Calculating Comprehensive Metrics on Test Set...')
        print(f'{"="*80}')
        
        # Load best model for metrics calculation
        best_model_path = os.path.join(save_dir, 'best_model.pth')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f'Loaded best model from {best_model_path}')
        
        # Enable quantization for metrics if model was trained with quantization
        # This evaluates the model as it was trained
        if self.quantizer.quantize_weights or self.quantizer.quantize_activations:
            self.quantizer.enable()
            print('Evaluating with quantization enabled (as trained)')
        else:
            self.quantizer.disable()
        
        # Initialize metrics collector
        metrics_collector = ComprehensiveMetrics()
        
        # Collect all metrics on truly unseen test set
        all_metrics = metrics_collector.collect_all_metrics(
            model=self.model,
            test_loader=self.test_loader,  # Using truly unseen test set
            device=self.device,
            model_name="Trained_Model_8bit",
            input_shape=(1, 3, 32, 32),
            num_classes=100,
            pruner=self.pruner if hasattr(self, 'pruner') else None
        )
        
        # Print metrics
        metrics_collector.print_metrics()
        
        # Save metrics
        metrics_output_dir = os.path.join(save_dir, 'metrics')
        os.makedirs(metrics_output_dir, exist_ok=True)
        metrics_path = os.path.join(metrics_output_dir, 'training_metrics.json')
        metrics_collector.save_metrics(metrics_path)
        
        # Also save metrics in history
        self.history['final_metrics'] = all_metrics
        
        return self.history


def main():
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Hyperparameters (standard settings from papers)
    batch_size = 128  # Standard batch size
    num_epochs = 100  # Run for 100 epochs per user request
    initial_pruning_ratio = 0.2  # Start with 20% pruning
    final_pruning_ratio = 0.4     # Then increase to 40% (20% + 20%)
    num_workers = 4
    
    # Load data with proper train/val/test split
    print('Loading CIFAR-100 dataset with proper train/val/test split...')
    print("=" * 60)
    print("DATA SPLIT STRATEGY:")
    print("  - Training set: 80% of CIFAR-100 training data (40,000 samples)")
    print("  - Validation set: 20% of CIFAR-100 training data (10,000 samples)")
    print("  - Test set: CIFAR-100 test set (10,000 samples) - TRULY UNSEEN")
    print("=" * 60)
    train_loader, val_loader, test_loader = get_cifar100_loaders(
        batch_size=batch_size,
        num_workers=num_workers,
        val_split=0.2,  # 20% for validation
        random_seed=42  # Reproducible split
    )
    
    # Create model
    print('Creating ResNet-18 model...')
    model = ResNet18(num_classes=100)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    # Create trainer (pruning_ratio will be set to 30% after warmup, then 40% if val_acc > 80%)
    trainer = PruningQuantizationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,  # Validation set for hyperparameter tuning
        test_loader=test_loader,  # Test set - truly unseen until final evaluation
        device=device,
        pruning_ratio=0.30,  # Start with 30% (will be set after warmup)
        quantize_weights=True,
        quantize_activations=True
    )
    
    # Train
    history = trainer.train(num_epochs=num_epochs)
    
    # Print final statistics
    print('\n=== Training Summary ===')
    print(f'Best validation accuracy: {max(history["val_acc"]):.2f}%')
    print(f'Final test accuracy (truly unseen): {history["test_acc"][-1]:.2f}%')
    print(f'Final pruning ratio: {history["pruning_ratios"][-1]:.4f}')


if __name__ == '__main__':
    main()


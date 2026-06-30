#!/usr/bin/env python3
"""
Trainer for combined pruning and quantization aware training.
WITH PROPER TRAIN/VAL/TEST SPLIT - Test set is truly unseen until final evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
from typing import Dict, List, Tuple, Optional
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


class TransformDataset(torch.utils.data.Dataset):
    """Dataset wrapper that applies transforms to a subset of a base dataset.
    
    This class is defined at module level to be picklable for Windows multiprocessing.
    """
    def __init__(self, base_dataset, indices, transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        image, label = self.base_dataset[actual_idx]
        if self.transform:
            image = self.transform(image)
        return image, label
    
    def __len__(self):
        return len(self.indices)


class PrunedQuantizedTrainer:
    """Trainer for models with combined pruning and quantization aware training."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, 
                 test_loader: DataLoader, device: torch.device, optimizer: optim.Optimizer, 
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 prune_interval: int = 10, prune_sensitivity: float = 0.25):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader  # Validation set for hyperparameter tuning
        self.test_loader = test_loader  # Test set - truly unseen until final evaluation
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.prune_interval = prune_interval
        self.prune_sensitivity = prune_sensitivity
        self.criterion = nn.CrossEntropyLoss()
        
        # Move model to device
        self.model.to(device)
        
        # Check if model is QAT-enabled
        self.is_qat_model = self._check_qat_preparation()
        if self.is_qat_model:
            print("Detected QAT model - fake quantization will be applied during training")
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],  # Validation loss (used during training)
            'val_acc': [],   # Validation accuracy (used during training)
            'test_loss': [], # Test loss (only at final evaluation)
            'test_acc': [],  # Test accuracy (only at final evaluation)
            'sparsity': []
        }
    
    def _check_qat_preparation(self) -> bool:
        """Check if model has fake quantization layers"""
        for module in self.model.modules():
            # Check for fake quantization attributes
            if hasattr(module, 'weight_fake_quant'):
                return True
            # Check for PyTorch QAT preparation
            if hasattr(module, 'qconfig') and module.qconfig is not None:
                return True
        return False
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass: Your PQAT layers apply mask -> quantize -> operation
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass: Updates ALL weights (including masked ones)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            if batch_idx % 100 == 0:
                qat_status = " (with fake quantization)" if self.is_qat_model else ""
                print(f'Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}{qat_status}')
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def evaluate_validation(self) -> Tuple[float, float]:
        """Evaluate the model on validation set (used during training)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def evaluate_test(self) -> Tuple[float, float]:
        """Evaluate the model on test set (ONLY for final evaluation - truly unseen)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        avg_loss = total_loss / len(self.test_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def apply_pruning(self) -> float:
        """Apply pruning to the model and return sparsity as float."""
        if hasattr(self.model, 'prune_by_std'):
            # Apply the pruning operation
            self.model.prune_by_std(self.prune_sensitivity)
            
            # Get sparsity info (returns dict)
            sparsity_info = self.model.get_model_sparsity()
            sparsity = sparsity_info['overall_sparsity']
            
            print(f"Applied pruning with sensitivity {self.prune_sensitivity}")
            print(f"Current overall sparsity: {sparsity:.3f}")
            
            return sparsity
        else:
            print("Model doesn't support pruning")
            return 0.0
    
    def get_model_sparsity(self) -> float:
        """Get current model sparsity as float."""
        if hasattr(self.model, 'get_model_sparsity'):
            sparsity_info = self.model.get_model_sparsity()  # This returns a dict
            return sparsity_info['overall_sparsity']  # Extract the float value
        return 0.0
    
    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """Train the model for specified number of epochs.
        
        Uses validation set during training for hyperparameter tuning.
        Test set remains truly unseen until final evaluation.
        """
        print(f"Starting PQAT training for {num_epochs} epochs...")
        print(f"Pruning interval: {self.prune_interval} epochs")
        print(f"Pruning sensitivity: {self.prune_sensitivity}")
        print(f"QAT enabled: {self.is_qat_model}")
        print("PQAT Forward Pass: Prune -> Quantize -> Evaluate -> Backpropagate")
        print("\n" + "="*60)
        print("DATA SPLIT:")
        print(f"  Training set: {len(self.train_loader.dataset):,} samples")
        print(f"  Validation set: {len(self.val_loader.dataset):,} samples (used during training)")
        print(f"  Test set: {len(self.test_loader.dataset):,} samples (truly unseen until final evaluation)")
        print("="*60 + "\n")
        
        best_val_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Evaluate on VALIDATION set (used during training)
            val_loss, val_acc = self.evaluate_validation()
            
            # Apply pruning periodically
            if (epoch + 1) % self.prune_interval == 0:
                sparsity = self.apply_pruning()
            else:
                sparsity = self.get_model_sparsity()
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['sparsity'].append(sparsity)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Sparsity: {sparsity:.3f}")
            
            # Track best validation accuracy
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"*** New best validation accuracy: {best_val_acc:.2f}% ***")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_model(f"./checkpoints/checkpoint_epoch_{epoch+1}.pth")
        
        # FINAL EVALUATION: Evaluate on truly unseen test set
        print("\n" + "="*60)
        print("FINAL EVALUATION ON UNSEEN TEST SET")
        print("="*60)
        test_loss, test_acc = self.evaluate_test()
        self.history['test_loss'].append(test_loss)
        self.history['test_acc'].append(test_acc)
        print(f"Final Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
        print("="*60 + "\n")
        
        return self.history
    

    def save_model(self, path: str):
        """Save the model with comprehensive training information for research reproducibility."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Get final sparsity info for saving
        final_sparsity_info = None
        if hasattr(self.model, 'get_model_sparsity'):
            final_sparsity_info = self.model.get_model_sparsity()
        
        # Get model architecture info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        import torch
        checkpoint = {
            # Model state
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            
            # Training history
            'history': self.history,
            
            # Hyperparameters
            'prune_interval': self.prune_interval,
            'prune_sensitivity': self.prune_sensitivity,
            'is_qat_model': self.is_qat_model,
            
            # Model info
            'final_sparsity_info': final_sparsity_info,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            
            # Framework info for reproducibility
            'pytorch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        }
        
        torch.save(checkpoint, path)
        
        model_type = "PQAT model" if self.is_qat_model else "Pruned model"
        print(f"Model saved to {path} ({model_type})")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        if final_sparsity_info:
            print(f"  Final sparsity: {final_sparsity_info.get('overall_sparsity', 0):.3f}")


def create_data_loaders(batch_size: int = 128, num_workers: int = 4, 
                       cifar_path: str = './data', val_split: float = 0.2,
                       random_seed: int = 42) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Create CIFAR-100 data loaders with proper train/val/test split.
    
    Args:
        batch_size: Batch size for all loaders
        num_workers: Number of data loading workers
        cifar_path: Path to CIFAR-100 dataset
        val_split: Fraction of training data to use for validation (default 0.2 = 20%)
        random_seed: Random seed for reproducible split
    
    Returns:
        train_loader: Training data loader (80% of training data)
        val_loader: Validation data loader (20% of training data)
        test_loader: Test data loader (CIFAR-100 test set - truly unseen)
        num_classes: Number of classes (100 for CIFAR-100)
    """
    # Data augmentation for training
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Normalization for validation and test (no augmentation)
    transform_val_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Download CIFAR-100 if not available
    try:
        # Load full training set (will be split)
        full_trainset = torchvision.datasets.CIFAR100(
            root=cifar_path, train=True, download=True, transform=None  # No transform yet
        )
        
        # Load test set (truly unseen)
        testset = torchvision.datasets.CIFAR100(
            root=cifar_path, train=False, download=True, transform=transform_val_test
        )
    except Exception as e:
        print(f"Error loading CIFAR-100: {e}")
        raise
    
    # Split training data into train and validation
    # Set random seed for reproducible split
    generator = torch.Generator().manual_seed(random_seed)
    train_size = int((1 - val_split) * len(full_trainset))
    val_size = len(full_trainset) - train_size
    
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(full_trainset)), [train_size, val_size], generator=generator
    )
    
    # Create train and validation datasets with appropriate transforms
    # TransformDataset is defined at module level for Windows multiprocessing compatibility
    trainset = TransformDataset(full_trainset, train_indices, transform_train)
    valset = TransformDataset(full_trainset, val_indices, transform_val_test)
    
    # Create data loaders
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True
    )
    
    val_loader = DataLoader(
        valset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    
    print(f"\nData Split Summary:")
    print(f"  Training set: {len(trainset):,} samples ({100*(1-val_split):.1f}% of training data)")
    print(f"  Validation set: {len(valset):,} samples ({100*val_split:.1f}% of training data)")
    print(f"  Test set: {len(testset):,} samples (truly unseen - CIFAR-100 test set)")
    print(f"  Total: {len(trainset) + len(valset) + len(testset):,} samples")
    
    return train_loader, val_loader, test_loader, 100  # CIFAR-100 has 100 classes

#!/usr/bin/env python3
"""
Baseline trainer for ResNet-18 without pruning and quantization.
WITH PROPER TRAIN/VAL/TEST SPLIT - Test set is truly unseen until final evaluation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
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
        # Extract actual indices if indices is a Subset object
        if hasattr(indices, 'indices'):
            # It's a Subset object from random_split
            self.indices = list(indices.indices)
        else:
            # It's already a list/iterable of indices
            self.indices = list(indices)
        self.transform = transform
    
    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        image, label = self.base_dataset[actual_idx]
        if self.transform:
            image = self.transform(image)
        return image, label
    
    def __len__(self):
        return len(self.indices)


class BaselineTrainer:
    """Baseline trainer for ResNet-18 without pruning and quantization."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                 test_loader: DataLoader, device: torch.device, optimizer: optim.Optimizer, 
                 scheduler: Optional[optim.lr_scheduler._LRScheduler] = None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader  # Validation set for hyperparameter tuning
        self.test_loader = test_loader  # Test set - truly unseen until final evaluation
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = nn.CrossEntropyLoss()
        
        # Move model to device
        self.model.to(device)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],  # Validation loss (used during training)
            'val_acc': [],   # Validation accuracy (used during training)
            'test_loss': [], # Test loss (only at final evaluation)
            'test_acc': []   # Test accuracy (only at final evaluation)
        }
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}')
        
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
    
    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """Train the model for specified number of epochs.
        
        Uses validation set during training for hyperparameter tuning.
        Test set remains truly unseen until final evaluation.
        """
        print(f"Starting baseline training for {num_epochs} epochs...")
        print("Training approach: Standard training without pruning or quantization")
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
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Track best validation accuracy
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"*** New best validation accuracy: {best_val_acc:.2f}% ***")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_model(f"./checkpoints/baseline_checkpoint_epoch_{epoch+1}.pth")
        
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
        """Save the model checkpoint.
        
        Args:
            path: Path to save the checkpoint
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'history': self.history
            }, path)
            print(f"Model saved to {path}")
        except Exception as e:
            print(f"Error saving model to {path}: {e}")
            raise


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
    # On Windows, multiprocessing with DataLoader can cause pickling issues
    # Set num_workers to 0 to avoid this problem
    if sys.platform == 'win32':
        if num_workers > 0:
            print(f"Warning: num_workers={num_workers} may cause issues on Windows.")
            print("Setting num_workers=0 for Windows compatibility.")
            num_workers = 0
    # Data augmentation for training (standard CIFAR-100 augmentations)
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
        print("Loading CIFAR-100 training set...")
        sys.stdout.flush()  # Ensure output is visible in Jupyter notebooks
        # Load full training set (will be split)
        full_trainset = torchvision.datasets.CIFAR100(
            root=cifar_path, train=True, download=True, transform=None  # No transform yet
        )
        print(f"Training set loaded: {len(full_trainset):,} samples")
        sys.stdout.flush()
        
        print("Loading CIFAR-100 test set...")
        sys.stdout.flush()
        # Load test set (truly unseen)
        testset = torchvision.datasets.CIFAR100(
            root=cifar_path, train=False, download=True, transform=transform_val_test
        )
        print(f"Test set loaded: {len(testset):,} samples")
        sys.stdout.flush()
    except Exception as e:
        print(f"Error loading CIFAR-100 dataset: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # Split training data into train and validation
    print("Splitting training data into train/validation sets...")
    sys.stdout.flush()
    # Set random seed for reproducible split
    generator = torch.Generator().manual_seed(random_seed)
    train_size = int((1 - val_split) * len(full_trainset))
    val_size = len(full_trainset) - train_size
    
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(full_trainset)), [train_size, val_size], generator=generator
    )
    
    # Create train and validation datasets with appropriate transforms
    print("Creating dataset wrappers with transforms...")
    sys.stdout.flush()
    # TransformDataset is defined at module level for Windows multiprocessing compatibility
    trainset = TransformDataset(full_trainset, train_indices, transform_train)
    valset = TransformDataset(full_trainset, val_indices, transform_val_test)
    
    # Create data loaders
    print(f"Creating data loaders (num_workers={num_workers})...")
    sys.stdout.flush()
    # On Windows, pin_memory should be False when num_workers=0
    # pin_memory=True is only useful with CUDA and multiple workers
    use_pin_memory = (num_workers > 0) and torch.cuda.is_available()
    
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=use_pin_memory
    )
    
    val_loader = DataLoader(
        valset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=use_pin_memory
    )
    
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=use_pin_memory
    )
    print("Data loaders created successfully!")
    sys.stdout.flush()
    
    print(f"\nData Split Summary:")
    print(f"  Training set: {len(trainset):,} samples ({100*(1-val_split):.1f}% of training data)")
    print(f"  Validation set: {len(valset):,} samples ({100*val_split:.1f}% of training data)")
    print(f"  Test set: {len(testset):,} samples (truly unseen - CIFAR-100 test set)")
    print(f"  Total: {len(trainset) + len(valset) + len(testset):,} samples")
    
    return train_loader, val_loader, test_loader, 100  # CIFAR-100 has 100 classes

#!/usr/bin/env python3
"""
Baseline trainer for ResNet-18 without pruning and quantization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
from typing import Dict, List, Tuple, Optional
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


class BaselineTrainer:
    """Baseline trainer for ResNet-18 without pruning and quantization."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                 device: torch.device, optimizer: optim.Optimizer, scheduler: Optional[optim.lr_scheduler._LRScheduler] = None):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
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
            'test_loss': [],
            'test_acc': []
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
    
    def evaluate(self) -> Tuple[float, float]:
        """Evaluate the model."""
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
        """Train the model for specified number of epochs."""
        print(f"Starting baseline training for {num_epochs} epochs...")
        print("Training approach: Standard training without pruning or quantization")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Evaluate
            test_loss, test_acc = self.evaluate()
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_model(f"./checkpoints/baseline_checkpoint_epoch_{epoch+1}.pth")
        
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
                       cifar_path: str = './data') -> Tuple[DataLoader, DataLoader, int]:
    """Create CIFAR-100 data loaders.
    
    Args:
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes for data loading
        cifar_path: Path to CIFAR-100 dataset directory
        
    Returns:
        Tuple of (train_loader, test_loader, num_classes)
    """
    # Data augmentation for training (standard CIFAR-100 augmentations)
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Normalization for testing (no augmentation)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Download CIFAR-100 if not available
    try:
        trainset = torchvision.datasets.CIFAR100(
            root=cifar_path, train=True, download=True, transform=transform_train
        )
        testset = torchvision.datasets.CIFAR100(
            root=cifar_path, train=False, download=True, transform=transform_test
        )
    except Exception as e:
        print(f"Error loading CIFAR-100 dataset: {e}")
        raise
    
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, test_loader, 100  # CIFAR-100 has 100 classes

#!/usr/bin/env python3
"""
Trainer for combined pruning and quantization aware training.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os
from typing import Dict, List, Tuple, Optional
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


class PrunedQuantizedTrainer:
    """Trainer for models with combined pruning and quantization aware training."""
    
    def __init__(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                 device: torch.device, optimizer: optim.Optimizer, scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
                 prune_interval: int = 10, prune_sensitivity: float = 0.25):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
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
            'test_loss': [],
            'test_acc': [],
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
        """Train the model for specified number of epochs."""
        print(f"Starting PQAT training for {num_epochs} epochs...")
        print(f"Pruning interval: {self.prune_interval} epochs")
        print(f"Pruning sensitivity: {self.prune_sensitivity}")
        print(f"QAT enabled: {self.is_qat_model}")
        print("PQAT Forward Pass: Prune -> Quantize -> Evaluate -> Backpropagate")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Evaluate
            test_loss, test_acc = self.evaluate()
            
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
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            self.history['sparsity'].append(sparsity)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
            print(f"Sparsity: {sparsity:.3f}")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_model(f"./checkpoints/checkpoint_epoch_{epoch+1}.pth")
        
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


# Data loader function remains the same - it's already correct
def create_data_loaders(batch_size: int = 128, num_workers: int = 4, 
                       cifar_path: str = './data') -> Tuple[DataLoader, DataLoader, int]:
    """Create CIFAR-100 data loaders."""
    
    # Data augmentation for training
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Normalization for testing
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
        print(f"Error loading CIFAR-100: {e}")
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

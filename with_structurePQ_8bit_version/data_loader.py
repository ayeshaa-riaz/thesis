import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_cifar100_loaders(batch_size=128, num_workers=4, data_dir='./data'):
    """
    Get CIFAR-100 data loaders with appropriate transforms.
    
    Args:
        batch_size: Batch size for training and validation
        num_workers: Number of data loading workers
        data_dir: Directory to store CIFAR-100 dataset
    
    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
    """
    # Standard data augmentation for CIFAR-100 (from papers)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),  # Standard: 4-pixel padding
        transforms.RandomHorizontalFlip(),  # Standard: random horizontal flip
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))  # CIFAR-100 mean/std
    ])
    
    # No augmentation for validation
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Load CIFAR-100 dataset
    train_dataset = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )
    
    val_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=val_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Verify dataset
    print(f'CIFAR-100 Dataset Verification:')
    print(f'  Training samples: {len(train_dataset):,}')
    print(f'  Validation samples: {len(val_dataset):,}')
    print(f'  Number of classes: {len(train_dataset.classes)}')
    print(f'  Class names (first 10): {train_dataset.classes[:10]}')
    
    # Verify a sample batch
    sample_batch = next(iter(train_loader))
    images, labels = sample_batch
    print(f'  Sample batch shape: images={images.shape}, labels={labels.shape}')
    print(f'  Sample labels (first 10): {labels[:10].tolist()}')
    print(f'  Image value range: [{images.min():.3f}, {images.max():.3f}]')
    print(f'  Image mean: {images.mean():.3f}, std: {images.std():.3f}')
    
    return train_loader, val_loader


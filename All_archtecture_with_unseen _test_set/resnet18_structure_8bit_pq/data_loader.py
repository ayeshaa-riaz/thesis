import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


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


def get_cifar100_loaders(batch_size=128, num_workers=4, data_dir='./data', val_split=0.2, random_seed=42):
    """
    Get CIFAR-100 data loaders with proper train/val/test split.
    
    Args:
        batch_size: Batch size for training, validation, and test
        num_workers: Number of data loading workers
        data_dir: Directory to store CIFAR-100 dataset
        val_split: Fraction of training data to use for validation (default 0.2 = 20%)
        random_seed: Random seed for reproducible split
    
    Returns:
        train_loader: Training data loader (80% of training data)
        val_loader: Validation data loader (20% of training data) - used during training
        test_loader: Test data loader (CIFAR-100 test set - truly unseen until final evaluation)
    """
    # Standard data augmentation for CIFAR-100 (from papers)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),  # Standard: 4-pixel padding
        transforms.RandomHorizontalFlip(),  # Standard: random horizontal flip
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))  # CIFAR-100 mean/std
    ])
    
    # No augmentation for validation and test
    val_test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Load CIFAR-100 dataset
    # Load full training set (will be split)
    full_train_dataset = datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=None  # No transform yet - will apply after split
    )
    
    # Load test set (truly unseen)
    test_dataset = datasets.CIFAR100(
        root=data_dir,
        train=False,  # Test set (10,000 samples)
        download=True,
        transform=val_test_transform
    )
    
    # Split training data into train and validation
    # Set random seed for reproducible split
    generator = torch.Generator().manual_seed(random_seed)
    train_size = int((1 - val_split) * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(full_train_dataset)), [train_size, val_size], generator=generator
    )
    
    # Create train and validation datasets with appropriate transforms
    # TransformDataset is defined at module level for Windows multiprocessing compatibility
    train_dataset = TransformDataset(full_train_dataset, train_indices, train_transform)
    val_dataset = TransformDataset(full_train_dataset, val_indices, val_test_transform)
    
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
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Verify dataset
    print(f'\nCIFAR-100 Dataset Verification (with proper train/val/test split):')
    print(f'  Training samples: {len(train_dataset):,} ({100*(1-val_split):.1f}% of training data)')
    print(f'  Validation samples: {len(val_dataset):,} ({100*val_split:.1f}% of training data) - used during training')
    print(f'  Test samples: {len(test_dataset):,} (truly unseen - CIFAR-100 test set)')
    print(f'  Number of classes: {len(full_train_dataset.classes)}')
    print(f'  Class names (first 10): {full_train_dataset.classes[:10]}')
    
    # Verify a sample batch
    sample_batch = next(iter(train_loader))
    images, labels = sample_batch
    print(f'  Sample batch shape: images={images.shape}, labels={labels.shape}')
    print(f'  Sample labels (first 10): {labels[:10].tolist()}')
    print(f'  Image value range: [{images.min():.3f}, {images.max():.3f}]')
    print(f'  Image mean: {images.mean():.3f}, std: {images.std():.3f}')
    
    return train_loader, val_loader, test_loader

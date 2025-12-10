# ResNet-18 with Novel Pruning and Quantization Approach

This project implements a novel combined pruning-aware and quantization-aware training approach for ResNet-18 on CIFAR-100. The method alternates between structural pruning (based on L1 norm thresholding) and 16-bit fake quantization during training.

## Key Features

1. **Structural Pruning**: L1 norm-based filter/channel pruning with threshold masking
2. **16-bit Fake Quantization**: Quantization-aware training with fake quantization
3. **Combined Training**: Pruning and quantization applied simultaneously during training
4. **Novel Approach**: Custom implementation without using built-in pruning/quantization libraries

## Architecture

- **ResNet-18**: Standard ResNet-18 architecture adapted for CIFAR-100 (100 classes)
- **Pruning**: Filters are masked based on L1 norm threshold, but all weights are still updated during backpropagation
- **Quantization**: 16-bit fake quantization applied to weights and activations

## Training Process

The training loop follows this novel approach:

1. **Mask filters/channels** based on L1 norm threshold
2. **Apply 16-bit fake quantization** to weights
3. **Forward pass** and compute loss
4. **Backward pass** - gradients computed for all weights
5. **Update all weights** (pruned filters remain zero due to masking)
6. **Repeat** - masks and quantization are reapplied each epoch

This creates a pruning-aware and quantization-aware training regime where the model learns to work with both constraints simultaneously.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Training

```bash
python train.py
```

### Configuration

You can modify the following parameters in `train.py`:

- `batch_size`: Batch size (default: 128)
- `num_epochs`: Number of training epochs (default: 200)
- `pruning_ratio`: Target pruning ratio (default: 0.3, i.e., 30% of filters)
- `quantize_weights`: Enable weight quantization (default: True)
- `quantize_activations`: Enable activation quantization (default: True)

### Custom Training

```python
from resnet18 import ResNet18
from train import PruningQuantizationTrainer
from data_loader import get_cifar100_loaders

# Load data
train_loader, val_loader = get_cifar100_loaders(batch_size=128)

# Create model
model = ResNet18(num_classes=100)

# Create trainer
trainer = PruningQuantizationTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device='cuda',
    pruning_ratio=0.3,
    quantize_weights=True,
    quantize_activations=True
)

# Train
history = trainer.train(num_epochs=200)
```

## Project Structure

```
.
├── resnet18.py          # ResNet-18 architecture
├── pruning.py           # L1 norm-based structural pruner
├── quantization.py      # 16-bit fake quantization module
├── data_loader.py       # CIFAR-100 data loading utilities
├── train.py             # Main training script with combined approach
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Novel Aspects

1. **Simultaneous Pruning and Quantization**: Unlike traditional approaches that apply pruning and quantization sequentially, this method applies both during training.

2. **Masking with Full Weight Updates**: Filters are masked (set to zero) but gradients are computed for all weights, allowing the model to adapt to the pruning structure.

3. **L1 Norm Thresholding**: Dynamic threshold calculation based on pruning ratio, applied per-epoch to maintain target sparsity.

4. **Fake Quantization Integration**: 16-bit quantization is applied during forward pass while maintaining full precision for gradients.

## Results

The model will save:
- Best model checkpoint (`checkpoints/best_model.pth`)
- Periodic checkpoints every 50 epochs
- Training history including loss, accuracy, and pruning ratios

## Notes

- The implementation uses custom pruning and quantization modules to maintain novelty
- All weights are updated during training, but pruned filters remain zero due to masking
- Quantization is applied before each forward pass
- Pruning masks are reapplied after each gradient update


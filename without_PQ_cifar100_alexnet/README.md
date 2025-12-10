# Baseline AlexNet for CIFAR-100

This project implements a standard AlexNet model for CIFAR-100 without any compression techniques (no pruning, no quantization). This serves as a baseline for comparison with the pruned and quantized versions.

## Overview

This is a clean, standard implementation of AlexNet optimized for CIFAR-100:
- **No Pruning**: All weights are active
- **No Quantization**: Full FP32 precision
- **Standard Training**: Standard SGD with learning rate scheduling
- **Research Standard**: Uses standard hyperparameters from research papers

## Architecture Adaptations for CIFAR-100

The standard AlexNet was designed for ImageNet (224x224 images). For CIFAR-100 (32x32 images), we made the following optimizations:

1. **Convolutional Layers**: Changed from large kernels (11x11, 5x5) to 3x3 kernels
2. **Stride**: Changed from stride 4 to stride 1 to preserve spatial information
3. **BatchNorm**: Added BatchNorm layers for better training stability
4. **Adaptive Pooling**: Used adaptive average pooling for consistent feature map sizes

## Project Structure

```
without_PQ_cifar100_alexnet/
├── models/
│   ├── __init__.py
│   └── baseline_alexnet.py      # Standard AlexNet architecture
├── training/
│   ├── __init__.py
│   ├── baseline_trainer.py       # Standard training loop
│   ├── utils.py                  # Utility functions
│   ├── metrics.py                # Comprehensive metrics
│   └── size_calculator.py        # Model size calculations
├── config.py                     # Configuration settings
├── train_baseline.py             # Main training script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure CIFAR-100 dataset is available (will be downloaded automatically if not present):
```bash
# Dataset will be downloaded to ./data/cifar-100-python/ automatically
```

## Usage

### Basic Training

Run the baseline training script:
```bash
python train_baseline.py
```

This will:
1. Download CIFAR-100 if not available
2. Create a standard AlexNet model
3. Train with standard training (no compression)
4. Save checkpoints, results, and visualizations
5. Generate comprehensive metrics

### Configuration

Edit `config.py` to customize:
- Batch size
- Number of epochs
- Learning rate
- Other hyperparameters

## Hyperparameters

Standard hyperparameters for AlexNet on CIFAR-100:
- **Batch Size**: 128
- **Epochs**: 100
- **Learning Rate**: 0.01 (initial), reduced by 0.1 at epochs [50, 75]
- **Momentum**: 0.9
- **Weight Decay**: 5e-4
- **Optimizer**: SGD with momentum

## Results

Results are saved to:
- `./checkpoints/` - Model checkpoints
- `./results/` - Training plots and metrics

## Comparison with Pruned+Quantized Version

This baseline can be compared with:
- `unstructure_PQ_8bit_alexnet/` - Pruned + Quantized AlexNet

The baseline provides:
- **Reference Accuracy**: What the model achieves without compression
- **Model Size**: Full FP32 model size for comparison
- **Training Time**: Baseline training time
- **Inference Speed**: Baseline inference speed

## Research Notes

- **Standard Hyperparameters**: Uses research-standard hyperparameters
- **Reproducibility**: Full reproducibility settings available
- **Metrics**: Comprehensive metrics collection for research
- **Baseline**: Serves as reference for compression techniques

## License

Same license as the other projects in this repository.


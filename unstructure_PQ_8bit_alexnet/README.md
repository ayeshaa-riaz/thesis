# Pruned and Quantized AlexNet for CIFAR-100

This project implements AlexNet with combined pruning and quantization-aware training (PQAT) for CIFAR-100, following the same approach as the ResNet-18 implementation in `unstructure_PQ_8bit`.

## Overview

This implementation applies the same novel architecture approach to AlexNet:
- **Pruning**: Periodic pruning during training using standard deviation-based thresholding
- **Quantization**: Quantization-aware training (QAT) with INT8 conversion
- **Combined Training**: Both techniques applied simultaneously during training
- **All Weights Updated**: Even pruned weights receive gradients and can be updated

## Architecture Adaptations for CIFAR-100

The standard AlexNet was designed for ImageNet (224x224 images). For CIFAR-100 (32x32 images), we made the following optimizations:

1. **Convolutional Layers**: Changed from large kernels (11x11, 5x5) to 3x3 kernels
2. **Stride**: Changed from stride 4 to stride 1 to preserve spatial information
3. **BatchNorm**: Added BatchNorm layers for better training stability
4. **Adaptive Pooling**: Used adaptive average pooling for consistent feature map sizes

## Project Structure

```
unstructure_PQ_8bit_alexnet/
├── models/
│   ├── __init__.py
│   ├── pruned_quantized_layers.py    # Custom layers with pruning + quantization
│   └── pruned_quantized_alexnet.py   # AlexNet architecture
├── training/
│   ├── __init__.py
│   ├── trainer.py                    # Training loop with PQAT
│   ├── utils.py                      # Utility functions
│   ├── metrics.py                    # Comprehensive metrics
│   ├── reproducibility.py            # Reproducibility utilities
│   └── size_calculator.py            # Model size calculations
├── config.py                         # Configuration settings
├── train.py                          # Main training script
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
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

Run the training script:
```bash
python train.py
```

This will:
1. Download CIFAR-100 if not available
2. Create a pruned + quantized AlexNet model
3. Train with combined pruning and quantization
4. Save checkpoints, results, and visualizations
5. Convert to INT8 after training

### Configuration

Edit `config.py` to customize:
- Batch size
- Number of epochs
- Learning rate
- Pruning interval and sensitivity
- Other hyperparameters

### Key Features

1. **Pruning**: Applied every `prune_interval` epochs (default: 10)
2. **Quantization**: Applied during every forward pass (QAT)
3. **All Weights Updated**: Pruned weights still receive gradients
4. **INT8 Conversion**: Automatic conversion after training

## Training Process

The training follows this approach:
1. **Forward Pass**: Apply pruning mask → Quantize → Evaluate
2. **Backward Pass**: Update ALL weights (including pruned ones)
3. **Periodic Pruning**: Re-evaluate and update pruning masks every N epochs
4. **QAT**: Fake quantization simulates INT8 during training

## Results

Results are saved to:
- `./checkpoints/` - Model checkpoints
- `./results/experiment_*/` - Training summaries, plots, and metrics
- `./weight_visualizations/` - Weight distribution visualizations (if enabled)

## Comparison with ResNet-18 Version

This AlexNet implementation uses the same:
- Custom layers (`PrunedQuantizedConv2d`, `PrunedQuantizedLinear`)
- Training strategy (PQAT)
- Pruning methodology
- Quantization approach

The main differences are:
- Architecture (AlexNet vs ResNet-18)
- Learning rate (0.01 for AlexNet vs 0.1 for ResNet)
- Model-specific optimizations for CIFAR-100

## Research Notes

- **Novel Architecture**: The combined pruning + quantization approach is preserved
- **Reproducibility**: Full reproducibility settings available
- **Metrics**: Comprehensive metrics collection for research
- **Safety**: Pruning benefits are maintained through INT8 conversion

## Troubleshooting

1. **CUDA Out of Memory**: Reduce batch size in `config.py`
2. **Import Errors**: Ensure all dependencies are installed
3. **Dataset Issues**: Check that CIFAR-100 path is correct in `config.py`

## License

Same license as the original `unstructure_PQ_8bit` project.


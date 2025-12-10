# Q_cifar100_resnet18 - Quantization-Only Framework

This folder contains a quantization-only implementation of ResNet-18 for CIFAR-100, derived from the combined pruning and quantization framework (`PQ_cifar100_resnet18`).

## Overview

This framework provides **quantization-aware training (QAT)** for ResNet-18 on CIFAR-100, without any pruning functionality. It focuses solely on model quantization to reduce model size and improve inference speed.

## Key Features

- **Quantization-Aware Training**: Apply fake quantization during training
- **Custom Quantized Layers**: `QuantizedLinear` and `QuantizedConv2d` with fake quantization
- **CIFAR-100 Optimized**: ResNet-18 architecture optimized for 32x32 images
- **Complete Training Pipeline**: From QAT to final INT8 conversion
- **Fine-tuning Support**: Fine-tune the quantized model after conversion

## File Structure

```
Q_cifar100_resnet18/
├── models/
│   ├── __init__.py
│   ├── quantized_layers.py      # Custom quantized layer implementations
│   └── quantized_resnet.py      # Quantized ResNet-18 model
├── training/
│   ├── __init__.py
│   ├── trainer.py               # QuantizedTrainer class
│   └── utils.py                 # Training utilities and visualization
├── config.py                    # Configuration settings
├── train.py                     # Main training script
├── test_setup.py               # Setup verification script
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

## Key Differences from PQ_cifar100_resnet18

### Removed Components
- **Pruning functionality**: No pruning masks, sparsity tracking, or pruning methods
- **PruningModule base class**: Removed pruning-specific utilities
- **Pruning parameters**: No pruning intervals or sensitivity settings
- **Sparsity tracking**: No sparsity metrics in training history

### Simplified Components
- **Layers**: `QuantizedLinear` and `QuantizedConv2d` without pruning masks
- **Model**: `QuantizedResNet` without pruning capabilities
- **Trainer**: `QuantizedTrainer` without pruning logic
- **Configuration**: Removed pruning-related settings

## Usage

### Basic Training

```python
from models.quantized_resnet import create_quantized_resnet18_cifar, prepare_model_for_qat
from training.trainer import QuantizedTrainer, create_data_loaders

# Create quantized model
model = create_quantized_resnet18_cifar(num_classes=100)
model_qat = prepare_model_for_qat(model)

# Create data loaders
train_loader, test_loader, num_classes = create_data_loaders()

# Train with quantization
trainer = QuantizedTrainer(model_qat, train_loader, test_loader, device, optimizer)
history = trainer.train(num_epochs=100)
```

### Running the Training Script

```bash
# Install dependencies
pip install -r requirements.txt

# Run training
python train.py

# Test setup
python test_setup.py
```

## Model Architecture

The quantized ResNet-18 uses custom layers that apply fake quantization during forward passes:

- **QuantizedConv2d**: Convolutional layers with fake quantization
- **QuantizedLinear**: Fully connected layers with fake quantization
- **CIFAR-optimized**: 3x3 first conv layer, no maxpool for 32x32 images

## Training Process

1. **QAT Phase**: Train with fake quantization (100 epochs by default)
2. **Conversion**: Convert to permanent INT8 quantization
3. **Fine-tuning**: Fine-tune the quantized model (10 epochs by default)

## Configuration

Key configuration options in `config.py`:

- `DEFAULT_BATCH_SIZE`: Training batch size (128)
- `DEFAULT_NUM_EPOCHS`: QAT training epochs (100)
- `DEFAULT_LEARNING_RATE`: Learning rate (0.01)
- `DEFAULT_FINETUNE_EPOCHS`: Fine-tuning epochs (10)
- `DEFAULT_FINETUNE_LEARNING_RATE`: Fine-tuning learning rate (0.001)

## Expected Results

- **Model Size Reduction**: ~75% reduction (FP32 → INT8)
- **Inference Speed**: Faster inference due to INT8 operations
- **Accuracy**: Minimal accuracy loss with proper QAT training

## Dependencies

- PyTorch >= 1.9.0
- TorchVision >= 0.10.0
- NumPy >= 1.21.0
- Matplotlib >= 3.3.0
- Pillow >= 8.0.0

## Notes

- This framework is derived from the combined pruning and quantization framework
- All pruning-related functionality has been removed
- The focus is purely on quantization for model compression
- Compatible with PyTorch's quantization backend (fbgemm/qnnpack)



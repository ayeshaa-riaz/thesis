# Code Walkthrough: Unstructured Pruning + Quantization (8-bit)

This document explains the logic of each file in the `unstructure_PQ_8bit` project, going through them one by one.

## Table of Contents
1. [Project Overview](#project-overview)
2. [Configuration (`config.py`)](#1-configuration-configpy)
3. [Model Layers (`models/pruned_quantized_layers.py`)](#2-model-layers-modelspruned_quantized_layerspy)
4. [ResNet Architecture (`models/pruned_quantized_resnet.py`)](#3-resnet-architecture-modelspruned_quantized_resnetpy)
5. [Training Script (`train.py`)](#4-training-script-trainpy)
6. [Trainer (`training/trainer.py`)](#5-trainer-trainingtrainerpy)
7. [Training Utilities (`training/utils.py`)](#6-training-utilities-trainingutilspy)
8. [Metrics (`training/metrics.py`)](#7-metrics-trainingmetricspy)
9. [Entry Point (`run.py`)](#8-entry-point-runpy)

---

## Project Overview

This project implements **Unstructured Pruning + 8-bit Quantization** for ResNet-18 on CIFAR-100. The key innovation is combining both techniques simultaneously during training (PQAT - Pruning + Quantization Aware Training).

**Key Concepts:**
- **Unstructured Pruning**: Removes individual weights (not entire filters/channels)
- **8-bit Quantization**: Converts FP32 weights to INT8 (4x size reduction)
- **Combined Training**: Both techniques applied together during training

---

## 1. Configuration (`config.py`)

**Purpose**: Centralizes all configuration parameters.

**Key Components:**

```python
class Config:
    # Dataset paths
    CIFAR_PATH = './data'
    
    # Model settings
    DEFAULT_NUM_CLASSES = 100  # CIFAR-100
    
    # Training hyperparameters
    DEFAULT_BATCH_SIZE = 128
    DEFAULT_NUM_EPOCHS = 100
    DEFAULT_LEARNING_RATE = 0.1
    DEFAULT_WEIGHT_DECAY = 5e-4
    DEFAULT_SCHEDULER_MILESTONES = [50, 75]  # LR reduction points
    
    # Pruning settings
    DEFAULT_PRUNE_INTERVAL = 10  # Prune every 10 epochs
    DEFAULT_PRUNE_SENSITIVITY = 0.25  # Threshold = std * sensitivity
    
    # Reproducibility
    DEFAULT_RANDOM_SEED = 42
    USE_DETERMINISTIC = False
```

**Logic:**
- All hyperparameters in one place for easy modification
- Environment variable overrides supported
- Helper methods to check dataset availability and create directories

---

## 2. Model Layers (`models/pruned_quantized_layers.py`)

**Purpose**: Defines custom layers that support both pruning and quantization.

### 2.1 `PrunedQuantizedLinear`

**Key Components:**

```python
class PrunedQuantizedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        # Learnable weights (FP32)
        self.weight = Parameter(torch.Tensor(out_features, in_features))
        
        # Pruning mask (buffer, not trainable)
        self.register_buffer('mask', torch.ones_like(self.weight))
        
        # Fake quantizer for QAT
        self.weight_fake_quant = torch.quantization.FakeQuantize()
```

**Forward Pass Logic:**
```python
def forward(self, input):
    # Step 1: Apply pruning mask
    masked_weight = self.weight * self.mask
    
    # Step 2: Apply fake quantization (simulates INT8)
    quantized_weight = self.weight_fake_quant(masked_weight)
    
    # Step 3: Perform linear operation
    return F.linear(input, quantized_weight, self.bias)
```

**Pruning Logic:**
```python
def prune(self, threshold):
    # Check raw weights (allows pruned weights to recover)
    new_mask = (torch.abs(self.weight) >= threshold).float()
    self.mask.copy_(new_mask)
    # Note: Weights are NOT zeroed - they remain trainable!
```

**Key Points:**
- Mask is a **buffer** (not a parameter) - doesn't get gradients
- Weights remain trainable even when masked (can recover)
- Quantization happens **after** masking in forward pass
- Fake quantizer simulates INT8 during training

### 2.2 `PrunedQuantizedConv2d`

**Similar to Linear layer but for convolutions:**
- Same mask + quantization approach
- Uses `F.conv2d` instead of `F.linear`
- Kaiming initialization for weights

### 2.3 `PruningModule` (Base Class)

**Provides pruning utilities:**

```python
def prune_by_std(self, sensitivity=0.25):
    """Prune each layer independently based on its weight std"""
    for name, layer in self.get_prunable_layers():
        std = torch.std(layer.weight).item()
        threshold = std * sensitivity
        layer.prune(threshold)
```

**Key Methods:**
- `get_prunable_layers()`: Finds all prunable layers
- `prune_by_std()`: Layer-wise pruning (used in training)
- `prune_by_percentile()`: Global pruning (alternative method)
- `get_model_sparsity()`: Calculates overall sparsity

---

## 3. ResNet Architecture (`models/pruned_quantized_resnet.py`)

**Purpose**: Builds ResNet-18 using custom pruned+quantized layers.

### 3.1 Architecture Components

**Helper Functions:**
```python
def conv3x3(in_planes, out_planes, stride=1):
    return PrunedQuantizedConv2d(...)

def conv1x1(in_planes, out_planes, stride=1):
    return PrunedQuantizedConv2d(...)
```

**Basic Block:**
```python
class PrunedQuantizedBasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1):
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        # ... residual connection
```

**Forward Pass:**
- Each `PrunedQuantizedConv2d` applies mask → quantize → conv
- Standard ResNet residual connections preserved

### 3.2 CIFAR-100 Optimization

**Standard ResNet-18** (for ImageNet):
- 7x7 conv (stride 2) → MaxPool → layers

**CIFAR-optimized ResNet-18** (for 32x32 images):
```python
def create_pruned_quantized_resnet18_cifar(num_classes=100):
    model = PrunedQuantizedResNet(...)
    
    # Replace 7x7 conv with 3x3 conv (preserves spatial info)
    model.conv1 = PrunedQuantizedConv2d(3, 64, kernel_size=3, stride=1, padding=1)
    
    # Remove maxpool (too aggressive for small images)
    model.maxpool = nn.Identity()
    
    return model
```

### 3.3 QAT Preparation

```python
def prepare_model_for_qat(model, backend="fbgemm"):
    # Get QAT config
    qconfig = torch.quantization.get_default_qat_qconfig(backend)
    
    # CRITICAL: Set qconfig=None on custom layers
    # (they already have built-in fake quantizers)
    for module in model.modules():
        if isinstance(module, (PrunedQuantizedConv2d, PrunedQuantizedLinear)):
            module.qconfig = None  # Prevent duplicate quantizers
    
    # Prepare standard PyTorch layers
    torch.quantization.prepare_qat(model, inplace=True)
    
    return QuantizedPrunedResNet(model)
```

**Why `qconfig=None`?**
- Custom layers already have `weight_fake_quant`
- `prepare_qat()` would add duplicate quantizers
- Setting `qconfig=None` prevents this

---

## 4. Training Script (`train.py`)

**Purpose**: Main training orchestration script.

### 4.1 Setup Phase

```python
def main():
    # 1. Setup reproducibility
    setup_reproducibility(seed=42)
    
    # 2. Create experiment directory
    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = Path("./results") / f"experiment_{experiment_id}"
    
    # 3. Load data
    train_loader, test_loader, num_classes = create_data_loaders(...)
    
    # 4. Create model
    model_fp32 = create_pruned_quantized_resnet18_cifar(num_classes=100)
    model_qat = prepare_model_for_qat(model_fp32)
    
    # 5. Setup optimizer
    optimizer = optim.SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[50, 75], gamma=0.1
    )
```

### 4.2 Training Phase

```python
    # 6. Create trainer
    trainer = PrunedQuantizedTrainer(
        model=model_qat,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        prune_interval=10,  # Prune every 10 epochs
        prune_sensitivity=0.25
    )
    
    # 7. Train
    history = trainer.train(num_epochs=100)
```

### 4.3 Post-Training Phase

```python
    # 8. Visualize weights
    visualize_model_weights(model_fp32, model_qat, ...)
    
    # 9. Convert to INT8 (optional)
    int8_model = create_pruned_int8_model(model_qat)
    
    # 10. Collect metrics
    metrics_collector.collect_all_metrics(...)
    
    # 11. Save everything
    # - Model checkpoints
    # - Training history
    # - Metrics
    # - Visualizations
```

---

## 5. Trainer (`training/trainer.py`)

**Purpose**: Handles the actual training loop with pruning and quantization.

### 5.1 Initialization

```python
class PrunedQuantizedTrainer:
    def __init__(self, model, train_loader, test_loader, ...):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.prune_interval = 10  # Prune every 10 epochs
        self.prune_sensitivity = 0.25
        self.criterion = nn.CrossEntropyLoss()
```

### 5.2 Training Epoch

```python
def train_epoch(self):
    self.model.train()  # Enable fake quantization
    
    for batch_idx, (data, target) in enumerate(self.train_loader):
        # Forward pass
        # - Pruning mask applied (in PrunedQuantizedConv2d/Linear)
        # - Fake quantization applied (simulates INT8)
        output = self.model(data)
        loss = self.criterion(output, target)
        
        # Backward pass
        # - Gradients computed for ALL weights (including masked)
        # - Optimizer updates ALL weights
        loss.backward()
        self.optimizer.step()
```

**Key Points:**
- Forward: Mask → Quantize → Operation
- Backward: Updates ALL weights (pruned weights can recover)
- Fake quantization only active in training mode

### 5.3 Pruning Application

```python
def apply_pruning(self):
    # Called every prune_interval epochs
    if hasattr(self.model, 'prune_by_std'):
        self.model.prune_by_std(self.prune_sensitivity)
        sparsity_info = self.model.get_model_sparsity()
        return sparsity_info['overall_sparsity']
```

**Pruning Strategy:**
- Every 10 epochs (configurable)
- Layer-wise: Each layer pruned independently
- Threshold = `std(weights) * sensitivity`
- Allows weight recovery (checks raw weights, not masked)

### 5.4 Training Loop

```python
def train(self, num_epochs):
    for epoch in range(num_epochs):
        # 1. Train one epoch
        train_loss, train_acc = self.train_epoch()
        
        # 2. Evaluate
        test_loss, test_acc = self.evaluate()
        
        # 3. Apply pruning periodically
        if (epoch + 1) % self.prune_interval == 0:
            sparsity = self.apply_pruning()
        else:
            sparsity = self.get_model_sparsity()
        
        # 4. Update learning rate
        if self.scheduler:
            self.scheduler.step()
        
        # 5. Record history
        self.history['train_loss'].append(train_loss)
        # ... etc
```

---

## 6. Training Utilities (`training/utils.py`)

**Purpose**: Helper functions for model analysis and visualization.

### 6.1 Model Information

```python
def print_model_info(model, model_name):
    total_params = sum(p.numel() for p in model.parameters())
    
    # Get sparsity if available
    if hasattr(model, 'get_model_sparsity'):
        sparsity_info = model.get_model_sparsity()
        overall_sparsity = sparsity_info['overall_sparsity']
        effective_params = total_params * (1 - overall_sparsity)
```

### 6.2 Model Size Calculation

```python
def calculate_model_size(model):
    # Handles FP32 vs INT8 detection
    # Accounts for pruning (effective parameters)
    # Returns size in MB, compression ratio, etc.
```

### 6.3 Visualization

```python
def plot_training_history(history, save_path):
    # Creates 4 subplots:
    # 1. Training/Validation Loss
    # 2. Training/Validation Accuracy
    # 3. Sparsity over time
    # 4. Loss vs Accuracy scatter
```

### 6.4 Inference Time

```python
def measure_inference_time(model, input_shape, device, num_samples=100):
    # Warmup phase
    # Measure inference time
    # Returns average latency in milliseconds
```

---

## 7. Metrics (`training/metrics.py`)

**Purpose**: Comprehensive metrics collection for research evaluation.

### 7.1 Metrics Categories

```python
class ComprehensiveMetrics:
    def collect_all_metrics(self, model, test_loader, device, ...):
        # 1. Accuracy metrics
        accuracy_metrics = self._measure_accuracy(...)
        
        # 2. Efficiency metrics
        efficiency_metrics = self._measure_efficiency(...)
        
        # 3. Compression metrics
        compression_metrics = self._measure_compression(...)
        
        # 4. Quantization metrics
        quant_metrics = self._measure_quantization_metrics(...)
```

### 7.2 Accuracy Metrics

```python
def _measure_accuracy(self, model, test_loader, device, num_classes):
    # Top-1 accuracy
    # Top-5 accuracy (if num_classes >= 5)
    # Computed on full test set
```

### 7.3 Efficiency Metrics

```python
def _measure_efficiency(self, model, test_loader, device):
    # Inference latency (ms)
    # Throughput (images/sec)
    # Memory footprint (GPU/CPU)
```

### 7.4 Compression Metrics

```python
def _measure_compression(self, model):
    # Model size (MB) - detects INT8 vs FP32
    # Total parameters
    # Nonzero parameters (respects pruning masks)
    # Sparsity percentage
    # Compression ratio vs baseline
    # Size reduction percentage
```

**Key Feature:**
```python
def _count_nonzero_params_mask_aware(self, model):
    # Respects pruning masks when counting nonzero params
    # Checks for 'mask', 'weight_mask', etc.
    # Applies mask before counting
```

### 7.5 Quantization Metrics

```python
def _measure_quantization_metrics(self, model, ...):
    # Detects true INT8 quantization (vs fake quant)
    # GPU utilization (if available)
```

---

## 8. Entry Point (`run.py`)

**Purpose**: Simple runner script.

```python
def main():
    # Check requirements
    check_requirements()
    
    # Run training
    subprocess.run([sys.executable, 'train.py'], check=True)
```

**Usage:**
```bash
python run.py
```

---

## Key Design Patterns

### 1. **Mask-Based Pruning**
- Masks stored as buffers (not parameters)
- Weights remain trainable (can recover)
- Applied only in forward pass

### 2. **Fake Quantization**
- Simulates INT8 during training
- Calibrates scale/zero-point automatically
- Only active in training mode

### 3. **Combined Forward Pass**
```
Input → Mask → Quantize → Operation → Output
```

### 4. **Weight Recovery**
- Pruning checks raw weights (not masked)
- Pruned weights can grow back if important
- All weights get gradients

### 5. **Layer-Wise Pruning**
- Each layer pruned independently
- Threshold = `std(weights) * sensitivity`
- More adaptive than global pruning

---

## Training Flow Summary

1. **Initialization**: Create model with masks (all 1s) and fake quantizers
2. **Training Loop**:
   - Forward: Apply mask → Quantize → Compute output
   - Backward: Update all weights
   - Every 10 epochs: Update pruning masks
3. **Post-Training**:
   - Convert to INT8 (optional)
   - Collect metrics
   - Visualize results

---

## File Dependencies

```
run.py
  └─> train.py
        ├─> config.py
        ├─> models/pruned_quantized_resnet.py
        │     └─> models/pruned_quantized_layers.py
        ├─> training/trainer.py
        │     └─> models/pruned_quantized_resnet.py
        ├─> training/utils.py
        │     └─> training/size_calculator.py
        └─> training/metrics.py
```

---

## Next Steps for Understanding

1. **Start with**: `config.py` → understand hyperparameters
2. **Then**: `models/pruned_quantized_layers.py` → understand core layers
3. **Then**: `models/pruned_quantized_resnet.py` → understand architecture
4. **Then**: `training/trainer.py` → understand training loop
5. **Finally**: `train.py` → understand full pipeline

---

## Common Questions

**Q: Why are weights not zeroed during pruning?**
A: To allow recovery. If a pruned weight becomes important, it can grow back.

**Q: What's the difference between fake quantization and real quantization?**
A: Fake quantization simulates INT8 during training. Real quantization converts to INT8 after training.

**Q: How does pruning work with quantization?**
A: Mask is applied first, then quantization. This ensures pruned weights don't affect quantization calibration.

**Q: Why layer-wise pruning instead of global?**
A: Layer-wise is more adaptive - each layer has different weight distributions.

---

This walkthrough covers the main logic of each file. For implementation details, refer to the actual source code with comments.







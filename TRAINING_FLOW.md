# Complete Training Flow: Pruning-Aware + Quantization-Aware Training

## Overview
This document explains how training happens with **Pruning-Aware** and **Quantization-Aware Training** combined.

---

## Training Phases

### Phase 1: Warmup (Epochs 1-10)
- **Pruning**: ❌ Disabled
- **Quantization**: ❌ Disabled
- **Purpose**: Let the model learn basic features without any compression
- **Learning Rate**: 0.1 (initial)

### Phase 2: Pruning + Quantization (Epochs 11+)
- **Pruning**: ✅ Enabled at 30% (fixed)
- **Quantization**: ✅ Enabled (both weights & activations)
- **Purpose**: Introduce both pruning and quantization together
- **Flow**: Prune → Quantize → Calculate Loss → Update All Weights → Recompute Masks
- **Mask Computation**: 
  - At start of each epoch: Compute masks based on current weights
  - After each batch: Recompute masks after weight update (weights may have changed)
- **Pruning Schedule**:
  - Epoch 11: Start with 30% pruning + quantization
  - Epoch 40: Check if validation accuracy > 80% → increase to 40% if yes
  - Otherwise: Stay at 30% pruning

---

## Detailed Training Flow (Per Epoch)

### At Start of Each Epoch

```
STEP 1: Calculate Pruning Criteria & Update Masks (First Computation)
─────────────────────────────────────────────────────────────────────
1. For each Conv2d layer:
   - Compute L1 norm of each filter: ||W_i||_1
   - Sort filters by importance (norm)
   - Calculate threshold: keep top (1 - pruning_ratio) filters
   - Create binary mask: 1 for kept filters, 0 for pruned
   
2. Apply masks to weights:
   - Zero out pruned filter weights: W = W ⊙ mask
   - Zero out corresponding biases and BatchNorm parameters
   
3. Store masks for later re-application

Note: Masks are computed at the start of each epoch based on current weights.
      They will be recomputed after each batch after weight updates.
```

---

### For Each Batch in the Epoch

#### Step 2a: Forward Pass with Masking & Quantization

```
Input Image (32×32×3)
    ↓
Conv Layer 1:
    ├─ [PRUNING] Weights already masked (pruned = 0)
    ├─ [WEIGHT QUANTIZATION] 
    │   └─ Quantize weights: W_q = quantize(W)
    │   └─ Use F.conv2d(input, W_q, ...) instead of normal forward
    │   └─ Gradients flow through quantized weights (straight-through)
    │
    └─ Output → [ACTIVATION QUANTIZATION]
        └─ Quantize activations: A_q = quantize(A)
        └─ Dequantize: A = dequantize(A_q)
        └─ Gradients flow through (straight-through)
    ↓
BatchNorm + ReLU
    ↓
Conv Layer 2: (same process)
    ├─ [PRUNING] Weights masked
    ├─ [WEIGHT QUANTIZATION]
    └─ [ACTIVATION QUANTIZATION]
    ↓
... (repeat for all layers)
    ↓
Final Output (100 classes)
```

**Key Points:**
- **Pruning**: Weights are already zeroed out (masked) from Step 1
- **Weight Quantization**: Happens during forward via replaced `forward()` method
  - Original weights: `W` (full precision, stored in optimizer)
  - Quantized weights: `W_q = quantize(W)` (16-bit, used for computation)
  - Forward uses: `F.conv2d(x, W_q, ...)` instead of `module.forward(x)`
- **Activation Quantization**: Happens via forward hooks after each conv
  - Activations quantized → dequantized (fake quantization)
  - Gradients flow through via straight-through estimator

---

#### Step 2b: Calculate Loss

```
Loss = CrossEntropyLoss(outputs, targets)
```

---

#### Step 2c: Backward Pass

```
Loss.backward()
    ↓
Compute gradients:
    ├─ Gradients for all weights (including pruned ones)
    ├─ Gradients flow through:
    │   ├─ Fake quantization (straight-through estimator)
    │   └─ Quantized weights (straight-through estimator)
    └─ Apply gradient clipping (max_norm = 1.0)
```

**Important:**
- Gradients are computed for **all weights**, even pruned ones
- Straight-through estimator allows gradients to flow through quantization
- Pruned weights can receive gradients and potentially "grow back"

---

#### Step 2d: Update All Weights

```
optimizer.step()
    ↓
SGD update: W = W - lr * gradient
    ↓
Result:
    ├─ Non-pruned weights: Updated normally
    ├─ Previously pruned weights: May have grown back (non-zero)
    └─ Previously non-pruned weights: May have shrunk
```

**Key Point:**
- Optimizer updates **all weights** (including previously pruned ones)
- This is why we need to recalculate masks after each update!

---

#### Step 2e: Recalculate Pruning Criteria & Re-apply Masks (After Each Batch)

```
1. Recalculate which filters to prune (based on updated weights):
   ├─ Compute L1 norms of updated weights
   ├─ Sort by importance
   └─ Determine new masks based on current pruning ratio
   
2. Apply new masks:
   ├─ Zero out newly determined pruned filters
   ├─ Re-mask filters that grew back
   └─ Mask filters that shrunk below threshold
```

**Why This is Critical:**
- Previously pruned filters may have grown back → need to re-mask
- Previously non-pruned filters may have shrunk → should now be pruned
- Ensures pruning ratio is maintained throughout training
- **Masks are recomputed after each batch** because weights change after optimizer.step()

**Mask Computation Frequency:**
- ✅ At start of each epoch (based on weights from end of previous epoch)
- ✅ After each batch (after weight update, before next batch)

---

### End of Epoch

```
1. Validate model (with quantization enabled)
2. Update learning rate scheduler
3. Save best model if validation accuracy improved
4. Check for early stopping
5. Save checkpoint every 50 epochs
```

---

## Quantization Details

### Weight Quantization (16-bit, Symmetric)

```python
# During forward pass (replaced forward method):
W_q = quantize_weights(W)  # Quantize to 16-bit
output = F.conv2d(input, W_q, bias, ...)  # Use quantized weights
# Gradients flow through W_q back to W (straight-through)
```

**Process:**
1. Compute scale: `scale = max(|W|) / 32767`
2. Quantize: `W_int = round(W / scale)`
3. Clamp to [-32768, 32767]
4. Dequantize: `W_q = W_int * scale`
5. Use `W_q` for convolution
6. Gradients: `∂L/∂W = ∂L/∂W_q` (straight-through)

### Activation Quantization (16-bit, Asymmetric)

```python
# After each conv layer (via forward hook):
A_q = quantize_activations(A)  # Quantize to 16-bit
return A_q  # Return quantized activations
# Gradients flow through (straight-through)
```

**Process:**
1. Compute scale: `scale = (max(A) - min(A)) / 65535`
2. Quantize: `A_int = round((A - min(A)) / scale)`
3. Clamp to [0, 65535]
4. Dequantize: `A_q = A_int * scale + min(A)`
5. Gradients: `∂L/∂A = ∂L/∂A_q` (straight-through)

---

## Pruning Schedule

| Epoch | Pruning Ratio | Condition |
|-------|--------------|-----------|
| 1-10  | 0% (warmup)  | - |
| 11+   | 30%          | Always (after warmup) |
| 40    | 40%          | If best val_acc at 30% > 80% |

---

## Learning Rate Schedule

- **Initial LR**: 0.1
- **Scheduler**: StepLR
- **Step Size**: 60 epochs
- **Gamma**: 0.1 (divide by 10)
- **LR at epoch 60**: 0.01
- **LR at epoch 120**: 0.001
- **LR at epoch 180**: 0.0001

---

## Key Differences from Standard Training

1. **Pruning**: Filters are dynamically pruned
   - Masks computed at start of each epoch
   - Masks recomputed after each batch (after weight update)
2. **Weight Quantization**: Weights are quantized during forward but stored in full precision
3. **Activation Quantization**: Activations are quantized after each conv layer
4. **Dynamic Masking**: Masks are recalculated:
   - At start of each epoch (based on weights from end of previous epoch)
   - After each batch (after optimizer.step(), before next batch)
5. **Adaptive Compression**: Pruning ratio starts at 30%, increases to 40% only if validation accuracy > 80%

---

## Example: Single Batch Flow

```
Batch starts:
  ├─ Weights: Already masked (pruned filters = 0)
  │
Forward:
  ├─ Input → Conv1
  │   ├─ Weight quant: W_q = quantize(W)  [16-bit]
  │   ├─ Conv: output = F.conv2d(x, W_q, ...)
  │   └─ Activation quant: A_q = quantize(output)  [16-bit]
  │
  ├─ A_q → Conv2 (same process)
  │   ...
  │
  └─ Final output → Loss
  │
Backward:
  ├─ Compute gradients (flow through quantization)
  │
Update:
  ├─ optimizer.step() → Update all weights
  │
Recalculate:
  ├─ Compute new pruning masks based on updated weights
  └─ Apply masks → Zero out pruned filters
```

---

## Summary

The training combines:
1. **Structured Pruning**: Filters are pruned based on L1 norm
   - Masks computed at start of each epoch
   - Masks recomputed after each batch (after weight update)
2. **Weight Quantization**: 16-bit symmetric quantization during forward pass
3. **Activation Quantization**: 16-bit asymmetric quantization after each conv layer
4. **Adaptive Compression**: Pruning ratio starts at 30%, increases to 40% only if validation accuracy > 80%
5. **Adaptive Training**: Pruning increases only if accuracy is maintained (>80%)

**Training Flow (Per Epoch):**
- **At Start**: Compute masks based on current weights

**Training Flow (Per Batch):**
1. **Prune**: Use masks (already computed at epoch start or from previous batch)
2. **Quantize**: Quantize weights and activations during forward pass
3. **Calculate Loss**: Compute loss with quantized outputs
4. **Backward**: Compute gradients (flow through quantization)
5. **Update**: Update all weights (optimizer.step())
6. **Recompute Masks**: Recalculate masks based on updated weights (for next batch)

All three techniques work together:
- Pruning reduces model size (fewer filters)
- Quantization reduces precision (16-bit instead of 32-bit)
- Combined: Significant model compression with maintained accuracy


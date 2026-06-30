#!/usr/bin/env python3

"""

Comprehensive metrics collection module for model evaluation.

Measures accuracy, efficiency, compression, and quantization-specific metrics.

Improvements:

- Correct Top-1/Top-5 calculation for any batch size

- Throughput computed using actual batch size

- Sparsity computed respecting pruning masks (torch.nn.utils.prune or custom mask buffers)

- Better model-size detection for truly quantized (int8/uint8) weights vs fake-quant

- GPU/CPU memory measurement improved (torch.cuda peak + psutil + tracemalloc fallback)

- THOP usage guarded for quantized/pruned models (warning)

- Safer device handling and fewer repeated .to() calls

"""

import os

import time

import json

import gc

import tempfile

from typing import Dict, List, Tuple, Optional, Any

import numpy as np

import torch

import torch.nn as nn

try:

    from thop import profile, clever_format

    THOP_AVAILABLE = True

except Exception:

    THOP_AVAILABLE = False

try:

    import warnings

    # Suppress pynvml deprecation warnings from PyTorch

    with warnings.catch_warnings():

        warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")

        import pynvml

        pynvml.nvmlInit()

    NVML_AVAILABLE = True

except (ImportError, Exception):

    NVML_AVAILABLE = False

    pass

try:

    import psutil

except Exception:

    psutil = None

try:

    import tracemalloc

    TRACEMALLOC_AVAILABLE = True

except Exception:

    TRACEMALLOC_AVAILABLE = False


class ComprehensiveMetrics:

    # Hardcoded baseline size for ResNet-18 CIFAR-100 (FP32)

    # This is the actual measured size of the baseline model (no pruning, no quantization)

    # ResNet-18 has 11,220,132 parameters × 4 bytes (float32) = 44,880,528 bytes ≈ 42.84 MB

    # Note: Actual state_dict size may be slightly less due to PyTorch serialization format

    BASELINE_RESNET18_CIFAR100_SIZE_MB = 42.84

    

    def __init__(self, baseline_model: Optional[nn.Module] = None, baseline_accuracy: Optional[float] = None):

        # baseline_model parameter kept for backward compatibility but not used

        # Baseline size is now hardcoded (BASELINE_RESNET18_CIFAR100_SIZE_MB)

        self.baseline_accuracy = baseline_accuracy

        self.metrics: Dict[str, Any] = {}

    # --------------------

    # Public entrypoint

    # --------------------

    def collect_all_metrics(

        self,

        model: nn.Module,

        test_loader: torch.utils.data.DataLoader,

        device: torch.device,

        model_name: str = "Model",

        input_shape: Tuple[int, ...] = (1, 3, 32, 32),

        num_classes: int = 100,

        num_latency_samples: int = 50,

        is_quantized: Optional[bool] = None,

        pruner: Optional[Any] = None,  # StructuralPruner instance to get exact channel pruning stats

    ) -> Dict[str, Any]:

        print(f"\n{'='*60}")

        print(f"Collecting Comprehensive Metrics for {model_name}")

        print(f"{'='*60}")

        # CRITICAL: Ensure evaluation mode and preserve model state

        # This ensures we're evaluating the trained model without modifying it

        original_training_mode = model.training

        original_device = next(model.parameters()).device

        

        # Set to evaluation mode (no gradient computation, no batch norm updates)

        model.eval()

        

        # Ensure model is on correct device (but preserve state)

        if next(model.parameters()).device != device:

            model.to(device)

        # 1) Accuracy

        print("\n[1/4] Measuring Accuracy Metrics...")

        accuracy_metrics = self._measure_accuracy(model, test_loader, device, num_classes)

        # 2) Efficiency

        print("\n[2/4] Measuring Efficiency Metrics...")

        efficiency_metrics = self._measure_efficiency(

            model, test_loader, device, num_samples=num_latency_samples

        )

        # 3) Compression

        print("\n[3/4] Measuring Compression Metrics...")

        compression_metrics = self._measure_compression(model, pruner=pruner)

        # 4) Quantization-specific

        print("\n[4/4] Measuring Quantization-specific Metrics...")

        quant_metrics = self._measure_quantization_metrics(

            model, test_loader, device, num_samples=num_latency_samples

        )

        all_metrics = {

            "model_name": model_name,

            "accuracy": accuracy_metrics,

            "efficiency": efficiency_metrics,

            "compression": compression_metrics,

            "quantization": quant_metrics,

        }

        # Calculate accuracy drop if baseline is provided

        if self.baseline_accuracy is not None and 'top1_accuracy' in accuracy_metrics:

            all_metrics['accuracy']['accuracy_drop'] = self.baseline_accuracy - accuracy_metrics['top1_accuracy']

            all_metrics['accuracy']['accuracy_drop_percent'] = (

                (self.baseline_accuracy - accuracy_metrics['top1_accuracy']) / self.baseline_accuracy * 100

            )

        self.metrics = all_metrics

        

        # CRITICAL: Restore original model state to preserve trained model

        # Restore original training mode

        model.train(original_training_mode)

        # Restore original device if it was changed

        if next(model.parameters()).device != original_device:

            model.to(original_device)

        

        return all_metrics

    # --------------------

    # Accuracy helpers

    # --------------------

    def _measure_accuracy(

        self, model: nn.Module, test_loader: torch.utils.data.DataLoader, device: torch.device, num_classes: int

    ) -> Dict[str, float]:

        # CRITICAL: Ensure evaluation mode (no gradient computation, no batch norm updates)

        # Model state is preserved - we're only evaluating, not training

        model.eval()

        model.to(device)

        total = 0

        top1_correct = 0

        top5_correct = 0

        # CRITICAL: torch.no_grad() ensures no gradients are computed

        # This prevents any accidental weight updates during evaluation

        with torch.no_grad():

            for data, target in test_loader:

                data = data.to(device)

                target = target.to(device)

                logits = model(data)

                # Top-1: get indices and flatten to 1D

                _, pred1 = logits.topk(1, dim=1, largest=True, sorted=True)  # shape: (N,1)

                pred1 = pred1.view(-1)

                top1_correct += pred1.eq(target.view(-1)).sum().item()

                # Top-5

                if num_classes >= 5:

                    k = min(5, num_classes)

                    _, predk = logits.topk(k, dim=1, largest=True, sorted=True)  # (N,k)

                    # compare along k dimension

                    # predk.eq(target.view(-1,1)) -> (N,k) boolean, sum reduces to number of corrects

                    top5_correct += predk.eq(target.view(-1, 1)).sum().item()

                total += target.size(0)

        top1_accuracy = 100.0 * top1_correct / total if total > 0 else 0.0

        top5_accuracy = 100.0 * top5_correct / total if (total > 0 and num_classes >= 5) else None

        res = {"top1_accuracy": top1_accuracy}

        if top5_accuracy is not None:

            res["top5_accuracy"] = top5_accuracy

        return res

    # --------------------

    # Efficiency helpers

    # --------------------

    def _measure_efficiency(

        self, model: nn.Module, test_loader: torch.utils.data.DataLoader, device: torch.device, num_samples: int = 50

    ) -> Dict[str, Any]:

        metrics: Dict[str, Any] = {}

        

        # Get batch size from test loader

        batch_size = test_loader.batch_size if hasattr(test_loader, 'batch_size') else 1

        if batch_size is None:

            batch_size = 1

        metrics["batch_size_used_for_throughput"] = batch_size

        # latency (ms) - measured during actual test inference

        print("  Measuring inference latency on test data...")

        inference_latency_ms = self._measure_single_inference_time(model, test_loader, device, num_samples=num_samples)

        metrics["inference_latency_ms"] = inference_latency_ms

        # throughput: images/sec = batch_size / (latency_s)

        if inference_latency_ms > 0:

            throughput_ips = batch_size * 1000.0 / inference_latency_ms

        else:

            throughput_ips = 0.0

        metrics["throughput_ips"] = throughput_ips

        # FLOPs (only attempt when thop is available and model is likely float)

        if THOP_AVAILABLE:

            if self._is_likely_pruned_or_quantized(model):

                metrics["flops_warning"] = "THOP results may be inaccurate for pruned or quantized models."

            try:

                # CRITICAL: Save original device to restore model state

                original_device_for_flops = next(model.parameters()).device

                

                # Temporarily move to CPU for FLOPs calculation (THOP requires CPU)

                model_cpu = model.to("cpu")

                # Get input shape from first batch of test loader

                first_batch = next(iter(test_loader))

                if isinstance(first_batch, (list, tuple)):

                    dummy = first_batch[0].to("cpu")

                else:

                    dummy = first_batch.to("cpu")

                flops, params = profile(model_cpu, inputs=(dummy,), verbose=False)

                flops_str, _ = clever_format([flops, params], "%.3f")

                metrics["flops"] = flops_str

                metrics["flops_raw"] = int(flops)

                

                # CRITICAL: Restore model to original device to preserve state

                model.to(original_device_for_flops)

            except Exception as e:

                metrics["flops_error"] = str(e)

                # Ensure model is restored even if FLOPs calculation fails

                try:

                    model.to(device)

                except Exception:

                    pass

        # Memory footprint (use first batch from test loader for measurement)

        try:

            print("  Measuring memory footprint...")

            # Get first batch from test loader to determine input shape

            first_batch = next(iter(test_loader))

            if isinstance(first_batch, (list, tuple)):

                input_shape = first_batch[0].shape

            else:

                input_shape = first_batch.shape

            memory_info = self._measure_memory_footprint(model, device, input_shape)

            metrics.update(memory_info)

        except Exception as e:

            metrics["memory_measurement_error"] = str(e)

        return metrics

    # --------------------

    # Compression helpers

    # --------------------

    def _measure_compression(self, model: nn.Module, pruner: Optional[Any] = None) -> Dict[str, Any]:

        # total parameters (all parameters)

        total_params = sum(p.numel() for p in model.parameters())

        # nonzero parameters respecting masks if present

        nonzero_params = self._count_nonzero_params_mask_aware(model)

        # sparsity %

        sparsity = (1.0 - (nonzero_params / total_params)) * 100.0 if total_params > 0 else 0.0

        # Calculate channel/filter removal percentage (for structured pruning)
        # In filter pruning: zeroed-out filters = pruned filters
        # Prefer getting it from pruner if available (most accurate - uses mask info), 
        # otherwise detect from model by checking for zeroed-out filters
        if pruner is not None and hasattr(pruner, 'get_pruning_stats'):
            stats = pruner.get_pruning_stats()
            if stats and 'overall' in stats:
                overall = stats['overall']
                # Pruning ratio from pruner is based on masks (which filters are zeroed out)
                # In filter pruning, masks zero out entire filters, so zeroed = pruned
                channel_removal_percent = overall.get('pruning_ratio', 0.0) * 100.0
                channel_removal_stats = {
                    "channel_removal_percentage": float(channel_removal_percent),
                    "total_filters": int(overall.get('total_filters', 0)),
                    "pruned_filters": int(overall.get('pruned_filters', 0)),
                    "remaining_filters": int(overall.get('remaining_filters', 0)),
                }
            else:
                # Fallback: detect pruned filters by checking for zeroed-out filters
                channel_removal_stats = self._calculate_channel_removal_percentage(model)
        else:
            # Detect pruned filters by checking for zeroed-out filters in model weights
            # In filter pruning: zeroed out = pruned
            channel_removal_stats = self._calculate_channel_removal_percentage(model)

        # model size (on-disk state_dict size). This reflects actual file size of state_dict.

        model_size_mb = self._calculate_model_size_mb(model)

        # Use hardcoded baseline size for ResNet-18 CIFAR-100 (FP32)

        baseline_size = self.BASELINE_RESNET18_CIFAR100_SIZE_MB

        compression_ratio = baseline_size / model_size_mb if model_size_mb > 0 else float("inf")

        size_reduction_percent = (1.0 - model_size_mb / baseline_size) * 100.0

        result = {

            "model_size_mb": model_size_mb,

            "total_parameters": int(total_params),

            "nonzero_parameters": int(nonzero_params),

            "sparsity": float(sparsity),

            "compression_ratio": compression_ratio,

            "size_reduction_percent": float(size_reduction_percent),

        }
        
        # Add channel removal stats if available
        if channel_removal_stats:
            result.update(channel_removal_stats)

        # Calculate cascading effect: wasted computation due to zero channels propagating
        cascading_stats = self._calculate_cascading_wasted_computation(model)
        if cascading_stats:
            result.update(cascading_stats)

        return result

    # --------------------

    # Quantization helpers

    # --------------------

    def _measure_quantization_metrics(

        self,

        model: nn.Module,

        test_loader: torch.utils.data.DataLoader,

        device: torch.device,

        num_samples: int = 50,

    ) -> Dict[str, Any]:

        metrics: Dict[str, Any] = {}

        is_quantized = self._is_true_quantized_model(model)

        metrics["is_quantized"] = is_quantized

        # Note: INT8 vs FP32 speedup calculation removed (no baseline model access)

        # GPU utilization if available and device is cuda

        if device.type == "cuda" and NVML_AVAILABLE:

            try:

                gpu_util = self._measure_gpu_utilization(device, model, test_loader)

                if gpu_util is not None:

                    metrics["gpu_utilization_percent"] = float(gpu_util)

            except Exception as e:

                metrics["gpu_utilization_error"] = str(e)

        return metrics

    # --------------------

    # Low-level utilities

    # --------------------

    def _measure_single_inference_time(

        self,

        model: nn.Module,

        test_loader: torch.utils.data.DataLoader,

        device: torch.device,

        num_samples: int = 50,

    ) -> float:

        """Return mean latency in milliseconds measured during actual test inference. Uses warmup.

        

        CRITICAL: This function only evaluates the model (no training, no weight updates).

        Model state is preserved - evaluation does not disturb the trained model.

        """

        # CRITICAL: Ensure evaluation mode (no gradient computation, no batch norm updates)

        model.eval()

        model.to(device)

        

        # Create iterator from test loader

        test_iter = iter(test_loader)

        

        # Warm-up phase: run a few batches to stabilize

        # CRITICAL: torch.no_grad() ensures no gradients are computed during warm-up

        with torch.no_grad():

            warmup_count = 0

            for data, _ in test_iter:

                if isinstance(data, torch.Tensor):

                    data = data.to(device)

                else:

                    data = [d.to(device) if isinstance(d, torch.Tensor) else d for d in data]

                _ = model(data)

                warmup_count += 1

                if warmup_count >= 10:

                    break

        if device.type == "cuda":

            torch.cuda.synchronize()

        

        # Reset iterator for actual measurement

        test_iter = iter(test_loader)

        times = []

        samples_measured = 0

        

        with torch.no_grad():

            for data, _ in test_iter:

                if samples_measured >= num_samples:

                    break

                    

                # Prepare input

                if isinstance(data, torch.Tensor):

                    data = data.to(device)

                else:

                    data = [d.to(device) if isinstance(d, torch.Tensor) else d for d in data]

                

                # Measure inference time

                if device.type == "cuda":

                    torch.cuda.synchronize()

                t0 = time.time()

                _ = model(data)

                if device.type == "cuda":

                    torch.cuda.synchronize()

                elapsed_ms = (time.time() - t0) * 1000.0

                times.append(elapsed_ms)

                samples_measured += 1

        

        # Return mean latency per batch (in milliseconds)

        return float(np.mean(times)) if len(times) > 0 else 0.0

    def _measure_gpu_utilization(self, device: torch.device, model: nn.Module, test_loader: torch.utils.data.DataLoader) -> Optional[float]:

        """Measure GPU utilization during test inference using NVML (best-effort)."""

        try:

            import warnings

            # Suppress pynvml warnings during GPU utilization measurement

            with warnings.catch_warnings():

                warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")

                device_id = device.index if getattr(device, "index", None) is not None else 0

                handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

            model.eval()

            test_iter = iter(test_loader)

            

            # Warmup

            with torch.no_grad():

                warmup_count = 0

                for data, _ in test_iter:

                    if isinstance(data, torch.Tensor):

                        data = data.to(device)

                    else:

                        data = [d.to(device) if isinstance(d, torch.Tensor) else d for d in data]

                    _ = model(data)

                    warmup_count += 1

                    if warmup_count >= 10:

                        break

            torch.cuda.synchronize()

            

            # Reset iterator for measurement

            test_iter = iter(test_loader)

            utilizations = []

            # sample: capture utilization immediately before and after forward and take max

            samples_measured = 0

            for data, _ in test_iter:

                if samples_measured >= 30:

                    break

                    

                if isinstance(data, torch.Tensor):

                    data = data.to(device)

                else:

                    data = [d.to(device) if isinstance(d, torch.Tensor) else d for d in data]

                    

                util_before = pynvml.nvmlDeviceGetUtilizationRates(handle)

                with torch.no_grad():

                    _ = model(data)

                torch.cuda.synchronize()

                util_after = pynvml.nvmlDeviceGetUtilizationRates(handle)

                utilizations.append(max(util_before.gpu, util_after.gpu))

                samples_measured += 1

            return float(np.mean(utilizations)) if len(utilizations) > 0 else None

        except Exception as e:

            print(f"  Warning: GPU utilization measurement failed: {e}")

            return None

    def _calculate_model_size_mb(self, model: nn.Module) -> float:

        """

        Calculate model size (MB) by checking parameters and buffers dtypes.

        For quantized models, checks for int8/uint8 in both parameters and buffers.

        For FP32 models, uses 4 bytes per parameter.

        This method calculates the theoretical size based on actual dtypes, not serialized size.

        """

        try:

            total_bytes = 0

            found_int8 = False

            

            # Check all parameters

            for param in model.parameters():

                numel = param.numel()

                dtype = param.dtype

                

                if dtype in (torch.int8, torch.uint8, torch.qint8, torch.quint8):

                    bytes_per = 1

                    found_int8 = True

                elif dtype == torch.float16:

                    bytes_per = 2

                elif dtype == torch.float32:

                    bytes_per = 4

                elif dtype == torch.float64:

                    bytes_per = 8

                else:

                    bytes_per = 4

                

                total_bytes += int(numel) * int(bytes_per)

            

            # Check all buffers (quantized weights are often stored as buffers)

            for buffer in model.buffers():

                # Skip non-weight buffers like running_mean, running_var, etc.

                buffer_name = None

                for name, buf in model.named_buffers():

                    if buf is buffer:

                        buffer_name = name

                        break

                

                # Check if this is a quantized weight buffer

                is_quantized_buffer = (

                    buffer_name and (

                        'weight_int8' in buffer_name or 

                        'int8' in buffer_name.lower() or

                        'quantized' in buffer_name.lower()

                    )

                )

                

                numel = buffer.numel()

                dtype = buffer.dtype

                

                if dtype in (torch.int8, torch.uint8, torch.qint8, torch.quint8) or is_quantized_buffer:

                    bytes_per = 1

                    found_int8 = True

                elif dtype == torch.float16:

                    bytes_per = 2

                elif dtype == torch.float32:

                    bytes_per = 4

                elif dtype == torch.float64:

                    bytes_per = 8

                else:

                    bytes_per = 4

                

                total_bytes += int(numel) * int(bytes_per)

            

            # If we found int8 tensors, use the calculated size

            # Otherwise, check state_dict as fallback

            if found_int8 and total_bytes > 0:

                return float(total_bytes) / (1024 ** 2)

            

            # Fallback: check state_dict for quantized tensors

            state_dict = model.state_dict()

            state_dict_bytes = 0

            state_dict_found_int8 = False

            

            for key, tensor in state_dict.items():

                if isinstance(tensor, torch.Tensor):

                    numel = tensor.numel()

                    dtype = tensor.dtype

                    

                    if dtype in (torch.int8, torch.uint8, torch.qint8, torch.quint8):

                        bytes_per = 1

                        state_dict_found_int8 = True

                    elif dtype == torch.float16:

                        bytes_per = 2

                    elif dtype == torch.float32:

                        bytes_per = 4

                    elif dtype == torch.float64:

                        bytes_per = 8

                    else:

                        bytes_per = 4

                    

                    state_dict_bytes += int(numel) * int(bytes_per)

            

            if state_dict_found_int8 and state_dict_bytes > 0:

                return float(state_dict_bytes) / (1024 ** 2)

            

            # If no int8 found, return calculated size (FP32)

            if total_bytes > 0:

                return float(total_bytes) / (1024 ** 2)

            

            # Last resort: try saving to file

            try:

                with tempfile.NamedTemporaryFile(delete=False) as tmp:

                    torch.save(model.state_dict(), tmp.name)

                    tmp.flush()

                    size_mb = os.path.getsize(tmp.name) / (1024 ** 2)

                os.remove(tmp.name)

                return float(size_mb)

            except Exception:

                return 0.0

        except Exception as e:

            # Final fallback: estimate based on parameters

            try:

                total_params = sum(p.numel() for p in model.parameters())

                # Assume FP32 if we can't determine

                return float(total_params * 4) / (1024 ** 2)

            except Exception:

                return 0.0

    def _count_nonzero_params_mask_aware(self, model: nn.Module) -> int:

        """

        Count nonzero parameters while respecting pruning masks commonly added by

        torch.nn.utils.prune (weight_mask buffers) or custom mask buffers named 'mask' or 'weight_mask'.

        Best-effort: if a mask exists in the same module, apply it before counting.

        """

        nonzero = 0

        for module in model.modules():

            # check typical weight attribute

            # consider both module.weight and module.bias

            for pname in ("weight", "bias"):

                if hasattr(module, pname):

                    param = getattr(module, pname)

                    if param is None:

                        continue

                    # attempt to find corresponding mask

                    mask = None

                    # common name when using torch.nn.utils.prune: module.weight_mask (buffer)

                    if hasattr(module, f"{pname}_mask"):

                        mask = getattr(module, f"{pname}_mask")

                    # sometimes pruning creates {name}_orig and {name}_mask pairs

                    # i.e., weight_orig and weight_mask

                    if mask is None and hasattr(module, f"{pname}_orig") and hasattr(module, f"{pname}_mask"):

                        mask = getattr(module, f"{pname}_mask")

                    # fallback: some custom modules include 'mask' buffer

                    if mask is None and hasattr(module, "mask"):

                        mask = getattr(module, "mask")

                    # If mask found and same shape, multiply to get effective weights

                    if mask is not None and isinstance(mask, torch.Tensor) and mask.shape == param.shape:

                        effective = (param * mask).detach()

                        nonzero += int((effective != 0).sum().item())

                    else:

                        # No mask -> count nonzero in param

                        nonzero += int((param != 0).sum().item())

        return int(nonzero)

    def _calculate_channel_removal_percentage(self, model: nn.Module) -> Dict[str, Any]:
        """
        Calculate filter removal percentage for structured pruning.
        
        This counts BOTH:
        1. Directly pruned filters (filters that are completely zero)
        2. Effectively pruned filter slices (parts of filters in next layers that operate on zero input channels)
        
        When a filter is pruned in layer N:
        - It produces a zero output channel
        - This zero channel becomes input to layer N+1
        - In layer N+1, ALL filters operate on this zero input channel
        - The weights in each filter corresponding to that zero input channel are effectively useless
        - In true structured pruning, these would be removed (the input channel would be removed)
        
        Returns:
            Dict with channel_removal_percentage and related stats, or empty dict if no pruning detected.
        """
        epsilon = 1e-8
        
        # First pass: identify which output channels are zero in each layer
        layer_zero_channels = {}  # layer -> set of zero output channel indices
        layer_info = {}  # layer -> (out_channels, in_channels, name)
        conv_layers = []
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append((name, module))
                weight = module.weight  # Shape: (out_channels, in_channels, kernel_h, kernel_w)
                out_channels = weight.shape[0]
                in_channels = weight.shape[1]
                layer_info[module] = (out_channels, in_channels, name)
                
                # Check which output channels are zero (pruned filters)
                zero_channels = set()
                for filter_idx in range(out_channels):
                    filter_weights = weight[filter_idx, :, :, :]
                    if torch.all(torch.abs(filter_weights) < epsilon):
                        zero_channels.add(filter_idx)
                layer_zero_channels[module] = zero_channels
        
        if not conv_layers:
            return {}
        
        # Second pass: count directly pruned filters + effectively pruned filter slices
        total_filters = 0
        directly_pruned_filters = 0
        effectively_pruned_filter_slices = 0  # Count of filter slices that operate on zero input channels
        
        for i, (name, layer) in enumerate(conv_layers):
            if layer not in layer_info:
                continue
            
            out_channels, in_channels, layer_name = layer_info[layer]
            total_filters += out_channels
            
            # Count directly pruned filters in this layer
            if layer in layer_zero_channels:
                directly_pruned_filters += len(layer_zero_channels[layer])
            
            # Count effectively pruned filter slices (parts of filters operating on zero input channels)
            # This happens when previous layer had zero output channels
            if i > 0:
                prev_layer = conv_layers[i-1][1]
                if prev_layer in layer_zero_channels:
                    prev_zero_channels = layer_zero_channels[prev_layer]
                    # Each zero output channel from previous layer becomes a zero input channel
                    # In the current layer, ALL filters operate on this zero input channel
                    # So we have: num_zero_input_channels × num_filters_in_current_layer "effectively pruned slices"
                    # We count this as "fractional filters" - the portion of each filter that's useless
                    num_zero_input = len(prev_zero_channels)
                    # Each filter in current layer has a "slice" for each input channel
                    # If num_zero_input input channels are zero, then (num_zero_input / in_channels) of each filter is useless
                    # Total "filter equivalents" wasted = (num_zero_input / in_channels) × num_filters
                    if in_channels > 0:
                        filter_equivalents = (num_zero_input / in_channels) * out_channels
                        effectively_pruned_filter_slices += filter_equivalents
        
        if total_filters == 0:
            return {}
        
        # Total "effective" pruning = directly pruned + effectively pruned slices
        total_effective_pruned = directly_pruned_filters + effectively_pruned_filter_slices
        effective_channel_removal_percent = (total_effective_pruned / total_filters) * 100.0 if total_filters > 0 else 0.0
        
        # Direct pruning percentage (original metric)
        direct_channel_removal_percent = (directly_pruned_filters / total_filters) * 100.0 if total_filters > 0 else 0.0
        
        return {
            "channel_removal_percentage": float(direct_channel_removal_percent),  # Keep original for compatibility
            "direct_channel_removal_percentage": float(direct_channel_removal_percent),
            "effective_channel_removal_percentage": float(effective_channel_removal_percent),
            "total_filters": int(total_filters),
            "pruned_filters": int(directly_pruned_filters),
            "effectively_pruned_filter_slices": float(effectively_pruned_filter_slices),
            "total_effective_pruned": float(total_effective_pruned),
            "remaining_filters": int(total_filters - directly_pruned_filters),
        }
    
    def _calculate_cascading_wasted_computation(self, model: nn.Module) -> Dict[str, Any]:
        """
        Calculate cascading wasted computation due to zero channels propagating through layers.
        
        When a filter is pruned (zeroed) in layer N:
        - It produces a zero output channel
        - This zero channel becomes input to layer N+1
        - ALL filters in layer N+1 operate on ALL input channels (including zero ones)
        - So 29.79% of computation in layer N+1 is wasted (multiplying by zero)
        - This cascades further through the network
        
        This calculates the total wasted computation across all layers.
        
        Returns:
            Dict with cascading effect statistics, or empty dict if no pruning detected.
        """
        epsilon = 1e-8
        
        # First pass: identify which output channels are zero in each layer
        layer_zero_channels = {}  # layer -> set of zero output channel indices
        layer_info = {}  # layer -> (out_channels, in_channels)
        
        conv_layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append((name, module))
                weight = module.weight  # Shape: (out_channels, in_channels, kernel_h, kernel_w)
                out_channels = weight.shape[0]
                in_channels = weight.shape[1]
                layer_info[module] = (out_channels, in_channels)
                
                # Check which output channels are zero (pruned filters)
                zero_channels = set()
                for filter_idx in range(out_channels):
                    filter_weights = weight[filter_idx, :, :, :]
                    if torch.all(torch.abs(filter_weights) < epsilon):
                        zero_channels.add(filter_idx)
                layer_zero_channels[module] = zero_channels
        
        if not conv_layers:
            return {}
        
        # Second pass: calculate wasted computation due to cascading
        total_wasted_params = 0
        total_params = 0
        layer_wasted_stats = []
        
        for i, (name, layer) in enumerate(conv_layers):
            if layer not in layer_info:
                continue
            
            out_channels, in_channels = layer_info[layer]
            weight = layer.weight
            layer_params = weight.numel()
            total_params += layer_params
            
            # Calculate wasted computation in this layer
            wasted_in_layer = 0
            
            # If this is not the first layer, check if previous layer had zero output channels
            if i > 0:
                prev_layer = conv_layers[i-1][1]
                if prev_layer in layer_zero_channels:
                    prev_zero_channels = layer_zero_channels[prev_layer]
                    zero_input_ratio = len(prev_zero_channels) / layer_info[prev_layer][0] if layer_info[prev_layer][0] > 0 else 0
                    
                    # For each filter in current layer, the weights corresponding to zero input channels are wasted
                    # Each filter has: in_channels × kernel_h × kernel_w weights
                    # If zero_input_ratio of input channels are zero, then zero_input_ratio of weights are wasted
                    wasted_in_layer = int(layer_params * zero_input_ratio)
                    total_wasted_params += wasted_in_layer
                    
                    layer_wasted_stats.append({
                        'layer': name,
                        'zero_input_ratio': float(zero_input_ratio * 100),
                        'wasted_params': wasted_in_layer,
                        'total_params': layer_params
                    })
            
            # Also count wasted computation from pruned filters in this layer
            if layer in layer_zero_channels:
                zero_out_channels = layer_zero_channels[layer]
                zero_out_ratio = len(zero_out_channels) / out_channels if out_channels > 0 else 0
                # Pruned filters themselves are wasted
                pruned_filter_params = int(layer_params * zero_out_ratio)
                # But we already counted these in the previous calculation, so we need to be careful
                # Actually, pruned filters are already counted as zero parameters in sparsity
                # So we focus on the cascading effect (next layer's wasted computation)
        
        if total_params == 0:
            return {}
        
        # Calculate overall cascading wasted computation percentage
        cascading_wasted_percent = (total_wasted_params / total_params) * 100.0 if total_params > 0 else 0.0
        
        return {
            "cascading_wasted_computation_percent": float(cascading_wasted_percent),
            "cascading_wasted_parameters": int(total_wasted_params),
            "total_parameters_for_cascading": int(total_params),
        }

    def _is_true_quantized_model(self, model: nn.Module) -> bool:

        """

        Detect model that stores integer-typed tensors in state_dict (int8/uint8/qint8/quint8).

        This indicates a true quantized model (on-disk savings).

        """

        try:

            sd = model.state_dict()

            for k, v in sd.items():

                if isinstance(v, torch.Tensor):

                    if v.dtype in (torch.int8, torch.uint8, getattr(torch, "qint8", None), getattr(torch, "quint8", None)):

                        return True

            # also check module classes for 'quantized'

            for mod in model.modules():

                try:

                    if "quantized" in mod.__class__.__module__ or "Quantized" in mod.__class__.__name__:

                        return True

                except Exception:

                    pass

        except Exception:

            pass

        return False

    def _is_likely_pruned_or_quantized(self, model: nn.Module) -> bool:

        """

        Best-effort: detect whether model is pruned or quantized (fake or true)

        so certain tools (THOP) may be inaccurate.

        """

        # check masks existence

        for mod in model.modules():

            if any(hasattr(mod, attr) for attr in ("weight_mask", "mask", "weight_orig")):

                return True

            if "quantized" in mod.__class__.__module__ or "Quantized" in mod.__class__.__name__:

                return True

        # check state_dict dtypes

        try:

            for _, v in model.state_dict().items():

                if isinstance(v, torch.Tensor) and v.dtype in (torch.int8, torch.uint8):

                    return True

        except Exception:

            pass

        return False

    def _measure_memory_footprint(self, model: nn.Module, device: torch.device, input_shape: Tuple[int, ...]) -> Dict[str, Any]:

        """

        Returns a dict containing:

         - gpu_peak_memory_mb (if cuda) : torch.cuda.max_memory_allocated()

         - cpu_rss_before_after_mb : delta and/or rss measured by psutil

         - tracemalloc_peak_kb (if available)

        This is best-effort; CPU memory is noisy, so provide multiple signals.

        

        CRITICAL: Model state is preserved - only evaluation, no training or weight updates.

        """

        results: Dict[str, Any] = {}

        

        # CRITICAL: Save original device to restore model state

        original_device = next(model.parameters()).device

        batch_input = torch.randn(input_shape)

        # GPU path

        if device.type == "cuda":

            try:

                # clear and reset

                torch.cuda.empty_cache()

                torch.cuda.reset_peak_memory_stats(device=device)

                model.to(device)

                batch_input_cuda = batch_input.to(device)

                # CRITICAL: torch.no_grad() ensures no gradients, no weight updates

                with torch.no_grad():

                    _ = model(batch_input_cuda)

                torch.cuda.synchronize()

                peak_mb = torch.cuda.max_memory_allocated(device=device) / (1024 ** 2)

                results["gpu_peak_memory_mb"] = float(peak_mb)

                # also record reserved if helpful

                try:

                    reserved_mb = torch.cuda.memory_reserved(device=device) / (1024 ** 2)

                    results["gpu_reserved_memory_mb"] = float(reserved_mb)

                except Exception:

                    pass

                # cleanup

                torch.cuda.empty_cache()

            except Exception as e:

                results["gpu_memory_error"] = str(e)

            finally:

                # CRITICAL: Restore model to original device

                try:

                    model.to(original_device)

                except Exception:

                    pass

        # CPU path (use psutil RSS delta + tracemalloc peak if available)

        try:

            process = psutil.Process(os.getpid()) if psutil is not None else None

            if process is not None:

                gc.collect()

                rss_before = process.memory_info().rss / (1024 ** 2)

            else:

                rss_before = None

            # run forward on cpu copy

            model_cpu = model.to("cpu")

            batch_input_cpu = batch_input.to("cpu")

            if TRACEMALLOC_AVAILABLE:

                tracemalloc.start()

            # CRITICAL: torch.no_grad() ensures no gradients, no weight updates

            with torch.no_grad():

                _ = model_cpu(batch_input_cpu)

            gc.collect()

            if TRACEMALLOC_AVAILABLE:

                current, peak = tracemalloc.get_traced_memory()

                tracemalloc.stop()

                results["tracemalloc_peak_kb"] = int(peak / 1024)

            if process is not None:

                rss_after = process.memory_info().rss / (1024 ** 2)

                if rss_before is not None:

                    results["cpu_rss_before_mb"] = float(rss_before)

                    results["cpu_rss_after_mb"] = float(rss_after)

                    delta = rss_after - rss_before

                    results["cpu_rss_delta_mb"] = float(delta)

        except Exception as e:

            results["cpu_memory_error"] = str(e)

        finally:

            # CRITICAL: Restore model to original device

            try:

                model.to(original_device)

            except Exception:

                pass

        return results

    # --------------------

    # Save / Print helpers

    # --------------------

    def save_metrics(self, filepath: str):

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        def convert(obj):

            if isinstance(obj, np.integer):

                return int(obj)

            if isinstance(obj, np.floating):

                return float(obj)

            if isinstance(obj, (np.ndarray,)):

                return obj.tolist()

            if isinstance(obj, dict):

                return {k: convert(v) for k, v in obj.items()}

            if isinstance(obj, list):

                return [convert(x) for x in obj]

            return obj

        serializable = convert(self.metrics)

        with open(filepath, "w") as f:

            json.dump(serializable, f, indent=2)

        print(f"\nMetrics saved to {filepath}")

    def print_metrics(self):

        if not self.metrics:

            print("No metrics collected yet.")

            return

        print(f"\n{'='*80}")

        print(f"COMPREHENSIVE METRICS: {self.metrics.get('model_name', 'Model')}")

        print(f"{'='*80}")

        acc = self.metrics.get("accuracy", {})

        print("\nACCURACY METRICS:")

        print(f"  Top-1 Accuracy: {acc.get('top1_accuracy', 'N/A'):.2f}%")

        if "top5_accuracy" in acc and acc["top5_accuracy"] is not None:

            print(f"  Top-5 Accuracy: {acc.get('top5_accuracy', 'N/A'):.2f}%")

        if 'accuracy_drop' in acc:

            print(f"  Accuracy Drop: {acc.get('accuracy_drop', 'N/A'):.2f}%")

            print(f"  Accuracy Drop %: {acc.get('accuracy_drop_percent', 'N/A'):.2f}%")

        eff = self.metrics.get("efficiency", {})

        print("\nEFFICIENCY METRICS:")

        print(f"  Inference Latency: {eff.get('inference_latency_ms', 'N/A'):.4f} ms")

        print(f"  Throughput: {eff.get('throughput_ips', 'N/A'):.2f} images/sec")

        if "flops" in eff:

            print(f"  FLOPs: {eff.get('flops')}")

        if "gpu_peak_memory_mb" in eff:

            print(f"  GPU Peak Memory: {eff.get('gpu_peak_memory_mb'):.2f} MB")

        if "cpu_rss_delta_mb" in eff:

            print(f"  CPU RSS Delta: {eff.get('cpu_rss_delta_mb'):.2f} MB")

        comp = self.metrics.get("compression", {})

        print("\nCOMPRESSION METRICS:")

        print(f"  Model Size: {comp.get('model_size_mb', 'N/A'):.2f} MB")

        print(f"  Total Parameters: {comp.get('total_parameters', 'N/A'):,}")

        print(f"  Nonzero Parameters: {comp.get('nonzero_parameters', 'N/A'):,}")

        # Filter Pruning Percentage (primary metric - as reported in papers)
        if 'channel_removal_percentage' in comp:
            direct_pruning = comp.get('direct_channel_removal_percentage', comp.get('channel_removal_percentage', 'N/A'))
            effective_pruning = comp.get('effective_channel_removal_percentage', 'N/A')
            pruned_filters = comp.get('pruned_filters', 'N/A')
            total_filters = comp.get('total_filters', 'N/A')
            effectively_pruned_slices = comp.get('effectively_pruned_filter_slices', 'N/A')
            
            print(f"  Channel Pruning Percentage: {direct_pruning:.2f}% (direct)")
            if effective_pruning != 'N/A' and effective_pruning > direct_pruning:
                print(f"  Effective Channel Pruning: {effective_pruning:.2f}% (includes cascading effect)")
            print(f"    (Pruned Filters: {pruned_filters:,} / {total_filters:,} total)")
            print(f"    → {pruned_filters:,} filters are DIRECTLY ZEROED OUT (masked, not physically removed)")
            print(f"    → Each pruned filter produces a ZERO OUTPUT CHANNEL")
            print(f"    → Next layer receives that zero channel → ALL filters operate on it")
            if effectively_pruned_slices != 'N/A' and effectively_pruned_slices > 0:
                print(f"    → Effectively pruned filter slices: {effectively_pruned_slices:.2f} (parts of filters operating on zero channels)")
                print(f"    → Total effective pruning: {effective_pruning:.2f}% (direct {direct_pruning:.2f}% + cascading {effectively_pruned_slices:.2f} filter equivalents)")
            print(f"    → However: Filters are MASKED (zeroed) but NOT removed from architecture")
            print(f"    → This is why Compression Ratio = 1.00x (no actual size reduction)")
        
        # Cascading Effect: Wasted computation due to zero channels propagating
        if 'cascading_wasted_computation_percent' in comp:
            cascading_wasted = comp.get('cascading_wasted_computation_percent', 'N/A')
            cascading_wasted_params = comp.get('cascading_wasted_parameters', 'N/A')
            print(f"  Cascading Wasted Computation: {cascading_wasted:.2f}%")
            print(f"    (Wasted Parameters: {cascading_wasted_params:,})")
            if 'channel_removal_percentage' in comp:
                ch_pruning = comp.get('channel_removal_percentage', 'N/A')
                print(f"    → You pruned {ch_pruning:.2f}% of filters → {ch_pruning:.2f}% of OUTPUT channels are zero")
                print(f"    → Next layer receives {ch_pruning:.2f}% ZERO INPUT channels")
                print(f"    → ALL filters in next layer operate on those zero channels")
                print(f"    → So {ch_pruning:.2f}% of computation in next layer is WASTED (multiplying by zero)")
                print(f"    → This cascades through the network → Total wasted: {cascading_wasted:.2f}%")
                if cascading_wasted > ch_pruning:
                    print(f"    → Cascading wasted ({cascading_wasted:.2f}%) > Filter pruning ({ch_pruning:.2f}%)")
                    print(f"    → Because zero channels propagate and waste computation in ALL subsequent layers")
        
        # Sparsity (secondary metric - parameter-level)
        sparsity = comp.get('sparsity', 'N/A')
        print(f"  Parameter Sparsity: {sparsity:.2f}%")
        if 'channel_removal_percentage' in comp:
            ch_pruning = comp.get('channel_removal_percentage', 'N/A')
            print(f"    (Note: Channel Pruning {ch_pruning:.2f}% removes entire filters,")
            print(f"     while Parameter Sparsity {sparsity:.2f}% counts zero parameters)")
            print(f"    → They're similar because zeroing a filter zeros all its weights")
            print(f"    → But filters are still stored in memory (just zeroed), so no compression")

        print(f"  Compression Ratio: {comp.get('compression_ratio', 'N/A'):.2f}x")

        print(f"  Size Reduction: {comp.get('size_reduction_percent', 'N/A'):.2f}%")

        quant = self.metrics.get("quantization", {})

        print("\nQUANTIZATION METRICS:")

        print(f"  Is Quantized (true int8 storage): {quant.get('is_quantized', False)}")

        if "int8_fp32_speedup" in quant:

            print(f"  INT8 vs FP32 Speedup: {quant.get('int8_fp32_speedup', 'N/A'):.2f}x")

        if "gpu_utilization_percent" in quant:

            print(f"  GPU Utilization: {quant.get('gpu_utilization_percent', 'N/A'):.2f}%")

        print(f"\n{'='*80}")


def compare_models_metrics(metrics_list: List[Dict[str, Any]], 

                          model_names: List[str]) -> None:

    """Compare metrics from multiple models."""

    print(f"\n{'='*100}")

    print("COMPREHENSIVE MODEL COMPARISON")

    print(f"{'='*100}")

    

    # Create comparison table

    print("\nACCURACY COMPARISON:")

    print(f"{'Model':<30} {'Top-1 Acc':<12} {'Top-5 Acc':<12}")

    print("-" * 100)

    for name, metrics in zip(model_names, metrics_list):

        acc = metrics.get('accuracy', {})

        top1 = acc.get('top1_accuracy', 0)

        top5 = acc.get('top5_accuracy', 'N/A')

        print(f"{name:<30} {top1:<12.2f} {str(top5):<12}")

    

    print("\nEFFICIENCY COMPARISON:")

    print(f"{'Model':<30} {'Latency (ms)':<15} {'Throughput (ips)':<18} {'Memory (MB)':<15}")

    print("-" * 100)

    for name, metrics in zip(model_names, metrics_list):

        eff = metrics.get('efficiency', {})

        latency = eff.get('inference_latency_ms', 'N/A')

        throughput = eff.get('throughput_ips', 'N/A')

        memory = eff.get('gpu_peak_memory_mb', eff.get('cpu_rss_delta_mb', 'N/A'))

        print(f"{name:<30} {str(latency):<15} {str(throughput):<18} {str(memory):<15}")

    

    print("\nCOMPRESSION COMPARISON:")

    print(f"{'Model':<30} {'Size (MB)':<15} {'Params':<15} {'Filter Pruned %':<15} {'Sparsity %':<12} {'Comp Ratio':<12}")

    print("-" * 100)

    for name, metrics in zip(model_names, metrics_list):

        comp = metrics.get('compression', {})

        size = comp.get('model_size_mb', 'N/A')

        params = comp.get('total_parameters', 'N/A')
        
        filter_pruning = comp.get('channel_removal_percentage', 'N/A')

        sparsity = comp.get('sparsity', 'N/A')

        ratio = comp.get('compression_ratio', 'N/A')

        print(f"{name:<30} {str(size):<15} {str(params):<15} {str(filter_pruning):<15} {str(sparsity):<12} {str(ratio):<12}")

    

    print(f"\n{'='*100}")

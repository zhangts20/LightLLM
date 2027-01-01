"""Opt-in reuse of an exact Triton launch for repeated MLU linear-attention layers."""

import os
import threading

import torch

_enabled = os.getenv("LIGHTLLM_MLU_FAST_LAUNCH") == "1" and os.getenv("LIGHTLLM_DISABLE_FAST_LAUNCH") != "1"
_state = threading.local()


def _signature(kernel, args, kwargs):
    heuristics = getattr(kernel, "values", None)
    fn = kernel.fn if heuristics is not None else kernel
    if not hasattr(fn, "params") or getattr(fn, "pre_run_hooks", None):
        return None
    scope = dict(zip(fn.arg_names, args))
    scope.update(kwargs)
    if heuristics is not None:
        for name, rule in heuristics.items():
            scope[name] = rule(scope)
    values = []
    key = []
    device = None
    for param in fn.params:
        if not param.is_constexpr and (param.is_const or param.annotation_type):
            return None
        if param.name not in scope:
            return None
        value = scope.pop(param.name)
        values.append(value)
        if isinstance(value, torch.Tensor):
            if value.device.type != "mlu" or (device is not None and device != value.device):
                return None
            device = value.device
            key.append((device, value.dtype, value.data_ptr() % 16))
        elif value is None or type(value) in (bool, int, float, str):
            key.append((type(value), value))
        else:
            return None
    if device is None or device.index != torch.mlu.current_device():
        return None
    if any(name not in ("num_warps", "num_stages") for name in scope):
        return None
    return (tuple(key), tuple(sorted(scope.items()))), values


def launch(kernel, grid, *args, **kwargs):
    first = args[0] if args else next(iter(kwargs.values()), None)
    if not _enabled or not isinstance(first, torch.Tensor) or first.device.type != "mlu":
        return kernel[grid](*args, **kwargs)
    try:
        from triton import knobs
    except ImportError:
        return kernel[grid](*args, **kwargs)
    if (
        knobs.runtime.launch_enter_hook
        or knobs.runtime.launch_exit_hook
        or torch.mlu.is_current_stream_capturing()
        or not isinstance(grid, tuple)
        or not 1 <= len(grid) <= 3
    ):
        return kernel[grid](*args, **kwargs)
    signature = _signature(kernel, args, kwargs)
    if signature is None:
        return kernel[grid](*args, **kwargs)

    # Bound memory to one specialization per kernel and thread. Keep tensor arguments
    # as tensors so the vendor launcher retains its normal pointer checks.
    key, values = signature
    if not hasattr(_state, "last"):
        _state.last = {}
    cached = _state.last.get(kernel)
    if cached is not None and cached[0] == (grid, key):
        cached[1](*values)
        return cached[2]
    compiled = kernel[grid](*args, **kwargs)
    if compiled is not None:
        _state.last[kernel] = ((grid, key), compiled[grid + (1,) * (3 - len(grid))], compiled)
    return compiled

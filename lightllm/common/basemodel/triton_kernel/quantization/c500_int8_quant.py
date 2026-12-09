import torch
import triton
import triton.language as tl


@triton.jit
def _to_symmetric_int8(x, absmax):
    # 直接计算量化乘数 127 / absmax，避免输出缩放因子的舍入误差影响乘数。
    value = x * tl.div_rn(127.0, absmax)
    # absmax 极小时，量化乘数可能溢出。转为 int8 前先将数值限制在 [-127, 127]，
    # 并将 NaN 置零，包括零乘以无穷大产生的 NaN。
    value = tl.where(value == value, tl.minimum(127.0, tl.maximum(-127.0, value)), 0.0)
    return tl.extra.cuda.libdevice.rint(value).to(tl.int8)


@triton.jit
def _quantize_row(input_ptr, quant_ptr, scale_ptr, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * width + col
    x = tl.load(input_ptr + offset, mask=col < width, other=0).to(tl.float32)
    absmax = tl.max(tl.abs(x), axis=0)
    tl.store(quant_ptr + offset, _to_symmetric_int8(x, absmax), mask=col < width)
    tl.store(scale_ptr + row, tl.div_rn(absmax, 127.0))


@triton.jit
def _quantize_gated_rmsnorm(x_ptr, gate_ptr, weight_ptr, quant_ptr, scale_ptr, gate_stride, eps):
    row = tl.program_id(0)
    head = tl.arange(0, 16)
    col = tl.arange(0, 128)
    offset = head[:, None] * 128 + col[None, :]
    valid = head[:, None] < 12
    x = tl.load(x_ptr + row * 1536 + offset, valid, other=0).to(tl.float32)
    gate = tl.load(gate_ptr + row * gate_stride + offset, valid, other=0).to(tl.float32)
    weight = tl.load(weight_ptr + col).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
    y = (x * inv_rms[:, None]) * weight[None, :] * (gate * tl.sigmoid(gate))
    # 常规投影接收 BF16 激活值，因此先舍入到 BF16，再计算绝对值的最大值。
    y = y.to(tl.bfloat16).to(tl.float32)
    absmax = tl.max(tl.max(tl.where(valid, tl.abs(y), 0.0), axis=1), axis=0)
    tl.store(quant_ptr + row * 1536 + offset, _to_symmetric_int8(y, absmax), valid)
    tl.store(scale_ptr + row, tl.div_rn(absmax, 127.0))


def quantize_gated_rmsnorm(x, gate, weight, eps):
    rows = gate.shape[0]
    quantized = torch.empty((rows, 1536), dtype=torch.int8, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _quantize_gated_rmsnorm[(rows,)](
        x, gate, weight, quantized, scales, gate.stride(0), eps, num_warps=8
    )
    return quantized, scales


def quantize_decode_rows(x):
    rows, width = x.shape
    quantized = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _quantize_row[(rows,)](
        x, quantized, scales, width, triton.next_power_of_2(width), num_warps=4 if width == 1536 else 8
    )
    return quantized, scales

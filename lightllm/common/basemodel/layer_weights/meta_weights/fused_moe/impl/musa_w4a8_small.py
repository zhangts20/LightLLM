"""Decode path for the slot-compact MUSA W4A8 MoE.

MTT S5000 (musa:31) has 56 MPs and a warp of 32. The masked GEMM tile stays
M=128, but each copied expert has one live row. Two things dominated the glue:

* The activation scale was a chain of PyTorch kernels, then the reorder kernel
  lowered to ``sizePerThread = 4`` with a one-trip pipelined loop.
* ``sgl_per_tensor_quant_fp8`` plus a SiLU and a strided copy scanned that
  padding. Its FP8 codes match ``clamp(x / (amax / 448), -448, 448)`` cast to
  e4m3, including the bf16 rounding of the SiLU. A cast that used the
  bf16-rounded scale does not.

One CTA is enough for a single token. Wider batches use a parallel reduction
so the 56 MPs are not stuck behind one program. Both write only row 0. The
down GEMM does not read the other rows, so the M=128 buffer is left unzeroed.

The masked GEMM takes the activation scale as ``[slots, alignment, 1]`` fp32.
Broadcasting the scalar is its own kernel, about 40 µs, flat in the slot
count. The quant CTA already holds that scalar and writes the broadcast
itself. The value is the bf16 rounding of the scale, which is what the
SGLang wrapper passes; the SiLU quant still divides by the raw fp32 scale.
"""

import torch
import triton
import triton.language as tl

_FP8_MAX = 448.0
_A1_EPS = 1e-4
_META = {}


def _masked_and_rows(slots, device):
    key = (device.type, device.index, slots)
    found = _META.get(key)
    if found is None:
        found = (
            torch.ones(slots, dtype=torch.int32, device=device),
            torch.zeros(slots, dtype=torch.int32, device=device),
        )
        _META[key] = found
    return found


@triton.jit
def _fill_rounded(scale_fp, rounded, nfill, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    val = rounded.to(tl.float32)
    for start in tl.range(0, nfill, BLOCK):
        tl.store(scale_fp + start + offs, val, mask=start + offs < nfill)


@triton.jit
def _a1_scale_one(
    src, scale_bf, gemm_scale, n, nfill, EPS: tl.constexpr, FP8: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    amax = 0.0
    for start in tl.range(0, n, BLOCK):
        val = tl.load(src + start + offs, mask=start + offs < n, other=0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(val)))
    rounded = (tl.maximum(amax, EPS) / FP8).to(tl.bfloat16)
    tl.store(scale_bf, rounded)
    _fill_rounded(gemm_scale, rounded, nfill, BLOCK)


@triton.jit
def _partial_absmax(src, partial, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(src + offs, mask=offs < n, other=0).to(tl.float32)
    tl.store(partial + pid, tl.max(tl.abs(val)))


@triton.jit
def _finish_a1(
    partial, scale_bf, gemm_scale, npartial, nfill,
    EPS: tl.constexpr, FP8: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    amax = 0.0
    for start in tl.range(0, npartial, BLOCK):
        val = tl.load(partial + start + offs, mask=start + offs < npartial, other=0)
        amax = tl.maximum(amax, tl.max(val))
    rounded = (tl.maximum(amax, EPS) / FP8).to(tl.bfloat16)
    tl.store(scale_bf, rounded)
    _fill_rounded(gemm_scale, rounded, nfill, BLOCK)


@triton.jit
def _quant_scatter_row0(
    hidden, gateup, scale_bf, hidden_size, topk, align,
    FP8: tl.constexpr, BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hidden_size
    scale = tl.load(scale_bf).to(tl.float32)
    val = tl.load(hidden + token * hidden_size + offs, mask=mask, other=0).to(tl.float32)
    q = tl.minimum(tl.maximum(val / scale, -FP8), FP8).to(tl.float8e4nv)
    stride = align * hidden_size
    base = token * topk
    # topk is 6 on DeepSeek V4. The extra iterations are predicated off.
    for i in tl.static_range(0, 8):
        if i < topk:
            tl.store(gateup + (base + i) * stride + offs, q, mask=mask)


@triton.jit
def _silu_quant_one(
    src, dst, scale_fp, gemm_scale, stride_src, stride_dst, n, slots, nfill,
    LIMIT: tl.constexpr, FP8: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    amax = 0.0
    for slot in tl.range(0, slots):
        base = src + slot * stride_src
        for start in tl.static_range(0, 512, BLOCK):
            col = start + offs
            mask = col < n
            out = _silu(base, col, mask, n, LIMIT)
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(out.to(tl.float32)), 0.0)))
    scale = amax / FP8
    scale = tl.where(amax == 0.0, 1.0, scale)
    tl.store(scale_fp, scale)
    _fill_rounded(gemm_scale, scale.to(tl.bfloat16), nfill, BLOCK)
    for slot in tl.range(0, slots):
        base = src + slot * stride_src
        for start in tl.static_range(0, 512, BLOCK):
            col = start + offs
            mask = col < n
            out = _silu(base, col, mask, n, LIMIT)
            q = tl.minimum(tl.maximum(out.to(tl.float32) / scale, -FP8), FP8).to(tl.float8e4nv)
            tl.store(dst + slot * stride_dst + col, q, mask=mask)


@triton.jit
def _silu(base, col, mask, n, LIMIT: tl.constexpr):
    gate = tl.load(base + col, mask=mask, other=0).to(tl.bfloat16)
    up = tl.load(base + n + col, mask=mask, other=0).to(tl.bfloat16)
    gate = tl.minimum(gate, LIMIT)
    up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    return (gate.to(tl.float32) * tl.sigmoid(gate.to(tl.float32)) * up.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _silu_partial(src, partial, stride_e, n, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    base = src + tl.program_id(0) * stride_e
    acc = 0.0
    for start in tl.static_range(0, 512, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        out = _silu(base, offs, mask, n, LIMIT)
        acc = tl.maximum(acc, tl.max(tl.abs(out.to(tl.float32))))
    tl.store(partial + tl.program_id(0), acc)


@triton.jit
def _finish_a2(
    partial, scale_fp, gemm_scale, npartial, nfill, FP8: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    amax = 0.0
    for start in tl.range(0, npartial, BLOCK):
        val = tl.load(partial + start + offs, mask=start + offs < npartial, other=0)
        amax = tl.maximum(amax, tl.max(val))
    scale = amax / FP8
    scale = tl.where(amax == 0.0, 1.0, scale)
    tl.store(scale_fp, scale)
    _fill_rounded(gemm_scale, scale.to(tl.bfloat16), nfill, BLOCK)


@triton.jit
def _silu_quant_row0(
    src, dst, scale_fp, stride_src, stride_dst, n,
    LIMIT: tl.constexpr, FP8: tl.constexpr, BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    out = _silu(src + slot * stride_src, offs, mask, n, LIMIT)
    scale = tl.load(scale_fp)
    q = tl.minimum(tl.maximum(out.to(tl.float32) / scale, -FP8), FP8).to(tl.float8e4nv)
    tl.store(dst + slot * stride_dst + offs, q, mask=mask)


def _quantize_hidden(hidden, gateup, tokens, k, topk, align):
    """Per-tensor FP8 of each token, copied onto row 0 of that token's slots.

    Also writes the bf16-rounded scale into ``[slots, align, 1]`` fp32 for the GEMM.
    """
    slots = tokens * topk
    scale_bf = torch.empty(1, device=hidden.device, dtype=torch.bfloat16)
    gemm_scale = torch.empty(slots, align, 1, device=hidden.device, dtype=torch.float32)
    nfill = slots * align
    if tokens == 1:
        _a1_scale_one[(1,)](
            hidden, scale_bf, gemm_scale, k, nfill,
            EPS=_A1_EPS, FP8=_FP8_MAX, BLOCK=512, num_warps=2,
        )
    else:
        block = 1024
        npartial = triton.cdiv(hidden.numel(), block)
        partial = torch.empty(npartial, device=hidden.device, dtype=torch.float32)
        _partial_absmax[(npartial,)](hidden, partial, hidden.numel(), BLOCK=block, num_warps=4)
        _finish_a1[(1,)](
            partial, scale_bf, gemm_scale, npartial, nfill,
            EPS=_A1_EPS, FP8=_FP8_MAX, BLOCK=256, num_warps=4,
        )
    _quant_scatter_row0[(tokens, triton.cdiv(k, 512))](
        hidden, gateup, scale_bf, k, topk, align, FP8=_FP8_MAX, BLOCK=512, num_warps=2,
    )
    return gemm_scale


def _quantize_silu(c1, act, slots, n, align):
    """SiLU of row 0, then the same FP8 codes as ``sgl_per_tensor_quant_fp8``.

    Quantization divides by the raw fp32 scale. The returned GEMM scale is that
    value rounded to bf16 and back, broadcast across the M=128 tile.
    """
    scale_fp = torch.empty(1, device=c1.device, dtype=torch.float32)
    gemm_scale = torch.empty(slots, align, 1, device=c1.device, dtype=torch.float32)
    nfill = slots * align
    if slots <= 8:
        _silu_quant_one[(1,)](
            c1, act, scale_fp, gemm_scale, c1.stride(0), act.stride(0), n, slots, nfill,
            LIMIT=10.0, FP8=_FP8_MAX, BLOCK=512, num_warps=2,
        )
        return gemm_scale
    partial = torch.empty(slots, device=c1.device, dtype=torch.float32)
    _silu_partial[(slots,)](
        c1, partial, c1.stride(0), n, LIMIT=10.0, BLOCK=256, num_warps=1,
    )
    _finish_a2[(1,)](
        partial, scale_fp, gemm_scale, slots, nfill, FP8=_FP8_MAX, BLOCK=256, num_warps=4,
    )
    _silu_quant_row0[(slots, triton.cdiv(n, 512))](
        c1, act, scale_fp, c1.stride(0), act.stride(0), n,
        LIMIT=10.0, FP8=_FP8_MAX, BLOCK=512, num_warps=2,
    )
    return gemm_scale


def _masked_mm(c, a, b, a_scale, b_scale, masked_m, expected_m):
    """mubin masked GEMM. ``a_scale`` is already ``[slots, alignment, 1]`` fp32."""
    import mate.gemm

    mate.gemm.masked_moe_gemm_mixed_dtype(
        (a, a_scale),
        (b, b_scale),
        masked_m,
        c,
        expect_tokens=expected_m,
        enable_overlap=False,
        signal=None,
        mixed_dtype=mate.gemm.GemmMixedDType.S4FP8,
        backend="mubin",
        a_quant_recipe=(1, -1),
        b_quant_recipe=(1, 128),
    )


def slot_masked_forward(
    hidden, w1_q, w2_q, w1_scale, w2_scale, topk_weights, local_ids,
) -> torch.Tensor:
    """One copied expert per slot. ``local_ids`` are ``arange(slots)``."""
    from sglang.srt.layers.moe.musa_w4a8_moe import (
        _get_alignment_m,
        _post_reorder_for_musa_small_m_masked,
    )

    tokens, k = hidden.shape
    topk = local_ids.shape[1]
    slots = tokens * topk
    n = w1_q.shape[1] // 2
    if topk > 8 or n > 512:
        return _slot_legacy(
            hidden, w1_q, w2_q, w1_scale, w2_scale, topk_weights, local_ids,
        )
    alignment = _get_alignment_m()
    device = hidden.device
    masked_m, rows = _masked_and_rows(slots, device)
    gateup = torch.empty(slots, alignment, k, device=device, dtype=torch.float8_e4m3fn)
    a1_scale = _quantize_hidden(hidden, gateup, tokens, k, topk, alignment)
    c1 = torch.empty(slots, alignment, n * 2, device=device, dtype=torch.bfloat16)
    _masked_mm(c1, gateup, w1_q, a1_scale, w1_scale, masked_m, alignment)
    act = torch.empty(slots, alignment, n, device=device, dtype=torch.float8_e4m3fn)
    a2_scale = _quantize_silu(c1, act, slots, n, alignment)
    c2 = torch.empty(slots, alignment, k, device=device, dtype=torch.bfloat16)
    _masked_mm(c2, act, w2_q, a2_scale, w2_scale, masked_m, alignment)
    out = torch.empty(tokens, k, device=device, dtype=torch.bfloat16)
    _post_reorder_for_musa_small_m_masked(
        c2, out, rows, local_ids, topk_weights, slots, topk, tokens, k, alignment, 1.0,
    )
    return out


@triton.jit
def _row0_silu(src_ptr, dst_ptr, stride_expert, n, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + expert * n + offs, _silu(src_ptr + expert * stride_expert, offs, mask, n, LIMIT), mask=mask)


def _slot_legacy(
    hidden, w1_q, w2_q, w1_scale, w2_scale, topk_weights, local_ids,
) -> torch.Tensor:
    """Top-k above 8 or an intermediate above 512. Same math, original glue."""
    from sgl_kernel import sgl_per_tensor_quant_fp8
    from sglang.srt.layers.moe.musa_w4a8_moe import (
        _get_alignment_m,
        _musa_w4a8_moe_mm_masked,
        _post_reorder_for_musa_small_m_masked,
        _pre_reorder_quantized_for_musa_masked,
    )

    tokens, k = hidden.shape
    topk = local_ids.shape[1]
    slots = tokens * topk
    n = w1_q.shape[1] // 2
    alignment = _get_alignment_m()
    device = hidden.device
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    a1_scale = (hidden.float().abs().amax().reshape(1).clamp(min=_A1_EPS) / fp8_max).to(torch.bfloat16)
    masked_m, rows = _masked_and_rows(slots, device)
    gateup = torch.empty(slots, alignment, k, device=device, dtype=torch.float8_e4m3fn)
    _pre_reorder_quantized_for_musa_masked(
        hidden, gateup, rows, local_ids, a1_scale, slots, topk, tokens, k, alignment,
    )
    c1 = torch.empty(slots, alignment, n * 2, device=device, dtype=torch.bfloat16)
    _musa_w4a8_moe_mm_masked(c1, gateup, w1_q, a1_scale, w1_scale, masked_m, alignment)
    compact = torch.empty(slots, n, device=device, dtype=torch.bfloat16)
    _row0_silu[(slots, triton.cdiv(n, 512))](
        c1, compact, c1.stride(0), n, LIMIT=10.0, BLOCK=512, num_warps=2,
    )
    scale_fp = torch.empty(1, device=device, dtype=torch.float32)
    quantized = torch.empty_like(compact, dtype=torch.float8_e4m3fn)
    sgl_per_tensor_quant_fp8(compact, quantized, scale_fp, False)
    act = torch.empty(slots, alignment, n, device=device, dtype=torch.float8_e4m3fn)
    act.view(torch.uint8).zero_()
    act[:, 0, :].copy_(quantized)
    c2 = torch.empty(slots, alignment, k, device=device, dtype=torch.bfloat16)
    _musa_w4a8_moe_mm_masked(c2, act, w2_q, scale_fp.to(torch.bfloat16), w2_scale, masked_m, alignment)
    out = torch.empty(tokens, k, device=device, dtype=torch.bfloat16)
    _post_reorder_for_musa_small_m_masked(
        c2, out, rows, local_ids, topk_weights, slots, topk, tokens, k, alignment, 1.0,
    )
    return out

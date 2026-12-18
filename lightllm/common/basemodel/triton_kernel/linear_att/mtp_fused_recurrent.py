# SPDX-License-Identifier: Apache-2.0
#                            MIT
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# Extracted from fused_recurrent.py — directly launches the triton kernel
# without a torch.autograd.Function wrapper. Used by the MTP decode
# verify path of the GDN (Gated DeltaNet) layer in Qwen3Next.
#
# Upstream source: flash-linear-attention / fused-recurrent gated delta rule.
# https://github.com/fla-org/flash-linear-attention
# ruff: noqa: E501

from typing import Optional

import torch
import triton
import triton.language as tl

from lightllm.common.triton_utils.autotuner import autotune
from lightllm.utils.device_utils import is_corex, is_maca


def _mtp_configs():
    if is_maca():
        return [
            {"BV": bv, "num_warps": w, "num_stages": 1} for bv in (8, 16, 32, 64) for w in (1, 2, 4)
        ]
    return [{"num_warps": w, "num_stages": s} for w in (1, 2, 4) for s in (1, 2, 3)]


def _mtp_static(k, v):
    return {"H": int(k.shape[2]), "HV": int(v.shape[2]), "K": int(k.shape[-1]), "V": int(v.shape[-1])}


def _mtp_run(q):
    return int(q.shape[1])


def compact_state_fits(k_dim: int, v_dim: int, group: int) -> bool:
    # 每头有 K×V 个元素。组首头依次存 V 更新量、本轮 K 和衰减、上轮 K 和衰减。
    # 每组衰减占用至多 K 个元素，最后一段只写实际头数。
    return 0 < group <= k_dim and v_dim + 3 * k_dim + group <= k_dim * v_dim


def packed_ssm_delta_shape(
    width: int, dtype: torch.dtype, k_heads: int, state_shape: tuple[int, int, int]
) -> Optional[tuple[int, int]]:
    """返回单个候选的增量形状。未支持的布局沿用完整状态槽。"""
    if dtype != torch.float32 or width > 8:
        return None
    v_heads, k_dim, v_dim = state_shape
    group = v_heads // k_heads
    # GDN 必须能启用 compact_state，且每份 K 后只预留了 16 个衰减系数。
    if group > 16 or not compact_state_fits(k_dim, v_dim, group):
        return None
    return k_heads, group * v_dim + 2 * (k_dim + 16)


# ---------------------------------------------------------------------------
# Triton kernel
# ---------------------------------------------------------------------------


@triton.jit
def _fused_recurrent_gated_delta_rule_fwd_npu_kernel(
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    ssm_state_write_indices,
    A_log,
    dt_bias,
    a_raw,
    b_raw,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_q_tok: tl.constexpr,  # token stride in q/k/v/a/b
    stride_k_tok: tl.constexpr,
    stride_v_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_o_tok: tl.constexpr,  # token stride in output ([HV, V] contiguous → HV*V)
    stride_init_state_token: tl.constexpr,  # stride per slot in initial/final state
    stride_final_state_token: tl.constexpr,
    stride_state_hv: tl.constexpr,  # stride per HV-head inside a state slot (K*V)
    stride_write_indices_seq: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    TOKENS_PER_SEQ: tl.constexpr,
):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    read_idx = tl.load(ssm_state_indices + i_n).to(tl.int64)
    p_h0 = h0 + read_idx * stride_init_state_token
    p_h0 = p_h0 + i_hv * stride_state_hv + o_k[:, None] * V + o_v[None, :]
    b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.static_range(TOKENS_PER_SEQ):
        token = bos + i_t
        p_q = q + token * stride_q_tok + i_h * K + o_k
        p_k = k + token * stride_k_tok + i_h * K + o_k
        p_v = v + token * stride_v_tok + i_hv * V + o_v
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        b_a = tl.load(a_raw + token * stride_a_tok + i_hv).to(tl.float32)
        x = b_a + b_dt_bias
        softplus_x = tl.where(
            SOFTPLUS_BETA * x <= SOFTPLUS_THRESHOLD,
            (1.0 / SOFTPLUS_BETA) * tl.log(1.0 + tl.exp(SOFTPLUS_BETA * x)),
            x,
        )
        b_g = -tl.exp(b_A_log) * softplus_x
        b_h *= tl.exp(b_g)
        b_b = tl.load(b_raw + token * stride_b_tok + i_hv).to(tl.float32)
        b_beta = tl.sigmoid(b_b)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        p_output = o + token * stride_o_tok + i_hv * V + o_v
        tl.store(p_output, b_o.to(p_output.dtype.element_ty), mask=mask_v)
        write_idx = tl.load(ssm_state_write_indices + i_n * stride_write_indices_seq + i_t).to(tl.int64)
        p_ht = ht + write_idx * stride_final_state_token
        p_ht = p_ht + i_hv * stride_state_hv + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        # Match the dtype of the persistent per-token state before continuing.
        b_h = b_h.to(p_ht.dtype.element_ty).to(tl.float32)


@triton.jit
def _prepare_maca_mtp_inputs(
    q, k, a, b, A_log, dt_bias, q_norm, k_norm, decay, beta, state, indices, deltas,
    stride_q: tl.constexpr, stride_k: tl.constexpr, stride_a: tl.constexpr, stride_b: tl.constexpr,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    scale: tl.constexpr, BLOCK_GROUP: tl.constexpr, COMPACT_WIDTH: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    col = head * K + tl.arange(0, K)
    query = tl.load(q + token * stride_q + col).to(tl.float32)
    key = tl.load(k + token * stride_k + col).to(tl.float32)
    query = (query / tl.sqrt(tl.sum(query * query, 0) + 1e-6)) * scale
    key = key / tl.sqrt(tl.sum(key * key, 0) + 1e-6)
    tl.store(q_norm + token * H * K + col, query)
    tl.store(k_norm + token * H * K + col, key)

    group: tl.constexpr = HV // H
    lane = tl.arange(0, BLOCK_GROUP)
    v_head = head * group + lane
    valid = lane < group
    alpha = tl.load(a + token * stride_a + v_head, valid, other=0).to(tl.float32)
    raw_beta = tl.load(b + token * stride_b + v_head, valid, other=0).to(tl.float32)
    log_rate = tl.load(A_log + v_head, valid, other=0).to(tl.float32)
    bias = tl.load(dt_bias + v_head, valid, other=0).to(tl.float32)
    x = alpha + bias
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    gamma = tl.exp(-tl.exp(log_rate) * softplus)
    tl.store(decay + token * HV + v_head, gamma, valid)
    if COMPACT_WIDTH:
        # 跳过完整状态槽。先备份上轮参数，避免 V 分块并行读写冲突。
        if token % COMPACT_WIDTH != 0:
            slot = tl.load(indices + token).to(tl.int64)
            if deltas is not None:
                # indices 使用逻辑槽号。每个请求只有 WIDTH-1 个物理增量槽。
                step = slot - slot // COMPACT_WIDTH - 1
                backup: tl.constexpr = K + 16
                stride_delta: tl.constexpr = group * V + 2 * backup
                base = deltas + (step * H + head) * stride_delta + group * V
            else:
                base = state + (slot * HV + head * group) * K * V + V
                backup: tl.constexpr = 2 * K
            pk = base + tl.arange(0, K)
            pg = base + K + lane
            tl.store(pk + backup, tl.load(pk))
            tl.store(pg + backup, tl.load(pg, valid, other=0.0), valid)
            tl.store(pk, key)
            tl.store(pg, gamma, valid)
    tl.store(beta + token * HV + v_head, tl.sigmoid(raw_beta), valid)


@triton.jit
def _maca_compact_verify(
    q, k, v, o, h0, ssm_state_indices, num_accepted_tokens, a_raw, b_raw, deltas,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr,
    stride_v_tok: tl.constexpr, WIDTH: tl.constexpr, stride_accepted: tl.constexpr,
):
    i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_h = i_hv // (HV // H)
    stride_init_state_token: tl.constexpr = HV * K * V
    stride_state_hv: tl.constexpr = K * V
    stride_q_tok: tl.constexpr = H * K
    stride_k_tok: tl.constexpr = H * K
    stride_a_tok: tl.constexpr = HV
    stride_b_tok: tl.constexpr = HV
    stride_o_tok: tl.constexpr = HV * V

    # 错开各头的 V 分块以分散访存，保持 K 布局和 FP32 归约顺序。
    i_v = (i_v + i_hv + i_n) % tl.cdiv(V, BV)
    cols = i_v * BV + tl.arange(0, BV)
    # BV 由调优选择。只有 V 不能整除 BV 时才生成尾块掩码。
    mask_v = cols < V if V % BV else None
    mask_h = mask_v[None, :] if V % BV else None
    rows = tl.arange(0, K)
    first = tl.load(ssm_state_indices + i_n * WIDTH).to(tl.int64)
    fixed_group: tl.constexpr = HV // H
    stride_delta: tl.constexpr = fixed_group * V + 2 * (K + 16)
    if deltas is not None:
        req = first // WIDTH
        changes = deltas + (req * (WIDTH - 1) * H + i_h) * stride_delta
        base = h0 + req * stride_init_state_token
    else:
        base = h0 + first * stride_init_state_token
    dense = base + i_hv * stride_state_hv + rows[:, None] * V + cols[None, :]
    state = tl.zeros((K, BV), tl.float32) + tl.load(dense, mask_h)
    accepted = tl.load(num_accepted_tokens + i_n * stride_accepted)
    for j in range(1, accepted):
        if deltas is not None:
            prev = changes + (j - 1) * H * stride_delta
            shared = prev + fixed_group * V + K + 16
            update = prev + (i_hv % fixed_group) * V
        else:
            prev = base + j * stride_init_state_token
            shared = prev + i_h * fixed_group * stride_state_hv + V + 2 * K
            update = prev + i_hv * stride_state_hv
        old_k = tl.load(shared + rows)
        old_g = tl.load(shared + K + i_hv % fixed_group)
        old_v = tl.load(update + cols, mask_v)
        state *= old_g
        state = tl.fma(old_k[:, None], old_v[None, :], state)

    for step in tl.static_range(WIDTH):
        tok = i_n * WIDTH + step
        query = tl.load(q + tok * stride_q_tok + i_h * K + rows)
        key = tl.load(k + tok * stride_k_tok + i_h * K + rows)
        value = tl.load(v + tok * stride_v_tok + i_hv * V + cols, mask_v).to(tl.float32)
        state *= tl.load(a_raw + tok * stride_a_tok + i_hv)
        beta = tl.load(b_raw + tok * stride_b_tok + i_hv)
        value -= tl.sum(state * key[:, None], 0)
        value *= beta
        state += key[:, None] * value[None, :]
        result = tl.sum(state * query[:, None], 0)
        dst = o + tok * stride_o_tok + i_hv * V + cols
        tl.store(dst[None, :], result[None, :].to(dst.dtype.element_ty), mask_h)
        if step == 0:
            tl.store(dense, state, mask_h)
        else:
            if deltas is not None:
                delta = changes + (step - 1) * H * stride_delta + (i_hv % fixed_group) * V
            else:
                delta = base + step * stride_init_state_token + i_hv * stride_state_hv
            tl.store(delta + cols[None, :], value[None, :], mask_h)


@triton.jit
def _fused_recurrent_gated_delta_rule_fwd_cuda_kernel(
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    ssm_state_write_indices,
    num_accepted_tokens,
    A_log,
    dt_bias,
    a_raw,
    b_raw,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_q_tok: tl.constexpr,
    stride_k_tok: tl.constexpr,
    stride_v_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_o_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_state_hv: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_accepted: tl.constexpr,
    stride_cu: tl.constexpr,
    stride_write_indices_seq: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    PREPARED: tl.constexpr = False,
    COMPACT: tl.constexpr = False,
):
    i_v = tl.program_id(0)
    if PREPARED:
        i_n, i_hv = tl.program_id(2), tl.program_id(1)
    else:
        i_n, i_hv = tl.program_id(1), tl.program_id(2)
    i_h = i_hv // (HV // H)
    bos, eos = (
        tl.load(cu_seqlens + i_n * stride_cu).to(tl.int64),
        tl.load(cu_seqlens + (i_n + 1) * stride_cu).to(tl.int64),
    )
    T = eos - bos

    if T == 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * stride_q_tok + i_h * K + o_k
    p_k = k + bos * stride_k_tok + i_h * K + o_k
    p_v = v + bos * stride_v_tok + i_hv * V + o_v
    if not PREPARED:
        b_A_log = tl.load(A_log + i_hv).to(tl.float32)
        b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)
    p_a_raw = a_raw + bos * stride_a_tok + i_hv
    p_b_raw = b_raw + bos * stride_b_tok + i_hv

    p_o = o + bos * stride_o_tok + i_hv * V + o_v

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    i_t = tl.load(num_accepted_tokens + i_n * stride_accepted).to(tl.int64) - 1
    read_offset = 0 if COMPACT else i_t
    initial_slot = tl.load(ssm_state_indices + i_n * stride_indices_seq + read_offset).to(tl.int64)
    p_h0 = h0 + initial_slot * stride_init_state_token
    p_h0 = p_h0 + i_hv * stride_state_hv + o_k[:, None] * V + o_v[None, :]
    b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    if COMPACT:
        # 按原 FP32 衰减和乘加顺序重放已接受的增量。
        group: tl.constexpr = HV // H
        for j in range(1, i_t + 1):
            slot = tl.load(ssm_state_indices + i_n * stride_indices_seq + j).to(tl.int64)
            prev = h0 + slot * stride_init_state_token
            shared = prev + i_h * group * stride_state_hv + V + 2 * K
            old_k = tl.load(shared + o_k)
            old_g = tl.load(shared + K + i_hv % group)
            old_v = tl.load(prev + i_hv * stride_state_hv + o_v, mask=mask_v, other=0.0)
            b_h *= old_g
            b_h = tl.fma(old_k[:, None], old_v[None, :], b_h)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)

        if PREPARED:
            b_h *= tl.load(p_a_raw)
            b_beta = tl.load(p_b_raw)
        else:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            b_a = tl.load(p_a_raw).to(tl.float32)
            x = b_a + b_dt_bias
            softplus_x = tl.where(
                SOFTPLUS_BETA * x <= SOFTPLUS_THRESHOLD,
                (1.0 / SOFTPLUS_BETA) * tl.log(1.0 + tl.exp(SOFTPLUS_BETA * x)),
                x,
            )
            b_g = -tl.exp(b_A_log) * softplus_x
            b_h *= tl.exp(b_g)
            b_b = tl.load(p_b_raw).to(tl.float32)
            b_beta = tl.sigmoid(b_b)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        write_idx = tl.load(ssm_state_write_indices + i_n * stride_write_indices_seq + i_t).to(tl.int64)
        p_ht = ht + write_idx * stride_final_state_token
        p_ht = p_ht + i_hv * stride_state_hv + o_k[:, None] * V + o_v[None, :]
        if COMPACT:
            if i_t == 0:
                tl.store(p_ht, b_h, mask=mask_h)
            else:
                tl.store(ht + write_idx * stride_final_state_token + i_hv * stride_state_hv + o_v, b_v, mask=mask_v)
        else:
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
        # Match the dtype of the persistent per-token state before continuing.
        b_h = b_h.to(p_ht.dtype.element_ty).to(tl.float32)

        p_q += stride_q_tok
        p_k += stride_k_tok
        p_o += stride_o_tok
        p_v += stride_v_tok
        p_a_raw += stride_a_tok
        p_b_raw += stride_b_tok


# ---------------------------------------------------------------------------
# Public API — directly launches the triton kernel (no autograd.Function)
# ---------------------------------------------------------------------------


def mtp_fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    ssm_state_write_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    final_state: Optional[torch.Tensor] = None,
    run_config=None,
    compact_state: bool = False,
    contiguous_slots: bool = False,
    delta_state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused recurrent gated delta rule with fused gating (GDN layer).

    Directly launches the triton kernel — no ``torch.autograd.Function``.

    Args:
        q:  ``[1, T, H, K]`` queries.
        k:  ``[1, T, H, K]`` keys.
        v:  ``[1, T, HV, V]`` values (GVA when HV > H).
        initial_state: ``[slots, HV, K, V]`` initial SSM state.
        cu_seqlens: ``[N+1]`` int32/int64 cumulative sequence lengths for the
            varlen (MTP verify) path. Offsets are promoted to int64 in-kernel.
        ssm_state_indices: NPU uses ``[N]`` accepted-state slot indices; CUDA
            uses ``[N, S+1]`` state slot indices.
        ssm_state_write_indices: ``[N, S+1]`` int32 write slot indices.
        num_accepted_tokens: ``[N]`` int32.  The read offset for each
            sequence is ``num_accepted_tokens[i] - 1``.
        A_log: ``[HV]`` per-head log decay.
        dt_bias: ``[HV]`` per-head dt bias.
        a_raw: ``[T, HV]`` raw alpha.
        b_raw: ``[T, HV]`` raw beta.
        contiguous_slots: 同一请求的状态槽连续排列。
        delta_state: 可选的 C500 FP32 增量区。使用逻辑槽号，完整状态每请求只占一行。
        compact_state: MetaX 固定步数验证。首槽存完整状态，其余槽存增量，同一请求跨轮沿用该布局。

    Returns:
        ``(o, final_state)`` where ``o`` is ``[1, T, HV, V]`` and
        ``final_state`` is ``[N, HV, K, V]``.
    """
    if compact_state:
        assert final_state is None or initial_state is final_state
    # 省略 final_state 时，显式传入原地更新的状态，供自动调优在预热时备份和恢复。
    return _mtp_fused_recurrent(
        q=q, k=k, v=v, initial_state=initial_state, cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices, ssm_state_write_indices=ssm_state_write_indices,
        num_accepted_tokens=num_accepted_tokens, A_log=A_log, dt_bias=dt_bias, a_raw=a_raw, b_raw=b_raw,
        final_state=initial_state if final_state is None else final_state,
        run_config=run_config, compact_state=compact_state, contiguous_slots=contiguous_slots, delta_state=delta_state,
    )


@autotune(
    kernel_name="mtp_fused_recurrent:v1",
    configs_gen_func=_mtp_configs,
    static_key_func=_mtp_static,
    run_key_func=_mtp_run,
    mutates_args=["final_state", "delta_state"],
)
def _mtp_fused_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    ssm_state_write_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    final_state: torch.Tensor,
    run_config=None,
    compact_state: bool = False,
    contiguous_slots: bool = False,
    delta_state: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = k.shape[-1] ** -0.5

    _, H, K = k.shape[1], k.shape[2], k.shape[3]
    V = v.shape[-1]
    HV = v.shape[2]
    N = len(cu_seqlens) - 1
    q, stride_q_tok = _ensure_qkv_token_strided(q)
    k, stride_k_tok = _ensure_qkv_token_strided(k)
    v, stride_v_tok = _ensure_qkv_token_strided(v)
    a_raw, stride_a_tok = _ensure_gate_token_strided(a_raw)
    b_raw, stride_b_tok = _ensure_gate_token_strided(b_raw)
    BK = triton.next_power_of_2(K)
    assert K == BK, f"K={K} must be a power of 2"
    use_maca = is_maca()
    compact_width = 0
    if compact_state:
        assert use_maca and HV % H == 0
        # 调优会克隆 final_state，准备和回放须共用同一份状态。
        initial_state = final_state
        assert initial_state.is_contiguous() and initial_state.shape[1:] == (HV, K, V)
        assert ssm_state_indices is ssm_state_write_indices and ssm_state_indices.is_contiguous()
        assert ssm_state_indices.ndim == 2 and ssm_state_indices.shape[0] == N
        compact_width = ssm_state_indices.shape[1]
        assert compact_width > 1 and q.shape[1] == N * compact_width
    if delta_state is not None:
        assert compact_state and contiguous_slots
        delta_shape = packed_ssm_delta_shape(compact_width, initial_state.dtype, H, initial_state.shape[1:])
        assert delta_shape is not None
        assert delta_state.shape == (initial_state.shape[0] * (compact_width - 1), *delta_shape)
        assert delta_state.is_contiguous() and delta_state.dtype == torch.float32 and delta_state.device == q.device
    elif compact_state:
        assert initial_state.dtype == torch.float32 and compact_state_fits(K, V, HV // H)
    if q.device.type == "npu":
        BV = min(triton.next_power_of_2(V), 64)
        num_warps = 4
        num_stages = 1
    elif use_maca:
        if run_config is None:
            BV = min(triton.next_power_of_2(V), 32)
            num_warps = 1
            num_stages = 1
        else:
            BV = min(int(run_config["BV"]), triton.next_power_of_2(V))
            num_warps = int(run_config["num_warps"])
            num_stages = int(run_config["num_stages"])
    else:
        BV = min(triton.next_power_of_2(V), 16 if is_corex() else 8)
        if run_config is None:
            num_warps = 1
            num_stages = 1 if is_corex() else 3
        else:
            num_warps = int(run_config["num_warps"])
            num_stages = int(run_config["num_stages"])
    NV = triton.cdiv(V, BV)

    o = q.new_empty(v.shape)
    if use_maca:
        # 同组的 V 头复用归一化后的 Q/K，各 V 分块复用预计算的门控值。
        tokens = q.shape[1]
        q_norm = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        k_norm = torch.empty_like(q_norm)
        decay = torch.empty((tokens, HV), device=q.device, dtype=torch.float32)
        beta = torch.empty_like(decay)
        _prepare_maca_mtp_inputs[(tokens, H)](
            q, k, a_raw, b_raw, A_log, dt_bias, q_norm, k_norm, decay, beta, initial_state, ssm_state_indices, delta_state,
            stride_q_tok, stride_k_tok, stride_a_tok, stride_b_tok, H, HV, K, V, scale,
            BLOCK_GROUP=triton.next_power_of_2(HV // H), COMPACT_WIDTH=compact_width, num_warps=1,
        )
        q, k, a_raw, b_raw = q_norm, k_norm, decay, beta
        stride_q_tok, stride_k_tok, stride_a_tok, stride_b_tok = H * K, H * K, HV, HV
        # 独立增量槽只能由该内核读写。原布局的 V 尾块仍走通用内核。
        if delta_state is not None or (0 < compact_width <= 8 and contiguous_slots and V % BV == 0):
            _maca_compact_verify[(NV, HV, N)](
                q, k, v, o, initial_state, ssm_state_indices, num_accepted_tokens, a_raw, b_raw, delta_state,
                H, HV, K, V, BV, stride_v_tok, compact_width, num_accepted_tokens.stride(0),
                num_warps=num_warps, num_stages=num_stages,
            )
            return o, final_state

    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = final_state.stride(0)
    stride_o_tok = o.stride(1)
    stride_state_hv = K * V

    assert ssm_state_write_indices.stride(-1) == 1, "2D ssm_state_write_indices must have contiguous rows"

    common_args = dict(
        q=q,
        k=k,
        v=v,
        o=o,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        ssm_state_write_indices=ssm_state_write_indices,
        A_log=A_log,
        dt_bias=dt_bias,
        a_raw=a_raw,
        b_raw=b_raw,
        scale=scale,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        stride_q_tok=stride_q_tok,
        stride_k_tok=stride_k_tok,
        stride_v_tok=stride_v_tok,
        stride_a_tok=stride_a_tok,
        stride_b_tok=stride_b_tok,
        stride_o_tok=stride_o_tok,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_state_hv=stride_state_hv,
        stride_write_indices_seq=ssm_state_write_indices.stride(0),
        SOFTPLUS_BETA=1.0,
        SOFTPLUS_THRESHOLD=20.0,
    )
    if q.device.type == "npu":
        tokens_per_seq = ssm_state_write_indices.shape[1]
        grid = (NV, N, HV)
        _fused_recurrent_gated_delta_rule_fwd_npu_kernel[grid](
            **common_args,
            ssm_state_indices=ssm_state_indices,
            TOKENS_PER_SEQ=tokens_per_seq,
            num_warps=num_warps,
            num_stages=num_stages,
            multibuffer=False,
        )
    else:
        assert ssm_state_indices.stride(-1) == 1, "2D ssm_state_indices must have contiguous rows"
        grid = (NV, HV, N) if use_maca else (NV, N, HV)
        kernel_kwargs = dict(
            **common_args,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            stride_accepted=num_accepted_tokens.stride(0),
            stride_cu=cu_seqlens.stride(0),
            stride_indices_seq=ssm_state_indices.stride(0),
            PREPARED=use_maca,
            COMPACT=compact_state,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        _fused_recurrent_gated_delta_rule_fwd_cuda_kernel[grid](**kernel_kwargs)
    return o, final_state


# ---------------------------------------------------------------------------
# Stride helpers
# ---------------------------------------------------------------------------


def _ensure_qkv_token_strided(x: torch.Tensor):
    if x.stride()[-2:] != (x.shape[-1], 1):
        x = x.contiguous()
    return x, x.stride(1)


def _ensure_gate_token_strided(x: torch.Tensor):
    if x.stride(1) != 1:
        x = x.contiguous()
    return x, x.stride(0)

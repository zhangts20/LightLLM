from __future__ import annotations

import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from lightllm.common.triton_utils.autotuner import autotune


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _align_block_d(head_dim: int, group_size: int) -> int:
    if group_size <= 0:
        raise ValueError(f"quant_group_size must be > 0, got {group_size}")
    block_d = _next_pow2(head_dim)
    while block_d % group_size != 0:
        block_d *= 2
    return block_d


def _q_rows(q_len: int, gqa: int) -> int:
    return max(16, _next_pow2(q_len * gqa))


def _default_run_config() -> dict:
    return {
        "BLOCK_N": 16,
        "num_warps": 2,
        "num_stages": 2,
        "scenario": "mla;cvt_shm_no_pad",
    }


def _fp16_dot_enabled(q_dtype: torch.dtype) -> bool:
    enabled = os.getenv("LIGHTLLM_INT8KV_FP16_DOT", "1").lower() in ["on", "true", "1"]
    return enabled and q_dtype in (torch.bfloat16, torch.float16)


def _split_count(batch_size: int, max_kv_len: int, block_seq: int) -> int:
    needed = max(1, triton.cdiv(max(max_kv_len, 1), block_seq))
    cap = 64 if batch_size >= 16 else 128
    return max(1, min(needed, cap))


@triton.jit
def _fwd_int8kv_decode_stage1(
    Q,
    K,
    K_scale,
    V,
    V_scale,
    Page_table,
    Token_req_indices,
    B_seqlen,
    Mid_O,
    Mid_LSE,
    sm_scale,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_q_d,
    stride_k_t,
    stride_k_h,
    stride_k_d,
    stride_ks_t,
    stride_ks_h,
    stride_ks_g,
    stride_v_t,
    stride_v_h,
    stride_v_d,
    stride_vs_t,
    stride_vs_h,
    stride_vs_g,
    stride_pt_b,
    stride_pt_p,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_lse_b,
    stride_lse_h,
    stride_lse_s,
    sliding_left,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_LEN: tl.constexpr,
    Q_ROWS: tl.constexpr,
    GQA: tl.constexpr,
    N_Q: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CAUSAL: tl.constexpr,
    USE_TOKEN_TABLE: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    n_splits = tl.num_programs(2)

    table_row = tl.load(Token_req_indices + cur_batch) if USE_TOKEN_TABLE else cur_batch
    kv_len = tl.load(B_seqlen + cur_batch)
    n_kv_blocks = tl.cdiv(kv_len, PAGE_SIZE)
    if split_id >= n_kv_blocks:
        return
    block_bias = 0
    span_blocks = n_kv_blocks
    if USE_SLIDING_WINDOW:
        window_lo = tl.maximum(kv_len - Q_LEN - sliding_left, 0)
        block_bias = window_lo // PAGE_SIZE
        span_blocks = tl.maximum(n_kv_blocks - block_bias, 0)

    offs_d = tl.arange(0, BLOCK_D)
    offs_g = tl.arange(0, NUM_GROUPS)
    d_mask = offs_d < HEAD_DIM
    g_mask = offs_g < (HEAD_DIM // GROUP_SIZE)

    offs_row = tl.arange(0, Q_ROWS)
    q_valid = offs_row < (Q_LEN * GQA)
    q_s = offs_row // GQA
    q_h = offs_row % GQA
    q_head = cur_kv_head * GQA + q_h
    q_head = tl.where(q_valid, q_head, cur_kv_head * GQA)
    q_s = tl.where(q_valid, q_s, 0)

    q = tl.load(
        Q
        + cur_batch * stride_q_b
        + q_s[:, None] * stride_q_s
        + q_head[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d,
        mask=q_valid[:, None] & d_mask[None, :],
        other=0.0,
    )

    acc = tl.zeros([Q_ROWS, BLOCK_D], dtype=tl.float32)
    # 使用有限的初始值，避免沐曦上部分 D=128 长序列的编译结果因 -inf - (-inf) 产生 NaN。
    m_i = tl.zeros([Q_ROWS], dtype=tl.float32) - 1.0e10
    l_i = tl.zeros([Q_ROWS], dtype=tl.float32)
    q_pos = kv_len - Q_LEN + q_s

    for local_block in range(split_id, span_blocks, n_splits):
        kv_block = block_bias + local_block
        block_start = kv_block * PAGE_SIZE
        block_end = tl.minimum(kv_len, block_start + PAGE_SIZE)
        n_tiles = tl.cdiv(block_end - block_start, BLOCK_N)
        offs_n0 = block_start + tl.arange(0, BLOCK_N)
        if not USE_TOKEN_TABLE:
            block_id = tl.load(Page_table + cur_batch * stride_pt_b + kv_block * stride_pt_p).to(tl.int64)
            page_base = block_id * PAGE_SIZE
        for tile in range(0, n_tiles):
            offs_n = offs_n0 + tile * BLOCK_N
            n_mask = offs_n < block_end
            if USE_TOKEN_TABLE:
                # Block draft 的临时槽位可能不满足物理页对齐。
                # 根据 token 槽位精确读取，省去展开 INT8 KV 缓存。
                kv_loc = tl.load(Page_table + table_row * stride_pt_b + offs_n * stride_pt_p,
                                 mask=n_mask, other=0).to(tl.int64)
            else:
                kv_loc = page_base + (offs_n - block_start)

            k_i8 = tl.load(
                K + kv_loc[None, :] * stride_k_t + cur_kv_head * stride_k_h + offs_d[:, None] * stride_k_d,
                mask=n_mask[None, :] & d_mask[:, None],
                other=0,
            )
            k_s = tl.load(
                K_scale + kv_loc[None, :] * stride_ks_t + cur_kv_head * stride_ks_h + offs_g[:, None] * stride_ks_g,
                mask=n_mask[None, :] & g_mask[:, None],
                other=0.0,
            )
            k_i8 = tl.reshape(k_i8, (NUM_GROUPS, GROUP_SIZE, BLOCK_N))
            k_s = tl.reshape(k_s, (NUM_GROUPS, 1, BLOCK_N))
            k = tl.reshape((k_i8.to(q.dtype) * k_s.to(q.dtype)), (BLOCK_D, BLOCK_N))

            qk = tl.dot(q, k).to(tl.float32) * sm_scale
            vis = n_mask[None, :] & q_valid[:, None]
            if CAUSAL:
                vis = vis & (offs_n[None, :] < (q_pos[:, None] + 1))
            if USE_SLIDING_WINDOW:
                win_lo = tl.maximum(q_pos - sliding_left, 0)
                vis = vis & (offs_n[None, :] >= win_lo[:, None])
            qk = tl.where(vis, qk, -1.0e10)

            v_i8 = tl.load(
                V + kv_loc[:, None] * stride_v_t + cur_kv_head * stride_v_h + offs_d[None, :] * stride_v_d,
                mask=n_mask[:, None] & d_mask[None, :],
                other=0,
            )
            v_s = tl.load(
                V_scale + kv_loc[:, None] * stride_vs_t + cur_kv_head * stride_vs_h + offs_g[None, :] * stride_vs_g,
                mask=n_mask[:, None] & g_mask[None, :],
                other=0.0,
            )
            v_i8 = tl.reshape(v_i8, (BLOCK_N, NUM_GROUPS, GROUP_SIZE))
            v_s = tl.reshape(v_s, (BLOCK_N, NUM_GROUPS, 1))
            v = tl.reshape((v_i8.to(q.dtype) * v_s.to(q.dtype)), (BLOCK_N, BLOCK_D))

            tile_max = tl.max(qk, axis=1)
            new_max = tl.maximum(m_i, tile_max)
            alpha = tl.exp(m_i - new_max)
            p = tl.where(vis, tl.exp(qk - new_max[:, None]), 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_max

    out_head = q_s * N_Q + q_head
    l_safe = tl.where(l_i == 0, 1.0, l_i)
    lse = tl.where(l_i == 0, -1.0e10, m_i + tl.log(l_i))
    tl.store(
        Mid_O + cur_batch * stride_mid_b + out_head[:, None] * stride_mid_h + split_id * stride_mid_s + offs_d[None, :],
        acc / l_safe[:, None],
        mask=q_valid[:, None] & d_mask[None, :],
    )
    tl.store(
        Mid_LSE + cur_batch * stride_lse_b + out_head * stride_lse_h + split_id * stride_lse_s,
        lse,
        mask=q_valid,
    )


@triton.jit
def _load_verify_tile(
    k_ptrs, ks_ptrs, v_ptrs, vs_ptrs, page_base, last_offset, tile_start,
    stride_k_t: tl.constexpr, stride_ks_t: tl.constexpr, stride_v_t: tl.constexpr, stride_vs_t: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 尾页中最后一个有效槽位之后的 scale 可能是 NaN。
    slots = page_base + tl.minimum(tile_start + tl.arange(0, BLOCK_N), last_offset)
    k = tl.load(k_ptrs + slots[None, :] * stride_k_t)
    ks = tl.load(ks_ptrs + slots[None, :] * stride_ks_t)
    v = tl.load(v_ptrs + slots[:, None] * stride_v_t)
    vs = tl.load(vs_ptrs + slots[:, None] * stride_vs_t)
    return k, ks, v, vs


@triton.jit
def _fwd_int8kv_decode_stage1_fp16(
    Q,
    K,
    K_scale,
    V,
    V_scale,
    Page_table,
    Token_req_indices,
    B_seqlen,
    Mid_O,
    Mid_LSE,
    sm_scale,
    stride_q_b,
    stride_q_s,
    stride_q_h,
    stride_q_d,
    stride_k_t: tl.constexpr,
    stride_k_h,
    stride_k_d,
    stride_ks_t: tl.constexpr,
    stride_ks_h,
    stride_ks_g,
    stride_v_t: tl.constexpr,
    stride_v_h,
    stride_v_d,
    stride_vs_t: tl.constexpr,
    stride_vs_h,
    stride_vs_g,
    stride_pt_b,
    stride_pt_p,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_lse_b,
    stride_lse_h,
    stride_lse_s,
    sliding_left,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_LEN: tl.constexpr,
    Q_ROWS: tl.constexpr,
    GQA: tl.constexpr,
    N_Q: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CAUSAL: tl.constexpr,
    USE_TOKEN_TABLE: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
    PREFETCH_THREE: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    n_splits = tl.num_programs(2)

    table_row = tl.load(Token_req_indices + cur_batch) if USE_TOKEN_TABLE else cur_batch
    kv_len = tl.load(B_seqlen + cur_batch)
    n_kv_blocks = tl.cdiv(kv_len, PAGE_SIZE)
    if split_id >= n_kv_blocks:
        return
    block_bias = 0
    span_blocks = n_kv_blocks
    if USE_SLIDING_WINDOW:
        window_lo = tl.maximum(kv_len - Q_LEN - sliding_left, 0)
        block_bias = window_lo // PAGE_SIZE
        span_blocks = tl.maximum(n_kv_blocks - block_bias, 0)

    offs_d = tl.arange(0, BLOCK_D)
    offs_g = tl.arange(0, NUM_GROUPS)
    d_mask = offs_d < HEAD_DIM
    g_mask = offs_g < (HEAD_DIM // GROUP_SIZE)

    offs_row = tl.arange(0, Q_ROWS)
    q_valid = offs_row < (Q_LEN * GQA)
    q_s = offs_row // GQA
    q_h = offs_row % GQA
    q_head = cur_kv_head * GQA + q_h
    q_head = tl.where(q_valid, q_head, cur_kv_head * GQA)
    q_s = tl.where(q_valid, q_s, 0)

    q = tl.load(
        Q
        + cur_batch * stride_q_b
        + q_s[:, None] * stride_q_s
        + q_head[:, None] * stride_q_h
        + offs_d[None, :] * stride_q_d,
        mask=q_valid[:, None] & d_mask[None, :],
        other=0.0,
    )
    q_dot = q.to(tl.float16)

    acc = tl.zeros([Q_ROWS, BLOCK_D], dtype=tl.float32)
    # 使用有限的初始值，避免沐曦上部分 D=128 长序列的编译结果因 -inf - (-inf) 产生 NaN。
    m_i = tl.zeros([Q_ROWS], dtype=tl.float32) - 1.0e10
    verify_tile: tl.constexpr = (
        ((PREFETCH_THREE & (Q_LEN == 3)) | (Q_LEN == 4)) & (GQA == 6) & (HEAD_DIM == 256)
        & (BLOCK_N == 16) & (PAGE_SIZE == 128) & (GROUP_SIZE == 8)
        & (not USE_TOKEN_TABLE) & (not USE_SLIDING_WINDOW)
    )
    # 三行 verify 复用四行的 KV 预取，但保留逐 tile 的 softmax 归约顺序。
    lane_denominator: tl.constexpr = verify_tile and Q_LEN == 4
    if lane_denominator:
        lane_sums = tl.full((Q_ROWS, BLOCK_N), 0, tl.float32)
    else:
        l_i = tl.zeros([Q_ROWS], dtype=tl.float32)
    q_pos = kv_len - Q_LEN + q_s

    # 同一个 split 内的 KV tile 复用按 head 和特征计算的基址。
    k_features = offs_d[:, None]
    k_groups = offs_g[:, None]
    v_groups = offs_g[None, :]
    if verify_tile:
        # 每个 lane 加载 8 个 K 特征。成对加载 scale 可减少加载与 FP16 反量化之间的寄存器交换。
        k_features = tl.max_contiguous(k_features, (8, 1))
        k_groups = tl.max_contiguous(k_groups, (2, 1))
        v_groups = tl.max_contiguous(v_groups, (1, 2))
    k_ptrs = K + cur_kv_head * stride_k_h + k_features * stride_k_d
    ks_ptrs = K_scale + cur_kv_head * stride_ks_h + k_groups * stride_ks_g
    v_ptrs = V + cur_kv_head * stride_v_h + offs_d[None, :] * stride_v_d
    vs_ptrs = V_scale + cur_kv_head * stride_vs_h + v_groups * stride_vs_g

    for local_block in range(split_id, span_blocks, n_splits):
        kv_block = block_bias + local_block
        block_start = kv_block * PAGE_SIZE
        block_end = tl.minimum(kv_len, block_start + PAGE_SIZE)
        n_tiles = tl.cdiv(block_end - block_start, BLOCK_N)
        offs_n0 = block_start + tl.arange(0, BLOCK_N)
        if not USE_TOKEN_TABLE:
            block_id = tl.load(Page_table + cur_batch * stride_pt_b + kv_block * stride_pt_p).to(tl.int64)
            page_base = block_id * PAGE_SIZE
        if verify_tile:
            last_offset = block_end - block_start - 1
            next_k, next_ks, next_v, next_vs = _load_verify_tile(
                k_ptrs, ks_ptrs, v_ptrs, vs_ptrs, page_base, last_offset, 0,
                stride_k_t, stride_ks_t, stride_v_t, stride_vs_t, BLOCK_N,
            )
        for tile in range(0, n_tiles):
            offs_n = offs_n0 + tile * BLOCK_N
            n_mask = offs_n < block_end
            if USE_TOKEN_TABLE:
                # Block draft 的临时槽位可能不满足物理页对齐。
                # 根据 token 槽位精确读取，省去展开 INT8 KV 缓存。
                kv_loc = tl.load(Page_table + table_row * stride_pt_b + offs_n * stride_pt_p,
                                 mask=n_mask, other=0).to(tl.int64)
            elif not verify_tile:
                kv_loc = page_base + (offs_n - block_start)

            if verify_tile:
                k_i8, k_s = next_k, next_ks
            else:
                k_i8 = tl.load(
                    k_ptrs + kv_loc[None, :] * stride_k_t,
                    mask=n_mask[None, :] & d_mask[:, None],
                    other=0,
                )
                k_s = tl.load(
                    ks_ptrs + kv_loc[None, :] * stride_ks_t,
                    mask=n_mask[None, :] & g_mask[:, None],
                    other=0.0,
                )
            k_i8 = tl.reshape(k_i8, (NUM_GROUPS, GROUP_SIZE, BLOCK_N))
            k_s = tl.reshape(k_s, (NUM_GROUPS, 1, BLOCK_N))
            k = tl.reshape((k_i8.to(tl.float16) * k_s.to(tl.float16)), (BLOCK_D, BLOCK_N))

            qk = tl.dot(q_dot, k, out_dtype=tl.float32) * sm_scale
            vis = n_mask[None, :] & q_valid[:, None]
            if CAUSAL:
                vis = vis & (offs_n[None, :] < (q_pos[:, None] + 1))
            if USE_SLIDING_WINDOW:
                win_lo = tl.maximum(q_pos - sliding_left, 0)
                vis = vis & (offs_n[None, :] >= win_lo[:, None])
            qk = tl.where(vis, qk, -1.0e10)

            if verify_tile:
                v_i8, v_s = next_v, next_vs
            else:
                v_i8 = tl.load(
                    v_ptrs + kv_loc[:, None] * stride_v_t,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0,
                )
                v_s = tl.load(
                    vs_ptrs + kv_loc[:, None] * stride_vs_t,
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0.0,
                )
            if verify_tile:
                # 在 C500 上，让每组 8 个 V 特征和对应的 scale 保持相同布局。
                scale = v_s.to(tl.float16)
                for _ in tl.static_range(3):
                    scale = tl.join(scale, scale)
                v = v_i8.to(tl.float16) * tl.reshape(scale, (BLOCK_N, BLOCK_D))
            else:
                v_i8 = tl.reshape(v_i8, (BLOCK_N, NUM_GROUPS, GROUP_SIZE))
                v_s = tl.reshape(v_s, (BLOCK_N, NUM_GROUPS, 1))
                v = tl.reshape((v_i8.to(tl.float16) * v_s.to(tl.float16)), (BLOCK_N, BLOCK_D))

            tile_max = tl.max(qk, axis=1)
            new_max = tl.maximum(m_i, tile_max)
            alpha = tl.exp(m_i - new_max)
            p = tl.where(vis, tl.exp(qk - new_max[:, None]), 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
            if lane_denominator:
                lane_sums = lane_sums * alpha[:, None] + p
            else:
                l_i = l_i * alpha + tl.sum(p, axis=1)
            if verify_tile:
                next_k, next_ks, next_v, next_vs = _load_verify_tile(
                    k_ptrs, ks_ptrs, v_ptrs, vs_ptrs, page_base, last_offset, (tile + 1) * BLOCK_N,
                    stride_k_t, stride_ks_t, stride_v_t, stride_vs_t, BLOCK_N,
                )
            m_i = new_max

    if lane_denominator:
        l_i = tl.sum(lane_sums, axis=1)

    out_head = q_s * N_Q + q_head
    l_safe = tl.where(l_i == 0, 1.0, l_i)
    lse = tl.where(l_i == 0, -1.0e10, m_i + tl.log(l_i))
    if lane_denominator:
        normalized = acc * (1.0 / l_safe)[:, None]
    else:
        normalized = acc / l_safe[:, None]
    tl.store(
        Mid_O + cur_batch * stride_mid_b + out_head[:, None] * stride_mid_h + split_id * stride_mid_s + offs_d[None, :],
        normalized,
        mask=q_valid[:, None] & d_mask[None, :],
    )
    tl.store(
        Mid_LSE + cur_batch * stride_lse_b + out_head * stride_lse_h + split_id * stride_lse_s,
        lse,
        mask=q_valid,
    )


@triton.jit(do_not_specialize=["n_splits"])
def _fwd_int8kv_decode_stage2(
    Mid_O,
    Mid_LSE,
    B_seqlen,
    O,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    stride_lse_b,
    stride_lse_h,
    stride_lse_s,
    stride_o_b,
    stride_o_s,
    stride_o_h,
    stride_o_d,
    n_splits,
    N_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_out_head = tl.program_id(1)
    kv_len = tl.load(B_seqlen + cur_batch)
    used = tl.minimum(tl.cdiv(kv_len, PAGE_SIZE), n_splits)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    m_i = -1.0e10
    l_i = 0.0

    for split in range(0, used):
        tv = tl.load(
            Mid_O + cur_batch * stride_mid_b + cur_out_head * stride_mid_h + split * stride_mid_s + offs_d,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        tlogic = tl.load(Mid_LSE + cur_batch * stride_lse_b + cur_out_head * stride_lse_h + split * stride_lse_s)
        new_max = tl.maximum(m_i, tlogic)
        alpha = tl.exp(m_i - new_max)
        beta = tl.exp(tlogic - new_max)
        acc = acc * alpha + beta * tv
        l_i = l_i * alpha + beta
        m_i = new_max

    q_s = cur_out_head // N_Q
    q_h = cur_out_head % N_Q
    l_safe = tl.where(l_i == 0, 1.0, l_i)
    tl.store(
        O + cur_batch * stride_o_b + q_s * stride_o_s + q_h * stride_o_h + offs_d * stride_o_d,
        acc / l_safe,
        mask=d_mask,
    )


def _int8_decode_configs():
    # BLOCK_N=128 需要 90112 字节共享内存，C500 的上限是 65536 字节。
    # C500 开启 TRITON_ENABLE_CALCULATE_CONF 时，32/64 列的 tile 配 4/8 个 warp 会算错。
    return [
        {"BLOCK_N": bn, "num_warps": w, "num_stages": s, "scenario": scen}
        for bn in (16, 32, 64)
        for w in ((1, 2, 4, 8) if bn == 16 else (1, 2))
        for s in (1, 2)
        for scen in ("mla", "mla;cvt_shm_no_pad")
    ]


def _int8_decode_static(q, k, k_scale, v, v_scale, cache_seqlens, page_size=None):
    return {
        "D": int(q.shape[-1]),
        "PAGE": int(page_size),
        "Q_LEN": int(q.shape[1]),
        "N_Q": int(q.shape[2]),
        "N_KV": int(k.shape[1]),
    }


def _int8_decode_run(q, k, k_scale, v, v_scale, cache_seqlens, page_size=None):
    return int(q.shape[0])


@torch.no_grad()
@autotune(
    kernel_name="int8kv_flash_decode:v2",
    configs_gen_func=_int8_decode_configs,
    static_key_func=_int8_decode_static,
    run_key_func=_int8_decode_run,
)
def int8kv_flash_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    v: torch.Tensor,
    v_scale: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    page_table: torch.Tensor,
    page_size: int,
    token_req_indices: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    causal: bool = True,
    sliding_window: tuple[int, int] = (-1, -1),
    quant_group_size: int = 8,
    max_kv_len: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    alloc_func=torch.empty,
    run_config: Optional[dict] = None,
) -> torch.Tensor:
    """对分页 INT8 KV 执行 decode，也可按请求的实际 token 槽位读取。

    传入 token_req_indices 时，page_table 保存完整的请求到 token 槽位映射，
    每个 batch 行按请求 ID 取槽位。计算仍按 page_size 划分，缓存槽位可以是离散的。
    """
    batch, q_len, n_q, head_dim = q.shape
    n_kv = k.shape[1]
    if n_q % n_kv != 0:
        raise ValueError(f"H_Q={n_q} must be divisible by H_KV={n_kv}")
    if head_dim % quant_group_size != 0:
        raise ValueError(f"head_dim {head_dim} is not divisible by group {quant_group_size}")
    gqa = n_q // n_kv
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    sliding_left = int(sliding_window[0])
    use_swa = sliding_left >= 0
    if use_swa and sliding_window[1] not in (0, -1):
        raise NotImplementedError("right sliding window is not supported")

    cfg = dict(_default_run_config())
    if run_config:
        cfg.update(run_config)
    # 以页为单位划分 split。
    block_n = cfg["BLOCK_N"]
    while page_size % block_n != 0:
        block_n //= 2

    if max_kv_len is None:
        max_kv_len = int(cache_seqlens.max().item())
    if use_swa:
        max_kv_len = min(max_kv_len, sliding_left + q_len + page_size)
    n_splits = cfg["n_splits"] if cfg.get("n_splits") else _split_count(batch, max_kv_len, page_size)
    n_splits = max(1, n_splits)

    block_d = _align_block_d(head_dim, quant_group_size)
    num_groups = block_d // quant_group_size
    q_rows = _q_rows(q_len, gqa)
    n_out_head = q_len * n_q

    mid_o = alloc_func((batch, n_out_head, n_splits, block_d), dtype=q.dtype, device=q.device)
    mid_lse = alloc_func((batch, n_out_head, n_splits), dtype=torch.float32, device=q.device)
    if out is None:
        out = alloc_func(q.shape, dtype=q.dtype, device=q.device)

    # q_len=1 时，decode 可见整个前缀以及当前 token。
    use_causal = bool(causal) and q_len > 1

    grid = (batch, n_kv, n_splits)
    if _fp16_dot_enabled(q.dtype):
        stage1_call = _fwd_int8kv_decode_stage1_fp16
    else:
        stage1_call = _fwd_int8kv_decode_stage1
    stage1_call[grid](
        q,
        k,
        k_scale,
        v,
        v_scale,
        page_table,
        token_req_indices if token_req_indices is not None else cache_seqlens,
        cache_seqlens,
        mid_o,
        mid_lse,
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v_scale.stride(0),
        v_scale.stride(1),
        v_scale.stride(2),
        page_table.stride(0),
        page_table.stride(1),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        sliding_left,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_N=block_n,
        Q_LEN=q_len,
        Q_ROWS=q_rows,
        GQA=gqa,
        N_Q=n_q,
        GROUP_SIZE=quant_group_size,
        NUM_GROUPS=num_groups,
        PAGE_SIZE=page_size,
        CAUSAL=use_causal,
        USE_TOKEN_TABLE=token_req_indices is not None,
        USE_SLIDING_WINDOW=use_swa,
        num_warps=int(cfg["num_warps"]),
        num_stages=int(cfg["num_stages"]),
        scenario=cfg["scenario"],
    )
    _fwd_int8kv_decode_stage2[(batch, n_out_head)](
        mid_o,
        mid_lse,
        cache_seqlens,
        out,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        n_splits,
        N_Q=n_q,
        BLOCK_D=block_d,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        num_warps=1,
        num_stages=1,
        scenario="mla",
    )
    return out

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl

from lightllm.common.triton_utils.autotuner import autotune
from lightllm.utils.device_utils import get_device_sm_count


_LONG_CONTEXT = tl.constexpr(65536)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _q_rows(q_len: int, gqa: int) -> int:
    return max(16, _next_pow2(q_len * gqa))


def _default_run_config() -> dict:
    return {
        "BLOCK_N": 16,
        "num_warps": 2,
        "num_stages": 2,
        "scenario": "mla;cvt_shm_no_pad",
    }


@lru_cache(maxsize=1)
def _fp16_dot_enabled() -> bool:
    return os.getenv("LIGHTLLM_INT8KV_FP16_DOT", "1").lower() in ("on", "true", "1")


def _decode_splits(cfg, batch, max_kv_len, page_size, allow_dynamic) -> tuple[int, int]:
    # 配置缺失时沿用原来的显存上限。第二个返回值为 0 时，两阶段均使用固定分片数。
    base = cfg.get("n_splits") or (64 if batch >= 16 else 128)
    base = max(1, min(base, triton.cdiv(max_kv_len, page_size)))
    long_splits = cfg.get("long_splits", 0)
    if allow_dynamic and max_kv_len >= _LONG_CONTEXT.value and long_splits > base:
        return long_splits, base
    return base, 0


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
    SEQLEN_STRIDE: tl.constexpr,
    REQ_INDEX_STRIDE: tl.constexpr,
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

    table_row = tl.load(Token_req_indices + cur_batch * REQ_INDEX_STRIDE) if USE_TOKEN_TABLE else cur_batch
    kv_len = tl.load(B_seqlen + cur_batch * SEQLEN_STRIDE)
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
def _load_kv_tile(
    k_ptrs, ks_ptrs, v_ptrs, vs_ptrs, page_base, last_offset, tile_start,
    stride_k_t: tl.constexpr, stride_ks_t: tl.constexpr, stride_v_t: tl.constexpr, stride_vs_t: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 页基址与页内偏移分开计算，保留 64 位寻址。
    # 页内偏移已取模，尾页需屏蔽无效的 NaN 缩放值。
    slots = tl.minimum(tile_start + tl.arange(0, BLOCK_N), last_offset).to(tl.int64)
    k = tl.load(k_ptrs + page_base * stride_k_t + slots[None, :] * stride_k_t)
    ks = tl.load(ks_ptrs + page_base * stride_ks_t + slots[None, :] * stride_ks_t)
    v = tl.load(v_ptrs + page_base * stride_v_t + slots[:, None] * stride_v_t)
    vs = tl.load(vs_ptrs + page_base * stride_vs_t + slots[:, None] * stride_vs_t)
    return k, ks, v, vs


@triton.jit
def _dequant_tile(data, scales, GROUP_SHIFT: tl.constexpr):
    scale = scales.to(tl.float16)
    # 小组用 join 在通道内复制缩放值，大组直接广播，避免多级展开。
    if GROUP_SHIFT <= 3:
        for _ in tl.static_range(GROUP_SHIFT):
            scale = tl.join(scale, scale)
    else:
        scale = tl.broadcast_to(scale[:, :, None], (data.shape[0], scale.shape[1], 1 << GROUP_SHIFT))
    return data.to(tl.float16) * tl.reshape(scale, data.shape)


@triton.jit
def _active_splits(kv_len, capacity, SHORT_SPLITS: tl.constexpr):
    # 按实际 token 数切换，避免末页未填满时提前使用长序列分片。
    if SHORT_SPLITS:
        return tl.where(kv_len < _LONG_CONTEXT, SHORT_SPLITS, capacity)
    return capacity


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
    SEQLEN_STRIDE: tl.constexpr,
    REQ_INDEX_STRIDE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Q_LEN: tl.constexpr,
    Q_ROWS: tl.constexpr,
    GQA: tl.constexpr,
    N_Q: tl.constexpr,
    GROUP_SHIFT: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CAUSAL: tl.constexpr,
    USE_TOKEN_TABLE: tl.constexpr,
    USE_SLIDING_WINDOW: tl.constexpr,
    PREFETCH_PAGES: tl.constexpr,
    SPLIT_GROUP: tl.constexpr,
    SHORT_SPLITS: tl.constexpr,
):
    GROUP_SIZE: tl.constexpr = 1 << GROUP_SHIFT
    # 同一请求的分片相邻调度，减少补齐请求造成的空转。
    idx = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    cur_batch = idx // SPLIT_GROUP
    # 每两个请求错开组内顺序，分散短序列的首个有效分片。
    split_id = tl.program_id(2) * SPLIT_GROUP + ((idx ^ (cur_batch >> 1)) % SPLIT_GROUP)
    n_splits = tl.num_programs(2) * SPLIT_GROUP

    table_row = tl.load(Token_req_indices + cur_batch * REQ_INDEX_STRIDE) if USE_TOKEN_TABLE else cur_batch
    kv_len = tl.load(B_seqlen + cur_batch * SEQLEN_STRIDE)
    n_kv_blocks = tl.cdiv(kv_len, PAGE_SIZE)
    n_splits = _active_splits(kv_len, n_splits, SHORT_SPLITS)
    if split_id >= tl.minimum(n_kv_blocks, n_splits):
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

    # 窄 tile 先按列累加，循环结束后再归约分母，限制额外的 FP32 累加器大小。
    defer_sum: tl.constexpr = (BLOCK_N == 16) & (Q_ROWS >= 32) & (Q_ROWS <= 64)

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
    if defer_sum:
        lane_sums = tl.full((Q_ROWS, BLOCK_N), 0, tl.float32)
    else:
        l_i = tl.zeros([Q_ROWS], dtype=tl.float32)
    q_pos = kv_len - Q_LEN + q_s

    # 同一个 split 内的 KV tile 复用按 head 和特征计算的基址。
    k_features = offs_d[:, None]
    k_groups = offs_g[:, None]
    v_groups = offs_g[None, :]
    if PREFETCH_PAGES:
        k_features = tl.max_contiguous(k_features, (8, 1))
        k_groups = tl.max_contiguous(k_groups, (1, 1))
        if NUM_GROUPS >= 2:
            v_groups = tl.max_contiguous(v_groups, (1, 2))
    k_ptrs = K + cur_kv_head * stride_k_h + k_features * stride_k_d
    ks_ptrs = K_scale + cur_kv_head * stride_ks_h + k_groups * stride_ks_g
    v_ptrs = V + cur_kv_head * stride_v_h + offs_d[None, :] * stride_v_d
    vs_ptrs = V_scale + cur_kv_head * stride_vs_h + v_groups * stride_vs_g

    # 两条路径均按 split_id + i * n_splits 的顺序遍历页。
    TILES_PER_PAGE: tl.constexpr = PAGE_SIZE // BLOCK_N
    if PREFETCH_PAGES:
        page_count = tl.cdiv(span_blocks - split_id, n_splits)
        last_page = split_id + (page_count - 1) * n_splits
        last_len = tl.minimum(kv_len - last_page * PAGE_SIZE, PAGE_SIZE)
        n_tiles = (page_count - 1) * TILES_PER_PAGE + tl.cdiv(last_len, BLOCK_N)
        page_table = Page_table + cur_batch * stride_pt_b
        first_page = tl.load(page_table + split_id * stride_pt_p).to(tl.int64)
        first_last_offset = kv_len - split_id * PAGE_SIZE - 1
        next_k, next_ks, next_v, next_vs = _load_kv_tile(
            k_ptrs, ks_ptrs, v_ptrs, vs_ptrs, first_page * PAGE_SIZE, first_last_offset, 0,
            stride_k_t, stride_ks_t, stride_v_t, stride_vs_t, BLOCK_N,
        )
        # 内层已覆盖整个 split，外层只执行一次。
        begin, end, step = 0, 1, 1
    else:
        begin, end, step = split_id, span_blocks, n_splits

    for local_block in range(begin, end, step):
        if not PREFETCH_PAGES:
            kv_block = block_bias + local_block
            block_start = kv_block * PAGE_SIZE
            block_end = tl.minimum(kv_len, block_start + PAGE_SIZE)
            n_tiles = tl.cdiv(block_end - block_start, BLOCK_N)
            offs_n0 = block_start + tl.arange(0, BLOCK_N)
            if not USE_TOKEN_TABLE:
                block_id = tl.load(Page_table + cur_batch * stride_pt_b + kv_block * stride_pt_p).to(tl.int64)
                page_base = block_id * PAGE_SIZE
        for tile in range(0, n_tiles):
            if PREFETCH_PAGES:
                page = split_id + (tile // TILES_PER_PAGE) * n_splits
                offs_n = page * PAGE_SIZE + (tile % TILES_PER_PAGE) * BLOCK_N + tl.arange(0, BLOCK_N)
                n_mask = offs_n < kv_len
                # 计算当前块前预取下一页，末次预取止于当前分片尾页。
                next_tile = tile + 1
                next_page = tl.minimum(split_id + (next_tile // TILES_PER_PAGE) * n_splits, last_page)
                next_page_id = tl.load(page_table + next_page * stride_pt_p).to(tl.int64)
                k = tl.trans(_dequant_tile(tl.trans(next_k), tl.trans(next_ks), GROUP_SHIFT))
            else:
                offs_n = offs_n0 + tile * BLOCK_N
                n_mask = offs_n < block_end
                if USE_TOKEN_TABLE:
                    # Block draft 的临时槽位可能不满足物理页对齐，按 token 槽位精确读取。
                    kv_loc = tl.load(
                        Page_table + table_row * stride_pt_b + offs_n * stride_pt_p, mask=n_mask, other=0
                    ).to(tl.int64)
                else:
                    kv_loc = page_base + (offs_n - block_start)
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
            # 跨页预取不使用滑窗，q_pos 已限定 KV 上界。
            if PREFETCH_PAGES and CAUSAL:
                vis = q_valid[:, None] & (offs_n[None, :] <= q_pos[:, None])
            else:
                vis = n_mask[None, :] & q_valid[:, None]
                if CAUSAL:
                    vis = vis & (offs_n[None, :] < (q_pos[:, None] + 1))
            if USE_SLIDING_WINDOW:
                win_lo = tl.maximum(q_pos - sliding_left, 0)
                vis = vis & (offs_n[None, :] >= win_lo[:, None])
            qk = tl.where(vis, qk, -1.0e10)

            if PREFETCH_PAGES:
                v = _dequant_tile(next_v, next_vs, GROUP_SHIFT)
                # 末次预取仅读一个有效槽位，避免重复加载尾页。
                next_last_offset = tl.where(next_tile < n_tiles, kv_len - next_page * PAGE_SIZE - 1, 0)
                next_k, next_ks, next_v, next_vs = _load_kv_tile(
                    k_ptrs, ks_ptrs, v_ptrs, vs_ptrs, next_page_id * PAGE_SIZE, next_last_offset,
                    (next_tile % TILES_PER_PAGE) * BLOCK_N, stride_k_t, stride_ks_t, stride_v_t, stride_vs_t, BLOCK_N,
                )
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
                v_i8 = tl.reshape(v_i8, (BLOCK_N, NUM_GROUPS, GROUP_SIZE))
                v_s = tl.reshape(v_s, (BLOCK_N, NUM_GROUPS, 1))
                v = tl.reshape((v_i8.to(tl.float16) * v_s.to(tl.float16)), (BLOCK_N, BLOCK_D))

            tile_max = tl.max(qk, axis=1)
            new_max = tl.maximum(m_i, tile_max)
            alpha = tl.exp(m_i - new_max)
            p = tl.where(vis, tl.exp(qk - new_max[:, None]), 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
            if defer_sum:
                lane_sums = lane_sums * alpha[:, None] + p
            else:
                l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = new_max

    if defer_sum:
        l_i = tl.sum(lane_sums, axis=1)

    # 每卡只有一个 KV 头时，行号即输出头号。
    out_head = offs_row if N_Q == GQA else q_s * N_Q + q_head
    l_safe = tl.where(l_i == 0, 1.0, l_i)
    lse = tl.where(l_i == 0, -1.0e10, m_i + tl.log(l_i))
    if defer_sum:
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


@triton.jit
def _merge_split(mid, lse, split, stride_mid_s, stride_lse_s, d_mask, acc, m_i, l_i):
    tv = tl.load(mid + split * stride_mid_s, mask=d_mask, other=0.0).to(tl.float32)
    tlogic = tl.load(lse + split * stride_lse_s)
    new_max = tl.maximum(m_i, tlogic)
    alpha = tl.exp(m_i - new_max)
    beta = tl.exp(tlogic - new_max)
    acc = acc * alpha + beta * tv
    l_i = l_i * alpha + beta
    return acc, new_max, l_i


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
    SEQLEN_STRIDE: tl.constexpr,
    N_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SHORT_SPLITS: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_out_head = tl.program_id(1)
    kv_len = tl.load(B_seqlen + cur_batch * SEQLEN_STRIDE)
    pages = tl.cdiv(kv_len, PAGE_SIZE)
    used = tl.minimum(pages, _active_splits(kv_len, n_splits, SHORT_SPLITS))

    offs_d = tl.arange(0, BLOCK_D)
    if BLOCK_D < HEAD_DIM:
        offs_d += tl.program_id(2) * BLOCK_D
    d_mask = offs_d < HEAD_DIM
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    m_i = -1.0e10
    l_i = 0.0

    mid = Mid_O + cur_batch * stride_mid_b + cur_out_head * stride_mid_h + offs_d
    lse = Mid_LSE + cur_batch * stride_lse_b + cur_out_head * stride_lse_h
    # 整组展开，尾组只读有效项，保持分片归约顺序。
    start = used // 8 * 8
    for first in range(0, start, 8):
        for inner in tl.static_range(8):
            split = first + inner
            acc, m_i, l_i = _merge_split(mid, lse, split, stride_mid_s, stride_lse_s, d_mask, acc, m_i, l_i)
    for split in range(start, used):
        acc, m_i, l_i = _merge_split(mid, lse, split, stride_mid_s, stride_lse_s, d_mask, acc, m_i, l_i)

    q_s = cur_out_head // N_Q
    q_h = cur_out_head % N_Q
    l_safe = tl.where(l_i == 0, 1.0, l_i)
    tl.store(
        O + cur_batch * stride_o_b + q_s * stride_o_s + q_h * stride_o_h + offs_d * stride_o_d,
        acc / l_safe,
        mask=d_mask,
    )


def _uses_fp16_dot(dtype: torch.dtype) -> bool:
    return _fp16_dot_enabled() and dtype in (torch.bfloat16, torch.float16)


def _int8_decode_configs():
    # BLOCK_N=128 需要 90112 字节共享内存，C500 的上限是 65536 字节。
    # C500 开启 TRITON_ENABLE_CALCULATE_CONF 时，32/64 列的 tile 配 4/8 个 warp 会算错。
    configs = [
        {"BLOCK_N": bn, "num_warps": w, "num_stages": s, "scenario": scen}
        for bn in (16, 32, 64)
        for w in ((1, 2, 4, 8) if bn == 16 else (1, 2))
        for s in (1, 2)
        for scen in ("mla", "mla;cvt_shm_no_pad")
    ]
    # 仅对常用的 16 列 tile 追加分片搜索，避免和所有编译参数做笛卡尔积。
    fixed_splits = (52, 56, 60, 64, 68, 72, 76, 80, 88, 96, 104, 108, 112, 120, 128, 136, 208)
    split_configs = [{"n_splits": n} for n in fixed_splits]
    split_configs += [
        {"n_splits": n, "long_splits": long_n}
        for n, long_n in ((64, 88), (128, 136), (128, 176), (128, 208), (128, 256))
    ]
    return configs + [
        config | splits
        for config in configs
        if config["BLOCK_N"] == 16 and config["num_warps"] <= 2
        for splits in split_configs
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
    may_pad_requests: bool = False,
    out: Optional[torch.Tensor] = None,
    alloc_func=torch.empty,
    run_config: Optional[dict] = None,
) -> torch.Tensor:
    """对分页 INT8 KV 执行 decode，也可按请求的实际 token 槽位读取。

    quant_group_size 必须是能整除 head_dim 的正整数且为 2 的幂。
    传入 token_req_indices 时，page_table 保存完整的请求到 token 槽位映射，
    每个 batch 行按请求 ID 取槽位。计算仍按 page_size 划分，缓存槽位可以是离散的。
    cache_seqlens 和 token_req_indices 支持非连续的一维视图。
    """
    batch, q_len, n_q, head_dim = q.shape
    n_kv = k.shape[1]
    if n_q % n_kv != 0:
        raise ValueError(f"H_Q={n_q} must be divisible by H_KV={n_kv}")
    if quant_group_size <= 0 or quant_group_size & (quant_group_size - 1) or head_dim % quant_group_size:
        raise ValueError(
            f"quant_group_size must be a positive power of two dividing head_dim={head_dim}, got {quant_group_size}"
        )
    gqa = n_q // n_kv
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)

    sliding_left = int(sliding_window[0])
    use_swa = sliding_left >= 0
    if use_swa and sliding_window[1] not in (0, -1):
        raise NotImplementedError("right sliding window is not supported")

    cfg = _default_run_config() | (run_config or {})
    # BLOCK_N 为 2 的幂，取能整分页的最大 tile。
    block_n = math.gcd(page_size, cfg["BLOCK_N"])

    if max_kv_len is None:
        max_kv_len = int(cache_seqlens.max().item())
    if use_swa:
        max_kv_len = min(max_kv_len, sliding_left + q_len + page_size)

    block_d = _next_pow2(head_dim)
    num_groups = block_d // quant_group_size
    n_out_head = q_len * n_q
    q_rows = _q_rows(q_len, gqa)
    fp16_dot = _uses_fp16_dot(q.dtype)

    # 预取从第 0 页开始，按页内连续槽位读取完整特征。
    can_prefetch = fp16_dot and token_req_indices is None and not use_swa and head_dim == block_d
    n_splits, short_splits = _decode_splits(cfg, batch, max_kv_len, page_size, can_prefetch)

    # 输出头不足时沿特征维拆分，目标为每个 SM 至少两个程序，每份至少 64 列。
    target_parts = triton.cdiv(2 * get_device_sm_count(), max(1, batch * n_out_head))
    merge_parts = min(triton.cdiv(block_d, 64), _next_pow2(target_parts))
    mid_o = alloc_func((batch, n_out_head, n_splits, block_d), dtype=q.dtype, device=q.device)
    if cfg["num_warps"] > 1 and merge_parts == 1:
        # 相邻程序沿批次写入 LSE，转置仅改变视图。
        mid_lse = alloc_func((n_splits, n_out_head, batch), dtype=torch.float32, device=q.device).transpose(0, 2)
    else:
        mid_lse = alloc_func((batch, n_out_head, n_splits), dtype=torch.float32, device=q.device)
    if out is None:
        out = alloc_func(q.shape, dtype=q.dtype, device=q.device)

    split_group = 1
    if fp16_dot:
        # KV 块或输出累加器过大时，逐页加载更快。
        prefetch_pages = can_prefetch and block_n * block_d <= 4096 and q_rows * block_d <= 8192
        if may_pad_requests and prefetch_pages and n_splits % 4 == 0:
            split_group = 4
        stage1_call = _fwd_int8kv_decode_stage1_fp16
        stage1_kwargs = {
            "SPLIT_GROUP": split_group,
            "SHORT_SPLITS": short_splits,
            "GROUP_SHIFT": quant_group_size.bit_length() - 1,
            "PREFETCH_PAGES": prefetch_pages,
        }
    else:
        stage1_call = _fwd_int8kv_decode_stage1
        stage1_kwargs = {"GROUP_SIZE": quant_group_size}

    req_indices = token_req_indices if token_req_indices is not None else cache_seqlens
    grid = (batch * split_group, n_kv, n_splits // split_group)
    stage1_call[grid](
        q,
        k,
        k_scale,
        v,
        v_scale,
        page_table,
        req_indices,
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
        SEQLEN_STRIDE=cache_seqlens.stride(0),
        REQ_INDEX_STRIDE=req_indices.stride(0),
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_N=block_n,
        Q_LEN=q_len,
        Q_ROWS=q_rows,
        GQA=gqa,
        N_Q=n_q,
        NUM_GROUPS=num_groups,
        PAGE_SIZE=page_size,
        CAUSAL=bool(causal) and q_len > 1,
        USE_TOKEN_TABLE=token_req_indices is not None,
        USE_SLIDING_WINDOW=use_swa,
        num_warps=int(cfg["num_warps"]),
        num_stages=int(cfg["num_stages"]),
        scenario=cfg["scenario"],
        **stage1_kwargs,
    )
    _fwd_int8kv_decode_stage2[(batch, n_out_head, merge_parts)](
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
        SEQLEN_STRIDE=cache_seqlens.stride(0),
        N_Q=n_q,
        BLOCK_D=block_d // merge_parts,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        SHORT_SPLITS=short_splits,
        num_warps=1,
        num_stages=1,
        scenario="mla",
    )
    return out

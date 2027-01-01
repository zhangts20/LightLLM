# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import os

import torch

import triton
import triton.language as tl
from lightllm.common.triton_utils.mlu_launch import launch
from lightllm.common.triton_utils.autotuner import autotune

BT_LIST = [8, 16, 32, 64, 128]

USE_DEFAULT_FLA_NORM = int(os.getenv("USE_DEFAULT_FLA_NORM", "0"))


@triton.jit(do_not_specialize=["T"])
def _pack_qkv_l2norm_kernel(X, Out, T, H: tl.constexpr, D: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    blocks = tl.cdiv(T * H, BLOCK)
    width: tl.constexpr = 2 * H * D + V
    if pid < 2 * blocks:
        # Q、K 分别按头归一化，沿用 l2norm_fwd_kernel2 的 FP32 归约和舍入。
        part = pid // blocks
        rows = (pid % blocks) * BLOCK + tl.arange(0, BLOCK)[:, None]
        cols = tl.arange(0, D)[None, :]
        src = (rows // H) * width + (part * H + rows % H) * D + cols
        x = tl.load(X + src, rows < T * H, other=0.0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x, axis=1)[:, None] + 1e-6)
        tl.store(Out + (part * T * H + rows) * D + cols, y, rows < T * H)
    else:
        # V 只搬运，按元素寻址以支持不同的 K、V 头维度。
        offsets = (pid - 2 * blocks) * BLOCK * D + tl.arange(0, BLOCK * D)
        v_src = (offsets // V) * width + 2 * H * D + offsets % V
        v = tl.load(X + v_src, offsets < T * V, other=0.0)
        tl.store(Out + 2 * T * H * D + offsets, v, offsets < T * V)


def pack_qkv_l2norm(mixed_qkv, k_heads, k_dim, v_heads, v_dim):
    # 卷积回退路径可能返回转置视图，融合内核按连续行寻址。
    mixed_qkv = mixed_qkv.contiguous()
    tokens = mixed_qkv.shape[0]
    k_size = tokens * k_heads * k_dim
    v_size = tokens * v_heads * v_dim
    packed = mixed_qkv.new_empty(2 * k_size + v_size)
    block = 32
    grid = 2 * triton.cdiv(tokens * k_heads, block) + triton.cdiv(v_size, block * k_dim)
    _pack_qkv_l2norm_kernel[(grid,)](mixed_qkv, packed, tokens, k_heads, k_dim, v_heads * v_dim, block, num_warps=4)
    q, k, v = packed.split((k_size, k_size, v_size))
    return q.view(1, tokens, k_heads, k_dim), k.view(1, tokens, k_heads, k_dim), v.view(1, tokens, v_heads, v_dim)


@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    # Compute mean and variance
    cols = tl.arange(0, BD)
    mask = cols < D
    b_x = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=0)
    b_rstd = 1 / tl.sqrt(b_var + eps)
    # tl.store(Rstd + i_t, rstd)
    # Normalize and apply linear transformation
    b_y = b_x * b_rstd
    tl.store(y + cols, b_y, mask=mask)


@triton.jit(do_not_specialize=["NB"])
def l2norm_fwd_kernel(
    x,
    y,
    eps,
    NB,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["M"])
def l2norm_fwd_kernel2(X, Y, eps, M, N: tl.constexpr, MBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * MBLOCK
    row_idx = xoffset + tl.arange(0, MBLOCK)[:, None]
    xmask = row_idx < M
    rindex = tl.arange(0, N)[None, :]
    xs = tl.load(X + (rindex + N * row_idx), xmask).to(tl.float32)
    square = tl.broadcast_to(xs * xs, [MBLOCK, N])
    square_sum = tl.sum(tl.where(xmask, square, 0), 1)[:, None]
    rsqrt = tl.rsqrt(square_sum + eps)
    tl.store(Y + (rindex + N * row_idx), xs * rsqrt, xmask)


def _get_l2norm_kernel1_configs():
    return [{"num_warps": num_warps} for num_warps in [1, 2, 4, 8, 16, 32]]


def _get_l2norm_kernel1_static_key(x):
    D = x.shape[-1]
    return {"D": D}


def _get_l2norm_kernel1_run_key(x):
    return x.shape[0]  # T


@autotune(
    kernel_name="l2norm_fwd_kernel1",
    configs_gen_func=_get_l2norm_kernel1_configs,
    static_key_func=_get_l2norm_kernel1_static_key,
    run_key_func=_get_l2norm_kernel1_run_key,
)
def _l2norm_fwd_kernel1_wrapper(x, y, eps, D, BD, run_config=None):
    if run_config is None:
        run_config = {"num_warps": 4}

    num_warps = run_config.get("num_warps", 4)
    T = x.shape[0]

    l2norm_fwd_kernel1[(T,)](x, y, eps=eps, D=D, BD=BD, num_warps=num_warps)


def _get_l2norm_kernel_configs():
    return [{"BT": BT, "num_warps": num_warps} for num_warps in [1, 2, 4, 8, 16] for BT in BT_LIST]


def _get_l2norm_kernel_static_key(x):
    D = x.shape[-1]
    return {"D": D}


def _get_l2norm_kernel_run_key(x):
    return x.shape[0]  # T


@autotune(
    kernel_name="l2norm_fwd_kernel",
    configs_gen_func=_get_l2norm_kernel_configs,
    static_key_func=_get_l2norm_kernel_static_key,
    run_key_func=_get_l2norm_kernel_run_key,
)
def _l2norm_fwd_kernel_wrapper(x, y, eps, T, D, BD, NB, run_config=None):
    if run_config is None:
        run_config = {"BT": 32, "num_warps": 4}

    BT = run_config.get("BT", 32)
    num_warps = run_config.get("num_warps", 4)

    grid = (triton.cdiv(T, BT),)
    l2norm_fwd_kernel[grid](x, y, eps, NB=NB, T=T, D=D, BT=BT, BD=BD, num_warps=num_warps)


def _get_l2norm_kernel2_configs():
    return [{"num_warps": w} for w in (1, 2, 4, 8)]


def _get_l2norm_kernel2_static_key(x):
    return {"D": int(x.shape[-1]), "DTYPE": str(x.dtype)}


def _get_l2norm_kernel2_run_key(x):
    return int(x.shape[0])


@autotune(
    kernel_name="l2norm_fwd_kernel2",
    configs_gen_func=_get_l2norm_kernel2_configs,
    static_key_func=_get_l2norm_kernel2_static_key,
    run_key_func=_get_l2norm_kernel2_run_key,
    mutates_args=["y"],
)
def _l2norm_fwd_kernel2_wrapper(x, y, eps, run_config=None):
    if run_config is None:
        run_config = {"num_warps": 4}
    T, D = x.shape
    MBLOCK = 32
    launch(
        l2norm_fwd_kernel2,
        (triton.cdiv(T, MBLOCK),),
        x,
        y,
        eps,
        T,
        D,
        MBLOCK,
        num_warps=int(run_config["num_warps"]),
    )


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6, output_dtype: torch.dtype | None = None):
    x_shape_og = x.shape
    x = x.view(-1, x.shape[-1])
    # allocate output
    if output_dtype is None:
        y = torch.empty_like(x)
    else:
        y = torch.empty_like(x, dtype=output_dtype)
    assert y.stride(-1) == 1
    T, D = x.shape[0], x.shape[-1]
    # rstd = torch.empty((T,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BD = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BD:
        raise RuntimeError("This layer doesn't support feature dim >= 64KB.")

    if not USE_DEFAULT_FLA_NORM:
        _l2norm_fwd_kernel2_wrapper(x, y, eps)
    else:
        if D <= 512:
            NB = triton.cdiv(T, 2048)
            _l2norm_fwd_kernel_wrapper(x, y, eps, T, D, BD, NB)
        else:
            _l2norm_fwd_kernel1_wrapper(x, y, eps, D, BD)

    return y.view(x_shape_og)

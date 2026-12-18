import torch
import triton
import triton.language as tl
from .gen_prefill_params import gen_cumsum_pad0_tensor


@triton.jit
def _gen_decode_params_kernel(
    b_seq_len,
    b_q_seq_len,
    b1_cu_q_seq_len,
    b1_cu_kv_seq_len,
    position_ids,
    size,
    BLOCK: tl.constexpr,
):
    # Decode has one query per request. Generate positions, lengths and both
    # padded prefix sums in one launch before replaying the MACA graph.
    offs = tl.arange(0, BLOCK)
    start_value = tl.cast(0, dtype=tl.int64)

    for start_index in range(0, size, BLOCK):
        current_offs = start_index + offs
        mask = current_offs < size
        in_data = tl.load(b_seq_len + current_offs, mask=mask, other=0)

        tl.store(position_ids + current_offs, in_data - 1, mask=mask)
        tl.store(b_q_seq_len + current_offs, tl.full((BLOCK,), 1, tl.int32), mask=mask)
        tl.store(b1_cu_q_seq_len + current_offs + 1, current_offs + 1, mask=mask)

        kv_data = tl.cumsum(in_data) + start_value
        start_value = tl.max(kv_data, 0)
        tl.store(b1_cu_kv_seq_len + current_offs + 1, kv_data, mask=mask)

    # Both prefix arrays start with zero.
    tl.store(b1_cu_q_seq_len + 0, 0)
    tl.store(b1_cu_kv_seq_len + 0, 0)


@torch.no_grad()
def _fused_decode_params(b_seq_len: torch.Tensor):
    size = b_seq_len.shape[0]
    b_q_seq_len = torch.empty((size,), dtype=torch.int32, device=b_seq_len.device)
    b1_cu_q_seq_len = torch.empty((size + 1,), dtype=torch.int32, device=b_seq_len.device)
    b1_cu_kv_seq_len = torch.empty((size + 1,), dtype=torch.int32, device=b_seq_len.device)
    position_ids = torch.empty((size,), dtype=torch.int32, device=b_seq_len.device)

    _gen_decode_params_kernel[(1,)](
        b_seq_len,
        b_q_seq_len,
        b1_cu_q_seq_len,
        b1_cu_kv_seq_len,
        position_ids,
        size,
        BLOCK=1024,
        num_warps=4,
    )

    b_kv_seq_len = b_seq_len
    return b_q_seq_len, b1_cu_q_seq_len, b_kv_seq_len, b1_cu_kv_seq_len, position_ids


@torch.no_grad()
def gen_decode_params(b_seq_len: torch.Tensor, *, fused: bool = False):
    if fused and b_seq_len.ndim == 1 and b_seq_len.is_contiguous() and b_seq_len.dtype == torch.int32:
        return _fused_decode_params(b_seq_len)
    b_kv_seq_len = b_seq_len
    position_ids = b_seq_len - 1
    b_q_seq_len = torch.ones(b_seq_len.shape[0], dtype=torch.int32, device=b_seq_len.device)
    b1_cu_q_seq_len, b1_cu_kv_seq_len = gen_cumsum_pad0_tensor(b_q_seq_len, b_kv_seq_len)
    return b_q_seq_len, b1_cu_q_seq_len, b_kv_seq_len, b1_cu_kv_seq_len, position_ids

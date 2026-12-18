"""MLU prefill attention using the native SDPA implementation."""
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lightllm.common.basemodel.attention.triton.fp import TritonAttBackend, TritonPrefillAttState
from lightllm.platform.base.attention import register_att_backend


@dataclass
class PrefillPlan:
    query_start: int
    query_length: int
    prefix_length: int
    kv_indices: torch.Tensor | None
    kv_slice: tuple[int, int] | None
    padded_query: torch.Tensor | None = None
    is_padding: bool = False


def build_prefill_plan(req_indices, query_starts, sequence_lengths, prefix_lengths, req_to_tokens, *, hold_id=None):
    count = sequence_lengths.numel()
    if not count:
        return []
    packed = torch.cat([req_indices, query_starts, sequence_lengths, prefix_lengths]).cpu().tolist()
    maximum = max(packed[2 * count : 3 * count])
    rows = req_to_tokens.index_select(0, req_indices.long())[:, :maximum].cpu().tolist()
    plans = []
    for index in range(count):
        full_length = packed[2 * count + index]
        prefix = packed[3 * count + index]
        if not 0 <= prefix <= full_length:
            raise ValueError("Cached prefix must be within the sequence")
        if full_length == prefix:
            continue
        if hold_id is not None and packed[index] == hold_id:
            plans.append(PrefillPlan(packed[count + index], full_length - prefix, prefix, None, None, is_padding=True))
            continue
        locations = rows[index][:full_length]
        contiguous = all(value == locations[0] + offset for offset, value in enumerate(locations))
        plans.append(
            PrefillPlan(
                packed[count + index],
                full_length - prefix,
                prefix,
                None if contiguous else torch.tensor(locations, device=req_to_tokens.device, dtype=torch.int64),
                (locations[0], locations[0] + full_length) if contiguous else None,
            )
        )
    return plans


def _gather_kv(key, value, indices):
    """Gather token rows once when K and V are adjacent halves of one cache."""
    rows, heads, dim = key.shape
    if (
        value.shape == key.shape
        and value.dtype == key.dtype
        and value.device == key.device
        and key.stride() == value.stride() == (2 * heads * dim, dim, 1)
        and value.storage_offset() == key.storage_offset() + heads * dim
        and key.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    ):
        # Keep the current layer's storage offset. The two slices cover each row exactly.
        packed = key.as_strided((rows, 2 * heads, dim), key.stride())
        return packed.index_select(0, indices).chunk(2, dim=1)
    return key.index_select(0, indices), value.index_select(0, indices)


def paged_prefill_sdpa(query, key, value, output, plans, *, flash=None):
    """Apply global causal positions, including cached prefixes and paged KV."""
    query_heads, kv_heads = query.shape[1], key.shape[1]
    if query_heads % kv_heads:
        raise ValueError("Query head count must be divisible by KV head count")
    for plan in plans:
        start, length, prefix = plan.query_start, plan.query_length, plan.prefix_length
        if plan.is_padding:
            # Reserved graph padding has no output request or reusable KV slots.
            output[start : start + length].zero_()
            continue
        if plan.kv_slice is not None:
            lo, hi = plan.kv_slice
            current_key, current_value = key[lo:hi], value[lo:hi]
        elif flash is not None:
            current_key, current_value = _gather_kv(key, value, plan.kv_indices)
        else:
            current_key = key.index_select(0, plan.kv_indices)
            current_value = value.index_select(0, plan.kv_indices)
        if flash is not None:
            # Native BSHD uses bottom-right causal alignment for a cached prefix.
            flash(
                query[start : start + length].unsqueeze(0),
                current_key.unsqueeze(0),
                current_value.unsqueeze(0),
                output[start : start + length].unsqueeze(0),
                None,
                None,
                None,
                None,
                length,
                prefix + length,
                query.shape[-1] ** -0.5,
                True,
            )
            continue
        current_key = current_key.transpose(0, 1).unsqueeze(0)
        current_value = current_value.transpose(0, 1).unsqueeze(0)
        if query_heads != kv_heads:
            groups = query_heads // kv_heads
            current_key = current_key.repeat_interleave(groups, dim=1)
            current_value = current_value.repeat_interleave(groups, dim=1)
        current_query = query[start : start + length].transpose(0, 1).unsqueeze(0)
        if prefix:
            shape = (1, query_heads, prefix + length, query.shape[2])
            if plan.padded_query is None or plan.padded_query.shape != shape:
                plan.padded_query = query.new_zeros(shape)
            plan.padded_query[:, :, prefix:].copy_(current_query)
            current_query = plan.padded_query
        result = F.scaled_dot_product_attention(current_query, current_key, current_value, is_causal=True)
        output[start : start + length].copy_(result[0, :, prefix:].transpose(0, 1))


@register_att_backend(name="sdpa", category="standard", platforms=("mlu",), validate_name="triton")
class MluSdpaAttBackend(TritonAttBackend):
    def create_att_prefill_state(self, infer_state):
        return MluSdpaPrefillState(backend=self, infer_state=infer_state)


@dataclass
class MluSdpaPrefillState(TritonPrefillAttState):
    # SDPA preserves query layout. Its paged plan requires host reads, so only
    # execute attention in the replay callback, never in a shape-probing graph.
    output_matches_query = True

    def _nomarl_prefill_att(self, q, k, v, att_control, alloc_func=torch.empty):
        # Host metadata reads cannot be captured. Keep graph and windowed paths
        # on the existing Triton implementation.
        if self.infer_state.is_cuda_graph or att_control.use_sliding_window:
            return super()._nomarl_prefill_att(q, k, v, att_control, alloc_func)
        state = self.infer_state
        flash = None
        if (
            os.getenv("LIGHTLLM_MLU_SHORT_MHA") == "1"
            and q.device.type == "mlu"
            and q.dtype == k.dtype == v.dtype == torch.float16
            and q.shape[1:] == k.shape[1:] == v.shape[1:] == (32, 128)
            and state.max_kv_seq_len <= 1024
        ):
            import torch_mlu_ops

            flash = getattr(torch_mlu_ops, "flash_attention", None)
        plans = getattr(state, "_mlu_sdpa_prefill_plan", None)
        if plans is None:
            plans = build_prefill_plan(
                state.b_req_idx,
                state.b_q_start_loc,
                state.b_seq_len,
                state.b_ready_cache_len,
                state.req_manager.req_to_token_indexs,
                hold_id=state.req_manager.HOLD_REQUEST_ID if flash is not None else None,
            )
            state._mlu_sdpa_prefill_plan = plans
        output = alloc_func(q.shape, q.dtype, device=q.device)
        paged_prefill_sdpa(q, k, v, output, plans, flash=flash)
        return output

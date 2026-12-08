import dataclasses
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton

from lightllm.common.attention_state.bounded_att import FP8E8M0SlidingWindowState
from lightllm.common.attention_state.full_att.compressed_att.compressed_att_state import CompressedAttentionState

from ..base_att import AttControl, BaseAttBackend, BaseDecodeAttState, BasePrefillAttState

if TYPE_CHECKING:
    from flash_mla.flash_mla_interface import FlashMLASchedMeta
    from lightllm.common.basemodel.infer_struct import InferStateInfo


def _flashmla():
    import flash_mla

    return flash_mla


def _stream_is_capturing() -> bool:
    from lightllm.platform import get_backend

    if get_backend().graph.is_capturing():
        return True
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# get_mla_metadata launches one block with dynamic shared memory
# sizeof(int) * (batch * 5 + 1). This MUSA device rejects that launch once the
# request passes ~192KB, which is batch 9830. The scheduled decode kernel also
# keeps a float workspace of about (batch + splits) * heads * dim. 4096 keeps
# that workspace under the memory left after decode-graph capture.
_MUSA_METADATA_MAX_BATCH = 4096


def _batch_slice(tensor: Optional[torch.Tensor], start: int, end: int) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    return tensor[start:end]


def _gather_model1_tokens(k_cache: torch.Tensor, indices: torch.Tensor):
    """Copy each referenced page into a fixed-shape cache.

    Graph capture cannot record ``unique`` (the page count depends on the
    data). One page per index keeps the copy size fixed and leaves the page
    size unchanged, so FlashMLA keeps the same index width as the eager path.
    """

    page = k_cache.shape[1]
    flat = indices.reshape(-1)
    valid = flat >= 0
    last = k_cache.shape[0] * page - 1
    safe = flat.clamp(0, last)
    page_ids = torch.div(safe, page, rounding_mode="floor")
    offs = torch.remainder(safe, page)
    # 整页拷出，页大小保持不变。压成 1 会让 FlashMLA 换一套索引。
    selected = k_cache.index_select(0, page_ids.to(dtype=torch.long))
    n = selected.shape[0]
    positions = torch.arange(n, device=selected.device, dtype=torch.int32) * page
    positions = positions + offs.to(dtype=torch.int32)
    positions = positions.masked_fill(~valid, -1)
    return selected, positions.view_as(indices)


def _compact_model1_cache(k_cache: torch.Tensor, indices: Optional[torch.Tensor]):
    """Copy referenced pages into a small cache.

    The int64-index FlashMLA kernel does not compile on this MUSA backend.
    A cache whose storage exceeds signed int32 selects that kernel, so keep
    each launch on the pages this batch actually reads.
    """

    from lightllm.utils.device_utils import is_musa
    from mate.sparse_mla.tilelang.sparse_mla_index_type import needs_index_type_promotion

    # CUDA 的 int64 FlashMLA 能编过，超 int32 时原样把 cache 交进去。
    if not is_musa() or indices is None or not needs_index_type_promotion(k_cache):
        return k_cache, indices
    if _stream_is_capturing():
        return _gather_model1_tokens(k_cache, indices)
    page = k_cache.shape[1]
    flat = indices.detach().reshape(-1)
    valid = flat >= 0
    if not bool(valid.any()):
        return k_cache[:1].contiguous(), indices
    pages = torch.unique(flat[valid] // page)
    compact = k_cache.index_select(0, pages).contiguous()
    remapped = torch.searchsorted(pages, torch.div(flat, page, rounding_mode="floor").clamp_min(0))
    new_flat = torch.where(valid, remapped * page + torch.remainder(flat, page), flat)
    return compact, new_flat.to(dtype=torch.int32).view_as(indices)


def _merge_sparse_outputs(out_a, lse_a, out_b, lse_b, attn_sink: Optional[torch.Tensor]) -> torch.Tensor:
    """Join two sink-free FlashMLA results, then apply the attention sink once.

    The fused extra-KV kernel does not compile on this MUSA backend
    (``group-empty-commit`` / ``ldlms``). SWA and compressed KV are the same
    584-byte layout, so each runs through the kernel that does compile.
    """

    # A full fp32 copy of an 8192-token FlashMLA output is 1 GiB per side.
    # Write the mix back into out_a in tiles so the prefill check still fits
    # after the decode graphs have taken the remaining device memory.
    sink = None if attn_sink is None else attn_sink.view(1, -1)
    tile = 512
    for start in range(0, out_a.shape[0], tile):
        end = min(start + tile, out_a.shape[0])
        values_a = out_a[start:end, 0].float()
        values_b = out_b[start:end, 0].float()
        score_a = lse_a[start:end, :, 0]
        score_b = lse_b[start:end, :, 0]
        mixed_max = torch.maximum(score_a, score_b)
        if sink is not None:
            mixed_max = torch.maximum(mixed_max, sink)
        weight_a = torch.exp(score_a - mixed_max)
        weight_b = torch.exp(score_b - mixed_max)
        mixed = values_a * weight_a[:, :, None] + values_b * weight_b[:, :, None]
        denom = weight_a + weight_b
        if sink is not None:
            denom = denom + torch.exp(sink - mixed_max)
        mixed = torch.where(denom[:, :, None] > 0, mixed / denom[:, :, None].clamp_min(1e-20), 0.0)
        out_a[start:end, 0] = mixed.to(dtype=out_a.dtype)
    return out_a[:, 0]


class DeepseekV4FlashMlaFp8SparseAttBackend(BaseAttBackend):
    """FlashMLA layouts and operator workspace; forward states own sparse metadata."""

    def __init__(self, model):
        super().__init__(model=model)

        self.tp_q_head_num = model.config["num_attention_heads"] // model.tp_world_size_
        # Sparse FlashMLA uses 64-head tiles; TP can leave fewer local Q heads.
        self.padded_q_head_num = ((self.tp_q_head_num + 63) // 64) * 64
        manager = model.att_state_manager
        role = model.att_state_role
        (swa_state,) = (
            state
            for state in manager.get_bounded_attention_states(role)
            if isinstance(state, FP8E8M0SlidingWindowState)
        )
        self.swa_config = swa_state.config
        self.compressed_configs = {
            state.config.compress_ratio: state.config
            for state in manager.get_full_attention_states(role)
            if isinstance(state, CompressedAttentionState)
        }
        self.layer_compress_ratios = dict.fromkeys(self.swa_config.logical_layer_ids, 0)
        for ratio, config in self.compressed_configs.items():
            for layer_group in config.logical_layer_groups:
                self.layer_compress_ratios.update(dict.fromkeys(layer_group, ratio))
        self.compress_ratios = tuple(dict.fromkeys(self.layer_compress_ratios.values()))

    @classmethod
    def get_swa_prefill_workspace(cls, model, swa_config):
        """由 backend 复用计算临时区；模型在 KV 容量评估前调用，以计入实际显存占用。"""

        page_token_num = swa_config.page_token_size
        max_forward_tokens = max(model.batch_max_tokens, model.max_req_num) + 2 * model.tp_world_size_
        capacity = (
            triton.cdiv(
                max_forward_tokens + model.max_req_num * (swa_config.window_size + 2 * page_token_num), page_token_num
            )
            * page_token_num
        )
        if model.args.run_mode == "decode":
            # D 节点初始化仍会对 HOLD 请求执行一次 prefill；只保留末尾的 HOLD 页，
            # 不为普通请求预留长 prefill 临时区，实际请求的前缀由 P 节点传入。
            capacity = 0
        regions = 1 + int(model.args.enable_prefill_microbatch_overlap)
        # 每个 microbatch 使用独立临时区；最后一页留给 HOLD 请求。
        token_num = regions * capacity + page_token_num
        # 物理行宽由 SWA 原子配置给出，backend 仅决定 workspace 的 token 容量。
        slot_bytes = swa_config.get_packed_kv_bytes(page_token_num) // page_token_num
        layer_count = len(swa_config.logical_layer_ids)
        buffer = cls.get_gpu_workspace_buffer(
            key_name=f"deepseek_v4_swa_prefill_{model.att_state_role}",
            workspace_size=layer_count * token_num * slot_bytes,
            dtype=torch.uint8,
        )
        return buffer.view(layer_count, token_num, slot_bytes), capacity

    def get_att_input_params(self, infer_state, logical_layer_id: int):
        state = infer_state.swa_state
        swa_buffer = state.get_layer_view(logical_layer_id=logical_layer_id)
        config = state.config
        swa = swa_buffer.view(-1, config.get_packed_kv_bytes(config.page_token_size))
        ratio = self.layer_compress_ratios[logical_layer_id]
        compressed_kv = infer_state.get_compressed_kv_view(logical_layer_id=logical_layer_id).kv if ratio else None
        if infer_state.is_prefill:
            swa = infer_state.prefill_att_state.swa_buffer[config.logical_layer_ids.index(logical_layer_id)].view(
                -1,
                config.get_packed_kv_bytes(config.page_token_size),
            )
        return swa, compressed_kv

    def _flashmla_att(
        self,
        q: torch.Tensor,
        packed_kv: Tuple[torch.Tensor, Optional[torch.Tensor]],
        nsa_dict: dict,
        sched_meta: "FlashMLASchedMeta",
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Attend to SWA plus optional compressed KV and return all padded Q heads."""
        swa_packed, compressed_packed = packed_kv
        # 原子配置提供计算视图；backend 不再计算编码字节数或解释压缩块布局。
        compressed_cache = None
        if compressed_packed is not None:
            config = self.compressed_configs[nsa_dict["compress_ratio"]]
            compressed_cache = config.get_attention_view(packed_kv=compressed_packed)
        swa_cache = self.swa_config.get_attention_view(packed_kv=swa_packed)
        q = q.unsqueeze(1)
        shared = dict(
            block_table=None,
            cache_seqlens=None,
            head_dim_v=nsa_dict["head_dim_v"],
            num_splits=None,
            softmax_scale=nsa_dict["softmax_scale"],
            causal=False,
            is_fp8_kvcache=True,
        )
        indices = nsa_dict["swa_indices"]
        lengths = nsa_dict["swa_lengths"]
        extra_indices = nsa_dict.get("extra_indices")
        extra_lengths = nsa_dict.get("extra_lengths")
        attn_sink = nsa_dict["attn_sink"]
        use_split_extra = compressed_cache is not None

        def attend(q_part, index_part, length_part, meta, k_cache, sink):
            k_cache, index_part = _compact_model1_cache(k_cache, index_part)
            return _flashmla().flash_mla_with_kvcache(
                q=q_part,
                k_cache=k_cache,
                tile_scheduler_metadata=meta,
                indices=index_part,
                topk_length=length_part,
                attn_sink=sink,
                extra_k_cache=None,
                extra_indices_in_kvcache=None,
                extra_topk_length=None,
                **shared,
            )

        def attend_range(start, end, meta):
            q_part = q[start:end]
            swa_out, swa_lse = attend(
                q_part,
                _batch_slice(indices, start, end),
                _batch_slice(lengths, start, end),
                meta,
                swa_cache,
                None if use_split_extra else attn_sink,
            )
            if not use_split_extra:
                return swa_out[:, 0]
            extra_meta, _ = _flashmla().get_mla_metadata()
            extra_out, extra_lse = attend(
                q_part,
                _batch_slice(extra_indices, start, end),
                _batch_slice(extra_lengths, start, end),
                extra_meta,
                compressed_cache,
                None,
            )
            return _merge_sparse_outputs(swa_out, swa_lse, extra_out, extra_lse, attn_sink)

        batch = q.shape[0]
        if batch <= _MUSA_METADATA_MAX_BATCH:
            result = attend_range(0, batch, sched_meta)
        else:
            parts = []
            for start in range(0, batch, _MUSA_METADATA_MAX_BATCH):
                end = min(start + _MUSA_METADATA_MAX_BATCH, batch)
                chunk_meta, _ = _flashmla().get_mla_metadata()
                parts.append(attend_range(start, end, chunk_meta))
            result = torch.cat(parts, dim=0)
        del out
        return result

    def create_att_prefill_state(self, infer_state: "InferStateInfo") -> "_PrefillAttState":
        return _PrefillAttState(backend=self)

    def create_att_decode_state(self, infer_state: "InferStateInfo") -> "_DecodeAttState":
        return _DecodeAttState(backend=self)


@dataclasses.dataclass
class _PrefillAttState(BasePrefillAttState):
    sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None

    def prepare_swa_workspace(self, infer_state):
        from lightllm.models.deepseek_v4.triton_kernel.swa_cache import prepare_swa_prefill_workspace

        swa_state = infer_state.swa_state
        self.swa_buffer, capacity = self.backend.get_swa_prefill_workspace(self.backend.model, swa_state.config)
        self.HOLD_SWA_SLOT = self.swa_buffer.shape[1] - swa_state.config.page_token_size
        self.prefill_token_ranges = torch.zeros(
            (swa_state.request_capacity, 2), dtype=torch.int32, device=self.swa_buffer.device
        )
        self.swa_prefill_workspace_offsets = torch.full(
            (swa_state.request_capacity,), -1, dtype=torch.int32, device=self.swa_buffer.device
        )
        prepare_swa_prefill_workspace(
            swa_state=swa_state,
            prefill_state=self,
            b_req_idx=infer_state.b_req_idx,
            b_ready_cache_len=infer_state.b_ready_cache_len,
            b_seq_len=infer_state.b_seq_len,
            workspace_base=infer_state.microbatch_index * capacity,
        )

    def init_state(self):
        self.sched_meta_by_ratio = {ratio: _flashmla().get_mla_metadata()[0] for ratio in self.backend.compress_ratios}

    def prefill_att(
        self,
        q: torch.Tensor,
        k: Tuple[torch.Tensor, Optional[torch.Tensor]],
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
        *,
        out: torch.Tensor = None,
    ) -> torch.Tensor:
        nsa_dict = att_control.nsa_prefill_dict
        if out is None:
            out = alloc_func((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)

        padded_out = self.backend._flashmla_att(
            q,
            k,
            nsa_dict,
            self.sched_meta_by_ratio[nsa_dict["compress_ratio"]],
            out=out,
        )
        return padded_out[:, : self.backend.tp_q_head_num]


@dataclasses.dataclass
class _DecodeAttState(BaseDecodeAttState):
    sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None
    capture_sched_meta_by_ratio: dict[int, "FlashMLASchedMeta"] | None = None

    def init_state(self):
        self.sched_meta_by_ratio = {ratio: _flashmla().get_mla_metadata()[0] for ratio in self.backend.compress_ratios}
        # Keep capture metadata untouched by warmup so its GPU planning kernels enter the graph.
        self.capture_sched_meta_by_ratio = {
            ratio: _flashmla().get_mla_metadata()[0] for ratio in self.backend.compress_ratios
        }

    def decode_att(
        self,
        q: torch.Tensor,
        k: Tuple[torch.Tensor, Optional[torch.Tensor]],
        v: torch.Tensor,
        att_control: AttControl = AttControl(),
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        nsa_dict = att_control.nsa_decode_dict
        sched_meta_by_ratio = (
            self.capture_sched_meta_by_ratio
            if _stream_is_capturing()
            else self.sched_meta_by_ratio
        )
        out = alloc_func((q.shape[0], q.shape[1], nsa_dict["head_dim_v"]), dtype=q.dtype, device=q.device)
        padded_out = self.backend._flashmla_att(
            q,
            k,
            nsa_dict,
            sched_meta_by_ratio[nsa_dict["compress_ratio"]],
            out=out,
        )
        return padded_out[:, : self.backend.tp_q_head_num]


DSV4_NSA_BACKENDS = {
    "fp8kv_dsa": {
        "flashmla_sparse": "nsa.dsv4_fp8_flashmla_sparse:DeepseekV4FlashMlaFp8SparseAttBackend",
    }
}

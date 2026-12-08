from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.registry import ModelRegistry
from lightllm.models.deepseek_v4.layer_weights.pre_and_post_layer_weight import (
    DeepseekV4PreAndPostLayerWeight,
)
from lightllm.models.deepseek_v4.layer_weights.transformer_layer_weight import (
    DeepseekV4TransformerLayerWeight,
)
from lightllm.models.deepseek_v4.layer_infer.pre_layer_infer import (
    DeepseekV4PreLayerInfer,
)
from lightllm.models.deepseek_v4.layer_infer.post_layer_infer import (
    DeepseekV4PostLayerInfer,
)
from lightllm.models.deepseek_v4.layer_infer.transformer_layer_infer import (
    DeepseekV4TransformerLayerInfer,
)
from lightllm.common.basemodel.attention.nsa.dsv4_fp8_flashmla_sparse import (
    DeepseekV4FlashMlaFp8SparseAttBackend,
)
from lightllm.common.basemodel.hidden_collector import LayerHiddenCollector
from lightllm.common.basemodel.triton_kernel.mhc import hc_contract, hc_post
from lightllm.models.deepseek_v4.infer_struct import DeepseekV4InferStateInfo
from lightllm.models.deepseek_v4.workspace import DeepseekV4Workspace
from lightllm.models.llama.yarn_rotary_utils import (
    find_correction_range,
    linear_ramp_mask,
)
from lightllm.utils.envs_utils import get_env_start_args, get_page_size, get_redundancy_expert_num
from lightllm.utils.log_utils import init_logger
from lightllm.distributed.communication_op import dist_group_manager

if TYPE_CHECKING:
    from easydict import EasyDict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.common.attention_state.full_att.base_state import FullAttentionState
    from lightllm.common.attention_state.bounded_att.base_state import BoundedAttentionState

logger = init_logger(__name__)


class _PlaceholderAllocator:
    def __init__(self, size):
        self.size = size
        self.page_size = 1

    def alloc(self, need_size):
        raise RuntimeError("DeepSeek-V4 attention storage is not initialized")

    def free(self, free_index):
        return

    def free_all(self):
        return


class _PrefillWorkspaceOwner:
    """Expose another attention role to the shared SWA prefill workspace allocator."""

    def __init__(self, model, role: str):
        self.att_state_role = role
        self.batch_max_tokens = model.batch_max_tokens
        self.max_req_num = model.max_req_num
        self.tp_world_size_ = model.tp_world_size_
        self.args = model.args


class _AttentionAllocatorMemManager:
    """Expose the shared full-attention allocator through the existing mem_manager calls.

    Graph warmup allocates a decode batch that is smaller than one KV page. Those
    calls are rounded up to a page, and free_all returns the pages afterwards.
    """

    def __init__(self, allocator):
        self.allocator = allocator
        self.size = allocator.size
        self.HOLD_TOKEN_MEMINDEX = allocator.size

    def alloc(self, need_size):
        page = self.allocator.page_size
        aligned = ((int(need_size) + page - 1) // page) * page
        tokens = self.allocator.alloc(aligned)
        if aligned == int(need_size):
            return tokens
        return tokens[: int(need_size)]

    def free(self, free_index):
        count = len(free_index)
        page = self.allocator.page_size
        if count == 0 or count % page == 0:
            self.allocator.free(free_index)
            return
        if isinstance(free_index, torch.Tensor):
            first = int(free_index.detach().flatten()[0].item())
        else:
            first = int(free_index[0])
        page_start = first - first % page
        pages = (count + page - 1) // page
        self.allocator.free(torch.arange(page_start, page_start + pages * page, dtype=torch.int32))

    def free_all(self):
        self.allocator.free_all()


class DeepseekV4LayerHiddenCollector(LayerHiddenCollector):
    """Materialize deferred mHC streams before collecting draft-model features."""

    def _load_layer_ids(self):
        layer_ids = self.model.config.get("dspark_target_layer_ids")
        if layer_ids is None:
            return super()._load_layer_ids()
        layer_ids = frozenset(map(int, layer_ids))
        assert layer_ids and all(0 <= layer < self.layer_num for layer in layer_ids)
        return layer_ids

    def add(self, layer_index: int, hidden):
        if layer_index not in self.layer_ids:
            return
        hc_mult = self.model.config["hc_mult"]
        if isinstance(hidden, tuple):
            hidden = hc_post(*hidden, streams=hc_mult)
        super().add(layer_index=layer_index, hidden=hc_contract(hidden, hc_mult))


@ModelRegistry("deepseek_v4")
class DeepseekV4TpPartModel(LlamaTpPartModel):
    is_hybrid_att_model = True
    has_vision = False

    pre_and_post_weight_class = DeepseekV4PreAndPostLayerWeight
    transformer_weight_class = DeepseekV4TransformerLayerWeight

    pre_layer_infer_class = DeepseekV4PreLayerInfer
    post_layer_infer_class = DeepseekV4PostLayerInfer
    transformer_layer_infer_class = DeepseekV4TransformerLayerInfer

    infer_state_class = DeepseekV4InferStateInfo

    @classmethod
    def normalize_model_config(cls, model_config):
        from lightllm.common.build_utils import repair_config

        config = model_config.get("thinker_config", model_config)
        config = config.get("llm_config", config)
        config = config.get("text_config", config).copy()
        repair_config(config, same_names=["num_attention_heads", "n_head"])
        repair_config(config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(config, same_names=["num_hidden_layers", "n_layer"])
        return config

    def _init_config(self):
        import json
        import os

        with open(os.path.join(self.weight_dir_, "config.json"), "r") as json_file:
            raw = json.load(json_file)
        self.config = type(self).normalize_model_config(raw)
        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size

    @property
    def att_state_role(self) -> str:
        from lightllm.common.attention_state.utils import MAX_DRAFT_MODELS

        if not self.is_mtp_draft_model:
            return "main"
        draft_index = len(self.mtp_previous_draft_models)
        assert draft_index < MAX_DRAFT_MODELS, "at most 36 draft models are supported"
        return f"draft{draft_index}"

    def _init_mem_manager(self):
        # Real KV lives in AttentionStateManager. Keep a stand-in until weights are loaded
        # and the remaining device memory can be measured.
        self.mem_manager = _AttentionAllocatorMemManager(_PlaceholderAllocator(self.max_seq_length))

    def _verify_params(self):
        assert self.load_way == "HF", "only support HF format weights"
        assert self.config["num_attention_heads"] % self.tp_world_size_ == 0
        assert self.config["o_groups"] % self.tp_world_size_ == 0
        assert self.config["index_n_heads"] % self.tp_world_size_ == 0
        if self.args.enable_dp_prefill_balance:
            raise ValueError(
                "DeepSeek-V4 does not support --enable_dp_prefill_balance: KV slots remain in request order"
            )
        if self.args.enable_ep_moe:
            if self.args.enable_tpsp_mix_mode and self.tp_world_size_ > 1:
                raise ValueError("DeepSeek-V4 EP with TP-SP is not supported: FFN and mHC token layouts differ")
            if get_redundancy_expert_num():
                raise ValueError("DeepSeek-V4 preselected MoE routing does not yet support redundant experts")
        return

    @classmethod
    def create_full_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        tp_rank: int = 0,
        tp_world_size: int = 1,
    ) -> list[FullAttentionState]:
        """分别创建 C4/C128 定义；逻辑索引保留原始 token 域，不提前分配存储。"""
        from lightllm.common.attention_state.full_att.compressed_att.create_compressed_att_state import (
            create_compressed_att_state,
        )
        from .config import create_attention_config

        assert args.llm_kv_type in ("None", "fp8kv_dsa"), f"unsupported V4 KV encoding: {args.llm_kv_type}"
        config = create_attention_config(
            model_config=model_config,
            model_logical_layer_ids=model_logical_layer_ids,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
        )
        states = []
        for ratio in (4, 128):
            if ratio not in config.compress_ratios:
                continue
            states.append(
                create_compressed_att_state(
                    config=config.create_compressed_config(compress_ratio=ratio),
                    page_size=args.page_size,
                    device="meta",
                )
            )
        return states

    @classmethod
    def create_bounded_att_states(
        cls,
        model_config: dict[str, object],
        args: StartArgs | EasyDict,
        model_logical_layer_ids: tuple[int, ...],
        request_capacity: int = 1,
        tp_rank: int = 0,
        tp_world_size: int = 1,
        device: str = "meta",
    ) -> list[BoundedAttentionState]:
        """创建本模型的 SWA/compressor 请求运行态，大小页容量由管理器后续确定。"""
        from lightllm.common.attention_state.bounded_att import (
            WindowCompressorStateConfig,
            create_window_compressor_state,
            create_sliding_window_state,
        )
        from .config import create_attention_config, create_swa_config

        config = create_attention_config(
            model_config=model_config,
            model_logical_layer_ids=model_logical_layer_ids,
            tp_rank=tp_rank,
            tp_world_size=tp_world_size,
        )
        states = [
            create_sliding_window_state(
                config=create_swa_config(model_config, model_logical_layer_ids, tp_rank, tp_world_size),
                request_capacity=request_capacity,
                mtp_step=args.mtp_step,
                device=device,
            )
        ]
        # 模型决定窗口组合：CSA 使用 W8/S4，HCA 使用 W128/S128；State 本身不识别 C4/C128。
        for ratio, window_size in ((4, 8), (128, 128)):
            layers = tuple(
                layer
                for layer, compress_ratio in zip(model_logical_layer_ids, config.compress_ratios)
                if compress_ratio == ratio
            )
            if not layers:
                continue
            targets = (
                (("kv", config.head_dim), ("indexer", config.indexer_head_dim))
                if ratio == 4
                else (("kv", config.head_dim),)
            )
            for target, head_dim in targets:
                states.append(
                    create_window_compressor_state(
                        config=WindowCompressorStateConfig(
                            logical_layer_ids=layers,
                            window_size=window_size,
                            compress_stride=ratio,
                            candidate_dim=head_dim * (2 if window_size > ratio else 1),
                            target=target,
                            tp_rank=tp_rank,
                            tp_world_size=tp_world_size,
                        ),
                        request_capacity=request_capacity,
                        mtp_step=args.mtp_step,
                        device=device,
                    )
                )
        return states

    def prepare_attention_states(self) -> None:
        from .config import create_swa_config

        super().prepare_attention_states()
        swa_config = create_swa_config(
            self.config,
            tuple(layer.layer_num_ for layer in self.layers_infer),
            self.tp_rank_,
            self.tp_world_size_,
        )
        # 在统一容量规划前预留长 prefill 的 SWA 临时区，避免 KV 分配挤占计算所需空间。
        DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(self, swa_config)

    def _init_quant(self):
        if not self.is_mtp_draft_model:
            return super()._init_quant()
        from lightllm.common.quantization import Quantcfg

        # 权重量化按 checkpoint 层号查询；draft 的资源层数仍只描述自身。
        config = dict(self.config, n_layer=len(self.config["compress_ratios"]))
        self.quant_cfg = Quantcfg(config, self.quant_type, self.quant_cfg_path, self.expert_dtype)

    def _dspark_draft_layer_ids(self) -> tuple[int, ...]:
        start = self.config["num_hidden_layers"]
        ratios = self.config["compress_ratios"]
        assert start < len(ratios), "DSpark draft layers are missing from compress_ratios"
        return tuple(range(start, len(ratios)))

    def _register_dspark_draft_states(self) -> None:
        """Register the draft SWA on the main manager before the shared KV pool is sized."""
        if self.args.mtp_mode != "dspark":
            return
        logical_layer_ids = self._dspark_draft_layer_ids()
        full_states = self.create_full_att_states(
            model_config=self.config,
            args=self.args,
            model_logical_layer_ids=logical_layer_ids,
            tp_rank=self.tp_rank_,
            tp_world_size=self.tp_world_size_,
        )
        bounded_states = self.create_bounded_att_states(
            model_config=self.config,
            args=self.args,
            model_logical_layer_ids=logical_layer_ids,
            request_capacity=self.max_req_num + 1,
            tp_rank=self.tp_rank_,
            tp_world_size=self.tp_world_size_,
            device=self.target_device,
        )
        assert bounded_states, "DSpark draft has no sliding-window state"
        for state in (*full_states, *bounded_states):
            self.att_state_manager.register_state("draft0", state)

    def _reserve_dspark_draft_workspace(self) -> None:
        if self.args.mtp_mode != "dspark":
            return
        from .config import create_swa_config

        swa_config = create_swa_config(
            self.config,
            self._dspark_draft_layer_ids(),
            self.tp_rank_,
            self.tp_world_size_,
        )
        DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(
            _PrefillWorkspaceOwner(self, "draft0"),
            swa_config,
        )

    def _attach_dspark_main_storage(self) -> None:
        assert self.args.mtp_mode == "dspark", "DeepSeek-V4 draft attention storage only supports DSpark"
        manager = self.main_model.att_state_manager
        allocator = manager.full_att_allocator
        assert allocator is not None, "DSpark draft SWA must be registered before the draft model is built"
        self.att_state_manager = manager
        self.mem_manager = self.main_model.mem_manager
        self.req_manager.mem_manager = self.mem_manager
        self.max_total_token_num = allocator.size

    def _init_attention_storage(self):
        from lightllm.common.attention_state import AttentionStateManager
        from lightllm.utils.dist_utils import get_current_rank_in_dp
        from .config import create_swa_config

        self.tp_rank_ = get_current_rank_in_dp()
        if not getattr(self.args, "page_size", None):
            self.args.page_size = get_page_size()
        if self.is_mtp_draft_model:
            self._attach_dspark_main_storage()
            return
        if getattr(self, "att_state_manager", None) is None:
            self.att_state_manager = AttentionStateManager(request_capacity=self.max_req_num + 1)
        if self.att_state_manager.full_att_allocator is not None:
            return

        logical_layer_ids = tuple(layer.layer_num_ for layer in self.layers_infer)
        full_states = self.create_full_att_states(
            model_config=self.config,
            args=self.args,
            model_logical_layer_ids=logical_layer_ids,
            tp_rank=self.tp_rank_,
            tp_world_size=self.tp_world_size_,
        )
        bounded_states = self.create_bounded_att_states(
            model_config=self.config,
            args=self.args,
            model_logical_layer_ids=logical_layer_ids,
            request_capacity=self.max_req_num + 1,
            tp_rank=self.tp_rank_,
            tp_world_size=self.tp_world_size_,
            device=self.target_device,
        )
        for state in (*full_states, *bounded_states):
            self.att_state_manager.register_state(self.att_state_role, state)
        self._register_dspark_draft_states()
        self.att_state_manager.finish_state_registration()
        swa_config = create_swa_config(
            self.config,
            logical_layer_ids,
            self.tp_rank_,
            self.tp_world_size_,
        )
        DeepseekV4FlashMlaFp8SparseAttBackend.get_swa_prefill_workspace(self, swa_config)
        self._reserve_dspark_draft_workspace()
        self.att_state_manager.initialize_storage(
            args=self.args,
            token_capacity=None if self.max_total_token_num == self.max_seq_length else self.max_total_token_num,
            mem_fraction=self.mem_fraction,
            device=self.target_device,
        )
        allocator = self.att_state_manager.full_att_allocator
        self.mem_manager = _AttentionAllocatorMemManager(allocator)
        self.req_manager.mem_manager = self.mem_manager
        self.max_total_token_num = allocator.size
        logger.info(
            f"DeepSeek-V4 attention capacity {allocator.size} tokens, page {allocator.page_size}"
        )

    def _init_att_backend(self):
        args = get_env_start_args()
        if args.llm_kv_type == "None":
            args.llm_kv_type = "fp8kv_dsa"
        # TODO: 支持其他 kv type
        if args.llm_kv_type != "fp8kv_dsa":
            raise RuntimeError("DeepSeek-V4 requires llm_kv_type=fp8kv_dsa for packed FlashMLA sparse attention")
        self._init_attention_storage()
        # The installed flash_mla package is the MUSA operator sglang calls for this model.
        backend_cls = DeepseekV4FlashMlaFp8SparseAttBackend
        self.prefill_att_backend = backend_cls(model=self)
        self.decode_att_backend = backend_cls(model=self)

        tp_q_head_num = self.prefill_att_backend.tp_q_head_num
        padded_q_head_num = self.prefill_att_backend.padded_q_head_num
        if not self.is_mtp_draft_model:
            # Drafts share this buffer after the main model has captured its CUDA graphs.
            self.dsv4_workspace.init_flashmla_prefill_q(
                tp_q_head_num=tp_q_head_num,
                padded_q_head_num=padded_q_head_num,
                head_dim=self.config["head_dim"],
                dtype=self.data_type,
            )
        for layer_infer in self.layers_infer:
            layer_infer.flashmla_q_head_num_ = padded_q_head_num
        return

    def _init_custom(self):
        self._init_to_get_rotary()
        self.dsv4_workspace = DeepseekV4Workspace(self)
        self.dsv4_workspace.init_c128_compress_scratch(self)
        if self.run_mode != "decode" and 4 in self.config["compress_ratios"]:
            self.dsv4_workspace.init_c4_prefill_aux(self)
        dist_group_manager.new_deepep_group(
            n_routed_experts=self.config["n_routed_experts"],
            hidden_size=self.config["hidden_size"],
            expert_quant_method_names=dist_group_manager.get_moe_quant_methods(self.trans_layers_weight),
            num_experts_per_tok=self.config["num_experts_per_tok"],
            moe_intermediate_size=self.config["moe_intermediate_size"],
        )
        return

    def _init_hidden_collector(self):
        if not self.is_mtp_draft_model and self.mtp_manager.args.mtp_mode == "dspark":
            self.hidden_collector_prototype = DeepseekV4LayerHiddenCollector(self)
        else:
            super()._init_hidden_collector()
            if isinstance(self.hidden_collector_prototype, LayerHiddenCollector):
                self.hidden_collector_prototype = DeepseekV4LayerHiddenCollector(self)

    def _init_cudagraph(self):
        if self.args.run_mode == "prefill":
            self.graph = None
        else:
            super()._init_cudagraph()
        # Capture leaves the caching allocator fragmented. Release it before the
        # long prefill check, which needs a contiguous FlashMLA workspace.
        self.platform_backend.runtime.empty_cache()

    def _init_prefill_cuda_graph(self):
        if self.args.run_mode == "decode":
            self.prefill_graph = None
        else:
            super()._init_prefill_cuda_graph()

    def _autotune_warmup(self):
        if self.args.run_mode != "decode":
            super()._autotune_warmup()

    def _check_max_len_infer(self):
        if self.args.run_mode != "decode":
            super()._check_max_len_infer()

    def _init_to_get_rotary(self):
        # Interleaved (GPT-J) rope. Build complex64 freqs_cis tables (_freqs_cis_*) following the
        # gemma4 two-variant convention; the fused CUDA Q/K kernels consume them directly, while
        # _cos_cached_*/_sin_cached_* are .real/.imag views of the same storage for the inverse
        # rope and compressor paths.
        # Pure sliding-window layers use unscaled rope_theta. Compressed layers use
        # compress_rope_theta with YaRN for both local SWA and compressed attention.
        # Kept fp32 for accuracy (the apply upcasts anyway).
        cfg = self.config
        rs = cfg.get("rope_scaling", {}) or {}
        dim = cfg["qk_rope_head_dim"]
        # The rope tables MUST span every absolute position any request can produce (the served
        # max_req_total_len / max_position_embeddings, up to 1M). Capping them shorter makes
        # init_some_extra_state's index_select(cos/sin, position_ids) read OOB past the table at
        # contexts beyond the cap (device-side assert / crash). ~268MB total at 1M, fp32x32 x4 views.
        max_seq = max(self.max_seq_length, cfg["max_position_embeddings"])
        freq_exponents = torch.arange(0, dim, 2, dtype=torch.float32, device=self.target_device) / dim
        positions = torch.arange(max_seq, dtype=torch.float32, device=self.target_device)

        rope_type = rs.get("rope_type", rs.get("type", "default"))
        orig_max = rs.get("original_max_position_embeddings", 0)

        def build_inv_freq(base):
            freqs = 1.0 / (base ** freq_exponents)
            if rope_type == "yarn" and orig_max > 0:
                beta_fast = rs.get("beta_fast", 32)
                beta_slow = rs.get("beta_slow", 1)
                factor = rs.get("factor", 1)
                if factor is None:
                    factor = cfg["max_position_embeddings"] / orig_max
                low, high = find_correction_range(beta_fast, beta_slow, dim, base, orig_max)
                smooth = 1 - linear_ramp_mask(low, high, dim // 2).to(device=self.target_device)
                freqs = freqs / factor * (1 - smooth) + freqs * smooth
            return freqs

        sliding_freqs = 1.0 / (cfg["rope_theta"] ** freq_exponents)
        f = torch.outer(positions, sliding_freqs)  # [max_seq, dim//2]
        self._freqs_cis_sliding = torch.complex(f.cos(), f.sin())

        compress_freqs = build_inv_freq(cfg["compress_rope_theta"])
        f = torch.outer(positions, compress_freqs)  # [max_seq, dim//2]
        self._freqs_cis_compress = torch.complex(f.cos(), f.sin())
        self._cos_cached_sliding = self._freqs_cis_sliding.real
        self._sin_cached_sliding = self._freqs_cis_sliding.imag
        self._cos_cached_compress = self._freqs_cis_compress.real
        self._sin_cached_compress = self._freqs_cis_compress.imag
        # Each layer uses exactly one rope variant; wire its table once here (layers are already
        # built: _init_infer_layer runs before _init_custom) instead of relaying via infer_state.
        # The compressor needs the full compress tables (entry rope positions != token positions).
        for layer in self.layers_infer:
            layer.freqs_cis = self._freqs_cis_compress if layer.compress_ratio else self._freqs_cis_sliding
            layer.cos_compress_table = self._cos_cached_compress
            layer.sin_compress_table = self._sin_cached_compress
            # the indexer-Q fused kernel (compress rope) needs the complex compress freqs table.
            layer.index_infer.freqs_cis = self._freqs_cis_compress
        return


@ModelRegistry(
    "deepseek_v4",
    is_multimodal=True,
    condition=lambda cfg: cfg.get("vision_n_layers", 0) > 0,
)
class DeepseekV4VisionTpPartModel(DeepseekV4TpPartModel):
    has_vision = True

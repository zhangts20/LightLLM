"""Fused MoE forward for weights produced by ``w4a8-musa``.

The GEMM is SGLang's MUSA W4A8 kernel. Top-k ids are the local expert ids used by
tensor-parallel loading (every expert is on this rank). Expert-parallel dispatch
is not handled here.
"""

import torch
from typing import Optional

from lightllm.common.quantization.quantize_method import WeightPack
from lightllm.utils.device_utils import is_musa
from .base_impl import FuseMoeBaseImpl


class FuseMoeMusaW4A8(FuseMoeBaseImpl):
    def create_workspace(self):
        return None

    def _kernel_args(self, w13: WeightPack, w2: WeightPack):
        if getattr(self, "_kernel_args_cache", None) is not None:
            return self._kernel_args_cache
        w1 = w13.weight
        hidden = w2.weight.shape[1]
        intermediate = w2.weight.shape[2] * 2
        num_experts = w1.shape[0]
        device = w1.device
        if w1.shape[1] != 2 * intermediate or w1.shape[2] * 2 != hidden:
            raise RuntimeError(
                f"w4a8-musa weight layout mismatch w13={tuple(w1.shape)} w2={tuple(w2.weight.shape)}"
            )
        args = (
            torch.full((num_experts, 3), hidden, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), hidden, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), 2 * intermediate, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), intermediate, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), intermediate, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), hidden, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), 2 * intermediate, device=device, dtype=torch.int64),
            torch.full((num_experts, 3), hidden, device=device, dtype=torch.int64),
            torch.empty(num_experts + 1, dtype=torch.int32, device=device),
            torch.empty((num_experts, 3), dtype=torch.int32, device=device),
            torch.empty((num_experts, 3), dtype=torch.int32, device=device),
        )
        self._kernel_args_cache = args
        return args

    def _fused_experts(
        self,
        input_tensor: torch.Tensor,
        w13: WeightPack,
        w2: WeightPack,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_prefill: bool = False,
        limit: float = 10.0,
        alpha: float = 1.0,
        clamp_up_add_one: bool = False,
    ) -> torch.Tensor:
        del is_prefill
        if limit != 10.0 or alpha != 1.0 or clamp_up_add_one:
            raise NotImplementedError(
                "w4a8-musa uses the MUSA kernel's SwiGLU (limit 10, alpha 1); "
                f"got limit={limit} alpha={alpha} clamp_up_add_one={clamp_up_add_one}"
            )
        from sglang.srt.layers.moe.musa_w4a8_moe import musa_w4a8_moe

        # Router weights already include routed_scaling_factor.
        kernel_args = self._kernel_args(w13, w2)
        # MUSA masked GEMM visits every local expert at tile M=128. Copy one
        # weight row per selected slot when that set is at most half the table.
        # The slot count depends only on the token count, so a CUDA graph can
        # replay it. Bit-exact against the full table, and faster through 192
        # slots; past that the copy costs more than it saves.
        if is_musa():
            num_tokens = input_tensor.shape[0]
            topk = topk_ids.shape[1]
            slots = num_tokens * topk
            if 0 < num_tokens <= 128 and slots <= w13.weight.shape[0] // 2:
                from .musa_w4a8_small import slot_masked_forward

                flat_ids = topk_ids.contiguous().view(slots).to(dtype=torch.int64)
                local_ids = torch.arange(slots, device=input_tensor.device, dtype=torch.int32).view(
                    num_tokens, topk
                )
                return slot_masked_forward(
                    input_tensor,
                    w13.weight.index_select(0, flat_ids),
                    w2.weight.index_select(0, flat_ids),
                    w13.weight_scale.index_select(0, flat_ids),
                    w2.weight_scale.index_select(0, flat_ids),
                    topk_weights,
                    local_ids,
                )
        # Dynamic per-tensor FP8 scale. The full-table kernel refuses to
        # compute this while a graph is capturing because that path syncs.
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        a1_scale = (
            input_tensor.float().abs().amax().reshape(1).clamp(min=1e-4) / fp8_max
        ).to(torch.bfloat16)
        return musa_w4a8_moe(
            input_tensor,
            w13.weight,
            w2.weight,
            w13.weight_scale,
            w2.weight_scale,
            topk_weights,
            topk_ids,
            *kernel_args,
            a1_scale=a1_scale,
            routed_scaling_factor=1.0,
        )

    def __call__(
        self,
        input_tensor: torch.Tensor,
        router_logits: torch.Tensor,
        w13: WeightPack,
        w2: WeightPack,
        correction_bias: Optional[torch.Tensor],
        scoring_func: str,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool,
        topk_group: int,
        num_expert_group: int,
        is_prefill: Optional[bool] = None,
        moe_capture_callback=None,
        per_expert_scale: Optional[torch.Tensor] = None,
        shared_expert_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("w4a8-musa is entered from experts_with_topk with the router already applied")

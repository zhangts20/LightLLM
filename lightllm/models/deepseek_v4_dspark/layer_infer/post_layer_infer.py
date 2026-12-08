import torch

from lightllm.common.basemodel.triton_kernel.mhc import hc_head, hc_post
from lightllm.distributed.communication_op import all_gather_into_tensor
from lightllm.models.deepseek_v4_dspark.layer_weights.pre_and_post_layer_weight import (
    DeepseekV4DSparkPreAndPostLayerWeight,
)
from lightllm.models.qwen3_dspark.layer_infer.post_layer_infer import (
    Qwen3DSparkPostLayerInfer,
)


class DeepseekV4DSparkPostLayerInfer(Qwen3DSparkPostLayerInfer):
    """Collapse mHC streams, then run the shared head plus DSpark Markov/confidence heads."""

    @torch.no_grad()
    def predict_confidence_logits(
        self,
        block_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        sampled_tokens: torch.Tensor,
        layer_weight: DeepseekV4DSparkPreAndPostLayerWeight,
    ):
        prev_token_ids = torch.cat(
            [anchor_token_ids.view(-1, 1), sampled_tokens[:, :-1]],
            dim=1,
        )
        prev_embeddings = self._markov_prev_embeddings(prev_token_ids, layer_weight)
        features = torch.cat([block_hidden, prev_embeddings.to(dtype=block_hidden.dtype)], dim=-1)
        logits = layer_weight.confidence_head_weight_.mm(features.flatten(0, -2).float())
        return logits.view(features.shape[:-1])

    def _mix_hc_streams(self, input_embdings, layer_weight):
        cfg = layer_weight.network_config_
        if isinstance(input_embdings, tuple):
            input_embdings = hc_post(*input_embdings, streams=cfg["hc_mult"])
        out = self.alloc_tensor(
            (input_embdings.shape[0], cfg["hidden_size"]), dtype=input_embdings.dtype, device=input_embdings.device
        )
        return hc_head(
            x=input_embdings,
            fn=layer_weight.hc_head_fn_.weight,
            scale=layer_weight.hc_head_scale_.weight,
            base=layer_weight.hc_head_base_.weight,
            streams=cfg["hc_mult"],
            rms_eps=cfg["rms_norm_eps"],
            hc_eps=cfg.get("hc_eps", 1e-6),
            out=out,
        )

    def _sample_markov(
        self,
        local_logits: torch.Tensor,
        block_hidden: torch.Tensor,
        infer_state,
        anchor_token_ids: torch.Tensor,
        layer_weight: DeepseekV4DSparkPreAndPostLayerWeight,
    ) -> torch.Tensor:
        num_reqs = anchor_token_ids.shape[0]
        local_start = layer_weight.markov_w2_weight_.tp_vocab_start_id
        prev_token_ids = anchor_token_ids
        state = None
        sampled_tokens = []
        req_rows = torch.arange(num_reqs, dtype=torch.long, device=local_logits.device)
        for step_idx in range(self.block_size_):
            prev_embeddings = self._markov_prev_embeddings(prev_token_ids, layer_weight)
            state, markov_latent = self._markov_step_latent(
                prev_embeddings=prev_embeddings,
                hidden_states=block_hidden[:, step_idx, :],
                state=state,
                layer_weight=layer_weight,
            )
            markov_w2 = layer_weight.markov_w2_weight_.weight
            local_markov_bias = torch.mm(markov_latent.to(dtype=markov_w2.dtype), markov_w2.t())
            local_base_logits = local_logits[:, step_idx :: self.block_size_].permute(1, 0).float()
            local_scores = local_base_logits + local_markov_bias
            local_max_values, local_max_indexes = torch.max(local_scores, dim=-1)
            local_token_ids = local_max_indexes + local_start

            if self.tp_world_size_ == 1:
                next_token_ids = local_token_ids
            else:
                local_winners = torch.stack(
                    [local_max_values, local_token_ids.to(dtype=torch.float32)],
                    dim=-1,
                ).contiguous()
                gathered_winners = self.alloc_tensor(
                    (self.tp_world_size_ * num_reqs, 2),
                    dtype=torch.float32,
                    device=local_logits.device,
                )
                all_gather_into_tensor(
                    gathered_winners,
                    local_winners,
                    group=infer_state.dist_group,
                    async_op=False,
                )
                gathered_winners = gathered_winners.view(self.tp_world_size_, num_reqs, 2)
                # 分数列 stride 为 2，MUSA 的 argmax 会选错卡，先拷成连续内存。
                winning_ranks = torch.argmax(gathered_winners[:, :, 0].contiguous(), dim=0)
                next_token_ids = gathered_winners[winning_ranks, req_rows, 1].long()

            sampled_tokens.append(next_token_ids)
            prev_token_ids = next_token_ids

        return torch.stack(sampled_tokens, dim=1)

    def token_forward(
        self,
        input_embdings: torch.Tensor,
        infer_state,
        layer_weight: DeepseekV4DSparkPreAndPostLayerWeight,
    ):
        if infer_state.is_prefill:
            return input_embdings.new_empty((0,))

        collapsed = self._mix_hc_streams(input_embdings, layer_weight)
        last_input, token_num = self._slice_get_last_input(collapsed, infer_state)
        num_reqs = token_num // self.block_size_
        block_hidden = last_input.reshape(num_reqs, self.block_size_, -1)
        anchor_token_ids = infer_state.input_ids.reshape(num_reqs, self.block_size_)[:, 0]

        normed_input = self._norm(last_input, infer_state, layer_weight)
        lm_head_input = normed_input.permute(1, 0).reshape(-1, token_num)
        local_logits = layer_weight.lm_head_weight_(input=lm_head_input, alloc_func=self.alloc_tensor)
        sampled_tokens = self._sample_markov(
            local_logits,
            block_hidden=block_hidden,
            infer_state=infer_state,
            anchor_token_ids=anchor_token_ids,
            layer_weight=layer_weight,
        )
        confidence_logits = self.predict_confidence_logits(
            block_hidden,
            anchor_token_ids=anchor_token_ids,
            sampled_tokens=sampled_tokens,
            layer_weight=layer_weight,
        )
        infer_state.hidden_collector.add_mtp_outputs(
            draft_token_ids=sampled_tokens.reshape(-1),
            confidence_logits=confidence_logits,
        )
        # The proposer consumes token ids directly; keep only the row dimension for graph unpadding.
        return local_logits.new_empty((token_num, 1))

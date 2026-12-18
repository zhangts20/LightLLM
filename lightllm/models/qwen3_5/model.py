import os
import json

import torch

from lightllm.common.basemodel.hidden_collector import HiddenCollector
from lightllm.models.registry import ModelRegistry
from lightllm.models.qwen3next.model import Qwen3NextTpPartModel
from lightllm.models.qwen3_5.layer_weights.transformer_layer_weight import (
    Qwen35TransformerLayerWeight,
)
from lightllm.models.qwen3_vl.model import QWen3VLTokenizer
from lightllm.models.qwen3_vl.layer_infer.pre_layer_infer import (
    Qwen3VLMultimodalPreLayerInfer,
)
from lightllm.models.qwen3_5.layer_weights.pre_and_post_layer_weight import (
    Qwen35PreAndPostLayerWeight,
)
from lightllm.models.qwen3_5.layer_infer.transformer_layer_infer import (
    Qwen35TransformerLayerInfer,
)
from lightllm.models.qwen3_5.infer_struct import Qwen35InferStateInfo
from lightllm.common.build_utils import repair_config
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


class QWen3_5Tokenizer(QWen3VLTokenizer):
    """
    Tokenizer for Qwen3.5 multimodal model.

    Inherits all multimodal tokenization logic from Qwen3VL,
    including image and video token handling.
    """

    def __init__(self, tokenizer=None, image_processor=None, **kwargs):
        super().__init__(tokenizer, image_processor, **kwargs)


@ModelRegistry(["qwen3_5"], is_multimodal=True)
class Qwen3_5TpPartModel(Qwen3NextTpPartModel):
    """
    Qwen3.5 Multimodal Model (Dense Variant)

    This model combines:
    - Hybrid attention from Qwen3Next (Gated Delta Networks + Full Attention)
    - Multimodal capabilities from Qwen3VL (image/video processing)
    - Dense MLP layers (non-MoE)

    Architecture:
        - Every Nth layer uses full attention (config: full_attention_interval)
        - Other layers use linear attention (Gated Delta Networks)
        - Vision encoder processes images/videos before text model
        - Multimodal embeddings merged with text embeddings
    """

    transformer_weight_class = Qwen35TransformerLayerWeight
    pre_and_post_weight_class = Qwen35PreAndPostLayerWeight

    pre_layer_infer_class = Qwen3VLMultimodalPreLayerInfer
    transformer_layer_infer_class = Qwen35TransformerLayerInfer

    infer_state_class = Qwen35InferStateInfo
    local_logits_rows = ()

    def _init_some_value(self):
        super()._init_some_value()
        self._enable_cross_layer_fusion = (
            self.layers_num > 1
            and self.transformer_layer_infer_class is Qwen35TransformerLayerInfer
            and all(layer._enable_maca_norm_fusion for layer in self.layers_infer)
        )

    def _init_custom(self):
        super()._init_custom()
        args = self.args
        tp = self.tp_world_size_
        if (
            type(self) is Qwen3_5TpPartModel
            and self.platform_backend.name == "maca"
            and tp > 1
            and args.mtp_mode == "eagle_with_att"
            and not args.mtp_dynamic_verify
            and not args.enable_rl
            and args.sampling_backend == "maca_triton"
        ):
            # 词表需均分，候选 ID 用 FP32 无损传输。
            vocab = self.pre_post_weight.lm_head_weight_.vocab_size
            if vocab <= 2**24 and vocab % tp == 0:
                # 每个请求占 mtp_step + 1 行，只对能按 TP 均分的验证行做分片。
                max_rows = self.max_req_num * (args.mtp_step + 1)
                self.local_logits_rows = range(tp, max_rows + 1, tp)

    def _decode_output(self, last_input_embs, infer_state):
        # 捕图时按补齐后的行数选择输出布局。
        if last_input_embs.shape[0] not in self.local_logits_rows or last_input_embs.dtype != torch.bfloat16:
            return super()._decode_output(last_input_embs, infer_state)

        comm = infer_state.dist_group.pynccl_reduce
        if comm is None or not comm.nccl.has_mccl_all_to_all:
            return super()._decode_output(last_input_embs, infer_state)

        from lightllm.common.basemodel.maca_vocab import MacaVocabOutput

        hidden = self.post_infer._norm(last_input_embs, infer_state, self.pre_post_weight)
        local = self.pre_post_weight.lm_head_weight_(input=hidden.t(), alloc_func=self.post_infer.alloc_tensor)
        infer_state.hidden_collector.add_final_hidden(last_input_embs)
        collector = infer_state.hidden_collector.finish_output(infer_state=infer_state)
        return MacaVocabOutput(logits=local.t(), mtp_collector=collector, comm=comm)

    def _decode(self, model_input):
        output = super()._decode(model_input)
        if not self.local_logits_rows or model_input.return_local_logits:
            return output
        from lightllm.common.basemodel.maca_vocab import MacaVocabOutput

        if isinstance(output, MacaVocabOutput):
            return output.gather()
        return output

    def _decode_layers(self, input_embs, infer_state):
        # 收集中间层时，每层都要先完成残差相加。
        if (
            not self._enable_cross_layer_fusion
            or getattr(type(infer_state.hidden_collector), "add", None) is not HiddenCollector.add
            or not Qwen35TransformerLayerInfer._can_fuse_maca_norm_input(input_embs)
        ):
            return super()._decode_layers(input_embs, infer_state)

        # FFN 残差留到下一层归一化时合并，末层直接加回。
        pending = []
        for i in range(self.layers_num):
            layer = self.layers_infer[i]
            pending.append(layer._maca_decode_delta(input_embs, infer_state, self.trans_layers_weight[i], pending))
        input_embs.add_(pending.pop().view_as(input_embs))
        return input_embs

    def _init_config(self):
        config_path = os.path.join(self.weight_dir_, "config.json")

        with open(config_path, "r") as json_file:
            all_config = json.load(json_file)

            self.config = all_config["text_config"]
            self.vision_config = all_config.get("vision_config", None)

            if self.vision_config is None:
                logger.warning("No vision_config found in checkpoint. " "Multimodal features may not work correctly.")

        repair_config(self.config, same_names=["num_attention_heads", "n_head"])
        repair_config(self.config, same_names=["hidden_size", "n_embd", "n_embed"])
        repair_config(self.config, same_names=["num_hidden_layers", "n_layer"])

        rope_parameters = self.config.get("rope_parameters")
        if isinstance(rope_parameters, dict):
            if "rope_theta" in rope_parameters and "rope_theta" not in self.config:
                self.config["rope_theta"] = rope_parameters["rope_theta"]
            if "partial_rotary_factor" in rope_parameters and "partial_rotary_factor" not in self.config:
                self.config["partial_rotary_factor"] = rope_parameters["partial_rotary_factor"]
            if "rope_scaling" not in self.config:
                self.config["rope_scaling"] = rope_parameters

        # MoE routing parameters - set defaults for Qwen3.5 compatibility
        if "norm_topk_prob" not in self.config:
            self.config["norm_topk_prob"] = True

        if self.finetune_config:
            self.config["vocab_size"] = self.finetune_config.vocab_size
        self.num_kv_heads = max(self.config["num_key_value_heads"] // self.tp_world_size_, 1)

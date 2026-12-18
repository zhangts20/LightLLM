import os
import torch
import torch.distributed as dist
from ..transformer_layer_infer import TransformerLayerInfer
from ...infer_struct import InferStateInfo
from lightllm.distributed import all_reduce
from typing import Tuple
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor


class TransformerLayerInferTpl(TransformerLayerInfer):
    """ """

    def __init__(self, layer_num, network_config):
        super().__init__(layer_num, network_config)
        # need to set by subclass
        self.eps_ = 1e-5
        self.tp_q_head_num_ = -1
        self.tp_k_head_num_ = -1
        self.tp_v_head_num_ = -1
        self.tp_o_head_num_ = -1
        self.head_dim_ = -1
        self.embed_dim_ = -1
        return

    def _att_norm(self, input, infer_state: InferStateInfo, layer_weight) -> torch.Tensor:
        raise Exception("need to impl")

    def _ffn_norm(self, input, infer_state: InferStateInfo, layer_weight) -> torch.Tensor:
        raise Exception("need to impl")

    def _get_qkv(self, input, infer_state: InferStateInfo, layer_weight) -> Tuple[torch.Tensor, torch.Tensor]:
        raise Exception("need to impl")

    def _post_cache_kv(self, cache_kv, infer_state: InferStateInfo, layer_weight):
        mem_manager = infer_state.mem_manager
        mem_manager.operator.copy_kv_to_mem_manager(
            layer_index=self.layer_num_,
            mem_index=infer_state.mem_index,
            kv=cache_kv,
        )
        return

    def _context_attention_kernel(self, q, kv, infer_state: InferStateInfo, layer_weight, out=None) -> torch.Tensor:
        raise Exception("need to impl")

    def _token_attention_kernel(self, q, infer_state: InferStateInfo, layer_weight, out=None) -> torch.Tensor:
        raise Exception("need to impl")

    def _get_o(self, input, infer_state: InferStateInfo, layer_weight) -> torch.Tensor:
        raise Exception("need to impl")

    def _ffn(self, input, infer_state: InferStateInfo, layer_weight) -> torch.Tensor:
        raise Exception("need to impl")

    def context_attention_forward(self, input_embdings, infer_state: InferStateInfo, layer_weight):
        q, cache_kv = self._get_qkv(input_embdings, infer_state, layer_weight)
        self._post_cache_kv(cache_kv, infer_state, layer_weight)
        o = self._context_attention_wrapper_run(
            q=q, cache_kv=cache_kv, infer_state=infer_state, layer_weight=layer_weight
        )
        q = None
        o = self._get_o(o, infer_state, layer_weight)

        return o

    def _add_and_ffn_norm(self, hidden, delta, infer_state: InferStateInfo, layer_weight):
        hidden.add_(delta.view(-1, self.embed_dim_))
        return self._ffn_norm(hidden, infer_state, layer_weight)

    def context_forward(self, input_embdings, infer_state: InferStateInfo, layer_weight):
        input1 = self._att_norm(input_embdings, infer_state, layer_weight)
        o = self.context_attention_forward(input1, infer_state, layer_weight)
        input1 = self._add_and_ffn_norm(input_embdings, o, infer_state, layer_weight)
        o = None

        ffn_out = self._ffn(input1, infer_state, layer_weight)
        input1 = None

        input_embdings.add_(ffn_out.view(-1, self.embed_dim_))
        return input_embdings

    def token_attention_forward(self, input_embdings, infer_state: InferStateInfo, layer_weight):
        return self._token_attention_from_qkv(
            *self._get_qkv(input_embdings, infer_state, layer_weight), infer_state, layer_weight
        )

    def _token_attention_from_qkv(self, q, cache_kv, infer_state, layer_weight):
        self._post_cache_kv(cache_kv, infer_state, layer_weight)
        o = self._token_attention_kernel(q, infer_state, layer_weight)
        q = None
        o = self._get_o(o, infer_state, layer_weight)

        return o

    def token_forward(self, input_embdings, infer_state: InferStateInfo, layer_weight):
        input1 = self._att_norm(input_embdings, infer_state, layer_weight)
        o = self.token_attention_forward(input1, infer_state, layer_weight)
        input1 = self._add_and_ffn_norm(input_embdings, o, infer_state, layer_weight)
        o = None

        ffn_out = self._ffn(input1, infer_state, layer_weight)

        input_embdings.add_(ffn_out.view(-1, self.embed_dim_))
        return input_embdings

    def _context_attention_wrapper_run(
        self, q: torch.Tensor, cache_kv: torch.Tensor, infer_state: InferStateInfo, layer_weight
    ) -> torch.Tensor:
        if self.platform_backend.graph.is_capturing():
            q = q.contiguous()
            # cache_kv is None for layers that own no K/V slot (e.g. gemma4
            # KV-shared layers, which read K/V from a prior layer's cache and
            # ignore this arg in _context_attention_kernel). Skip the
            # graph-input plumbing for it instead of crashing on None.
            cache_kv = cache_kv.contiguous() if cache_kv is not None else None
            _q = tensor_to_no_ref_tensor(q)
            _cache_kv = tensor_to_no_ref_tensor(cache_kv) if cache_kv is not None else None
            pre_capture_graph = infer_state.prefill_cuda_graph_get_current_capture_graph()
            pre_capture_graph.__exit__(None, None, None)

            def get_o_shape_dtype_device():
                # 在一个新的 graph 中尝试运行，并不是为了捕获图，是为了尝试得到 o 的形状等信息
                # empty_cache 必须等这张临时图结束。沐曦在 capture 未结束时调用会断言失败。
                with self.platform_backend.graph.graph(graph_obj=self.platform_backend.graph.create_graph()):
                    __o = self._context_attention_kernel(_q, _cache_kv, infer_state, layer_weight)
                    o_shape = __o.shape
                    o_dtype = __o.dtype
                    o_device = __o.device
                    del __o

                import gc

                gc.collect()
                self.platform_backend.runtime.empty_cache()
                return o_shape, o_dtype, o_device

            if getattr(infer_state.prefill_att_state, "output_matches_query", False):
                o_shape, o_dtype, o_device = q.shape, q.dtype, q.device
            else:
                o_shape, o_dtype, o_device = get_o_shape_dtype_device()
            infer_state.prefill_cuda_graph_create_graph_obj()
            infer_state.prefill_cuda_graph_get_current_capture_graph().__enter__()
            o = torch.empty(o_shape, dtype=o_dtype, device=o_device)
            _o = tensor_to_no_ref_tensor(o)

            def att_func(new_infer_state: InferStateInfo):
                tmp_o = self._context_attention_kernel(_q, _cache_kv, new_infer_state, layer_weight)
                assert tmp_o.shape == _o.shape
                _o.copy_(tmp_o)
                return

            infer_state.prefill_cuda_graph_add_cpu_runnning_func(func=att_func, after_graph=pre_capture_graph)
        else:
            o = self._context_attention_kernel(q, cache_kv, infer_state, layer_weight)

        return o

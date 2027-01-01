from types import SimpleNamespace

import pytest
import torch

from lightllm.server.router.model_infer.mode_backend import generic_post_process as post
from lightllm.server.router.model_infer.mode_backend.base_backend import ModeBackend


def request(**kwargs):
    params = dict(
        top_k=1,
        temperature=1.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        min_new_tokens=1,
        exponential_decay_length_penalty=SimpleNamespace(to_tuple=lambda: (0, 1.0)),
    )
    params.update(kwargs)
    return SimpleNamespace(
        sampling_param=SimpleNamespace(shm_param=SimpleNamespace(**params), invalid_token_ids=[]),
        get_cur_total_len=lambda: 8,
        shm_req=SimpleNamespace(input_len=8),
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("temperature", 0.5),
        ("repetition_penalty", 1.2),
        ("top_k", 2),
        ("min_new_tokens", 2),
        ("frequency_penalty", 0.5),
        ("presence_penalty", 0.5),
        ("exponential_decay_length_penalty", SimpleNamespace(to_tuple=lambda: (0, 1.1))),
    ],
)
def test_mixed_sampling_requests(key, value):
    assert not post._plain_greedy([request(), request(**{key: value})])


def test_greedy_logprobs_and_masks(monkeypatch):
    req = request()
    runtime = SimpleNamespace(fast_greedy=True)
    monkeypatch.setattr(post, "g_infer_context", SimpleNamespace(platform_backend=SimpleNamespace(runtime=runtime)))
    logits = torch.tensor([[0.5, 0.75, -0.3]])
    ids, scores = post.sample(logits, [req])
    assert ids.tolist() == [1]
    torch.testing.assert_close(scores, torch.log(logits.softmax(-1)[:, 1]))
    req.sampling_param.invalid_token_ids = [1]
    assert not post._plain_greedy([req])


def test_maca_runtime_preserves_native_sampling(monkeypatch):
    from lightllm.platform.base import registry
    from lightllm.platform.base.sampling.registry import sampling_registry
    from lightllm.platform.runtime.maca import MacaRuntime
    from lightllm.platform.sampling import maca

    spec = registry.get_platform_spec("maca")
    monkeypatch.setattr(registry, "build_ops", lambda name: None)
    monkeypatch.setattr(registry, "build_sampling", lambda name: None)
    assert isinstance(spec.backend_cls().runtime, MacaRuntime)
    sampler = sampling_registry.resolve(
        "top_p_top_k_sample", sampling_backend="maca_triton", fallback_chain=spec.sampling_fallback
    )
    assert sampler is maca.top_p_top_k_sample
    assert "cuda_like" in spec.sampling_fallback


def test_maca_eagle_topk_preserves_mask_with_fast_greedy_enabled(monkeypatch):
    from unittest.mock import Mock

    req = request(top_k=2)
    req.maca_topk, req.cur_output_len, req.generator = (2, 0.9), 0, None
    args = SimpleNamespace(
        sampling_backend="maca_triton", mtp_mode="eagle_with_att", mtp_step=3, mtp_dynamic_verify=False
    )
    sampler = Mock()
    backend = SimpleNamespace(runtime=SimpleNamespace(fast_greedy=True), sampling=sampler)
    monkeypatch.setattr(post, "g_infer_context", SimpleNamespace(args=args, platform_backend=backend))
    monkeypatch.setattr(post, "is_maca", lambda: True)
    logits = torch.zeros(256, 3)
    post.sample(logits, [req] * 256, post_penalty_mask_func=lambda x: x[:, 0].fill_(-torch.inf))
    kwargs = sampler.top_p_top_k_sample.call_args.kwargs
    assert kwargs["max_top_k"] == 2
    assert torch.all(kwargs["probs"][:, 0] == 0)
    req.generator = torch.Generator()
    assert post._maca_uniform_topk([req] * 256, 3) is None


@pytest.mark.parametrize("name,warps", [("mlu", 1), ("maca", 4), ("cuda", 8)])
def test_paged_prefill_warps(monkeypatch, name, warps):
    from unittest.mock import MagicMock
    from lightllm.common.basemodel.triton_kernel.att.prefill_att import context_flashattention_nopad as prefill

    kernel = MagicMock()
    monkeypatch.setattr(prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(prefill, "get_backend", lambda: SimpleNamespace(name=name))
    monkeypatch.setattr(prefill, "is_maca", lambda: name == "maca")
    monkeypatch.setattr(prefill, "is_tesla", lambda: False)
    q = torch.empty(1, 1, 128)
    idx = torch.zeros(1, dtype=torch.int32)
    prefill.context_attention_fwd(q, q, q, q, idx, idx, idx + 1, idx, 1, idx.view(1, 1))
    assert kernel.__getitem__.return_value.call_args.kwargs["num_warps"] == warps


@pytest.mark.parametrize(
    "hint,confirmed,expected", [(False, True, []), (True, False, ["lock"]), (True, True, ["lock", "read"])]
)
def test_single_rank_hint(hint, confirmed, expected):
    calls = []
    buf = SimpleNamespace(may_be_ready=lambda: hint, is_ready=lambda: calls.append("lock") or confirmed)
    backend = SimpleNamespace(
        local_request_poll=True,
        node_world_size=1,
        is_pd_mode=False,
        shm_reqs_io_buffer=buf,
        _read_reqs_buffer_and_init_reqs=lambda: calls.append("read"),
    )
    ModeBackend._try_read_new_reqs_normal(backend)
    assert calls == expected


@pytest.mark.parametrize("prefill", [False, True])
def test_graph_refresh_skips_aliases_before_runtime_copy(prefill):
    from unittest.mock import Mock
    from lightllm.common.basemodel.infer_struct import InferStateInfo

    runtime = Mock()
    state = object.__new__(InferStateInfo)
    state.platform_backend = SimpleNamespace(runtime=runtime)
    state.b_seq_len = torch.zeros(2)
    state.b_kv_seq_len = state.b_seq_len
    state.b_q_start_loc = torch.zeros(2)
    state.b_kv_start_loc = torch.zeros(2)
    source = SimpleNamespace(
        b_seq_len=torch.ones(2),
        b_kv_seq_len=torch.ones(2),
        b_q_start_loc=torch.ones(2),
        b_kv_start_loc=torch.ones(2),
    )
    state._copy_graph_tensors(source, prefill=prefill)
    runtime.copy_tensors.assert_called_once()
    destinations, sources = runtime.copy_tensors.call_args.args
    offset = "b_kv_start_loc" if prefill else "b_q_start_loc"
    assert len(destinations) == len(sources) == 2
    assert destinations[0] is state.b_seq_len and sources[0] is source.b_seq_len
    assert destinations[1] is getattr(state, offset) and sources[1] is getattr(source, offset)


def test_mtp_dispatch_uses_hidden_when_token_columns_are_absent(monkeypatch):
    from unittest.mock import Mock
    from lightllm.common.basemodel.triton_kernel import select_mtp_rows
    from lightllm.server.router.model_infer.mtp_speculative import row_ops

    hidden = torch.ones(3, 4)
    runtime = SimpleNamespace(is_device_tensor=lambda value: value is hidden)
    monkeypatch.setattr(row_ops, "get_backend", lambda: SimpleNamespace(runtime=runtime))
    kernel = Mock()
    monkeypatch.setattr(select_mtp_rows, "select_accepted_tail_rows", kernel)
    result = row_ops.select_accepted_tail_rows(
        torch.tensor([0]), torch.tensor([2]), input_ids=None, b_mtp_index=None, hidden=hidden
    )
    assert result is kernel.return_value
    assert kernel.call_args.kwargs["input_ids"] is None


def test_vision_graph_shape_key_and_fallback(monkeypatch):
    from lightllm.models.minicpmv4_6 import visual
    from lightllm.common.basemodel.attention_vit.sdpa.fp import SdpaVitAttBackend

    class Replay:
        def __init__(self, forward, pixels, *, constants):
            self.run = forward

    monkeypatch.setattr(visual, "VisionGraphRunner", Replay)
    monkeypatch.setattr(visual, "get_vit_attn_backend", lambda: SdpaVitAttBackend._vit_att_fwd)
    monkeypatch.setenv("LIGHTLLM_VIT_MLUGRAPH_CACHE", "2")
    cfg = dict(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        patch_size=2,
        image_size=16,
        insert_layer_id=0,
    )
    model = visual.MiniCPMV4_6VisionModel({"data_type": "float32"}, cfg, 8).eval()
    pixels = torch.randn(1, 3, 2, 64)
    for shape in ([[4, 8]], [[8, 4]], [[4, 8]]):
        sizes = torch.tensor(shape)
        hidden, out_sizes = model.vision_tower(pixels, sizes)
        expected = model.merger(hidden, out_sizes)
        torch.testing.assert_close(model._graph_forward(pixels, sizes), expected)
        pixels = torch.randn_like(pixels)
    assert len(model._vit_runners) == 2
    assert model._graph_forward(pixels, torch.tensor([[4, 4], [4, 4]])) is None


def test_mlu_shape_probe_defers_attention_until_replay(monkeypatch):
    from lightllm.common.basemodel.attention.mlu.sdpa import MluSdpaPrefillState
    from lightllm.common.basemodel.layer_infer.template import transformer_layer_infer_template as layer

    monkeypatch.setattr(layer, "tensor_to_no_ref_tensor", lambda tensor: tensor)
    callbacks = []
    context = SimpleNamespace(__enter__=lambda: None, __exit__=lambda *args: None)
    state = SimpleNamespace(
        prefill_att_state=MluSdpaPrefillState(),
        prefill_cuda_graph_get_current_capture_graph=lambda: context,
        prefill_cuda_graph_create_graph_obj=lambda: None,
        prefill_cuda_graph_add_cpu_runnning_func=lambda func, after_graph: callbacks.append(func),
    )
    calls = []
    model = SimpleNamespace(
        platform_backend=SimpleNamespace(graph=SimpleNamespace(is_capturing=lambda: True)),
        _context_attention_kernel=lambda q, kv, current, weight: calls.append(current) or q + 1,
    )
    query = torch.randn(4, 8)
    output = layer.TransformerLayerInferTpl._context_attention_wrapper_run(model, query, None, state, None)
    assert calls == [] and len(callbacks) == 1
    new_state = object()
    callbacks[0](new_state)
    assert calls == [new_state]
    torch.testing.assert_close(output, query + 1)


def test_mlu_launch_key_guards(monkeypatch):
    from lightllm.common.triton_utils import mlu_launch

    class Tensor:
        dtype = torch.float32
        device = SimpleNamespace(type="mlu", index=0)

        def __init__(self, address):
            self.data_ptr = lambda: address

    monkeypatch.setattr(
        mlu_launch, "torch", SimpleNamespace(Tensor=Tensor, mlu=SimpleNamespace(current_device=lambda: 0))
    )
    fn = SimpleNamespace(
        params=[SimpleNamespace(name=n, is_constexpr=False, annotation_type="", is_const=False) for n in ["x", "n"]],
        arg_names=["x", "n"],
    )

    def key(ptr, size=8, warps=1):
        return mlu_launch._signature(fn, (Tensor(ptr), size), {"num_warps": warps})[0]

    assert key(32) == key(48)
    assert key(32) != key(36)
    assert key(32) != key(32, size=9)
    assert key(32) != key(32, warps=2)
    fn.pre_run_hooks = [object()]
    assert mlu_launch._signature(fn, (Tensor(32), 8), {}) is None


@pytest.mark.parametrize("explicit_stream", [True, False])
def test_flashinfer_decode_plan_stream_abi(monkeypatch, explicit_stream):
    import sys
    from lightllm.common.basemodel.attention.flashinfer import utils

    decode = SimpleNamespace(_get_range_buf=lambda n, device: torch.arange(n, dtype=torch.int32, device=device))
    if explicit_stream:
        decode.get_cuda_stream = lambda device: 42
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(decode=decode))
    monkeypatch.setitem(sys.modules, "flashinfer.decode", decode)
    wrapper = SimpleNamespace(
        use_tensor_cores=True,
        is_cuda_graph_enabled=True,
        device=torch.device("cpu"),
        _cached_module=SimpleNamespace(plan=lambda *args: args),
        _float_workspace_buffer=None,
        _int_workspace_buffer=None,
        _pin_memory_int_workspace_buffer=None,
    )
    utils._refresh_cuda_graph_decode_plan(
        wrapper,
        batch_size=2,
        num_qo_heads=8,
        num_kv_heads=4,
        head_dim=64,
        page_size=1,
        indptr_host=torch.tensor([0, 3, 6], dtype=torch.int32),
    )
    assert wrapper._plan_info[6:15] == (2, 2, 8, 4, 1, True, 64, 64, False)
    assert wrapper._plan_info[15:] == ((42,) if explicit_stream else ())

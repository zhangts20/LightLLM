from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.att.decode_att.mha.flash_decoding.flash_decoding import (
    _fits_int32_offsets,
    _short_mlu_decode,
    token_decode_attention_flash_decoding,
)


def test_mlu_dispatch_boundaries(monkeypatch):
    def tensor(heads=32, dim=128, dtype=torch.float16, platform="mlu"):
        return SimpleNamespace(device=SimpleNamespace(type=platform), shape=(4, heads, dim), dtype=dtype)

    q = k = tensor()
    monkeypatch.delenv("LIGHTLLM_MLU_SHORT_MHA", raising=False)
    assert not _short_mlu_decode(q, k, 1024)
    monkeypatch.setenv("LIGHTLLM_MLU_SHORT_MHA", "1")
    assert _short_mlu_decode(q, k, 1024)
    assert not _short_mlu_decode(q, k, 1025)
    assert not _short_mlu_decode(q, tensor(heads=8), 1024)
    for other in (tensor(dim=64), tensor(dtype=torch.bfloat16), tensor(platform="cuda")):
        assert not _short_mlu_decode(other, other, 1024)


def test_mlu_offset_bounds():
    # Metadata only: these strided views would otherwise need several GiB.
    def cache(rows, row_stride):
        return torch.empty_strided((rows, 32, 128), (row_stride, 128, 1), device="meta")

    assert _fits_int32_offsets(cache(8193, 8192))
    assert _fits_int32_offsets(cache(2**19, 4096))
    assert not _fits_int32_offsets(cache(2**19 + 1, 4096))
    assert not _fits_int32_offsets(cache(2**18 + 1, 8192))
    assert not _fits_int32_offsets(cache(4, 8192).transpose(1, 2))


def test_mlu_short_mha_replay(monkeypatch):
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("Requires an MLU device")
    generator = torch.Generator().manual_seed(114)
    kv = torch.randn(4097, 64, 128, generator=generator, dtype=torch.float16)
    k, v = kv.to("mlu").split(32, dim=1)
    query = torch.randn(4, 32, 128, generator=generator, dtype=torch.float16)
    q = query.to("mlu")
    tables = torch.stack([torch.randperm(4096, generator=generator, dtype=torch.int32) for _ in range(4)])
    state = SimpleNamespace(
        req_manager=SimpleNamespace(req_to_token_indexs=tables.to("mlu")),
        b_req_idx=torch.arange(4, dtype=torch.int32, device="mlu"),
        b_seq_len=torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="mlu"),
        batch_size=4,
        max_kv_seq_len=1024,
    )
    monkeypatch.setenv("LIGHTLLM_MLU_SHORT_MHA", "1")
    output = token_decode_attention_flash_decoding(q, state, k, v)
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        token_decode_attention_flash_decoding(q, state, k, v, out=output)
    for lengths in ([1, 255, 256, 257], [511, 512, 513, 720], [767, 768, 769, 1024]):
        tables = tables.roll(13, 1)
        state.req_manager.req_to_token_indexs.copy_(tables)
        state.b_seq_len.copy_(torch.tensor(lengths, dtype=torch.int32))
        graph.replay()
        actual = output.cpu().float()
        for row, n in enumerate(lengths):
            keys, values = kv.index_select(0, tables[row, :n].long()).float().split(32, dim=1)
            scores = (keys * query[row].float()).sum(-1) * (128 ** -0.5)
            reference = (scores.softmax(0).unsqueeze(-1) * values).sum(0)
            torch.testing.assert_close(actual[row], reference, atol=0.002, rtol=0.002)


def test_padding_requires_explicit_reserved_id():
    from lightllm.common.basemodel.attention.mlu.sdpa import build_prefill_plan, paged_prefill_sdpa

    inputs = (
        torch.tensor([1, 0]),
        torch.tensor([0, 2]),
        torch.tensor([2, 2]),
        torch.tensor([0, 0]),
        torch.tensor([[2, 3], [1, 0]]),
    )
    assert not any(plan.is_padding for plan in build_prefill_plan(*inputs))
    plans = build_prefill_plan(*inputs, hold_id=0)
    assert [plan.is_padding for plan in plans] == [False, True]
    query = torch.ones(4, 2, 8)
    output = torch.full_like(query, float("nan"))
    paged_prefill_sdpa(query, query, query, output, plans)
    torch.testing.assert_close(output[:2], query[:2])
    assert not output[2:].count_nonzero()


def test_mlu_short_prefill_prefix_and_padding(monkeypatch):
    pytest.importorskip("torch_mlu")
    if not torch.mlu.is_available():
        pytest.skip("Requires an MLU device")
    from lightllm.common.basemodel.attention.mlu.sdpa import MluSdpaPrefillState

    monkeypatch.setenv("LIGHTLLM_MLU_SHORT_MHA", "1")
    generator = torch.Generator().manual_seed(114)
    kv = torch.randn(1024, 64, 128, generator=generator, dtype=torch.float16)
    query = torch.randn(545, 32, 128, generator=generator, dtype=torch.float16)
    mapping = torch.stack([torch.arange(1024), torch.randperm(1024, generator=generator), torch.zeros(1024)]).int()
    manager = SimpleNamespace(req_to_token_indexs=mapping.to("mlu"), HOLD_REQUEST_ID=2)
    state = SimpleNamespace(
        is_cuda_graph=False,
        max_kv_seq_len=512,
        req_manager=manager,
        b_req_idx=torch.tensor([0, 1, 2], dtype=torch.int32, device="mlu"),
        b_q_start_loc=torch.tensor([0, 512, 539], dtype=torch.int32, device="mlu"),
        b_seq_len=torch.tensor([512, 48, 6], dtype=torch.int32, device="mlu"),
        b_ready_cache_len=torch.tensor([0, 21, 0], dtype=torch.int32, device="mlu"),
    )
    att = MluSdpaPrefillState(infer_state=state)
    k, v = kv.to("mlu").split(32, dim=1)
    result = att._nomarl_prefill_att(
        query.to("mlu"),
        k,
        v,
        SimpleNamespace(use_sliding_window=False),
        alloc_func=lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device),
    ).cpu()
    assert state._mlu_sdpa_prefill_plan[-1].is_padding
    assert not result[539:].count_nonzero()
    for row, start, n, prefix in [(0, 0, 512, 0), (1, 512, 27, 21)]:
        keys, values = kv.index_select(0, mapping[row, : n + prefix].long()).float().split(32, dim=1)
        mask = torch.arange(n + prefix)[None, :] <= torch.arange(n)[:, None] + prefix
        expected = torch.nn.functional.scaled_dot_product_attention(
            query[start : start + n].float().transpose(0, 1),
            keys.transpose(0, 1),
            values.transpose(0, 1),
            attn_mask=mask,
        )
        torch.testing.assert_close(result[start : start + n].float(), expected.transpose(0, 1), atol=0.003, rtol=0.003)

"""MLU decode page mapping and CNNL argument checks without an accelerator."""

import sys
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.attention.fa3 import fp_mlu
from lightllm.common.basemodel.attention.fa3 import mlu_decode_attention as decode
from lightllm.common.basemodel.attention.triton.fp import TritonDecodeAttState


@pytest.mark.parametrize("size, expected", [(1, TritonDecodeAttState), (16, fp_mlu.MluFa3DecodeAttState)])
def test_decode_backend_for_page_size(monkeypatch, size, expected):
    monkeypatch.setattr(fp_mlu, "get_page_size", lambda: size)
    backend = fp_mlu.MluFa3AttBackend(model=None)
    assert isinstance(backend.create_att_decode_state(None), expected)


@pytest.mark.parametrize("size", [1, 16])
def test_decode_page_table(monkeypatch, size):
    monkeypatch.setattr(decode, "get_page_size", lambda: size)
    slots = torch.tensor([[32, 48, 0], [32, 16, 64], [32, 80, 96]], dtype=torch.int32)
    rows = (slots[:, :, None] + torch.arange(16, dtype=torch.int32)).reshape(3, 48)
    state = SimpleNamespace(
        req_manager=SimpleNamespace(req_to_token_indexs=rows),
        b_req_idx=torch.tensor([2, 0, 1], dtype=torch.int32),
        b_seq_len=torch.tensor([17, 15, 16], dtype=torch.int32),
    )
    table = decode.prepare_mlu_decode_block_table(state, 48)
    if size == 16:
        assert table.tolist() == [[2, 5, 0], [2, 0, 0], [2, 0, 0]]
        state.b_seq_len[0] = 16
        assert decode.prepare_mlu_decode_block_table(state, 48)[0].tolist() == [2, 0, 0]
    else:
        assert torch.equal(table, rows[[2, 0, 1]])
        padded = decode.prepare_mlu_decode_block_table(state, 50)
        assert torch.equal(padded[:, :48], table)
        assert not padded[:, 48:].any()
    assert table.dtype == torch.int32 and table.is_contiguous()


@pytest.mark.parametrize("size", [1, 16])
@pytest.mark.parametrize("packed", [True, False])
def test_decode_cnnl_layout(monkeypatch, size, packed):
    monkeypatch.setattr(decode, "get_page_size", lambda: size)
    calls = []
    ops = SimpleNamespace(single_query_cached_kv_attn=lambda *args: calls.append(args))
    monkeypatch.setitem(sys.modules, "torch_mlu_ops", ops)
    query = torch.zeros(2, 4, 8)
    key, value = torch.arange(64 * 4 * 8).reshape(64, 4, 8).float().chunk(2, dim=1)
    if not packed:
        key, value = key.clone(), value.clone()
    output = torch.empty_like(query)
    lengths = torch.tensor([15, 17], dtype=torch.int32)
    table = torch.zeros(2, 48 // size, dtype=torch.int32)
    assert decode.mlu_decode_attention_fwd(query, key, value, output, table, lengths) is output
    (args,) = calls
    assert args[4] is table and args[5] is lengths
    assert args[9] == 48
    for cache, source in zip(args[1:3], (key, value)):
        assert cache.shape == (64 // size, 2, size, 8)
        assert torch.equal(cache[1, :, 0], source[size])
        assert torch.equal(cache[1, :, -1], source[2 * size - 1])
        if size == 16:
            assert cache.is_contiguous()
        else:
            assert cache.data_ptr() == source.data_ptr()

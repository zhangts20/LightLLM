import torch
import pytest
from lightllm.common.basemodel.triton_kernel.gen_decode_params import gen_decode_params


def test_gen_decode_params_basic():
    b_seq_len = torch.ones((9,), dtype=torch.int64, device="cuda") * 8192
    (
        b_q_seq_len,
        b1_cu_q_seq_len,
        b_kv_seq_len,
        b1_cu_kv_seq_len,
        position_ids,
    ) = gen_decode_params(b_seq_len)

    true_b_q_seq_len = torch.ones_like(b_seq_len)

    assert torch.equal(b_q_seq_len, true_b_q_seq_len)
    assert torch.equal(b1_cu_q_seq_len, torch.nn.functional.pad(torch.cumsum(true_b_q_seq_len, dim=0), (1, 0), value=0))
    assert torch.equal(b_kv_seq_len, b_seq_len)
    assert torch.equal(b1_cu_kv_seq_len, torch.nn.functional.pad(torch.cumsum(b_seq_len, dim=0), (1, 0), value=0))
    assert torch.equal(position_ids, b_seq_len - 1)


@pytest.mark.parametrize("size", [1, 7, 1024, 1025])
def test_fused_decode_matches_reference(size):
    lengths = torch.arange(1, size + 1, dtype=torch.int32, device="cuda")
    for inputs in (lengths, lengths[::2], lengths.long()):
        reference = gen_decode_params(inputs)
        fused = gen_decode_params(inputs, fused=True)
        assert fused[2] is inputs
        for actual, expected in zip(fused, reference):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main()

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
        q, cu_q, kv, cu_kv, positions = gen_decode_params(inputs)
        assert kv is inputs
        torch.testing.assert_close(q, torch.ones_like(inputs, dtype=torch.int32))
        torch.testing.assert_close(cu_q, torch.arange(inputs.numel() + 1, dtype=torch.int32, device=inputs.device))
        torch.testing.assert_close(cu_kv, torch.nn.functional.pad(inputs.cumsum(0, dtype=torch.int32), (1, 0)))
        torch.testing.assert_close(positions, inputs - 1)


if __name__ == "__main__":
    pytest.main()

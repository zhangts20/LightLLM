import triton
import triton.language as tl


@triton.jit
def _transpose_logits(
    source,
    output,
    tokens,
    vocab,
    BLOCK_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
    FULL_TOKEN_TILES: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    word = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = word[None, :] < vocab
    if not FULL_TOKEN_TILES:
        mask = mask & (token[:, None] < tokens)
    values = tl.load(source + word[None, :] * tokens + token[:, None], mask=mask, other=0)
    tl.store(output + token[:, None] * vocab + word[None, :], values.to(tl.float32), mask=mask)


def transpose_logits(source, output):
    """将 Triton 设备上连续的 [vocab, tokens] logits 转置到连续的 FP32 [tokens, vocab]。"""
    vocab, tokens = source.shape
    if source.numel() >= 2**31:
        output[:, :] = source.permute(1, 0)
        return

    block_t = 64 if tokens % 64 == 0 else min(32, triton.next_power_of_2(tokens))
    block_v = max(32, 1024 // block_t)
    grid = (triton.cdiv(tokens, block_t), triton.cdiv(vocab, block_v))
    _transpose_logits[grid](source, output, tokens, vocab, block_t, block_v, tokens % block_t == 0, num_warps=4)

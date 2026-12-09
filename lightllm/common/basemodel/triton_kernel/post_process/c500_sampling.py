import torch
import triton
import triton.language as tl


@triton.jit
def _block_maxima(probs, maxima, blocks_per_row: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr):
    row = tl.program_id(1)
    blocks = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    valid = blocks < blocks_per_row
    offsets = (row * blocks_per_row + blocks[:, None]) * BLOCK + tl.arange(0, BLOCK)[None, :]
    values = tl.load(probs + offsets, valid[:, None], other=-float("inf"))
    largest = tl.max(values, axis=1)
    # torch.topk 会优先选取 NaN，因此含 NaN 的块也要优先进入候选集。
    has_nan = tl.sum((values != values).to(tl.int32), axis=1) > 0
    tl.store(maxima + row * blocks_per_row + blocks, tl.where(has_nan, float("nan"), largest), valid)


def topk_decode_probs(probs: torch.Tensor, k: int):
    rows, vocab_size = probs.shape
    block = 128
    blocks_per_row = vocab_size // block
    maxima = probs.new_empty((rows, blocks_per_row))
    _block_maxima[(triton.cdiv(blocks_per_row, 16), rows)](probs, maxima, blocks_per_row, block, 16, num_warps=4)

    # 保留块各有一个 token 的概率大于或等于被丢弃块的最大值，因此只需保留 k 个块。
    # 块最大值相同时，稳定排序优先保留词表中靠前的块。
    best_blocks = maxima.argsort(dim=1, descending=True, stable=True)[:, :k]
    block_ids = best_blocks.sort(dim=1).values
    # 按原词表顺序收集候选 token，保留概率相同的 token 之间的相对顺序。
    candidates = probs.view(rows, blocks_per_row, block).gather(1, block_ids.unsqueeze(-1).expand(-1, -1, block))
    values, local_ids = candidates.view(rows, k * block).topk(k, dim=1)
    token_ids = block_ids.gather(1, local_ids // block) * block + local_ids % block
    return values, token_ids

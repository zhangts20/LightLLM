import torch
from lightllm.utils.envs_utils import get_page_size

from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def decode_block_table_width(model, batch_size: int, max_kv_seq_len: int) -> int:
    graph = getattr(model, "graph", None)
    if graph is not None and graph.can_run(batch_size=batch_size, max_len_in_batch=max_kv_seq_len):
        return int(graph.graph_max_len_in_batch)
    return max_kv_seq_len


def prepare_mlu_decode_block_table(infer_state, width: int) -> torch.Tensor:
    if get_page_size() == 16:
        # CNNL consumes physical page IDs. Only inspect the first slot of each page.
        first = infer_state.req_manager.req_to_token_indexs[:, :width:16]
        pages = first.index_select(0, infer_state.b_req_idx.long()).to(torch.int32) // 16
        starts = torch.arange(pages.shape[1], device=pages.device, dtype=torch.int32) * 16
        return pages.masked_fill(starts[None, :] >= infer_state.b_seq_len[:, None], 0).contiguous()
    rows = infer_state.req_manager.req_to_token_indexs.index_select(
        0, infer_state.b_req_idx.to(dtype=torch.int64)
    )
    if rows.shape[1] >= width:
        return rows[:, :width].contiguous()
    table = torch.zeros((rows.shape[0], width), dtype=rows.dtype, device=rows.device)
    table[:, : rows.shape[1]] = rows
    return table


@torch.no_grad()
def mlu_decode_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    window_left: int = -1,
) -> torch.Tensor:
    import torch_mlu_ops as tmo

    batch, q_heads, head_dim = q.shape
    q_in = q.view(batch, 1, q_heads, head_dim)
    out_in = out.view(batch, 1, q_heads, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    if get_page_size() == 16:
        # The standard cache interleaves K and V heads in each token row.
        # Reorder the physical slots once per layer for CNNL's [page, head, token, dim].
        slots, heads, dim = k.shape
        assert slots % 16 == 0 and tuple(v.shape) == (slots, heads, dim)
        # K and V are views returned by MemoryManager.get_att_input_params.
        # Retain independent copies for layouts with separate storage.
        k_cache = k.view(-1, 16, heads, dim).transpose(1, 2).contiguous()
        v_cache = v.view(-1, 16, heads, dim).transpose(1, 2).contiguous()
    else:
        k_cache, v_cache = k.unsqueeze(2), v.unsqueeze(2)
    tmo.single_query_cached_kv_attn(
        q_in,
        k_cache,
        v_cache,
        out_in,
        block_tables,
        context_lens,
        None,
        None,
        None,
        int(block_tables.shape[1]) * (16 if get_page_size() == 16 else 1),
        int(window_left),
        -1,
        scale,
        False,
        -1,
        None,
        None,
        q.dtype,
        torch.float32,
        -1,
        None,
        None,
        -1,
        None,
    )
    return out

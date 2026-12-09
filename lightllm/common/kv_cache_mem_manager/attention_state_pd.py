"""Transfer-process view of a model whose KV is owned by AttentionStateManager."""

import torch

from lightllm.common.attention_state.manager import AttentionStateManager
from lightllm.common.kv_cache_mem_manager.mem_manager import MemoryManager


class AttentionStatePDMemory(MemoryManager):
    def __init__(self, resources: AttentionStateManager):
        # Only export runtime tensors. Page allocators and local prefix pools stay in the inference rank.
        self.resources = resources.get_pd_operator().create_ipc_copy()

    def alloc_paged_kv_move_buffer(self, page_num, page_size):
        page_bytes = self.resources.get_pd_operator().get_page_bytes()
        self.kv_move_buffer = torch.empty((page_num, page_bytes), device=self.target_device, dtype=torch.uint8)
        return self.kv_move_buffer

    def copy_page(
        self,
        mem_managers,
        dp_index,
        tp_size,
        *,
        page_index,
        mem_indexes,
        write,
        page_kind="kv",
        req_idx=None,
        state_token_len=None,
    ):
        tokens = None
        if page_kind == "kv":
            tokens = torch.tensor(mem_indexes, dtype=torch.int64, device=self.target_device)
        for rank_memory in mem_managers[dp_index * tp_size : (dp_index + 1) * tp_size]:
            operator = rank_memory.resources.get_pd_operator()
            layouts = (
                operator.get_pd_full_att_page_layouts()
                if page_kind == "kv"
                else operator.get_pd_bounded_att_page_layouts()
            )
            assert operator.get_page_bytes() == self.kv_move_buffer.shape[1]
            copy_page = operator.write_page if write else operator.read_page
            copy_page(
                pd_page_buffers=self.kv_move_buffer,
                pd_page_index=page_index,
                kind=page_kind,
                layouts=layouts,
                token_indices=tokens,
                req_idx=req_idx,
                state_token_len=state_token_len,
            )

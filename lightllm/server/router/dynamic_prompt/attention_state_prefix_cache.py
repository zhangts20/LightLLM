from collections import OrderedDict
from threading import Lock

from lightllm.platform import get_backend
from lightllm.utils.kv_cache_utils import compute_token_list_hash


class AttentionStatePrefixCache:
    """Rank-local bounded-state checkpoints. The radix tree owns and verifies the matching KV pages."""

    def __init__(self, manager, stride):
        self.manager = manager
        self.stride = stride
        self.slots = OrderedDict()
        self.lock = Lock()

    def hashes(self, req):
        if req.sampling_param.disable_prompt_cache or any(req.multimodal_params.get(k) for k in ("images", "audios")):
            return []
        ids = req.shm_req.shm_prompt_ids.arr[:req.shm_req.input_len]
        return compute_token_list_hash(ids, self.stride)

    def save(self, req):
        length = req.get_chuncked_input_token_len()
        blocks, tail = divmod(length, self.stride)
        if tail or not 0 < blocks <= len(req.prefix_hashes):
            return
        key = (length, req.prefix_hashes[blocks - 1])
        with self.lock:
            if key in self.slots:
                self.slots.move_to_end(key)
                return
            allocated = self.manager.bounded_att_small_page_allocator.alloc(1)
            if allocated:
                slot = allocated[0]
            else:
                _, slot = self.slots.popitem(last=False)
            self.manager.save_bounded_att_runtime_to_pages([req.req_idx], [length], "small", [slot])
            get_backend().runtime.current_stream().synchronize()
            self.slots[key] = slot

    def restore(self, req, available_kv_len):
        blocks = min(available_kv_len // self.stride, len(req.prefix_hashes))
        with self.lock:
            for block in range(blocks, 0, -1):
                length = block * self.stride
                key = (length, req.prefix_hashes[block - 1])
                if key in self.slots:
                    self.manager.restore_bounded_att_runtime_from_pages([req.req_idx], [length], "small", [self.slots[key]])
                    get_backend().runtime.current_stream().synchronize()
                    self.slots.move_to_end(key)
                    return length
        return 0

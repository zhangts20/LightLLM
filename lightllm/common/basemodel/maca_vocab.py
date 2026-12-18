"""MetaX 固定步数 EAGLE 解码的主模型词表分片。"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

import torch

from lightllm.common.basemodel.batch_objs import ModelOutput
from lightllm.common.basemodel.triton_kernel.logits_transpose import transpose_logits
from lightllm.common.basemodel.triton_kernel.post_process.c500_sampling import topk_decode_probs
from lightllm.utils.tensor_utils import tensor_to_no_ref_tensor


if TYPE_CHECKING:
    from lightllm.distributed.pynccl import PyNcclCommunicator


@dataclass
class MacaVocabOutput(ModelOutput):
    """保留验证行和本卡词表两维，便于图回放后去除填充。"""

    comm: "PyNcclCommunicator" = field(kw_only=True)

    @property
    def vocab_size(self) -> int:
        return self.logits.shape[1] * self.comm.world_size

    def to_no_ref_tensor(self):
        # 先转回 LM Head 输出的连续布局，转换后再恢复行视图。
        self.logits = tensor_to_no_ref_tensor(self.logits.t()).t()
        self.mtp_collector.to_no_ref_tensor()

    def gather(self) -> ModelOutput:
        """汇总各卡词表分片，恢复完整的 FP32 logits。"""
        local = self.logits.t().contiguous()
        rows = local.shape[1]
        full = local.new_empty((self.vocab_size, rows))
        self.comm.all_gather_into_tensor(full, local)
        logits = local.new_empty((rows, self.vocab_size), dtype=torch.float32)
        transpose_logits(full, logits)
        # Graph 回放会复用当前对象，单独返回完整输出。
        return ModelOutput(logits=logits, mtp_collector=self.mtp_collector)

    def topk(self, k: int, mask_padding: Optional[Callable[[torch.Tensor], None]]):
        """按行分配计算任务，汇总每行的 top-k 概率和 token ID。"""
        # 去掉补齐行后仍可分组，调整为通信布局时只拷贝一次。
        local = self.logits.t()
        vocab, rows = local.shape
        tp = self.comm.world_size
        # 每卡负责连续的一段验证行，对完整词表做 softmax。
        local_rows = rows // tp
        send = local.view(vocab, tp, local_rows).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        # 两次通信均在当前流执行，避免跨流等待。
        self.comm.all_to_all_single(recv, send)
        logits = local.new_empty((local_rows, self.vocab_size), dtype=torch.float32)
        transpose_logits(recv.view(self.vocab_size, local_rows), logits)
        if mask_padding is not None:
            mask_padding(logits)
        values, ids = topk_decode_probs(logits.softmax(dim=-1), k)

        # 用 FP32 无损传输 ID 和概率，恢复行序后采样。
        packed = torch.cat((values, ids.float()), dim=1)
        candidates = packed.new_empty((rows, 2 * k))
        self.comm.all_gather_into_tensor(candidates, packed)
        return candidates[:, :k].contiguous(), candidates[:, k:].long()

"""DeepSeek-V4.1-Flash-1017 在 MUSA 上的权重格式。

稠密矩阵保持 FP8 e4m3，块大小 [32, 32]，ue8m0 scale 在 CPU 上解成 float32。
路由专家的 checkpoint 是 MXFP4（打包的 e2m1 + ue8m0，group 32）。
``w4a8-musa`` 把每个专家解出来，再打成对称 INT4、group 128，一个 int8 字节放两个值。
这是 ``musa_w4a8_moe`` 用的排布。一层的专家在权重所在设备上一次转完。
"""

import torch
from typing import Dict, List, Optional, Sequence, Tuple, Union

from lightllm.common.quantization.quantize_method import QuantizationMethod, WeightPack
from lightllm.common.quantization.registry import QUANTMETHODS
from lightllm.common.quantization.w8a8 import FP8w8a8B128TritonQuantizationMethod

_GROUP_SIZE = 128
_FP4_BLOCK = 32
_INT4_MAX = 7

# e2m1 magnitude table, indexed by the 4-bit code. Matches SGLang's DSV4 table.
_FP4_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def align_group(size: int, group: int = _GROUP_SIZE) -> int:
    return (size + group - 1) // group * group


def decode_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """Decode an ue8m0 scale tensor to float32. A float scale is returned unchanged."""
    if scale.dtype == torch.float32:
        return scale.contiguous()
    if scale.dtype == torch.float16 or scale.dtype == torch.bfloat16:
        return scale.float().contiguous()
    if scale.dtype == torch.uint8:
        bits = scale
    else:
        bits = scale.view(torch.uint8)
    # e8m0fnu stores the biased exponent in the byte. Value is 2^(bits - 127).
    return torch.ldexp(torch.ones(bits.shape, dtype=torch.float32), bits.to(torch.int16) - 127)


def dequant_mxfp4(packed_weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Unpack MXFP4 [N, K/2] int8 and ue8m0 scale [N, K/32] to float32 [N, K]."""
    packed = packed_weight.detach().to(device="cpu").contiguous().view(torch.uint8)
    if scale.shape[-1] * _FP4_BLOCK != packed.shape[-1] * 2:
        raise ValueError(f"MXFP4 shape mismatch weight={tuple(packed_weight.shape)} scale={tuple(scale.shape)}")
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    table = torch.tensor(_FP4_E2M1, dtype=torch.float32)
    values = torch.stack((table[low.long()], table[high.long()]), dim=-1)
    values = values.reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sf = decode_ue8m0(scale.detach().to(device="cpu")).contiguous()
    if sf.shape[:-1] != values.shape[:-1]:
        raise ValueError(f"MXFP4 scale {tuple(sf.shape)} does not match unpacked weight {tuple(values.shape)}")
    return values * sf.repeat_interleave(_FP4_BLOCK, dim=-1)


def quantize_symmetric_int4(weight: torch.Tensor, group_size: int = _GROUP_SIZE) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT4, group along the last dim. Returns packed int8 [..., K/2] and float scale [..., K/group]."""
    grouped = weight.float().reshape(*weight.shape[:-1], weight.shape[-1] // group_size, group_size)
    scale = grouped.abs().amax(dim=-1).clamp(min=1e-12) / _INT4_MAX
    codes = torch.round(grouped / scale.unsqueeze(-1)).clamp(-_INT4_MAX, _INT4_MAX).to(torch.int8)
    codes = codes.reshape(*weight.shape[:-1], weight.shape[-1])
    low = codes[..., 0::2]
    high = codes[..., 1::2]
    packed = ((high.to(torch.int16) << 4) | (low.to(torch.int16) & 0x0F)).to(torch.int8)
    return packed, scale


def mxfp4_to_w4a8(
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    dest_out: int,
    dest_in: int,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize one MXFP4 matrix and repack it into a [dest_out, dest_in/2] INT4 buffer.

    Rows or K that the destination pads (so both dimensions are multiples of 128)
    stay zero. Their scales follow the symmetric INT4 rule on those zeros.
    """
    packed, group_scale = mxfp4_to_w4a8_batch(
        packed_weight.unsqueeze(0),
        scale.unsqueeze(0),
        dest_out,
        dest_in,
        device or packed_weight.device,
    )
    return packed[0], group_scale[0]


_FP4_TABLES: Dict[str, torch.Tensor] = {}


def _fp4_table(device: torch.device) -> torch.Tensor:
    key = str(device)
    table = _FP4_TABLES.get(key)
    if table is None:
        table = torch.tensor(_FP4_E2M1, dtype=torch.float32, device=device)
        _FP4_TABLES[key] = table
    return table


def _scale_to_float(scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if scale.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return scale.to(device=device, dtype=torch.float32)
    bits = scale.detach().contiguous().view(torch.uint8).to(device=device)
    return torch.exp2(bits.to(torch.float32) - 127)


def mxfp4_to_w4a8_batch(
    packed_weight: torch.Tensor,
    scale: torch.Tensor,
    dest_out: int,
    dest_in: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantize MXFP4 [E, N, K/2] and repack INT4 [E, dest_out, dest_in/2]."""
    if scale.shape[-1] * _FP4_BLOCK != packed_weight.shape[-1] * 2 or scale.shape[:-1] != packed_weight.shape[:-1]:
        raise ValueError(
            f"MXFP4 scale {tuple(scale.shape)} does not match packed weight {tuple(packed_weight.shape)}"
        )
    experts = packed_weight.shape[0]
    packed_out = torch.empty(experts, dest_out, dest_in // 2, dtype=torch.int8, device=device)
    group_scale = torch.empty(experts, dest_out, dest_in // _GROUP_SIZE, dtype=torch.float32, device=device)
    table = _fp4_table(device)
    # One chunk is a few hundred MB of float workspace. A full w2 layer is several GB.
    for start in range(0, experts, 64):
        end = min(start + 64, experts)
        packed = packed_weight[start:end].detach().to(device=device).contiguous().view(torch.uint8)
        values = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.float32, device=device)
        values[..., 0::2] = table[(packed & 0x0F).long()]
        values[..., 1::2] = table[(packed >> 4).long()]
        sf = _scale_to_float(scale[start:end], device)
        values.mul_(sf.repeat_interleave(_FP4_BLOCK, dim=-1))
        if values.shape[-1] > dest_in or values.shape[-2] > dest_out:
            raise ValueError(f"MXFP4 {tuple(values.shape)} does not fit destination {(dest_out, dest_in)}")
        canvas = values.new_zeros(end - start, dest_out, dest_in)
        canvas[:, : values.shape[-2], : values.shape[-1]] = values
        grouped = canvas.reshape(end - start, dest_out, dest_in // _GROUP_SIZE, _GROUP_SIZE)
        chunk_scale = grouped.abs().amax(dim=-1).clamp(min=1e-12) / _INT4_MAX
        codes = torch.round(grouped / chunk_scale.unsqueeze(-1)).clamp(-_INT4_MAX, _INT4_MAX).to(torch.int8)
        codes = codes.reshape(end - start, dest_out, dest_in)
        packed_out[start:end] = (
            (codes[..., 1::2].to(torch.int16) << 4) | (codes[..., 0::2].to(torch.int16) & 0x0F)
        ).to(torch.int8)
        group_scale[start:end] = chunk_scale
    return packed_out, group_scale


def _stack_sliced(tensors: Sequence[torch.Tensor], slice_fn, device: torch.device, integer_bits: bool = False):
    """Stack expert tensors and apply the TP slice on the destination device.

    A column slice is not contiguous. Copying that slice on the host reads the
    whole matrix with a stride, which dominates checkpoint loading. Contiguous
    slices are narrowed on the host. Everything else is copied whole, then sliced.
    """
    # Eight ranks each spawning the default OpenMP pool saturate host bandwidth.
    torch.set_num_threads(2)
    prepared: List[torch.Tensor] = []
    for tensor in tensors:
        src = tensor.detach()
        if integer_bits and src.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            src = src.contiguous().view(torch.uint8)
        prepared.append(src)
    sliced0 = slice_fn(prepared[0])
    if sliced0.is_contiguous():
        stacked = torch.empty((len(prepared),) + tuple(sliced0.shape), dtype=sliced0.dtype)
        for index, src in enumerate(prepared):
            stacked[index].copy_(slice_fn(src))
        return stacked.to(device=device, non_blocking=True)
    # Column slices are strided. Move the contiguous matrix, then narrow it on device.
    out = torch.empty((len(prepared),) + tuple(sliced0.shape), dtype=sliced0.dtype, device=device)
    for index, src in enumerate(prepared):
        out[index].copy_(slice_fn(src.to(device=device, non_blocking=True)))
    return out


def _copy_expert_stack(dests: Sequence[WeightPack], local_ids: Sequence[int], attr: str, values: torch.Tensor) -> bool:
    """Copy a stacked expert tensor in one op when the destinations are packed contiguously."""
    if local_ids != list(range(len(local_ids))) or len(local_ids) < 2:
        return False
    first = getattr(dests[0], attr)
    second = getattr(dests[1], attr)
    if first is None or not first.is_contiguous():
        return False
    step = second.storage_offset() - first.storage_offset()
    if step != first.numel():
        return False
    parent = first.as_strided((len(local_ids),) + tuple(first.shape), (step,) + tuple(first.stride()))
    parent.copy_(values)
    return True


class _W4A8Mixin:
    group_size = _GROUP_SIZE

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        dest_out, dest_packed_in = output.weight.shape[-2:]
        values = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if values.dim() != 2:
            raise ValueError(f"w4a8 quantize expects a 2D matrix, got {tuple(values.shape)}")
        canvas = values.new_zeros(dest_out, dest_packed_in * 2)
        canvas[: values.shape[-2], : values.shape[-1]] = values
        packed, group_scale = quantize_symmetric_int4(canvas, self.group_size)
        output.weight.zero_()
        output.weight_scale.fill_(1)
        output.weight.copy_(packed)
        output.weight_scale.copy_(group_scale.to(dtype=output.weight_scale.dtype))

    def load_weight(self, weight: torch.Tensor, weight_pack: WeightPack) -> None:
        if self._check_weight_need_quanted(weight):
            self.quantize(weight, weight_pack)
            weight_pack.load_ok = [True, True, True]
            return
        # MXFP4 needs the ue8m0 scale, which arrives in load_weight_scale.
        weight_pack._pending_mxfp4 = weight.detach().contiguous()

    def load_weight_scale(self, weight_scale: torch.Tensor, weight_pack: WeightPack) -> None:
        pending = getattr(weight_pack, "_pending_mxfp4", None)
        if pending is None:
            super().load_weight_scale(weight_scale, weight_pack)
            return
        dest_out, dest_packed_in = weight_pack.weight.shape[-2:]
        packed, group_scale = mxfp4_to_w4a8(
            pending, weight_scale, dest_out, dest_packed_in * 2, device=weight_pack.weight.device
        )
        weight_pack.weight.copy_(packed)
        weight_pack.weight_scale.copy_(group_scale.to(dtype=weight_pack.weight_scale.dtype))
        del weight_pack._pending_mxfp4
        weight_pack.load_ok = [True, True, True]


@QUANTMETHODS.register("w4a8-musa", platform="musa")
class MusaW4A8QuantizationMethod(_W4A8Mixin, QuantizationMethod):
    """Routed-expert method: MXFP4 checkpoint -> symmetric INT4 group 128."""

    def __init__(self):
        super().__init__()
        self.weight_suffix = "weight"
        self.weight_scale_suffix = "scale"
        self.weight_zero_point_suffix = None
        self.has_weight_scale = True
        self.has_weight_zero_point = False
        self.group_size = _GROUP_SIZE
        self.block_size = _GROUP_SIZE

    @property
    def method_name(self):
        return "w4a8-musa"

    def load_moe_experts(self, moe, expert_idx_to_local_idx: Dict[int, int], weights: Dict[str, torch.Tensor]) -> bool:
        """Convert every MXFP4 expert matrix in this shard on the destination device.

        Returns True when the shard's routed-expert weights were consumed here, so
        the per-expert loader does not convert them again.
        """
        specs = (
            (moe.w1_weight_name, moe.row_slicer, moe.w1_list),
            (moe.w3_weight_name, moe.row_slicer, moe.w3_list),
            (moe.w2_weight_name, moe.col_slicer, moe.w2_list),
        )
        found = False
        for name, slicer, dests in specs:
            pairs: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
            for expert_idx, local_idx in expert_idx_to_local_idx.items():
                weight_key = f"{moe.weight_prefix}.{expert_idx}.{name}.{self.weight_suffix}"
                scale_key = f"{moe.weight_prefix}.{expert_idx}.{name}.{self.weight_scale_suffix}"
                has_weight = weight_key in weights
                has_scale = scale_key in weights
                if not has_weight and not has_scale:
                    continue
                found = True
                weight = weights[weight_key] if has_weight else None
                if has_weight and has_scale and not weight.dtype.is_floating_point:
                    # Slice after the copy. A column slice is not contiguous, and
                    # materializing it on the host is what made expert loading slow.
                    pairs.append((local_idx, weight, weights[scale_key]))
                    continue
                dest = dests[local_idx]
                if has_weight:
                    self.load_weight(slicer._slice_weight(weight), dest)
                if has_scale:
                    self.load_weight_scale(slicer._slice_weight_scale(weights[scale_key]), dest)
            if pairs:
                self._store_converted_experts(moe, name, slicer, dests, pairs)
        return found

    def _store_converted_experts(self, moe, name: str, slicer, dests: Sequence[WeightPack], pairs) -> None:
        local_ids = [item[0] for item in pairs]
        device = dests[local_ids[0]].weight.device
        packed = _stack_sliced([item[1] for item in pairs], slicer._slice_weight, device)
        scale = _stack_sliced([item[2] for item in pairs], slicer._slice_weight_scale, device, integer_bits=True)
        dest0 = dests[local_ids[0]]
        dest_out, dest_packed_in = dest0.weight.shape[-2:]
        converted, group_scale = mxfp4_to_w4a8_batch(
            packed, scale, dest_out, dest_packed_in * 2, device=device
        )
        group_scale = group_scale.to(dtype=dest0.weight_scale.dtype)
        if not _copy_expert_stack(dests, local_ids, "weight", converted):
            for row, local_idx in enumerate(local_ids):
                dests[local_idx].weight.copy_(converted[row])
        if not _copy_expert_stack(dests, local_ids, "weight_scale", group_scale):
            for row, local_idx in enumerate(local_ids):
                dests[local_idx].weight_scale.copy_(group_scale[row])
        for local_idx in local_ids:
            dests[local_idx].load_ok = [True, True, True]

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("w4a8-musa runs through FuseMoeMusaW4A8, not a single GEMM")

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        if isinstance(out_dims, int):
            out_dims = [out_dims]
        aligned_out_dims = [align_group(dim, self.group_size) for dim in out_dims]
        aligned_in = align_group(in_dim, self.group_size)
        out_dim = sum(aligned_out_dims)
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.zeros(expert_prefix + (out_dim, aligned_in // 2), dtype=torch.int8, device=self.target_device)
        weight_scale = torch.ones(
            expert_prefix + (out_dim, aligned_in // self.group_size),
            dtype=torch.bfloat16,
            device=self.target_device,
        )
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=aligned_out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=aligned_out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list


@QUANTMETHODS.register("fp8w8a8-b32-musa", platform="musa")
class MusaFP8w8a8B32QuantizationMethod(FP8w8a8B128TritonQuantizationMethod):
    """Dense FP8 e4m3 block-32. Checkpoint ue8m0 scales are decoded to float32."""

    def __init__(self):
        super().__init__()
        self.block_size = 32
        self.weight_scale_suffix = "scale"

    @property
    def method_name(self):
        return "fp8w8a8-b32-musa"

    def load_weight_scale(self, weight_scale: torch.Tensor, weight_pack: WeightPack) -> None:
        decoded = decode_ue8m0(weight_scale.detach().to(device="cpu"))
        if tuple(decoded.shape) != tuple(weight_pack.weight_scale.shape):
            raise ValueError(
                f"FP8 block-32 scale {tuple(decoded.shape)} != buffer {tuple(weight_pack.weight_scale.shape)}"
            )
        weight_pack.weight_scale.copy_(decoded)
        weight_pack.load_ok[1] = True

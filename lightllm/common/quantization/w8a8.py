import os
import threading
import torch
import torch.nn.functional as F
from typing import Optional, List, Union, Tuple
from .quantize_method import QuantizationMethod, WeightPack
from .registry import QUANTMETHODS
from lightllm.utils.vllm_utils import HAS_VLLM, vllm_ops, cutlass_scaled_mm
from lightllm.utils.sgl_utils import HAS_SGL_KERNEL, sgl_ops
from lightllm.utils.maca_utils import maca_w8a8_need_partial_m_split
from lightllm.utils.device_utils import get_current_device_name

_HAS_SGL_FP8 = HAS_SGL_KERNEL and sgl_ops is not None and hasattr(sgl_ops, "fp8_scaled_mm")


if HAS_VLLM:
    scaled_fp8_quant = vllm_ops.scaled_fp8_quant

LIGHTLLM_USE_TRITON_FP8_SCALED_MM = os.getenv("LIGHTLLM_USE_TRITON_FP8_SCALED_MM", "False").upper() in [
    "ON",
    "TRUE",
    "1",
]


class BaseQuantizationMethod(QuantizationMethod):
    def __init__(self):
        super().__init__()
        from lightllm.common.basemodel.layer_infer.cache_tensor_manager import g_cache_manager

        self.cache_manager = g_cache_manager

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        raise NotImplementedError("Not implemented")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("Not implemented")

    @property
    def method_name(self):
        return "w8a8-base"

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        raise NotImplementedError("Not implemented")


class _NPUW8A8WeightGroup:

    def __init__(
        self,
        full_weight_pack: WeightPack,
        split_weight_packs: List[WeightPack],
        num_experts: int,
    ):
        self.full_weight_pack = full_weight_pack
        self.split_weight_packs = split_weight_packs
        self.num_experts = num_experts
        self.expected_load_pack_num = len(split_weight_packs) * num_experts
        self.load_weight_packs = list(split_weight_packs) if num_experts == 1 else []
        self.expert_weight_packs = {}


@QUANTMETHODS.register(["w8a8-vllm", "w8a8"], platform="cuda")
class w8a8QuantizationMethod(BaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        weight = weight.float().to(device=self.target_device)
        scale = weight.abs().max(dim=-1)[0] / 127
        weight = weight / scale.reshape(-1, 1)
        weight = torch.round(weight.clamp(min=-127, max=127)).to(dtype=torch.int8)
        output.weight.copy_(weight)
        output.weight_scale.copy_(scale)
        return

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_q, x_scale = self._quantize_input(input_tensor)
        return self.apply_quantized(x_q, x_scale, weight_pack, input_tensor.dtype, out, use_custom_tensor_mananger, bias)

    def apply_quantized(
        self, x_q, x_scale, weight_pack, out_dtype, out=None, use_custom_tensor_mananger=True, bias=None
    ):
        qweight = weight_pack.weight.t()
        if out is None:
            shape = (x_q.shape[0], qweight.shape[1])
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor(shape, out_dtype, device=x_q.device)
            else:
                out = torch.empty(shape, dtype=out_dtype, device=x_q.device)
        self._scaled_mm(out, x_q, qweight, x_scale, weight_pack.weight_scale, bias)
        return out

    @staticmethod
    def _quantize_input(input_tensor):
        x_q, x_scale, _ = vllm_ops.scaled_int8_quant(input_tensor, scale=None, azp=None, symmetric=True)
        return x_q, x_scale

    @staticmethod
    def _scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias):
        cutlass_scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias)

    @property
    def method_name(self):
        return "w8a8-vllm"

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(expert_prefix + (out_dim, in_dim), dtype=torch.int8).to(device=self.target_device)
        weight_scale = torch.empty(expert_prefix + (out_dim,), dtype=torch.float32).to(device=self.target_device)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-1,
        )
        return mm_param, mm_param_list


# One workspace for every layer. Each get() builds a new method object, so a
# per-instance buffer would keep a padded copy of every linear_in weight.
_corex_pad_w = None
_corex_pad_s = None
_corex_pad_b = None


@QUANTMETHODS.register(["w8a8-vllm", "w8a8"], platform="corex")
class w8a8CorexQuantizationMethod(w8a8QuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import ixformer.inference.functions as ixf

        x = input_tensor.contiguous()
        weight = weight_pack.weight
        m, n = x.shape[0], weight.shape[0]
        x_q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        x_scale = torch.empty((m,), dtype=torch.float32, device=x.device)
        ixf.dynamic_scaled_int8_quant(x_q, x, x_scale)
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), x.dtype, device=x.device)
            else:
                out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        align = 128
        if weight.ndim == 2 and m >= 128 and n >= 1024 and n % align != 0:
            global _corex_pad_w, _corex_pad_s, _corex_pad_b
            n_pad = (n + align - 1) // align * align
            scale = weight_pack.weight_scale
            w_buf = _corex_pad_w
            if (
                w_buf is None
                or w_buf.shape != (n_pad, weight.shape[1])
                or w_buf.device != weight.device
                or w_buf.dtype != weight.dtype
            ):
                _corex_pad_w = torch.empty((n_pad, weight.shape[1]), dtype=weight.dtype, device=weight.device)
                _corex_pad_s = torch.empty((n_pad,), dtype=scale.dtype, device=weight.device)
                _corex_pad_b = None
            w_buf = _corex_pad_w
            s_buf = _corex_pad_s
            w_buf[:n].copy_(weight)
            w_buf[n:].zero_()
            s_buf[:n].copy_(scale.reshape(-1))
            s_buf[n:].zero_()
            b_buf = None
            if bias is not None:
                if (
                    _corex_pad_b is None
                    or _corex_pad_b.numel() != n_pad
                    or _corex_pad_b.dtype != bias.dtype
                    or _corex_pad_b.device != bias.device
                ):
                    _corex_pad_b = torch.empty((n_pad,), dtype=bias.dtype, device=bias.device)
                b_buf = _corex_pad_b
                b_buf[:n].copy_(bias.reshape(-1))
                b_buf[n:].zero_()
            out_pad = torch.empty((m, n_pad), dtype=x.dtype, device=x.device)
            ixf.w8a8(
                x_q,
                w_buf,
                x_scale,
                s_buf,
                bias=b_buf,
                output=out_pad,
                format="TN",
                out_dtype=x.dtype,
            )
            out.copy_(out_pad[:, :n])
            return out
        return ixf.w8a8(
            x_q,
            weight,
            x_scale,
            weight_pack.weight_scale,
            bias=bias,
            output=out,
            format="TN",
            out_dtype=x.dtype,
        )

    @property
    def method_name(self):
        return "w8a8-corex"


@QUANTMETHODS.register(["w8a8-vllm", "w8a8"], platform="maca")
class w8a8MacaQuantizationMethod(w8a8QuantizationMethod):
    @staticmethod
    def _quantize_input(input_tensor):
        if input_tensor.is_contiguous():
            from lightllm.common.basemodel.triton_kernel.quantization.c500_int8_quant import quantize_decode_rows

            return quantize_decode_rows(input_tensor)
        return w8a8QuantizationMethod._quantize_input(input_tensor)

    @staticmethod
    def _scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias):
        rows = x_q.shape[0]
        full_rows = rows // 256 * 256
        if maca_w8a8_need_partial_m_split() and full_rows and full_rows != rows:
            cutlass_scaled_mm(
                out[:full_rows], x_q[:full_rows], qweight, x_scale[:full_rows], weight_scale, bias
            )
            cutlass_scaled_mm(
                out[full_rows:], x_q[full_rows:], qweight, x_scale[full_rows:], weight_scale, bias
            )
        else:
            cutlass_scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias)


@QUANTMETHODS.register(["w8a8-vllm", "w8a8"], platform="mlu")
class w8a8MluQuantizationMethod(w8a8QuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from vllm_mlu import _mlu_ops as mlu_ops

        x = input_tensor.contiguous()
        m, n = x.shape[0], weight_pack.weight.shape[0]
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), x.dtype, device=x.device)
            else:
                out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        x_q, x_scale = mlu_ops.scaled_quantize(x, quant_type=torch.int8, quant_mode="dynamic_per_token")
        return mlu_ops.smooth_quant_matmul(
            x_q,
            x_scale,
            weight_pack.weight,
            weight_pack.weight_scale,
            x.dtype,
            bias,
            output=out,
        )

    @property
    def method_name(self):
        return "w8a8-mlu"


@QUANTMETHODS.register(["w8a8", "w8a8-ascend"], platform="ascend")
class w8a8NPUQuantizationMethod(BaseQuantizationMethod):

    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

        # A fused MoE creates both w13 and w2 through one quantization-method
        # instance. Track finalization per full weight instead of keeping one
        # global pending pack.
        self._weight_group_by_pack_id = {}

    @property
    def method_name(self):
        return "w8a8-ascend"

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        import torch_npu

        quant_dtype = weight.dtype
        if quant_dtype not in (torch.float16, torch.bfloat16):
            quant_dtype = torch.bfloat16
        weight = weight.to(device=self.target_device, dtype=quant_dtype)

        q_weight, weight_scale = torch_npu.npu_dynamic_quant(weight, dst_type=torch.int8)
        q_weight = q_weight.transpose(-1, -2).contiguous()

        output.weight.copy_(q_weight)
        output.weight_scale.copy_(weight_scale.reshape_as(output.weight_scale))

    def load_weight(self, weight: torch.Tensor, weight_pack: WeightPack) -> None:
        if getattr(weight_pack, "_npu_w8a8_format_finalized", False):
            raise RuntimeError("Cannot load Ascend W8A8 weight after it has been converted to FRACTAL_NZ")

        if not self._check_weight_need_quanted(weight):
            raise NotImplementedError("Loading pre-quantized Ascend W8A8 weights is not supported")

        super().load_weight(weight, weight_pack)

        group_entry = self._weight_group_by_pack_id.get(id(weight_pack))
        if group_entry is None:
            return
        weight_group, _ = group_entry
        self._try_finalize_weight_group(weight_group)

    def get_expert_weight_pack(self, weight_pack: WeightPack, expert_idx: int) -> WeightPack:
        if getattr(weight_pack, "_npu_w8a8_format_finalized", False):
            raise RuntimeError("Cannot create an expert view after the Ascend W8A8 weight has been finalized")

        group_entry = self._weight_group_by_pack_id.get(id(weight_pack))
        if group_entry is None:
            return super().get_expert_weight_pack(weight_pack, expert_idx)

        weight_group, split_index = group_entry
        if weight_group.num_experts == 1:
            return super().get_expert_weight_pack(weight_pack, expert_idx)
        if split_index is None:
            if len(weight_group.split_weight_packs) != 1:
                raise RuntimeError("A full multi-output MoE weight cannot be loaded as one expert pack")
            split_index = 0

        expert_pack_key = (split_index, expert_idx)
        cached_expert_pack = weight_group.expert_weight_packs.get(expert_pack_key)
        if cached_expert_pack is not None:
            return cached_expert_pack

        expert_pack = super().get_expert_weight_pack(weight_pack, expert_idx)
        weight_group.expert_weight_packs[expert_pack_key] = expert_pack
        weight_group.load_weight_packs.append(expert_pack)
        self._weight_group_by_pack_id[id(expert_pack)] = (weight_group, split_index)
        return expert_pack

    def _try_finalize_weight_group(self, weight_group: _NPUW8A8WeightGroup) -> None:
        if len(weight_group.load_weight_packs) != weight_group.expected_load_pack_num:
            return
        if not all(all(weight_pack.load_ok) for weight_pack in weight_group.load_weight_packs):
            return

        self._finalize_weight_group(weight_group)

    def _finalize_weight_group(self, weight_group: _NPUW8A8WeightGroup) -> None:
        from .ascend_w8a8_layout import format_dense_weight_nz

        full_weight_pack = weight_group.full_weight_pack
        split_weight_packs = weight_group.split_weight_packs
        split_sizes = [split_pack.weight.shape[-1] for split_pack in split_weight_packs]

        full_weight_pack.weight = format_dense_weight_nz(full_weight_pack.weight)
        nz_weight_views = torch.split(full_weight_pack.weight, split_sizes, dim=-1)
        for split_pack, nz_weight_view in zip(split_weight_packs, nz_weight_views):
            split_pack.weight = nz_weight_view

        # Per-expert packs are used only while loading and verifying weights,
        # but rebinding them releases their old ND views immediately and keeps
        # their load state usable by FusedMoeWeight.verify_load().
        for (split_index, expert_idx), expert_pack in weight_group.expert_weight_packs.items():
            expert_pack.weight = nz_weight_views[split_index][expert_idx]

        all_weight_packs = [full_weight_pack, *split_weight_packs]
        if weight_group.num_experts > 1:
            all_weight_packs.extend(weight_group.load_weight_packs)
        for weight_pack in all_weight_packs:
            weight_pack._npu_w8a8_format_finalized = True
            self._weight_group_by_pack_id.pop(id(weight_pack), None)

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import torch_npu

        original_shape = input_tensor.shape
        x = input_tensor.reshape(-1, original_shape[-1])

        x_q, x_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)

        result = self.apply_quantized(
            x_q,
            x_scale,
            weight_pack,
            output_dtype=input_tensor.dtype,
            bias=bias,
        )
        result = result.reshape(*original_shape[:-1], weight_pack.weight.shape[-1])

        if out is not None:
            out.copy_(result)
            return out

        return result

    def apply_quantized(
        self,
        input_tensor: torch.Tensor,
        input_scale: torch.Tensor,
        weight_pack: WeightPack,
        output_dtype: torch.dtype,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import torch_npu

        return torch_npu.npu_quant_matmul(
            input_tensor,
            weight_pack.weight,
            weight_pack.weight_scale,
            pertoken_scale=input_scale,
            bias=bias,
            output_dtype=output_dtype,
        )

    def _create_weight(
        self,
        out_dims: Union[int, List[int]],
        in_dim: int,
        dtype: torch.dtype,
        device_id: int,
        num_experts: int = 1,
    ) -> Tuple[WeightPack, List[WeightPack]]:
        weight_out_dims = out_dims if isinstance(out_dims, list) else [out_dims]
        out_dim = sum(weight_out_dims)
        expert_prefix = (num_experts,) if num_experts > 1 else ()

        # Dense: [K, N], MoE: [E, K, N]
        weight = torch.empty(
            expert_prefix + (in_dim, out_dim),
            dtype=torch.int8,
            device=self.target_device,
        )
        # Dense: [N], MoE: [E, N]
        weight_scale = torch.empty(
            expert_prefix + (out_dim,),
            dtype=torch.float32,
            device=self.target_device,
        )

        pack = WeightPack(weight=weight, weight_scale=weight_scale)
        pack_list = self._split_weight_pack(
            pack,
            weight_out_dims=weight_out_dims,
            weight_split_dim=-1,
            weight_scale_out_dims=weight_out_dims,
            weight_scale_split_dim=-1,
        )

        weight_group = _NPUW8A8WeightGroup(
            full_weight_pack=pack,
            split_weight_packs=pack_list,
            num_experts=num_experts,
        )
        self._weight_group_by_pack_id[id(pack)] = (weight_group, None)
        for split_index, split_pack in enumerate(pack_list):
            self._weight_group_by_pack_id[id(split_pack)] = (weight_group, split_index)

        return pack, pack_list


@QUANTMETHODS.register(["fp8w8a8-vllm", "fp8w8a8"], platform="cuda")
class FP8w8a8QuantizationMethod(BaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        qweight, weight_scale = scaled_fp8_quant(
            weight.to(device=self.target_device), scale=None, use_per_token_if_dynamic=True
        )
        output.weight.copy_(qweight)
        output.weight_scale.copy_(weight_scale.view(-1))
        return

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from lightllm.common.basemodel.triton_kernel.quantization.scaled_mm_per_token_kernel import (
            fp8_scaled_mm_per_token,
        )

        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale
        x_q, x_scale = scaled_fp8_quant(input_tensor, scale=None, scale_ub=None, use_per_token_if_dynamic=True)
        m = input_tensor.shape[0]
        n = qweight.shape[1]
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), input_tensor.dtype, device=input_tensor.device)
            else:
                out = torch.empty((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        if LIGHTLLM_USE_TRITON_FP8_SCALED_MM:
            out = fp8_scaled_mm_per_token(x_q, qweight, x_scale, weight_scale, input_tensor.dtype, out)
            assert bias is None, "Bias addition is not supported in fp8w8a8 quantization method for now"
        else:
            cutlass_scaled_mm(out, x_q, qweight, x_scale, weight_scale, bias)
        return out

    @property
    def method_name(self):
        return "fp8w8a8-vllm"

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(
            expert_prefix + (out_dim, in_dim), dtype=torch.float8_e4m3fn
        ).to(device=self.target_device)
        weight_scale = torch.empty(
            expert_prefix + (out_dim,), dtype=torch.float32
        ).to(device=self.target_device)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)

        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=out_dims,
            weight_scale_split_dim=-1,
        )
        return mm_param, mm_param_list


class FP8w8a8PerTensorQuantizationMethod(BaseQuantizationMethod):
    """Common weight and activation quantization for FP8 per-tensor GEMMs.

    A fused dense projection may be exposed as several ``WeightPack`` objects
    during checkpoint loading (for example, the gate and up projections). The
    packs are views of one fused runtime weight and therefore must be quantized
    together with one scale. Private ``_ptq_*`` attributes coordinate that
    deferred loading path until every source tensor is available.
    """

    def __init__(self):
        super().__init__()
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def _fp8_ptq_quant(self, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize a complete weight tensor with one FP8 E4M3 scale."""
        weight = weight.float().cuda(self.device_id_)
        fp8_e4m3_max = torch.finfo(torch.float8_e4m3fn).max
        # Map the largest absolute weight to the largest finite E4M3 value. The
        # lower bound keeps an all-zero tensor from producing a zero divisor.
        scale = weight.abs().max() / fp8_e4m3_max
        scale = torch.clamp(scale, min=torch.finfo(torch.float32).tiny)
        qweight = (weight / scale).clamp(min=-fp8_e4m3_max, max=fp8_e4m3_max).to(dtype=torch.float8_e4m3fn)
        return qweight, scale.reshape(-1)

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        qweight, weight_scale = self._fp8_ptq_quant(weight)
        output.weight.copy_(qweight)
        # The logical scale is always a single value. Triton and Cutlass store it
        # as one element, whereas the SGL GEMM API requires an [N] scale buffer.
        # Tensor.copy_ broadcasts the scalar into that backend-specific storage
        # without changing the per-tensor quantization semantics.
        output.weight_scale.copy_(weight_scale)
        return

    def load_weight(self, weight: torch.Tensor, weight_pack: WeightPack) -> None:
        # A pack without staging metadata represents a complete weight, so the
        # standard loader can quantize it immediately. Split packs instead defer
        # quantization through their shared parent pack.
        parent_pack = getattr(weight_pack, "_ptq_parent_pack", None)
        if parent_pack is None:
            super().load_weight(weight, weight_pack)
            return

        # Checkpoint loaders may populate sibling projections concurrently. The
        # parent lock protects the loaded flags and guarantees that exactly one
        # thread performs the final fused quantization and metadata cleanup.
        with parent_pack._ptq_staged_lock:
            if parent_pack._ptq_finalized:
                return
            staged_view = weight_pack._ptq_staged_view
            staged_view.copy_(weight.to(dtype=staged_view.dtype))
            weight_pack._ptq_staged_loaded = True
            if all(child_pack._ptq_staged_loaded for child_pack in parent_pack._ptq_child_packs):
                # Quantizing each child independently would produce different
                # scales for slices of the same fused GEMM weight. Quantize the
                # assembled buffer once so every output channel uses the scale
                # stored on the parent pack.
                self.quantize(parent_pack._ptq_staging_buffer, parent_pack)
                parent_pack.load_ok = [True, True, True]
                for child_pack in parent_pack._ptq_child_packs:
                    child_pack.load_ok = [True, True, True]
                parent_pack._ptq_finalized = True

                # The full-precision CPU staging allocation is needed only while
                # checkpoint shards are arriving. Drop all parent/child metadata
                # after quantization so it cannot retain memory for inference.
                child_packs = parent_pack._ptq_child_packs
                del parent_pack._ptq_staging_buffer
                del parent_pack._ptq_child_packs
                for child_pack in child_packs:
                    del child_pack._ptq_parent_pack
                    del child_pack._ptq_staged_view
                    del child_pack._ptq_staged_loaded
        return

    def _dynamic_quant_input(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import (
            lightllm_per_token_group_quant_fp8,
        )

        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale
        m = input_tensor.shape[0]
        k = input_tensor.shape[-1]
        n = qweight.shape[1]
        # Per-token activation quantization is the group-quantization case where
        # group_size equals the full K dimension. Call the LightLLM Triton kernel
        # directly because the generic wrapper may dispatch to the SGL kernel,
        # which rejects group_size == K.
        alloc_func = self.cache_manager.empty if use_custom_tensor_mananger else torch.empty
        x_q = alloc_func((m, k), dtype=torch.float8_e4m3fn, device=input_tensor.device)
        x_scale = alloc_func((m, 1), dtype=torch.float32, device=input_tensor.device)
        lightllm_per_token_group_quant_fp8(input_tensor, k, x_q, x_scale)
        assert bias is None, f"Bias addition is not supported in {self.method_name} for now"
        return qweight, weight_scale, x_q, x_scale, m, n

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        if num_experts != 1:
            raise NotImplementedError("FP8 per-tensor quantization currently supports dense weights only")
        if isinstance(out_dims, int):
            out_dims = [out_dims]
        out_dim = sum(out_dims)
        weight = torch.empty((out_dim, in_dim), dtype=torch.float8_e4m3fn, device=f"cuda:{device_id}")
        weight_scale = self._create_weight_scale(out_dim, device_id)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        weight_splits = torch.split(weight, out_dims, dim=-2)
        mm_param_list = [WeightPack(weight=split_weight, weight_scale=weight_scale) for split_weight in weight_splits]
        if len(mm_param_list) > 1:
            # Checkpoints store fused projections as separate tensors, but this
            # method needs one scale for the concatenated runtime weight. Give
            # each child a view into a full-precision CPU staging buffer; the last
            # child loaded triggers one quantization of the complete parent pack.
            staging_buffer = torch.empty((out_dim, in_dim), dtype=dtype, device="cpu")
            mm_param._ptq_staging_buffer = staging_buffer
            mm_param._ptq_child_packs = mm_param_list
            mm_param._ptq_staged_lock = threading.Lock()
            mm_param._ptq_finalized = False
            staged_views = torch.split(staging_buffer, out_dims, dim=-2)
            for child_pack, staged_view in zip(mm_param_list, staged_views):
                child_pack._ptq_parent_pack = mm_param
                child_pack._ptq_staged_view = staged_view
                child_pack._ptq_staged_loaded = False
        return mm_param, mm_param_list

    def _create_weight_scale(self, out_dim: int, device_id: int) -> torch.Tensor:
        # Triton and Cutlass consume the logical per-tensor scale directly, so
        # their weight packs reserve only one element regardless of output size.
        return torch.empty((1,), dtype=torch.float32, device=f"cuda:{device_id}")


@QUANTMETHODS.register("fp8w8a8-pt-vllm", platform="cuda")
class FP8w8a8PerTensorVllmQuantizationMethod(FP8w8a8PerTensorQuantizationMethod):
    def __init__(self):
        super().__init__()
        if not HAS_VLLM:
            raise RuntimeError("fp8w8a8-pt-vllm requires vllm with cutlass_scaled_mm support")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight, weight_scale, x_q, x_scale, _, _ = self._dynamic_quant_input(
            input_tensor, weight_pack, use_custom_tensor_mananger, bias
        )
        result = vllm_ops.cutlass_scaled_mm(
            x_q, qweight, x_scale, weight_scale.reshape(1, 1).to(torch.float32), input_tensor.dtype
        )
        return out.copy_(result) if out is not None else result

    @property
    def method_name(self):
        return "fp8w8a8-pt-vllm"


@QUANTMETHODS.register("fp8w8a8-pt-sgl", platform="cuda")
class FP8w8a8PerTensorSglQuantizationMethod(FP8w8a8PerTensorQuantizationMethod):
    def __init__(self):
        super().__init__()
        if not _HAS_SGL_FP8:
            raise RuntimeError("fp8w8a8-pt-sgl requires sgl_kernel.fp8_scaled_mm support")

    def _create_weight_scale(self, out_dim: int, device_id: int) -> torch.Tensor:
        # SGL's scaled GEMM accepts only per-output-channel weight scales. Reserve
        # a contiguous [N] buffer; quantize() fills every entry with the same
        # scalar so this remains mathematically equivalent to per-tensor scaling.
        return torch.empty((out_dim,), dtype=torch.float32, device=f"cuda:{device_id}")

    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight, weight_scale, x_q, x_scale, _, _ = self._dynamic_quant_input(
            input_tensor, weight_pack, use_custom_tensor_mananger, bias
        )
        result = sgl_ops.fp8_scaled_mm(x_q, qweight, x_scale, weight_scale, input_tensor.dtype)
        return out.copy_(result) if out is not None else result

    @property
    def method_name(self):
        return "fp8w8a8-pt-sgl"


@QUANTMETHODS.register(["fp8w8a8-pt-triton", "fp8w8a8-pt"], platform="cuda")
class FP8w8a8PerTensorTritonQuantizationMethod(FP8w8a8PerTensorQuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from lightllm.common.basemodel.triton_kernel.quantization.scaled_mm_per_token_kernel import (
            fp8_scaled_mm_per_token,
        )

        qweight, weight_scale, x_q, x_scale, m, n = self._dynamic_quant_input(
            input_tensor, weight_pack, use_custom_tensor_mananger, bias
        )
        if out is None:
            if use_custom_tensor_mananger:
                out = self.cache_manager.alloc_tensor((m, n), input_tensor.dtype, device=input_tensor.device)
            else:
                out = torch.empty((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        return fp8_scaled_mm_per_token(
            x_q,
            qweight,
            x_scale,
            weight_scale,
            input_tensor.dtype,
            out,
        )

    @property
    def method_name(self):
        return "fp8w8a8-pt-triton"


class FP8w8a8B128QuantizationMethod(BaseQuantizationMethod):
    def __init__(self):
        super().__init__()
        self.block_size = 128
        self.weight_scale_suffix = "weight_scale_inv"
        self.has_weight_scale = True
        self.has_weight_zero_point = False

    def quantize(self, weight: torch.Tensor, output: WeightPack) -> None:
        from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_quant_kernel import weight_quant

        weight, scale = weight_quant(weight.to(device=output.weight.device), self.block_size)
        output.weight.copy_(weight)
        output.weight_scale.copy_(scale)
        return

    def _dynamic_quant_input(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from lightllm.common.basemodel.triton_kernel.quantization.fp8act_quant_kernel import per_token_group_quant_fp8

        qweight = weight_pack.weight.t()
        weight_scale = weight_pack.weight_scale.t()
        input_scale = None  # dynamic quantization for input tensor
        m, k = input_tensor.shape
        n = qweight.shape[1]
        alloc_func = torch.empty if not use_custom_tensor_mananger else self.cache_manager.empty
        if input_scale is None:
            qinput_tensor, input_scale = per_token_group_quant_fp8(
                input_tensor, self.block_size, dtype=qweight.dtype, alloc_func=alloc_func
            )
        if out is None:
            out = alloc_func((m, n), dtype=input_tensor.dtype, device=input_tensor.device)
        return qinput_tensor, qweight, input_scale, weight_scale, out

    def _create_weight(
        self, out_dims: Union[int, List[int]], in_dim: int, dtype: torch.dtype, device_id: int, num_experts: int = 1
    ) -> Tuple[WeightPack, List[WeightPack]]:
        out_dim = sum(out_dims) if isinstance(out_dims, list) else out_dims
        expert_prefix = (num_experts,) if num_experts > 1 else ()
        weight = torch.empty(
            expert_prefix + (out_dim, in_dim), dtype=torch.float8_e4m3fn).to(device=self.target_device)
        weight_scale = torch.empty(
            expert_prefix + (out_dim // self.block_size, in_dim // self.block_size), dtype=torch.float32
        ).to(device=self.target_device)
        mm_param = WeightPack(weight=weight, weight_scale=weight_scale)
        weight_scale_out_dims = [_out_dim // self.block_size for _out_dim in out_dims]
        mm_param_list = self._split_weight_pack(
            mm_param,
            weight_out_dims=out_dims,
            weight_split_dim=-2,
            weight_scale_out_dims=weight_scale_out_dims,
            weight_scale_split_dim=-2,
        )
        return mm_param, mm_param_list


@QUANTMETHODS.register("fp8w8a8-b128-vllm", platform="cuda")
class FP8w8a8B128VllmQuantizationMethod(FP8w8a8B128QuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qinput_tensor, qweight, input_scale, weight_scale, out = self._dynamic_quant_input(
            input_tensor, weight_pack, out, use_custom_tensor_mananger
        )
        if qweight.shape[1] % self.block_size != 0:
            raise ValueError(
                "fp8w8a8-b128-vllm requires the output dimension to be divisible by 128; "
                "use fp8w8a8-b128-triton instead"
            )
        input_scale = input_scale.t().contiguous().t()
        cutlass_scaled_mm(out, qinput_tensor, qweight, input_scale, weight_scale, bias)
        return out

    @property
    def method_name(self):
        return "fp8w8a8-b128-vllm"


@QUANTMETHODS.register(["fp8w8a8-b128-triton", "fp8w8a8-b128"], platform="cuda")
class FP8w8a8B128TritonQuantizationMethod(FP8w8a8B128QuantizationMethod):
    def apply(
        self,
        input_tensor: torch.Tensor,
        weight_pack: WeightPack,
        out: Optional[torch.Tensor] = None,
        workspace: Optional[torch.Tensor] = None,
        use_custom_tensor_mananger: bool = True,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_gemm_kernel import w8a8_block_fp8_matmul

        qinput_tensor, qweight, input_scale, weight_scale, out = self._dynamic_quant_input(
            input_tensor, weight_pack, out, use_custom_tensor_mananger
        )
        w8a8_block_fp8_matmul(
            qinput_tensor,
            qweight,
            input_scale,
            weight_scale,
            out,
            (self.block_size, self.block_size),
            dtype=input_tensor.dtype,
        )
        assert bias is None, f"Bias addition is not supported in {self.method_name} for now"
        return out

    @property
    def method_name(self):
        return "fp8w8a8-b128-triton"

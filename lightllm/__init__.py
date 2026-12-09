from lightllm.utils.device_utils import is_musa

if is_musa():
    import torchada  # noqa: F401
    import triton.language as tl

    # Triton 3.2.0+musa5.3.0 缺少 constexpr 元组下标，补齐 STRIDES[i] 的编译期求值。
    if not hasattr(tl.constexpr, "__getitem__"):

        def _constexpr_getitem(self, index):
            return tl.constexpr(self.value[index])

        tl.constexpr.__getitem__ = _constexpr_getitem

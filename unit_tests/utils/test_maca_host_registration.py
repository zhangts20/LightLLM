from types import SimpleNamespace

import pytest

from lightllm.utils import cpu_cache_host_register as register


@pytest.mark.parametrize(
    "version,has_shim,whole_region,prefix",
    [
        (3080, True, True, "cuda"),
        (3100, False, True, "mc"),
        (3079, True, False, "mc"),
        (3010, False, False, "mc"),
        (None, True, False, "mc"),
    ],
)
def test_maca_registration_selects_version_compatible_mapping(monkeypatch, version, has_shim, whole_region, prefix):
    calls = []

    class Function:
        def __init__(self, name):
            self.name = name

        def __call__(self, *args):
            calls.append(self.name)
            if self.name.endswith("GetDevicePointer"):
                args[0]._obj.value = 4096
            return 0

    def library(prefix):
        return SimpleNamespace(
            **{prefix + suffix: Function(prefix + suffix) for suffix in ("HostRegister", "HostGetDevicePointer")}
        )

    runtime, shim = library("mc"), library("cuda")
    queried = []

    def runtime_version(mc):
        queried.append(mc)
        return version

    # The Torch package label can disagree with the installed runtime.
    monkeypatch.setattr(register.torch.version, "maca", "3.1" if whole_region else "3.8", raising=False)
    monkeypatch.setattr(register, "get_maca_runtime_version", runtime_version)
    monkeypatch.setattr(register.ctypes, "CDLL", lambda path: shim if path.endswith("libsymbol_cu.so") else runtime)
    monkeypatch.setattr(register.os.path, "isfile", lambda path: has_shim and path.endswith("libsymbol_cu.so"))
    monkeypatch.setattr(register, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(register.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(register, "patch_mc_host_register_gpu_free_check", lambda: calls.append("legacy_patch"))
    operations = register._metax_ops()
    assert queried == [runtime]
    size = 32 * 1024 ** 3
    assert operations.host_register_mappings_are_contiguous() is whole_region
    assert operations.registration_chunk_bytes(size) == (
        size if whole_region else register.MACA_HOST_REGISTER_LIMIT_BYTES
    )
    operations.register_segment(4096, 0, 1024)
    assert operations.get_device_ptr(4096) == 4096
    assert prefix + "HostRegister" in calls
    assert ("legacy_patch" in calls) is not whole_region

"""在没导入过模型 KV 的进程里分配并注册 move buffer。

拼页的传输进程要先通过 CUDA IPC 导入模型 KV。maca 传输注册的是整段显存，
再由发起传输的进程 mcIpcOpenMemHandle 打开对端。导入过模型 KV 的进程不适合
再当这个发起方。buffer 放在子进程里注册。decode 侧的子进程持有目标显存，
prefill 拼完一页后请它 transfer_sync_read 一次。不再经过单独的 writer。
"""

import os
import queue
import threading
import time
import traceback
from typing import Tuple

import torch
import torch.multiprocessing as mp

from lightllm.utils.config_utils import get_num_key_value_heads
from lightllm.utils.device_utils import is_maca, kv_trans_use_p2p
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def use_separate_move_buffer(mode: str) -> bool:
    if not is_maca() or mode != "mooncake":
        return False
    protocol = os.environ.get("MOONCAKE_INITIALIZE_PROTOCOL", "").strip().lower()
    return protocol == "maca"


class MacaMoveExport:

    def __init__(self, proc: mp.Process, to_child: mp.Queue, from_child: mp.Queue, meta: dict):
        self.proc = proc
        self.to_child = to_child
        self.from_child = from_child
        self.session_id = meta["session_id"]
        self.buffer_ptr = meta["buffer_ptr"]
        self.buffer_len = meta["buffer_len"]
        self.scale_ptr = meta["scale_ptr"]
        self.scale_len = meta["scale_len"]
        self._lock = threading.Lock()

    def pull_into(self, src_session: str, src_addr: int, dst_page: int, which: str, length: int) -> int:
        # 只在持有这段显存的子进程里打开 prefill 的注册段。传输进程导入过模型 KV，不走这条。
        return self._call(
                ("pull", src_session, src_addr, dst_page, which, length),
                timeout=180,
            )

    def close(self) -> None:
        try:
            self.to_child.put(("stop",))
        except Exception:
            pass

    def _call(self, cmd, timeout: float = 60):
        with self._lock:
            if not self.proc.is_alive():
                raise RuntimeError(f"maca move export process exited: {self.proc.exitcode}")
            self.to_child.put(cmd)
            kind, payload = self.from_child.get(timeout=timeout)
        if kind != "ok":
            raise RuntimeError(payload)
        return payload


def start_maca_move_export():
    """在本进程第一次碰 CUDA 之前调用。子进程等 spec，自己再 set_device。

    父到子、子到父各一条队列。启动时先传 spec 和注册结果，之后同一对队列传 pull。
    """
    ctx = mp.get_context("spawn")
    to_child = ctx.Queue()
    from_child = ctx.Queue()
    proc = ctx.Process(target=_export_main, args=(to_child, from_child), daemon=True)
    proc.start()
    return to_child, from_child, proc


def alloc_separate_move_buffer(
    mem_manager,
    page_num: int,
    page_size: int,
    device_index: int,
    host_ip: str,
    export_slot: Tuple[mp.Queue, mp.Queue, mp.Process],
) -> Tuple[torch.Tensor, MacaMoveExport]:
    num_kv_head = get_num_key_value_heads(get_env_start_args().model_dir)
    kv_shape = (
        page_num,
        page_size,
        mem_manager.layer_num,
        2 * num_kv_head,
        mem_manager.head_dim,
    )
    scale_shape = None
    scale_dtype = None
    if getattr(mem_manager, "scale_buffer", None) is not None:
        scale_shape = kv_shape[:-1] + (mem_manager.scale_buffer.shape[-1],)
        scale_dtype = mem_manager.scale_dtype
    spec = {
        "device": device_index,
        "host_ip": host_ip,
        "kv_shape": kv_shape,
        "kv_dtype": mem_manager.dtype,
        "scale_shape": scale_shape,
        "scale_dtype": scale_dtype,
    }

    to_child, from_child, proc = export_slot
    to_child.put(spec)

    meta = _recv_ready(from_child, proc)
    if not meta.get("ok"):
        raise RuntimeError(f"maca move export failed: {meta.get('error')}")

    kv = _recv_ready(from_child, proc)
    scale = _recv_ready(from_child, proc) if scale_shape is not None else None

    mem_manager.kv_move_buffer = kv
    mem_manager._buffer_mem_indexes_tensors = [
        torch.empty((page_size,), dtype=torch.int64, device="cpu", pin_memory=True) for _ in range(page_num)
    ]
    if scale is not None:
        mem_manager.scale_move_buffer = scale
    if getattr(mem_manager, "linear_config", None) is not None:
        from lightllm.common.kv_cache_mem_manager.qwen3next_mem_manager import Qwen3NextLinearAttPageHelper

        Qwen3NextLinearAttPageHelper(mem_manager).assert_page_size()
    export = MacaMoveExport(proc, to_child, from_child, meta)
    logger.info(
        "maca move export pid=%s session=%s kv=%s bytes=%s scale_bytes=%s",
        proc.pid,
        export.session_id,
        tuple(kv.shape),
        export.buffer_len,
        export.scale_len,
    )
    return kv, export


def _recv_ready(from_child, proc, timeout: float = 180.0):
    deadline = time.time() + timeout
    while True:
        try:
            return from_child.get(timeout=1)
        except queue.Empty:
            if not proc.is_alive():
                raise RuntimeError(f"maca move export process exited before registering: {proc.exitcode}")
            if time.time() >= deadline:
                raise TimeoutError("maca move export process did not register the move buffer")


def _read_into_local_page(engine, kv, scale, src_session: str, src_addr: int, dst_page: int, which: str) -> None:
    tensor = kv if which == "kv" else scale
    page_bytes = tensor.nbytes // tensor.shape[0]
    local = tensor.data_ptr() + dst_page * page_bytes
    ret = engine.transfer_sync_read(src_session, local, src_addr, page_bytes)
    if ret != 0:
        raise RuntimeError(f"transfer_sync_read failed: {ret}")
    torch.cuda.synchronize()


def _export_main(to_child, from_child) -> None:
    try:
        spec = to_child.get(timeout=1800)
    except queue.Empty:
        return
    try:
        import setproctitle

        setproctitle.setproctitle("lightllm::maca_move_export")
        torch.cuda.set_device(spec["device"])
        if kv_trans_use_p2p():
            from lightllm.server.router.model_infer.mode_backend.pd.p2p_fix import reduce_tensor

            mp.reductions.reduce_tensor.__code__ = reduce_tensor.__code__
        kv = torch.empty(tuple(spec["kv_shape"]), dtype=spec["kv_dtype"], device="cuda")
        scale = None
        if spec["scale_shape"] is not None:
            scale = torch.empty(tuple(spec["scale_shape"]), dtype=spec["scale_dtype"], device="cuda")
        from lightllm.server.router.model_infer.mode_backend.pd.mooncake_kv_transporter import (
            resolve_mooncake_protocol,
        )
        from mooncake.engine import TransferEngine

        selected = os.environ.get("MOONCAKE_INITIALIZE_PROTOCOL", "maca")
        _, engine_protocol, _ = resolve_mooncake_protocol(selected)
        device_name = os.environ.get("MOONCAKE_INITIALIZE_DEVICES", "auto-discovery")

        engine = TransferEngine()
        ret = engine.initialize(spec["host_ip"], "P2PHANDSHAKE", engine_protocol, device_name)
        if ret != 0:
            raise RuntimeError(f"export engine initialize failed: {ret}")

        ret = engine.register_memory(kv.data_ptr(), kv.nbytes)
        if ret != 0:
            raise RuntimeError(f"export register kv failed: {ret}")

        scale_ptr = 0
        scale_len = 0
        if scale is not None:
            scale_ptr = scale.data_ptr()
            scale_len = scale.nbytes
            ret = engine.register_memory(scale_ptr, scale_len)
            if ret != 0:
                raise RuntimeError(f"export register scale failed: {ret}")
        from_child.put(
            {
                "ok": True,
                "session_id": f"{spec['host_ip']}:{engine.get_rpc_port()}",
                "buffer_ptr": kv.data_ptr(),
                "buffer_len": kv.nbytes,
                "scale_ptr": scale_ptr,
                "scale_len": scale_len,
            }
        )
        from_child.put(kv)
        if scale is not None:
            from_child.put(scale)
    except Exception:
        from_child.put({"ok": False, "error": traceback.format_exc()})
        return

    while True:
        if os.getppid() == 1:
            return
        try:
            cmd = to_child.get(timeout=1)
        except queue.Empty:
            continue
        if cmd[0] == "stop":
            return
        try:
            _, src_session, src_addr, dst_page, which, _ = cmd
            _read_into_local_page(engine, kv, scale, src_session, int(src_addr), int(dst_page), which)
            from_child.put(("ok", 1))
        except Exception as exc:
            logger.exception("maca pull failed")
            from_child.put(("err", str(exc)))

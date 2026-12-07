import copy
import errno
import os
import pickle
import queue
import threading
import time
import torch
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    from mooncake.engine import TransferEngine
except ImportError:
    raise ImportError("Mooncake is not installed. Please install it using `pip install mooncake-transfer-engine`")

import rpyc
from rpyc.utils.classic import obtain
from rpyc.utils.server import ThreadedServer

from lightllm.server.pd_io_struct import PDChunckedTransTask, PDAgentMetadata
from lightllm.utils.device_utils import is_maca
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.net_utils import get_hostname_ip

logger = init_logger(__name__)


def _assign_env(name: str, value: Optional[str]) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def resolve_mooncake_protocol(protocol: str) -> Tuple[str, str, bool]:
    """把 MOONCAKE_INITIALIZE_PROTOCOL 收成 maca、rdma、tcp 里的一个。

    MACA 上引擎不看这个字符串，它看 MC_MACA_HOST_TRANSPORT 和 MC_FORCE_TCP。
    这里在 TransferEngine.initialize 之前把那两个变量设好。
    返回 (对外的协议名, 传给 initialize 的协议名, 是否把页先落到 pinned host)。
    """
    selected = protocol.strip().lower()
    if not is_maca():
        if selected not in ("rdma", "tcp"):
            raise ValueError(f"MOONCAKE_INITIALIZE_PROTOCOL must be rdma or tcp, got {protocol!r}")
        return selected, selected, False

    if selected == "maca":
        _assign_env("MC_MACA_HOST_TRANSPORT", None)
        _assign_env("MC_FORCE_TCP", None)
        # 引擎只认 rdma 和 tcp。两个变量都清掉时，无论传哪个，装上的都是 MacaTransport。
        return selected, "rdma", False

    if selected == "rdma":
        _assign_env("MC_MACA_HOST_TRANSPORT", "1")
        _assign_env("MC_FORCE_TCP", None)
        return selected, "rdma", True

    if selected == "tcp":
        _assign_env("MC_MACA_HOST_TRANSPORT", "1")
        _assign_env("MC_FORCE_TCP", "1")
        return selected, "tcp", True

    raise ValueError(f"MOONCAKE_INITIALIZE_PROTOCOL must be maca, rdma, or tcp, got {protocol!r}")


@dataclass
class MooncakeAgentMetadata:
    agent_name: str
    session_id: str
    host_ip: str
    control_port: int
    buffer_ptr: int = 0
    page_len: int = 0
    scale_ptr: int = 0
    scale_page_len: int = 0
    # 只放在上报给 prefill 的那一份里。key 是本节点的 tp rank，value 是该 rank 的 agent_metadata。
    peers: Optional[Dict[int, bytes]] = None


class MooncakeKVTransporter:

    def __init__(
        self,
        node_id: int,
        tp_idx: int,
        kv_move_buffer: torch.Tensor,
        host_ip: Optional[str] = None,
        protocol: str = "rdma",
        control_port_min: int = 30000,
        control_port_max: int = 40000,
        maca_export=None,
    ):
        self.node_id = node_id
        self.tp_idx = tp_idx
        self.host_ip = host_ip or get_hostname_ip()
        assert self.host_ip is not None, "Can not get host ip for MooncakeKVTransporter"
        self.num_pages = kv_move_buffer.shape[0]
        self.maca_export = maca_export
        self.gpu_buffer = kv_move_buffer

        if maca_export is not None:
            # buffer 注册在没导入过小页 KV 的子进程里。这里的 data_ptr 是本进程映射，不能拿去 register。
            self.stage_on_host = False
            self.engine = None
            self.host_buffer = None
            self.session_id = maca_export.session_id
            self.buffer_ptr = maca_export.buffer_ptr
            self.buffer_len = maca_export.buffer_len
            logger.info(
                "Mooncake KV protocol maca, isolated export pid %s, session %s, buffer %s",
                maca_export.proc.pid,
                self.session_id,
                hex(self.buffer_ptr),
            )
        else:
            self.engine = TransferEngine()

            # https://kvcache-ai.github.io/Mooncake/getting_started/supported-protocols.html
            # maca、rdma、tcp 三选一。MACA 上由 resolve_mooncake_protocol 写成引擎真正读取的环境变量。
            selected = os.environ.get("MOONCAKE_INITIALIZE_PROTOCOL", protocol)
            protocol, engine_protocol, self.stage_on_host = resolve_mooncake_protocol(selected)
            # 预设值空自动发现或指定设备。只有 rdma 会用到这块网卡。
            device_name = os.environ.get("MOONCAKE_INITIALIZE_DEVICES", "auto-discovery")
            logger.info(
                "Mooncake KV protocol %s, engine protocol %s, stage_on_host %s, device %s",
                protocol,
                engine_protocol,
                self.stage_on_host,
                device_name,
            )
            ret = self.engine.initialize(self.host_ip, "P2PHANDSHAKE", engine_protocol, device_name)
            if ret != 0:
                raise RuntimeError(
                    f"Failed to initialize Mooncake engine: {ret}, "
                    f"protocol={protocol}, engine_protocol={engine_protocol}, device_name={device_name}"
                )

            # The session id is used to identify the session between the two nodes
            self.session_id = f"{self.host_ip}:{self.engine.get_rpc_port()}"

            if self.stage_on_host:
                self.host_buffer = torch.empty(kv_move_buffer.shape, dtype=kv_move_buffer.dtype, pin_memory=True)
                self.buffer_ptr = self.host_buffer.data_ptr()
                self.buffer_len = self.host_buffer.nbytes
            else:
                self.host_buffer = None
                self.buffer_ptr = kv_move_buffer.data_ptr()
                self.buffer_len = kv_move_buffer.nbytes
            self.page_len = self.buffer_len // self.num_pages

            # Single buffer here; use batch_register_memory if registering multiple regions at once
            ret = self.engine.register_memory(self.buffer_ptr, self.buffer_len)
            if ret != 0:
                raise RuntimeError(f"Failed to register Mooncake memory: {ret}")

        if maca_export is not None:
            self.page_len = self.buffer_len // self.num_pages

        self.control_channel = _MooncakeControlChannel(
            host_ip=self.host_ip,
            port_min=control_port_min,
            port_max=control_port_max,
        )

        start_args = get_env_start_args()
        self.is_prefill_node = start_args.run_mode == "prefill"
        if self.maca_export is not None and not self.is_prefill_node:
            self.control_channel.pull_handler = self._serve_maca_pull
        self.world_size = start_args.tp // start_args.nnodes
        self.remote_agents: Dict[str, PDAgentMetadata] = {}
        self._copy_events: Dict[tuple, tuple] = {}
        self._copy_lock = threading.Lock()
        self._scale_registered = False
        self.scale_host = None
        self.scale_gpu = None

    @property
    def agent_name(self) -> str:
        return f"{self.node_id}_{self.tp_idx}"

    @property
    def agent_metadata(self) -> bytes:
        # scale 可能在建 transporter 之后才挂上。打进 metadata 之前注册，prefill 才看得到 scale 地址。
        self._ensure_scale_registered()
        return pickle.dumps(
            MooncakeAgentMetadata(
                agent_name=self.agent_name,
                session_id=self.session_id,
                host_ip=self.host_ip,
                control_port=self.control_channel.port,
                buffer_ptr=self.buffer_ptr,
                page_len=self.page_len,
                scale_ptr=self.scale_ptr if self._scale_registered else 0,
                scale_page_len=self.scale_page_len if self._scale_registered else 0,
            )
        )

    def _need_maca_peers(self) -> bool:
        # 非 MACA 的 Mooncake 每个 rank 自己连对端，没有这份文件。TP=1 也只有一张卡。
        return is_maca() and self.world_size > 1 and not self.is_prefill_node

    def refresh_maca_decode_agent(self) -> None:
        # 发布时 agent_metadata 会先注册 scale。文件里带的是这张卡自己的地址。
        if not self._need_maca_peers():
            return
        self._publish_maca_decode_agent()

    def _decode_agent_path(self, rank: int) -> str:
        uid = os.environ.get("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "0")
        return f"/tmp/lightllm_{uid}_mooncake_decode_agent_{rank}"

    def _publish_maca_decode_agent(self) -> None:
        path = self._decode_agent_path(self.tp_idx)
        tmp = path + ".tmp"
        payload = self.agent_metadata
        with open(tmp, "wb") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
        logger.info(f"published mooncake decode agent rank={self.tp_idx} port={self.control_channel.port}")

    def decode_agent_table(self) -> Dict[int, bytes]:
        cached = getattr(self, "_decode_agents", None)
        if cached is not None:
            return cached
        deadline = time.time() + 30
        table: Dict[int, bytes] = {}
        for rank in range(self.world_size):
            path = self._decode_agent_path(rank)
            while not os.path.exists(path):
                if time.time() >= deadline:
                    raise TimeoutError(f"mooncake decode agent rank {rank} was not published within 30s")
                time.sleep(0.02)
            with open(path, "rb") as fp:
                table[rank] = fp.read()
        self._decode_agents = table
        return table

    def agent_metadata_for_prefill(self) -> bytes:
        # prefill 每个 rank 只把 KV 送给同号 decode rank。不带 peers 时四张卡会打到同一张 decode 卡上。
        if not is_maca() or self.world_size <= 1:
            return self.agent_metadata
        meta: MooncakeAgentMetadata = pickle.loads(self.agent_metadata)
        meta.peers = self.decode_agent_table()
        return pickle.dumps(meta)

    def _ensure_scale_registered(self) -> None:
        if self._scale_registered:
            return
        pages = getattr(self, "scale_move_buffer", None)
        if pages is None:
            return
        if self.maca_export is not None:
            if not self.maca_export.scale_ptr:
                raise RuntimeError("scale move buffer is set but the export process did not register one")
            self.scale_ptr = self.maca_export.scale_ptr
            self.scale_len = self.maca_export.scale_len
            self.scale_page_len = self.scale_len // self.num_pages
            self._scale_registered = True
            return
        self.scale_gpu = pages
        if self.stage_on_host:
            self.scale_host = torch.empty(pages.shape, dtype=pages.dtype, pin_memory=True)
            self.scale_ptr = self.scale_host.data_ptr()
            self.scale_len = self.scale_host.nbytes
        else:
            self.scale_host = None
            self.scale_ptr = pages.data_ptr()
            self.scale_len = pages.nbytes
        self.scale_page_len = self.scale_len // self.num_pages
        ret = self.engine.register_memory(self.scale_ptr, self.scale_len)
        if ret != 0:
            raise RuntimeError(f"Failed to register Mooncake scale memory: {ret}")
        self._scale_registered = True

    def get_new_notifs(self) -> Dict[str, List[bytes]]:
        notifs: Dict[str, List[bytes]] = {}
        for notify in self.control_channel.get_notifs():
            notifs.setdefault(self._get_notify_source_agent_name(notify), []).append(notify)
        return notifs

    def _get_notify_source_agent_name(self, notify: bytes) -> str:
        notify_obj = pickle.loads(notify)
        assert isinstance(notify_obj, PDChunckedTransTask), type(notify_obj)

        if notify_obj.error_info is not None:
            if notify_obj.decode_agent_name and notify_obj.decode_agent_name != self.agent_name:
                return notify_obj.decode_agent_name
            assert notify_obj.prefill_agent_name is not None
            return notify_obj.prefill_agent_name

        if notify_obj.write_stage == "request":
            assert notify_obj.prefill_agent_name is not None
            return notify_obj.prefill_agent_name

        if notify_obj.write_stage == "ready":
            assert notify_obj.decode_agent_name is not None
            return notify_obj.decode_agent_name

        if notify_obj.write_stage == "done":
            assert notify_obj.prefill_agent_name is not None
            return notify_obj.prefill_agent_name

        raise AssertionError(f"unexpected notify stage: {notify_obj.write_stage}")

    def connect_add_remote_agent(self, remote_agent: PDAgentMetadata):
        if remote_agent.agent_name in self.remote_agents:
            return

        metadata: MooncakeAgentMetadata = pickle.loads(remote_agent.agent_metadata)
        assert metadata.agent_name == remote_agent.agent_name

        self.remote_agents[remote_agent.agent_name] = remote_agent

    def _ensure_remote_agent(self, remote_agent_name: str, trans_task: PDChunckedTransTask):
        if remote_agent_name not in self.remote_agents:
            if remote_agent_name == trans_task.decode_agent_name:
                self.connect_add_remote_agent(trans_task.create_decode_agent_obj())
            else:
                self.connect_add_remote_agent(trans_task.create_prefill_agent_obj())

    def _get_remote_metadata(self, remote_agent_name: str) -> MooncakeAgentMetadata:
        remote_agent = self.remote_agents[remote_agent_name]
        return pickle.loads(remote_agent.agent_metadata)

    def _send_task_notif(self, remote_agent_name: str, trans_task: PDChunckedTransTask):
        self._ensure_remote_agent(remote_agent_name, trans_task)
        meta = self._get_remote_metadata(remote_agent_name)
        self.control_channel.send_notif(
            remote_agent_name,
            meta.host_ip,
            meta.control_port,
            pickle.dumps(trans_task),
        )

    def send_write_request_task_to_decode_node(self, trans_task: PDChunckedTransTask):
        self._ensure_remote_agent(trans_task.decode_agent_name, trans_task)

        new_trans_task: PDChunckedTransTask = copy.copy(trans_task)
        new_trans_task.write_stage = "request"
        new_trans_task.mem_indexes = None
        new_trans_task.xfer_handle = None
        new_trans_task.prefill_agent_name = self.agent_name
        new_trans_task.prefill_agent_metadata = self.agent_metadata
        new_trans_task.prefill_num_pages = self.num_pages
        new_trans_task.prefill_page_reg_desc = b""

        self._send_task_notif(trans_task.decode_agent_name, new_trans_task)

    def send_write_ready_task_to_prefill_node(self, trans_task: PDChunckedTransTask):
        self._ensure_remote_agent(trans_task.prefill_agent_name, trans_task)

        new_trans_task: PDChunckedTransTask = copy.copy(trans_task)
        new_trans_task.write_stage = "ready"
        new_trans_task.mem_indexes = None
        new_trans_task.xfer_handle = None
        new_trans_task.decode_agent_name = self.agent_name
        new_trans_task.decode_agent_metadata = self.agent_metadata
        new_trans_task.decode_num_pages = self.num_pages
        new_trans_task.decode_page_reg_desc = b""

        self._send_task_notif(trans_task.prefill_agent_name, new_trans_task)

    def send_write_done_task_to_decode_node(self, trans_task: PDChunckedTransTask):
        self._ensure_remote_agent(trans_task.decode_agent_name, trans_task)

        new_trans_task: PDChunckedTransTask = copy.copy(trans_task)
        new_trans_task.write_stage = "done"
        new_trans_task.mem_indexes = None
        new_trans_task.xfer_handle = None
        new_trans_task.prefill_agent_name = self.agent_name
        new_trans_task.prefill_agent_metadata = self.agent_metadata
        new_trans_task.prefill_num_pages = self.num_pages
        new_trans_task.prefill_page_reg_desc = b""

        self._send_task_notif(trans_task.decode_agent_name, new_trans_task)

    def send_error_info_to_prefill_node(self, trans_task: PDChunckedTransTask):
        if trans_task.prefill_agent_name is None:
            return
        self._ensure_remote_agent(trans_task.prefill_agent_name, trans_task)

        new_trans_task: PDChunckedTransTask = copy.copy(trans_task)
        new_trans_task.write_stage = "error"
        new_trans_task.mem_indexes = None
        new_trans_task.xfer_handle = None
        new_trans_task.decode_agent_name = self.agent_name
        new_trans_task.decode_agent_metadata = self.agent_metadata
        new_trans_task.decode_num_pages = self.num_pages
        new_trans_task.decode_page_reg_desc = b""

        self._send_task_notif(trans_task.prefill_agent_name, new_trans_task)

    def send_error_info_to_decode_node(self, trans_task: PDChunckedTransTask):
        self._ensure_remote_agent(trans_task.decode_agent_name, trans_task)

        new_trans_task: PDChunckedTransTask = copy.copy(trans_task)
        new_trans_task.write_stage = "error"
        new_trans_task.mem_indexes = None
        new_trans_task.xfer_handle = None
        new_trans_task.prefill_agent_name = self.agent_name
        new_trans_task.prefill_agent_metadata = self.agent_metadata
        new_trans_task.prefill_num_pages = self.num_pages
        new_trans_task.prefill_page_reg_desc = b""

        self._send_task_notif(trans_task.decode_agent_name, new_trans_task)

    def _copy_event_key(self, trans_task: PDChunckedTransTask):
        return (
            trans_task.request_id,
            trans_task.page_kind,
            trans_task.start_kv_index,
            trans_task.end_kv_index,
            trans_task.src_page_index,
        )

    def note_maca_copy_event(self, trans_task: PDChunckedTransTask, event, consumers: int = 1) -> None:
        # 页拷贝和发给 decode 的请求重叠。TCP 写之前要等这次拷贝，多路发送不能被第一路取走。
        if trans_task.src_page_index is None:
            return
        key = self._copy_event_key(trans_task)
        with self._copy_lock:
            current = self._copy_events.get(key)
            if current is None:
                self._copy_events[key] = (event, consumers)
                return
            kept, left = current
            self._copy_events[key] = (kept, max(left, consumers))

    def take_maca_copy_event(self, trans_task: PDChunckedTransTask):
        if trans_task.src_page_index is None:
            return None
        key = self._copy_event_key(trans_task)
        with self._copy_lock:
            current = self._copy_events.get(key)
            if not current:
                return None
            event, left = current
            if left <= 1:
                self._copy_events.pop(key, None)
            else:
                self._copy_events[key] = (event, left - 1)
            return event

    def finish_maca_copy(self, trans_task: PDChunckedTransTask) -> None:
        if trans_task.src_page_index is None:
            return
        key = self._copy_event_key(trans_task)
        with self._copy_lock:
            current = self._copy_events.pop(key, None)
        if current is None:
            return
        current[0].synchronize()

    def write_blocks_paged(self, trans_task: PDChunckedTransTask):
        self._ensure_remote_agent(trans_task.decode_agent_name, trans_task)
        assert trans_task.src_page_index is not None and trans_task.dst_page_index is not None
        copy_event = self.take_maca_copy_event(trans_task)
        if copy_event is not None:
            copy_event.synchronize()

        decode_meta: MooncakeAgentMetadata = pickle.loads(trans_task.decode_agent_metadata)
        if not decode_meta.buffer_ptr or decode_meta.page_len != self.page_len:
            raise RuntimeError(
                f"decode agent {trans_task.decode_agent_name} has no usable mooncake buffer address"
            )
        need_scale = trans_task.page_kind == "kv" and bool(decode_meta.scale_ptr)
        if need_scale:
            self._ensure_scale_registered()
            if not self._scale_registered or decode_meta.scale_page_len != self.scale_page_len:
                raise RuntimeError("decode published a scale page but this prefill rank has no matching scale buffer")

        src_page = trans_task.src_page_index
        dst_page = trans_task.dst_page_index
        if self.stage_on_host:
            self.host_buffer[src_page].copy_(self.gpu_buffer[src_page])
            if need_scale:
                self.scale_host[src_page].copy_(self.scale_gpu[src_page])
            torch.cuda.current_stream().synchronize()
        if self.maca_export is not None:
            # pull 返回时这一页已经读完，kv 和 scale 不用再轮询。
            self._request_maca_pull(decode_meta, "kv", src_page, dst_page, self.page_len)
            if not need_scale:
                return 1
            return self._request_maca_pull(decode_meta, "scale", src_page, dst_page, self.scale_page_len)
        # 只把最后一个 batch id 交回去轮询。scale 必须等 kv 写完再提交，否则 kv 还在飞就被当成完成。
        # TCP 同一条链路上叠两个 write 时，前一个也会一直停在 PROC。
        dst_addr = decode_meta.buffer_ptr + dst_page * decode_meta.page_len
        src_addr = self.buffer_ptr + src_page * self.page_len
        kv_id = self._submit_write(decode_meta.session_id, src_addr, dst_addr, self.page_len)
        if not need_scale:
            return kv_id
        self._wait_write(kv_id)
        return self._submit_write(
            decode_meta.session_id,
            self.scale_ptr + src_page * self.scale_page_len,
            decode_meta.scale_ptr + dst_page * decode_meta.scale_page_len,
            self.scale_page_len,
        )

    def _request_maca_pull(
        self,
        decode_meta: MooncakeAgentMetadata,
        which: str,
        src_page: int,
        dst_page: int,
        length: int,
    ) -> int:
        # decode 的导出进程持有目标页，直接从 prefill 已注册的那一页读。读完才返回。
        base = self.buffer_ptr if which == "kv" else self.scale_ptr
        src_addr = base + src_page * length
        self.control_channel.pull_page(
            decode_meta.agent_name,
            decode_meta.host_ip,
            decode_meta.control_port,
            self.session_id,
            src_addr,
            dst_page,
            which,
            length,
        )
        # pull 返回时传输已经结束。调用方仍按 batch id 轮询，固定返回完成。
        return 1

    def _serve_maca_pull(self, src_session: str, src_addr: int, dst_page: int, which: str, length: int) -> int:
        return self.maca_export.pull_into(src_session, src_addr, dst_page, which, length)

    def materialize_maca_page(self, page_index, page_kind: str) -> None:
        # TCP 写进的是 pinned host。读回显存缓存之前先拷回这张卡。
        if not self.stage_on_host or page_index is None:
            return
        if page_kind in ("kv", "linear_att_state"):
            self.gpu_buffer[page_index].copy_(self.host_buffer[page_index], non_blocking=True)
        if page_kind == "kv" and self.scale_host is not None:
            self.scale_gpu[page_index].copy_(self.scale_host[page_index], non_blocking=True)

    def _wait_write(self, batch_id: int, timeout: float = 30.0) -> None:
        deadline = time.time() + timeout
        while True:
            status = self._transfer_status(batch_id)
            if status == 1:
                return
            if status in (-1, -2):
                raise RuntimeError(f"mooncake write {batch_id} failed, status={status}")
            if time.time() >= deadline:
                raise TimeoutError(f"mooncake write {batch_id} still running after {timeout}s, status={status}")
            time.sleep(0.001)

    def _transfer_status(self, batch_id: int) -> int:
        if self.maca_export is not None:
            return 1
        return self.engine.transfer_check_status(batch_id)

    def _submit_write(self, session_id: str, src_addr: int, dst_addr: int, length: int) -> int:
        # https://kvcache-ai.github.io/Mooncake/api-reference/python/transfer-engine.html#transfer-submit-write
        batch_id = self.engine.transfer_submit_write(session_id, src_addr, dst_addr, length)
        # Batch ID for tracking this submit, or 0 on failure.
        # Older versions may also return other failure values, e.g. C++ uint64_t(-1) as (1<<64)-1 in Python.
        if batch_id in (0, (1 << 64) - 1) or (isinstance(batch_id, int) and batch_id < 0):
            raise RuntimeError(f"Failed to submit async write to decode node: {batch_id}")

        return batch_id

    def check_task_status(self, trans_task: PDChunckedTransTask) -> str:
        assert trans_task.xfer_handle is not None
        # https://kvcache-ai.github.io/Mooncake/api-reference/python/transfer-engine.html#transfer-check-status
        status = self._transfer_status(trans_task.xfer_handle)
        # 1: Transfer completed successfully
        if status == 1:
            return "DONE"
        # -1: Transfer failed, -2: Transfer timed out
        if status in (-1, -2):
            return "ERR"
        # 0: Transfer still in progress
        return "PROC"

    def release_xfer_handle(self, handle: int) -> None:
        return

    def remove_remote_agent(self, peer_name: str) -> None:
        if peer_name in self.remote_agents:
            self.remote_agents.pop(peer_name)
        else:
            pass

    def shutdown(self) -> None:
        self.remote_agents.clear()
        if self.maca_export is not None:
            self.maca_export.close()
        else:
            try:
                self.engine.unregister_memory(self.buffer_ptr, self.buffer_len)
            except Exception:
                pass
            if self._scale_registered:
                try:
                    self.engine.unregister_memory(self.scale_ptr, self.scale_len)
                except Exception:
                    pass

        self.control_channel.close()


class _MooncakeControlService(rpyc.Service):

    def __init__(self, channel: "_MooncakeControlChannel") -> None:
        super().__init__()

        self.channel = channel

    def exposed_push_notif(self, payload: bytes) -> None:
        payload = obtain(payload)
        self.channel.notif_queue.put(payload)

    def exposed_pull_page(self, src_session: str, src_addr: int, dst_page: int, which: str, length: int) -> int:
        handler = self.channel.pull_handler
        if handler is None:
            raise RuntimeError("decode node is not serving maca pulls")
        return handler(src_session, src_addr, dst_page, which, length)


class _MooncakeControlChannel:

    def __init__(self, host_ip: str, port_min: int, port_max: int) -> None:
        self.notif_queue: "queue.Queue[bytes]" = queue.Queue()
        self.pull_handler = None
        self._conn_lock = threading.Lock()
        self._conns: Dict[Tuple[str, str, int], rpyc.Connection] = {}
        self._conn_call_locks: Dict[Tuple[str, str, int], threading.Lock] = {}
        self._server, self.port = self._start_server(host_ip, port_min, port_max)

    def _start_server(self, host_ip: str, port_min: int, port_max: int) -> Tuple[ThreadedServer, int]:
        last_error = None
        for cur_port in range(port_min, port_max + 1):
            server = None
            try:
                server = ThreadedServer(
                    _MooncakeControlService(self),
                    hostname=host_ip,
                    port=cur_port,
                    protocol_config={
                        "allow_pickle": True,
                        "allow_all_attrs": True,
                        "allow_getattr": True,
                        "allow_setattr": True,
                    },
                )
                # listen 必须在当前线程做完。start() 把 listen 丢到后台时，
                # SO_REUSEADDR 会让同机的另一个进程也 bind 成功，连接会打到错误的 rank。
                server._listen()
                server._register()
            except OSError as e:
                last_error = e
                if server is not None:
                    try:
                        server.listener.close()
                    except Exception:
                        pass
                if e.errno == errno.EADDRINUSE:
                    continue
                logger.warning(f"Create Mooncake RPyC control channel on {host_ip}:{cur_port} failed: {e}")
                continue
            threading.Thread(target=self._accept_loop, args=(server,), daemon=True).start()
            logger.info(f"Mooncake RPyC control channel listen on {host_ip}:{cur_port}")
            return server, cur_port
        raise RuntimeError(
            f"can not allocate Mooncake control port in [{port_min}, {port_max}]"
        ) from last_error

    @staticmethod
    def _accept_loop(server: ThreadedServer) -> None:
        try:
            while server.active:
                server.accept()
        except EOFError:
            pass
        finally:
            server.close()

    def close(self) -> None:
        with self._conn_lock:
            for conn in self._conns.values():
                try:
                    conn.close()
                except Exception:
                    pass
            self._conns.clear()
            self._conn_call_locks.clear()
        self._server.close()

    def get_notifs(self) -> List[bytes]:
        notifs = []
        while True:
            try:
                notifs.append(self.notif_queue.get_nowait())
            except queue.Empty:
                break
        return notifs

    def send_notif(self, peer_name: str, host_ip: str, port: int, payload: bytes) -> None:
        self._call(peer_name, host_ip, port, "push_notif", payload)

    def pull_page(
        self,
        peer_name: str,
        host_ip: str,
        port: int,
        src_session: str,
        src_addr: int,
        dst_page: int,
        which: str,
        length: int,
    ) -> int:
        status = self._call(
            peer_name,
            host_ip,
            port,
            "pull_page",
            src_session,
            src_addr,
            dst_page,
            which,
            length,
        )
        return status

    def _call(self, peer_name: str, host_ip: str, port: int, method: str, *args):
        conn_key = (peer_name, host_ip, port)
        with self._conn_lock:
            conn = self._conns.get(conn_key)
            if conn is None:
                conn = rpyc.connect(
                    host_ip,
                    port,
                    config={
                        "allow_pickle": True,
                        "allow_all_attrs": True,
                        "allow_getattr": True,
                        "allow_setattr": True,
                        "sync_request_timeout": 180,
                    },
                )
                self._conns[conn_key] = conn
            call_lock = self._conn_call_locks.setdefault(conn_key, threading.Lock())
        # 读一页会停在这条连接上。锁只包住这一条连接，别挡住发往其他 rank 的通知。
        with call_lock:
            try:
                return getattr(conn.root, method)(*args)
            except Exception as e:
                with self._conn_lock:
                    self._conns.pop(conn_key, None)
                    self._conn_call_locks.pop(conn_key, None)
                try:
                    conn.close()
                except Exception:
                    pass
                raise RuntimeError(f"Mooncake control RPC {method} to {peer_name} failed") from e

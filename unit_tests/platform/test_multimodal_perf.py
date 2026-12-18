import runpy
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[2] / "tools" / "multimodal_perf.py"
configure = runpy.run_path(str(LAUNCHER))["configure"]


def command(platform):
    return ["--hardware_platform", platform, "--tp", "1", "--disable_cudagraph", "--llm_decode_att_backend", "triton"]


@pytest.mark.parametrize("platform", ("cuda", "maca", "mlu", "ascend"))
def test_baseline_is_unchanged(platform):
    cmd = command(platform)
    assert configure(cmd, "baseline") == (cmd, {"LIGHTLLM_PLATFORM_PERF": "0"})
    perf, env = configure(cmd, "performance")
    assert cmd == command(platform)
    if platform == "ascend":
        assert perf == cmd and env["LIGHTLLM_PLATFORM_PERF"] == "0"
    else:
        assert "--disable_cudagraph" not in perf
        assert env["LIGHTLLM_PLATFORM_PERF"] == "1"
        assert ("--enable_prefill_cudagraph" in perf) == (platform == "mlu")
        assert ("--schedule_time_interval" in perf) == (platform != "cuda")


@pytest.mark.parametrize("platform", ("cuda", "maca", "mlu"))
def test_decode_keeps_attention_choice(platform):
    cmd, _ = configure(command(platform), "decode")
    assert "--disable_cudagraph" not in cmd
    assert "--enable_prefill_cudagraph" not in cmd
    assert cmd[cmd.index("--llm_decode_att_backend") + 1] == "triton"


@pytest.mark.parametrize("key", ("--dp", "--nnodes", "--tp", "--run_mode"))
def test_excludes_distributed_and_pd(key):
    with pytest.raises(ValueError):
        configure(["--hardware_platform", "mlu", key, "2" if key != "--run_mode" else "decode"], "performance")


def test_launcher_dry_run():
    out = subprocess.check_output(
        [
            sys.executable,
            str(LAUNCHER),
            "--dry-run",
            "--platform",
            "mlu",
            "--profile",
            "performance",
            "--model",
            "minicpm",
            "--model-dir",
            "/tmp/example",
            "--port",
            "8100",
            "--nccl-port",
            "8101",
        ],
        text=True,
    )
    assert "--data_type bf16" in out and "--enable_prefill_cudagraph" in out and "--host 127.0.0.1" in out


def test_eager_cannot_inherit_prefill_graph():
    cmd, env = configure(["--hardware_platform", "mlu", "--enable_prefill_cudagraph"], "eager")
    assert "--disable_cudagraph" in cmd
    assert "--enable_prefill_cudagraph" not in cmd
    assert env["LIGHTLLM_VIT_MLUGRAPH"] == "0"


@pytest.mark.parametrize("platform", ["cuda", "maca", "mlu", "ascend"])
@pytest.mark.parametrize("model", ["llava", "internvl", "minicpm"])
def test_all_launch_profiles(platform, model):
    for profile in ("baseline", "decode", "performance"):
        out = subprocess.check_output(
            [
                sys.executable,
                str(LAUNCHER),
                "--dry-run",
                "--platform",
                platform,
                "--model",
                model,
                "--profile",
                profile,
                "--model-dir",
                "/tmp/example",
                "--port",
                "8100",
                "--nccl-port",
                "8101",
            ],
            text=True,
        )
        assert "--model_name" in out
        expected = profile
        if platform == "cuda" and profile == "performance":
            expected = "performance" if model == "llava" else "baseline"
            backend = "auto" if expected == "performance" else "triton"
            assert "--llm_prefill_att_backend " + backend in out
            assert "--llm_decode_att_backend " + backend in out
        assert ("--disable_cudagraph" in out) == (platform == "ascend" or expected == "baseline")
        assert ("LIGHTLLM_PLATFORM_PERF=0" in out) == (platform == "ascend" or expected == "baseline")
        assert ("PAGE_SIZE=128" in out) == (platform == "ascend")
        assert ("--linear_att_cache_size 1" in out) == (model != "llava")
        short_mha = platform == "mlu" and model == "llava" and profile == "performance"
        assert ("--graph_max_len_in_batch 1024" in out) == short_mha
        assert ("LIGHTLLM_MLU_SHORT_MHA=1" in out) == short_mha
        assert ("LIGHTLLM_MLU_VISION_PIPELINE=1" in out) == short_mha
        assert "--max_req_total_len 4096" in out

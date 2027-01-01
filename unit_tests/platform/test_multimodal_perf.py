import runpy
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[2] / "tools" / "multimodal_perf.py"
launcher = runpy.run_path(str(LAUNCHER))
configure = launcher["configure"]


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
        if platform == "maca" and profile == "performance":
            assert "--llm_prefill_att_backend " + ("flashinfer" if model == "llava" else "auto") in out
            assert "--llm_decode_att_backend " + ("triton" if model == "llava" else "auto") in out
        assert ("--disable_dynamic_prompt_cache" in out) == (
            platform == "maca" and profile == "performance" and model == "llava"
        )
        assert ("--disable_cudagraph" in out) == (platform == "ascend" or expected == "baseline")
        assert ("LIGHTLLM_PLATFORM_PERF=0" in out) == (platform == "ascend" or expected == "baseline")
        assert ("PAGE_SIZE=128" in out) == (platform == "ascend")
        assert ("--linear_att_cache_size 1" in out) == (model != "llava")
        short_mha = platform == "mlu" and model == "llava" and profile == "performance"
        assert ("--graph_max_len_in_batch 1024" in out) == short_mha
        assert ("LIGHTLLM_MLU_SHORT_MHA=1" in out) == short_mha
        assert ("LIGHTLLM_MLU_VISION_PIPELINE=1" in out) == short_mha
        assert "--max_req_total_len 4096" in out


@pytest.mark.parametrize(
    "platform,model,prefill,decode,page",
    [
        ("maca", "llava", "flashinfer", "triton", 1),
        ("maca", "internvl-8b", "flashinfer", "flashinfer", 1),
        ("maca", "minicpm", "flashinfer", "triton", 1),
        ("mlu", "llava", "sdpa", "fa3", 16),
        ("mlu", "internvl-8b", "sdpa", "fa3", 16),
        ("mlu", "minicpm", "sdpa", "fa3", 1),
    ],
)
def test_text_benchmark_dry_run(platform, model, prefill, decode, page):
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
            "text-benchmark",
            "--model-dir",
            "/tmp/example",
            "--port",
            "8100",
            "--nccl-port",
            "8101",
        ],
        text=True,
    )
    assert f"PAGE_SIZE={page} " in out
    assert f"--llm_prefill_att_backend {prefill}" in out
    assert f"--llm_decode_att_backend {decode}" in out
    assert "--disable_dynamic_prompt_cache" in out
    assert "--disable_cudagraph" not in out and "--enable_prefill_cudagraph" not in out
    assert "--graph_max_batch_size 2" in out and "--graph_max_len_in_batch 2048" in out
    assert "--running_max_req_size 4" in out and "--schedule_time_interval 0.003" in out
    assert ("--disable_vision" in out) == ("--disable_audio" in out) == (model != "minicpm")
    assert ("--linear_att_cache_size 16" in out) == (model == "minicpm")
    assert ("LIGHTLLM_MLU_FAST_LAUNCH=1" in out) == (platform == "mlu")
    assert ("OpenGVLab/InternVL3_5-8B-HF" in out) == (model == "internvl-8b")


def test_text_benchmark_requires_supported_model_and_platform():
    for platform, model in [("cuda", "llava-hf/llava-1.5-7b-hf"), ("mlu", "OpenGVLab/InternVL3_5-4B")]:
        with pytest.raises(ValueError):
            configure(command(platform) + ["--model_name", model], "text-benchmark")
    with pytest.raises(ValueError):
        configure(command("mlu") + ["--model_name", "OpenGVLab/InternVL3_5-8B-HF"], "performance")


@pytest.mark.parametrize("platform", ("maca", "mlu"))
@pytest.mark.parametrize("model", ("llava", "internvl-8b", "minicpm"))
def test_text_latency_is_opt_in(platform, model):
    name = launcher["MODELS"][model]
    cmd = command(platform) + ["--model_name", name]
    original, original_env = configure(cmd, "text-benchmark")
    latency, env = configure(cmd, "text-latency")
    assert "--disable_dynamic_prompt_cache" in latency
    graph = platform == "mlu" and model == "llava"
    assert ("--enable_prefill_cudagraph" in latency) == graph
    if graph:
        assert latency[latency.index("--prefill_cudagraph_max_handle_token") + 1] == "2048"
    assert env["PAGE_SIZE"] == original_env["PAGE_SIZE"]
    for flag in (
        "--llm_prefill_att_backend",
        "--llm_decode_att_backend",
        "--graph_max_batch_size",
        "--graph_max_len_in_batch",
    ):
        assert latency[latency.index(flag) + 1] == original[original.index(flag) + 1]
    assert "LIGHTLLM_MACA_FAST_IDLE" not in original_env
    assert ("LIGHTLLM_MACA_FAST_IDLE" in env) == (platform == "maca")
    assert ("LIGHTLLM_MLU_SHORT_MHA" in env) == graph
    expected = "0.003" if platform == "mlu" and model == "internvl-8b" else "0.001"
    assert latency[latency.index("--schedule_time_interval") + 1] == expected


def test_text_latency_rejects_unsupported_configurations():
    model = ["--model_name", "openbmb/MiniCPM-V-4.6"]
    for platform in ("cuda", "ascend"):
        with pytest.raises(ValueError):
            configure(command(platform) + model, "text-latency")
    with pytest.raises(ValueError):
        configure(command("maca") + model + ["--dp", "2"], "text-latency")


def test_internvl_long_preserves_vision_and_uses_single_request_graph():
    cmd = command("maca") + ["--model_name", launcher["MODELS"]["internvl-8b"]]
    args, env = configure(cmd, "internvl-long")
    assert "--disable_cudagraph" in cmd and "--disable_cudagraph" not in args
    assert "--enable_prefill_cudagraph" not in args
    assert "--disable_vision" not in args and "--disable_audio" not in args
    assert "--disable_dynamic_prompt_cache" in args
    assert env == {"LIGHTLLM_PLATFORM_PERF": "1", "PAGE_SIZE": "1"}
    for flag, expected in (
        ("--max_req_total_len", "18432"),
        ("--max_total_token_num", "24576"),
        ("--batch_max_tokens", "18432"),
        ("--chunked_prefill_size", "16384"),
        ("--running_max_req_size", "1"),
        ("--graph_max_batch_size", "1"),
        ("--graph_max_len_in_batch", "17408"),
        ("--llm_prefill_att_backend", "flashinfer"),
        ("--llm_decode_att_backend", "flashinfer"),
    ):
        assert args[args.index(flag) + 1] == expected


def test_internvl_long_rejects_other_platforms_and_text_only():
    model = ["--model_name", launcher["MODELS"]["internvl-8b"]]
    with pytest.raises(ValueError):
        configure(command("mlu") + model, "internvl-long")
    with pytest.raises(ValueError):
        configure(command("maca") + model + ["--disable_vision"], "internvl-long")
    with pytest.raises(ValueError):
        configure(command("maca") + ["--model_name", launcher["MODELS"]["llava"]], "internvl-long")

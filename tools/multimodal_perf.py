"""Opt-in single-device LightLLM launch profiles for paired multimodal checks."""

import argparse
import os
import sys


def configure(command, profile):
    """Transform the bounded validation command, leaving the original list intact."""
    args = list(command)

    def value(key, default=None):
        return args[args.index(key) + 1] if key in args else default

    def set_value(key, new):
        if key in args:
            args[args.index(key) + 1] = str(new)
        else:
            args.extend([key, str(new)])

    platform = value("--hardware_platform")
    if profile not in ("baseline", "eager", "decode", "performance"):
        raise ValueError("Unknown performance profile")
    if platform not in ("cuda", "maca", "mlu", "ascend"):
        raise ValueError("Unsupported hardware platform")
    if any(value(key, "1") != "1" for key in ("--tp", "--dp", "--nnodes")) or value("--run_mode", "normal") != "normal":
        raise ValueError("Expected a single-device, normal-mode server")
    # Neither graph configuration preserved all long answers in the paired CUDA check.
    long_models = ("OpenGVLab/InternVL3_5-4B", "openbmb/MiniCPM-V-4.6")
    if platform == "cuda" and profile == "performance" and value("--model_name") in long_models:
        profile = "baseline"
    if platform == "ascend" or profile == "baseline":
        return args, {"LIGHTLLM_PLATFORM_PERF": "0"}

    extra = {"LIGHTLLM_PLATFORM_PERF": "1"}
    if profile == "eager" and "--disable_cudagraph" not in args:
        args.append("--disable_cudagraph")
    if profile != "performance" and "--enable_prefill_cudagraph" in args:
        args.remove("--enable_prefill_cudagraph")
    if profile != "eager" and "--disable_cudagraph" in args:
        args.remove("--disable_cudagraph")
    if platform in ("maca", "mlu"):
        set_value("--schedule_time_interval", "0.003")
    if platform == "mlu":
        extra.update(DISABLE_GPU_TENSOR_CACHE="1", LIGHTLLM_VIT_MLUGRAPH="1" if profile != "eager" else "0")
        set_value("--llm_prefill_att_backend", "sdpa")
        set_value("--llm_decode_att_backend", "triton")
        if profile == "performance":
            if value("--model_name") == "llava-hf/llava-1.5-7b-hf":
                extra["LIGHTLLM_MLU_SHORT_MHA"] = "1"
                if value("--visual_infer_batch_size", "1") == "1":
                    extra["LIGHTLLM_MLU_VISION_PIPELINE"] = "1"
                set_value("--graph_max_len_in_batch", 1024)
            if "--enable_prefill_cudagraph" not in args:
                args.append("--enable_prefill_cudagraph")
            set_value("--chunked_prefill_size", min(4096, int(value("--batch_max_tokens", 4096))))
    elif profile == "performance":
        set_value("--llm_prefill_att_backend", "auto")
        set_value("--llm_decode_att_backend", "auto")
    return args, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("baseline", "eager", "decode", "performance"), required=True)
    parser.add_argument("--platform", choices=("cuda", "maca", "mlu", "ascend"), required=True)
    parser.add_argument("--model", choices=("llava", "internvl", "minicpm"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--nccl-port", type=int, required=True)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--request-limit", type=int, default=4096)
    parser.add_argument("--linear-cache", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if opts.linear_cache < 1:
        parser.error("The linear attention cache must be positive")
    if opts.token_budget < 8192:
        parser.error("The bounded profile requires a token budget of at least 8192")
    if not 4096 <= opts.request_limit <= opts.token_budget:
        parser.error("Request limit must be between 4096 and the total token budget")
    names = {
        "llava": "llava-hf/llava-1.5-7b-hf",
        "internvl": "OpenGVLab/InternVL3_5-4B",
        "minicpm": "openbmb/MiniCPM-V-4.6",
    }
    cmd = [
        sys.executable,
        "-m",
        "lightllm.server.api_server",
        "--hardware_platform",
        opts.platform,
        "--model_dir",
        opts.model_dir,
        "--model_name",
        names[opts.model],
        "--host",
        "127.0.0.1",
        "--port",
        str(opts.port),
        "--nccl_port",
        str(opts.nccl_port),
        "--tp",
        "1",
        "--data_type",
        "fp16" if opts.model == "llava" else "bf16",
        "--vit_att_backend",
        "sdpa",
        "--max_total_token_num",
        str(opts.token_budget),
        "--max_req_total_len",
        str(opts.request_limit),
        "--batch_max_tokens",
        "4096",
        "--running_max_req_size",
        "8",
        "--visual_infer_batch_size",
        "1",
        "--disable_cudagraph",
    ]
    if opts.model != "llava":
        cmd.extend(["--linear_att_cache_size", str(opts.linear_cache)])
    if opts.platform == "ascend":
        cmd.extend(["--embed_cache_storage_size", "1"])
        if opts.model == "minicpm":
            cmd[cmd.index("--batch_max_tokens") + 1] = "2048"
            cmd.extend(["--chunked_prefill_size", "2048"])
    else:
        cmd.extend(
            [
                "--graph_max_batch_size",
                "8",
                "--llm_prefill_att_backend",
                "sdpa" if opts.platform == "mlu" else "triton",
                "--llm_decode_att_backend",
                "triton",
            ]
        )
    cmd, env = configure(cmd, opts.profile)
    if opts.platform == "ascend":
        env["PAGE_SIZE"] = "128"
    elif opts.platform == "maca":
        env["MACA_PATH"] = os.environ.get("MACA_PATH", "/opt/maca")
    if opts.dry_run:
        import shlex

        print(shlex.join([f"{key}={v}" for key, v in env.items()] + cmd))
        return
    os.execve(sys.executable, cmd, {**os.environ, **env})


if __name__ == "__main__":
    main()

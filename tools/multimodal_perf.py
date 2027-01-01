"""Opt-in single-device LightLLM launch profiles for multimodal checks and text benchmarks."""

import argparse
import os
import sys

PROFILES = ("baseline", "eager", "decode", "performance", "text-benchmark", "text-latency", "internvl-long")
MODELS = {
    "llava": "llava-hf/llava-1.5-7b-hf",
    "internvl": "OpenGVLab/InternVL3_5-4B",
    "internvl-8b": "OpenGVLab/InternVL3_5-8B-HF",
    "minicpm": "openbmb/MiniCPM-V-4.6",
}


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
    if profile not in PROFILES:
        raise ValueError("Unknown performance profile")
    if platform not in ("cuda", "maca", "mlu", "ascend"):
        raise ValueError("Unsupported hardware platform")
    if any(value(key, "1") != "1" for key in ("--tp", "--dp", "--nnodes")) or value("--run_mode", "normal") != "normal":
        raise ValueError("Expected a single-device, normal-mode server")
    model = value("--model_name")
    if profile == "internvl-long":
        if platform != "maca" or model != MODELS["internvl-8b"]:
            raise ValueError("The long-input profile requires MACA and InternVL3.5-8B-HF")
        if any(flag in args for flag in ("--disable_vision", "--disable_audio")):
            raise ValueError("The long-input profile requires the multimodal server")
        for flag in ("--disable_cudagraph", "--enable_prefill_cudagraph"):
            if flag in args:
                args.remove(flag)
        if "--disable_dynamic_prompt_cache" not in args:
            args.append("--disable_dynamic_prompt_cache")
        set_value("--max_total_token_num", 24576)
        set_value("--max_req_total_len", 18432)
        set_value("--batch_max_tokens", 18432)
        set_value("--chunked_prefill_size", 16384)
        set_value("--running_max_req_size", 1)
        set_value("--visual_infer_batch_size", 1)
        set_value("--graph_max_batch_size", 1)
        set_value("--graph_max_len_in_batch", 17408)
        set_value("--schedule_time_interval", "0.003")
        set_value("--llm_prefill_att_backend", "flashinfer")
        set_value("--llm_decode_att_backend", "flashinfer")
        return args, {"LIGHTLLM_PLATFORM_PERF": "1", "PAGE_SIZE": "1"}
    if profile in ("text-benchmark", "text-latency"):
        if platform not in ("maca", "mlu") or model not in (MODELS["llava"], MODELS["internvl-8b"], MODELS["minicpm"]):
            raise ValueError("Text benchmarks require MACA or MLU and LLaVA, InternVL3.5-8B-HF or MiniCPM-V-4.6")
    elif model == MODELS["internvl-8b"]:
        raise ValueError("InternVL3.5-8B-HF requires a text profile or internvl-long")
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
    if profile in ("text-benchmark", "text-latency"):
        flags = ["--disable_dynamic_prompt_cache"]
        if model != MODELS["minicpm"]:
            flags.extend(["--disable_vision", "--disable_audio"])
        for flag in flags:
            if flag not in args:
                args.append(flag)
        set_value("--running_max_req_size", 4)
        set_value("--chunked_prefill_size", 4096)
        set_value("--graph_max_batch_size", 2)
        set_value("--graph_max_len_in_batch", 2048)
        if model == MODELS["minicpm"]:
            set_value("--linear_att_cache_size", 16)
        if platform == "mlu":
            # Single-token pages use the Triton fallback in the MLU FA3 backend.
            extra.update(
                PAGE_SIZE="1" if model == MODELS["minicpm"] else "16",
                DISABLE_GPU_TENSOR_CACHE="1",
                LIGHTLLM_MLU_FAST_LAUNCH="1",
            )
            set_value("--llm_prefill_att_backend", "sdpa")
            set_value("--llm_decode_att_backend", "fa3")
        else:
            extra["PAGE_SIZE"] = "1"
            set_value("--llm_prefill_att_backend", "flashinfer")
            set_value("--llm_decode_att_backend", "flashinfer" if model == MODELS["internvl-8b"] else "triton")
        if profile == "text-latency":
            if platform == "maca":
                extra["LIGHTLLM_MACA_FAST_IDLE"] = "1"
                set_value("--schedule_time_interval", "0.001")
            elif platform == "mlu" and model == MODELS["llava"]:
                extra["LIGHTLLM_MLU_SHORT_MHA"] = "1"
                set_value("--schedule_time_interval", "0.001")
                args.append("--enable_prefill_cudagraph")
                set_value("--prefill_cudagraph_max_handle_token", 2048)
            elif platform == "mlu" and model == MODELS["minicpm"]:
                set_value("--schedule_time_interval", "0.001")
    elif platform == "mlu":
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
    elif platform == "maca" and profile == "performance" and value("--model_name") == "llava-hf/llava-1.5-7b-hf":
        # FlashInfer decode with MACA graph replay produced repeated answers on LLaVA.
        set_value("--llm_prefill_att_backend", "flashinfer")
        set_value("--llm_decode_att_backend", "triton")
        if "--disable_dynamic_prompt_cache" not in args:
            args.append("--disable_dynamic_prompt_cache")
    elif profile == "performance":
        set_value("--llm_prefill_att_backend", "auto")
        set_value("--llm_decode_att_backend", "auto")
    return args, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--platform", choices=("cuda", "maca", "mlu", "ascend"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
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
    cmd = [
        sys.executable,
        "-m",
        "lightllm.server.api_server",
        "--hardware_platform",
        opts.platform,
        "--model_dir",
        opts.model_dir,
        "--model_name",
        MODELS[opts.model],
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
    try:
        cmd, env = configure(cmd, opts.profile)
    except ValueError as exc:
        parser.error(str(exc))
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

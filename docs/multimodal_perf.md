# Single-device multimodal performance checks

Run from the checkout with the existing vendor environment. Select an idle
device using the vendor's visibility variable. Keep the model, device, request
order, output limit, concurrency and cache budget fixed across a comparison.
The launcher binds only to loopback. Use separate unused ports for each server.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
MLU_VISIBLE_DEVICES=0 python tools/multimodal_perf.py \
  --platform mlu --model llava --model-dir /path/to/llava-1.5-7b-hf \
  --profile decode --port 8910 --nccl-port 18910 --dry-run
```

Remove `--dry-run` to start the service. Use `--model internvl` for
InternVL3.5-4B and `--model minicpm` for MiniCPM-V-4.6. Both use bf16.
LLaVA uses fp16. The launcher passes the canonical model ID to the API.
Use `CUDA_VISIBLE_DEVICES` for CUDA and MACA, and `ASCEND_RT_VISIBLE_DEVICES`
for Ascend. Retain the CANN environment on Ascend.

| Profile | Text graphs | Other changes |
| --- | --- | --- |
| baseline | Off | Bounded functional configuration, SDPA vision, Triton text decode on CUDA, MACA and MLU |
| eager | Off | Enable host-side optimizations, disable MLU vision graphs |
| decode | Decode | Keep the baseline text attention choice, enable MLU vision graphs |
| performance | Decode, plus MLU prefill | Auto-select text attention on CUDA LLaVA and MACA, use SDPA prefill and Triton decode on MLU |

On CUDA, both graph configurations changed some long-form outputs during
a six-request comparison. The performance profile therefore retains the
graph-disabled Triton baseline for InternVL3.5-4B and MiniCPM-V-4.6.
Select the decode profile explicitly to investigate Triton graph replay.
Inspect the generated command with `--dry-run` first.

Ascend uses its graph-disabled baseline and page size 128 in every profile.
The wrapper leaves the standard service CLI defaults unchanged. The MLU
prefill graph uses an eager attention callback for each layer. Shape discovery
uses the query layout so that the captured region needs no host reads.
If graph capture fails, keep the failure record and select a narrower profile
explicitly. Confirm graph capture and selected attention backends in the log.

## MLU LLaVA short-context attention

The performance profile sets `LIGHTLLM_MLU_SHORT_MHA=1` and limits decode
graph replay to 1024 KV tokens. Longer requests retain the 4096-token request
limit and use the existing eager path. The optimization targets FP16 MHA with
32 heads and head dimension 128. The first stage processes each 256-token
partition in one tile instead of sixteen. The second stage uses one warp.
The decode profile retains the standard tile and graph settings.

The first stage uses signed 32-bit offsets only when both KV views fit.
The bound includes the gaps between rows in interleaved caches. Larger
views retain 64-bit offsets. This only changes address arithmetic. Model
weights, KV data, attention scores and accumulation keep their original
types.

With batch size one the performance profile also sets
`LIGHTLLM_MLU_VISION_PIPELINE=1`. In normal single-rank vision serving,
two CPU workers prepare up to four LLaVA images ahead of the device.
The inference thread consumes the original queue in order. Requests
beyond the limit use inline preprocessing. Disabling the fast CLIP
processor with `LIGHTLLM_LLAVA_FAST_PREPROCESS=0` disables prefetch.

For prefill with at most 1024 KV tokens per request, the same opt-in
profile runs the installed torch_mlu_ops flash_attention on dense BSHD
views. It gathers noncontiguous KV pages first, keeps cached prefixes in
the KV sequence and excludes the reserved graph-padding request. Without
the native operation the existing SDPA path remains active.

For nonconsecutive token locations, the native short-context path gathers
K and V in a single operation when they occupy adjacent halves of each
cache row. It checks the shared storage, offsets and strides first. Other
layouts retain separate gathers. Consecutive token locations still use
slices. This requires no cache format change or additional launch flag.

On MLU590, a four-request graph replay check with KV lengths 710, 687, 720
and 761 took 671 microseconds per attention call with the original settings,
620 with only the smaller graph, and 206 with the smaller graph and new kernel
settings. These timings cover the attention operator alone. Run
`unit_tests/platform/test_mlu_short_mha.py` on an idle MLU to check changed
page mappings and boundary lengths against an FP32 reference.

## Memory and dispatch

The default total token budget is 8192, with a 4096-token request limit,
eight running requests and a visual batch of one. For a capacity experiment,
set `--token-budget` and `--request-limit` explicitly. Historical MLU budgets
were 16384/4096 for LLaVA, 196608/32768 for InternVL and 131072/32768 for
MiniCPM. Check available memory before using those values. The linear
attention cache defaults to one entry. Adjust it with `--linear-cache`.

The launcher sets `LIGHTLLM_PLATFORM_PERF=1` for accelerated profiles.
Single-rank MACA and MLU workers skip the device broadcast and confirm
positive shared-memory hints under the lock. MACA also pins decode metadata,
fuses contiguous int32 decode parameters and skips identity operations for
plain greedy sampling. Mixed or constrained batches keep normal sampling.
On MLU, the router interval is 3 ms and the idle worker polls every millisecond.
MiniCPM caches up to four visual graphs per model by device, dtype, packed
shape and segment layout. Set `LIGHTLLM_VIT_MLUGRAPH_CACHE` to adjust capacity.

MLU linear-attention Triton runner reuse is experimental and disabled by
default. Set `LIGHTLLM_MLU_FAST_LAUNCH=1` separately to evaluate this change.
`LIGHTLLM_DISABLE_FAST_LAUNCH=1` takes precedence. The cache is thread-local
and keeps one specialization per kernel. Capture and launch hooks use Triton
directly. The current GDN convolution state stores channels last. The earlier
padded channel-first kernel is incompatible with this layout.

## Interpreting results

Compare output text, stop reasons and token counts before interpreting timings.
Report cold requests separately from steady-state measurements. In streaming
mode, measure the time to first nonempty content and the time from there to
the finish event. For decode throughput, divide the sum of completion tokens
after the first by the sum of decode durations over measurable requests.
For end-to-end throughput, divide all output tokens by the wall time from
the first request to the last response. Do not sum overlapping request
durations for end-to-end throughput. Compare against A100 only with the
same workload, protocol and timing definition.

import torch
from typing import Callable, List, Optional, Sequence, Tuple
from lightllm.server.router.model_infer.infer_batch import InferReq, g_infer_context
from lightllm.server.router.model_infer.pin_mem_manager import g_pin_mem_manager
from lightllm.utils.device_utils import is_maca
from lightllm.utils.envs_utils import get_env_start_args


_MACA_COMPACT_TOPK_LIMIT = 256


def _maca_uniform_topk(reqs: List[InferReq], vocab_size: int) -> Optional[Tuple[int, float]]:
    """仅在无需调整 logits 且采样参数一致时返回公共参数。"""
    common = reqs[0].maca_topk
    if common is None:
        return None
    k, _ = common
    if not 1 < k <= _MACA_COMPACT_TOPK_LIMIT or k >= vocab_size:
        return None
    previous = None
    for req in reqs:
        if req is previous:
            continue
        previous = req
        if (
            req.maca_topk != common
            or req.generator is not None
            or req.sampling_param.invalid_token_ids
            or req.cur_output_len + 1 < req.sampling_param.shm_param.min_new_tokens
        ):
            return None
    return common


def _sample_maca_uniform(logits, k, p, mask, sampler):
    if mask is not None:
        mask(logits)
    shape = (logits.shape[0],)
    # 避免按任意用户概率值缓存张量。
    return sampler(
        probs=logits.softmax(dim=-1),
        top_ps=torch.full(shape, p, dtype=torch.float32, device=logits.device),
        top_ks=torch.full(shape, k, dtype=torch.int32, device=logits.device),
        generators=None,
        max_top_k=k,
    )


def _plain_greedy(reqs):
    """Skip transfers only when every penalty, mask and temperature is an identity."""
    for req in reqs:
        params = req.sampling_param.shm_param
        if (
            params.top_k != 1
            or params.temperature != 1.0
            or params.presence_penalty != 0.0
            or params.frequency_penalty != 0.0
            or params.repetition_penalty != 1.0
            or params.exponential_decay_length_penalty.to_tuple()[1] != 1.0
            or len(req.sampling_param.invalid_token_ids) > 0
            or req.get_cur_total_len() - req.shm_req.input_len < params.min_new_tokens - 1
        ):
            return False
    return bool(reqs)


def _greedy_sample(logits, probs):
    ids = torch.argmax(logits, -1)
    selected = torch.gather(probs, dim=1, index=ids.view(-1, 1))
    return ids.view(-1), torch.log(selected).view(-1)


def sample(
    logits: torch.Tensor,
    reqs: List[InferReq],
    eos_id: List[int] = [2],
    post_penalty_mask_func: Optional[Callable[[torch.Tensor], None]] = None,
    b_prefill_has_output_cpu: Optional[Sequence[bool]] = None,
):
    # 三步 EAGLE 每请求验证四行，目前仅 64 个请求时统一采样有稳定收益。
    if (
        len(reqs) == 256
        and g_infer_context.args.sampling_backend == "maca_triton"
        and g_infer_context.args.mtp_mode == "eagle_with_att"
        and g_infer_context.args.mtp_step == 3
        and not g_infer_context.args.mtp_dynamic_verify
        and is_maca()
    ):
        common = _maca_uniform_topk(reqs, logits.shape[1])
        if common is not None:
            k, p = common
            return _sample_maca_uniform(
                logits, k, p, post_penalty_mask_func, g_infer_context.platform_backend.sampling.top_p_top_k_sample
            )

    if (
        g_infer_context.platform_backend.runtime.fast_greedy
        and post_penalty_mask_func is None
        and _plain_greedy(reqs)
    ):
        return _greedy_sample(logits, torch.softmax(logits, dim=-1))

    (
        b_req_idx,
        b_temperatures,
        b_top_ps,
        b_top_ks,
        b_length_penalty_param,
        b_mask_eos_reqs,
        invalid_token_ids,
        cu_invalid_token_num,
        is_all_greedy,
        has_invalid_token_ids,
        skip_top_k,
        skip_top_p,
        exist_req_use_random_seed,
        max_top_k,
    ) = _get_post_sample_tensors(reqs)
    target_device = g_infer_context.platform_backend.runtime.target_device()

    eos_ids = g_pin_mem_manager.gen_from_list(key="eos_ids", data=eos_id, dtype=torch.int32).to(device=target_device, non_blocking=True)

    sampling_params_manager = g_infer_context.req_manager.req_sampling_params_manager

    # 这里需要区分历史token的频率惩罚类的系数的生效模式，目前支持两种在线统计方式:
    # 一种是基于 cpu 的，每个 req 对象利用其上绑定的dict对象out_token_id_count，每生成一个token就进行相应
    # 的计数更新，当进行使用的时候, 对一个需要处理的req list, 会生成对应的3个 triton kernel 需要使用的惩罚系数
    # 输入参数  p_token_ids, p_token_counts, p_cumsum_seq_len，这种方式的特点是占用的显存少，在请求输出不长的时候，
    # 速度快且没有代价，但是目前 RL 采样场景下，需要进行大量的长输出生成，这时候，cpu进行的处理操作会形成一些瓶颈，影响
    # 推理的速度。
    # 一种是基于 gpu buffer的，每个请求都会被分配一个 vocab_size 大小的 cuda tensor 用于出现过的token进行计数，
    # 然后在直接使用 triton kernel 在对应的logits上进行相应的惩罚操作，这种方法的特点是，处理速度快，但是需要预先
    # 分配较大的显存空间用于token的计数，如果以常见的词表大小 vocab_size = 500000, 预分配1000个请求的cuda tensor，
    # 使用int32类型进行计数大概需要600M的空间，这也不是一笔不菲的开销。
    # 所以需要根据具体的显卡，使用场景，来判断使用那种方式，默认情况下 为gpu模式，可以调整args.penalty_counter_mode
    # 参数来控制使用方式。
    if sampling_params_manager.penalty_counter_mode == "cpu_counter":
        (
            p_token_ids,
            p_token_counts,
            p_cumsum_seq_len,
        ) = sampling_params_manager.gen_cpu_out_token_counter_sampling_params(req_objs=reqs)

        g_infer_context.platform_backend.sampling.apply_penalty(
            logits=logits,
            b_req_idx=b_req_idx,
            b_length_penalty_param=b_length_penalty_param,
            b_mask_eos_reqs=b_mask_eos_reqs,
            p_token_ids=p_token_ids,
            p_token_counts=p_token_counts,
            p_cumsum_seq_len=p_cumsum_seq_len,
            eos_ids=eos_ids,
            req_to_presence_penalty=sampling_params_manager.req_to_presence_penalty,
            req_to_frequency_penalty=sampling_params_manager.req_to_frequency_penalty,
            req_to_repetition_penalty=sampling_params_manager.req_to_repetition_penalty,
            req_to_exponential_decay_length_penalty=sampling_params_manager.req_to_exponential_decay_length_penalty,
            vocab_size=sampling_params_manager.vocab_size,
        )
    else:
        g_infer_context.platform_backend.sampling.apply_penalty_gpu_cache(
            logits=logits,
            b_req_idx=b_req_idx,
            b_length_penalty_param=b_length_penalty_param,
            b_mask_eos_reqs=b_mask_eos_reqs,
            eos_ids=eos_ids,
            req_to_presence_penalty=sampling_params_manager.req_to_presence_penalty,
            req_to_frequency_penalty=sampling_params_manager.req_to_frequency_penalty,
            req_to_repetition_penalty=sampling_params_manager.req_to_repetition_penalty,
            req_to_out_token_id_counter=sampling_params_manager.req_to_out_token_id_counter,
            req_to_exponential_decay_length_penalty=sampling_params_manager.req_to_exponential_decay_length_penalty,
            vocab_size=sampling_params_manager.vocab_size,
        )

    if has_invalid_token_ids:
        g_infer_context.platform_backend.sampling.apply_invalid_token_ids(
            logits=logits,
            invalid_token_ids=invalid_token_ids,
            cu_invalid_token_num=cu_invalid_token_num,
        )

    logits.div_(b_temperatures.view((-1, 1)))
    if post_penalty_mask_func is not None:
        # Hard output constraints must be applied after penalties and temperature.
        post_penalty_mask_func(logits)
    if is_all_greedy:
        return g_infer_context.platform_backend.sampling.greedy_sample(logits=logits, return_logprobs=True)

    probs = torch.softmax(logits, dim=-1)
    generators = None
    if exist_req_use_random_seed:
        # 中间分块不会输出 token，不能提前消耗请求自己的随机数。
        generators = [
            req.generator if b_prefill_has_output_cpu is None or b_prefill_has_output_cpu[i] else None
            for i, req in enumerate(reqs)
        ]
    if skip_top_k and skip_top_p:
        batch_next_token_ids = _random_sample(probs, generators)
    else:
        # CPU 端已知本批请求的最大 k 值。直接传入该值，
        # 可避免在投机解码的每一步都从设备读取标量。
        batch_next_token_ids, batch_next_token_logprobs = g_infer_context.platform_backend.sampling.top_p_top_k_sample(
            probs=probs,
            top_ps=b_top_ps,
            top_ks=b_top_ks,
            generators=generators,
            max_top_k=max_top_k,
        )
        return batch_next_token_ids.view(-1), batch_next_token_logprobs.view(-1)

    batch_next_token_probs = torch.gather(probs, dim=1, index=batch_next_token_ids.view(-1, 1))
    return batch_next_token_ids.view(-1), batch_next_token_probs.log().view(-1)


def _top_p_top_k(probs: torch.Tensor, top_ps: torch.Tensor, top_ks: torch.Tensor):
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)

    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0

    probs_sort[torch.arange(0, probs.shape[-1], device=probs.device).view(1, -1) >= top_ks.view(-1, 1)] = 0.0
    return probs_sort, probs_idx


def _top_p_top_k_ascend(probs: torch.Tensor, top_ps: torch.Tensor, top_ks: torch.Tensor):
    vocab_size = probs.shape[-1]
    max_k = int(top_ks.max().item())
    if max_k <= 0 or max_k >= vocab_size:
        return _top_p_top_k(probs, top_ps, top_ks)

    probs_sort, probs_idx = torch.topk(probs, max_k, dim=-1)
    rank = torch.arange(max_k, device=probs.device).view(1, -1)
    probs_sort = probs_sort.masked_fill(rank >= top_ks.view(-1, 1), 0)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort = probs_sort.masked_fill((probs_sum - probs_sort) > top_ps.view(-1, 1), 0)
    return probs_sort, probs_idx


def _top_p_top_k_maca(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    max_top_k: int | None,
    use_maca_kernels: bool,
):
    vocab_size = probs.shape[-1]
    max_k = int(top_ks.max().item()) if max_top_k is None else max_top_k
    if max_k <= 0 or max_k >= vocab_size:
        return _top_p_top_k(probs, top_ps, top_ks)

    if use_maca_kernels:
        from lightllm.common.basemodel.triton_kernel.post_process.c500_sampling import topk_decode_probs

        probs_sort, probs_idx = topk_decode_probs(probs, max_k)
    else:
        probs_sort, probs_idx = torch.topk(probs, max_k, dim=-1)
    rank = torch.arange(max_k, device=probs.device).view(1, -1)
    probs_sort[rank >= top_ks.view(-1, 1)] = 0.0
    _mask_top_p_maca(probs_sort, top_ps)
    return probs_sort, probs_idx


def _mask_top_p_maca(probs_sort, top_ps):
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0


def sample_maca_vocab(output, k, p, mask_padding):
    probs, ids = output.topk(k, mask_padding)
    top_ps = probs.new_full((probs.shape[0],), p)
    _mask_top_p_maca(probs, top_ps)
    sampled = _sample_compact_topk(probs, output.vocab_size)
    return ids.gather(1, sampled).view(-1), probs.gather(1, sampled).log().view(-1)


def _sample_compact_topk(probs: torch.Tensor, vocab_size: int) -> torch.Tensor:
    smallest, largest = torch.aminmax(probs)
    torch._assert_async((smallest >= 0) & (largest < float("inf")), "invalid multinomial probabilities")
    torch._assert_async((probs.amax(dim=1) > 0).all(), "invalid multinomial distribution (sum of probabilities <= 0)")
    # 每行按完整词表生成噪声，只取前 k 列。这样在相同种子下，各候选项用到的随机数
    # 和采样后的随机数生成器状态都与原来的 torch.multinomial 一致。
    noise = probs.new_empty((probs.shape[0], vocab_size)).exponential_()
    return (probs / noise[:, : probs.shape[1]]).argmax(dim=1, keepdim=True)


def top_p_top_k_sample_maca(
    *,
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    generators: Sequence[Optional[torch.Generator]] | None = None,
    max_top_k: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    use_maca_kernels = is_maca()
    probs_sort, probs_idx = _top_p_top_k_maca(probs, top_ps, top_ks, max_top_k, use_maca_kernels)
    if generators is not None:
        sampled_index = _random_sample(probs_sort, generators).view(-1, 1)
    elif use_maca_kernels and probs_sort.shape[1] <= _MACA_COMPACT_TOPK_LIMIT:
        sampled_index = _sample_compact_topk(probs_sort, probs.shape[1])
    else:
        if probs_sort.shape[-1] == probs.shape[-1]:
            sample_probs = probs_sort
        else:
            sample_probs = probs.new_zeros(probs.shape)
            sample_probs[:, : probs_sort.shape[-1]] = probs_sort
        sampled_index = torch.multinomial(sample_probs, num_samples=1, replacement=True)
    next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)
    next_token_logprobs = torch.log(torch.gather(probs_sort, dim=1, index=sampled_index))
    return next_token_ids.view(-1), next_token_logprobs.view(-1)


def top_p_top_k_sample_triton(
    *,
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    generators: Sequence[Optional[torch.Generator]] | None = None,
    max_top_k: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sampling_backend = get_env_start_args().sampling_backend

    if sampling_backend == "triton":
        probs_sort, probs_idx = _top_p_top_k(probs, top_ps, top_ks)
        if generators is None:
            sampled_index = torch.multinomial(probs_sort, num_samples=1, replacement=True)
        else:
            sampled_index = _random_sample(probs_sort, generators).view(-1, 1)
        next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)
        next_token_logprobs = torch.log(torch.gather(probs_sort, dim=1, index=sampled_index))
        return next_token_ids.view(-1), next_token_logprobs.view(-1)

    elif sampling_backend == "ascend":
        probs_sort, probs_idx = _top_p_top_k_ascend(probs, top_ps, top_ks)
        if probs_sort.shape[-1] == probs.shape[-1]:
            sample_probs = probs_sort
        else:
            sample_probs = probs.new_zeros(probs.shape)
            sample_probs[:, : probs_sort.shape[-1]] = probs_sort
        if generators is None:
            sampled_index = torch.multinomial(sample_probs, num_samples=1, replacement=True)
        else:
            sampled_index = _random_sample(sample_probs, generators).view(-1, 1)
            probs_sort = sample_probs
        next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index)
        next_token_logprobs = torch.log(torch.gather(probs_sort, dim=1, index=sampled_index))
        return next_token_ids.view(-1), next_token_logprobs.view(-1)

    elif sampling_backend == "maca_triton":
        return top_p_top_k_sample_maca(
            probs=probs, top_ps=top_ps, top_ks=top_ks, generators=generators, max_top_k=max_top_k
        )

    elif sampling_backend == "flashinfer":
        from flashinfer.sampling import top_k_top_p_sampling_from_probs

        batch_next_token_ids = top_k_top_p_sampling_from_probs(
            probs,
            top_ks,
            top_ps,
            filter_apply_order="joint",
            check_nan=False,
        )
        int64_batch_next_token_ids = torch.empty_like(batch_next_token_ids, dtype=torch.int64)
        int64_batch_next_token_ids[:] = batch_next_token_ids
        batch_next_token_probs = torch.gather(probs, dim=1, index=int64_batch_next_token_ids.view(-1, 1))
        return batch_next_token_ids.view(-1), torch.log(batch_next_token_probs).view(-1)
    else:
        assert False, "Unsupported sampling backend for top_p_top_k_sample"


def top_p_top_k_sample_sglang_kernel(
    *,
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    generators: Sequence[Optional[torch.Generator]] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from sgl_kernel import top_k_top_p_sampling_from_probs

    batch_next_token_ids = top_k_top_p_sampling_from_probs(
        probs,
        top_ks,
        top_ps,
        filter_apply_order="joint",
        check_nan=False,
    )
    int64_batch_next_token_ids = torch.empty_like(batch_next_token_ids, dtype=torch.int64)
    int64_batch_next_token_ids[:] = batch_next_token_ids
    batch_next_token_probs = torch.gather(probs, dim=1, index=int64_batch_next_token_ids.view(-1, 1))
    return batch_next_token_ids.view(-1), torch.log(batch_next_token_probs).view(-1)


def _random_sample(
    probs: torch.Tensor,
    generators: Sequence[Optional[torch.Generator]] | None = None,
    *,
    vocab_size: int | None = None,
):
    q = torch.empty_like(probs) if vocab_size is None else probs.new_empty((probs.shape[0], vocab_size))
    q.exponential_()
    if generators is not None:
        for i, generator in enumerate(generators): 
            if generator is not None:
                q[i].exponential_(generator=generator)
    if vocab_size is not None:
        q = q[:, : probs.shape[1]]
    return probs.div(q).argmax(dim=-1).view(-1)


def _get_post_sample_tensors(reqs: List[InferReq]):
    req_idxes: List[int] = []
    temperatures: List[float] = []
    top_ps: List[float] = []
    top_ks: List[int] = []
    length_penalty_param: List[int] = []
    mask_eos_reqs: List[bool] = []
    max_top_k = 1
    skip_top_k = True
    skip_top_p = True
    exist_req_use_random_seed = False

    # invalid token ids
    invalid_token_ids: List[int] = []
    cu_invalid_token_num = [0]

    for req_obj in reqs:
        sample_param = req_obj.sampling_param
        shm_param = sample_param.shm_param
        exponential_decay_length_penalty = shm_param.exponential_decay_length_penalty.to_tuple()
        out_token_len = req_obj.get_cur_total_len() - req_obj.shm_req.input_len
        length_penalty_param.append(max(out_token_len - exponential_decay_length_penalty[0], 0))
        mask_eos_reqs.append(out_token_len < shm_param.min_new_tokens - 1)

        temperatures.append(shm_param.temperature)
        top_ps.append(shm_param.top_p)
        top_k_val = shm_param.top_k
        top_ks.append(top_k_val)
        if top_k_val > max_top_k:
            max_top_k = top_k_val
        if top_k_val != req_obj.vocab_size:
            skip_top_k = False
        if shm_param.top_p != 1.0:
            skip_top_p = False
        if req_obj.generator is not None:
            exist_req_use_random_seed = True
        req_idxes.append(req_obj.req_idx)
        invalid_token_ids.extend(sample_param.invalid_token_ids)
        cu_invalid_token_num.append(len(invalid_token_ids))

    req_idxes_cpu = g_pin_mem_manager.gen_from_list(key="req_idxes", data=req_idxes, dtype=torch.int32)
    temperatures_cpu = g_pin_mem_manager.gen_from_list(key="temperatures", data=temperatures, dtype=torch.float32)
    length_penalty_param_cpu = g_pin_mem_manager.gen_from_list(
        key="length_penalty_param", data=length_penalty_param, dtype=torch.int32
    )
    mask_eos_reqs_cpu = g_pin_mem_manager.gen_from_list(key="mask_eos_reqs", data=mask_eos_reqs, dtype=torch.bool)

    has_invalid_token_ids = bool(invalid_token_ids)
    if has_invalid_token_ids:
        invalid_token_ids_cpu = g_pin_mem_manager.gen_from_list(
            key="invalid_token_ids", data=invalid_token_ids, dtype=torch.int32
        )
        cu_invalid_token_num_cpu = g_pin_mem_manager.gen_from_list(
            key="cu_invalid_token_num", data=cu_invalid_token_num, dtype=torch.int32
        )

    target_device = g_infer_context.platform_backend.runtime.target_device()
    # 贪心采样和不做截断的随机采样都无需读取逐行截断参数。
    b_top_ps = b_top_ks = None
    is_all_greedy = max_top_k == 1
    if not is_all_greedy and not (skip_top_k and skip_top_p):
        top_ps_cpu = g_pin_mem_manager.gen_from_list(key="top_ps", data=top_ps, dtype=torch.float32)
        top_ks_cpu = g_pin_mem_manager.gen_from_list(key="top_ks", data=top_ks, dtype=torch.int32)
        b_top_ps = top_ps_cpu.to(device=target_device, non_blocking=True)
        b_top_ks = top_ks_cpu.to(device=target_device, non_blocking=True)
    return (
        req_idxes_cpu.to(device=target_device, non_blocking=True),
        temperatures_cpu.to(device=target_device, non_blocking=True),
        b_top_ps,
        b_top_ks,
        length_penalty_param_cpu.to(device=target_device, non_blocking=True),
        mask_eos_reqs_cpu.to(device=target_device, non_blocking=True),
        invalid_token_ids_cpu.to(device=target_device, non_blocking=True) if has_invalid_token_ids else None,
        cu_invalid_token_num_cpu.to(device=target_device, non_blocking=True) if has_invalid_token_ids else None,
        is_all_greedy,
        has_invalid_token_ids,
        skip_top_k,
        skip_top_p,
        exist_req_use_random_seed,
        max_top_k,
    )

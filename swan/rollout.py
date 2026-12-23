from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RolloutBatch:
    full_ids: torch.Tensor          # [B, L_prompt + L_gen]
    attention_mask: torch.Tensor    # [B, L_prompt + L_gen]
    prompt_len: int
    completion_mask: torch.Tensor   # [B, L_gen] bool (True up to and including first EOS)
    behavior_logprobs: torch.Tensor # [B, L_gen] float32 log pi_behavior(y_t | x, y_<t)
    gen_lengths: torch.Tensor       # [B] int


def _selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Memory-efficient log_softmax gathered at `index` (mirrors TRL selective_log_softmax)."""
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    selected = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    logsumexp = torch.logsumexp(logits, dim=-1)
    return selected - logsumexp


def _selective_log_softmax_and_entropy(
    logits: torch.Tensor, index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact gathered log-prob and Shannon entropy H(p) = -sum p log p in fp32."""
    logits_f = logits.float()
    log_probs = torch.log_softmax(logits_f, dim=-1)
    selected = torch.gather(log_probs, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    probs = torch.exp(log_probs)
    entropy = -(probs * log_probs).sum(dim=-1)
    return selected, entropy


@torch.no_grad()
def generate_with_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_token_id: int,
    pad_token_id: int,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    do_sample: bool = True,
    past_key_values=None,
) -> RolloutBatch:
    """Generate rollouts and record exact unwarped-temperature behavior logprobs log pi_behavior(y_t).

    Uses `output_logits=True` (raw pre-warper logits) divided by `temperature` so that dense
    re-scoring at the exact same `temperature` yields mathematically exact importance ratios
    rho_t = pi_dense(y_t) / pi_SWAN(y_t) with zero sampler-warper discrepancy.
    """
    prompt_len = input_ids.shape[1]
    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 1.0
        gen_kwargs["top_k"] = 0
    if past_key_values is not None:
        gen_kwargs["cache"] = past_key_values

    out = model.generate(**gen_kwargs)
    full_ids = out.sequences  # [B, L_prompt + L_gen]
    gen_ids = full_ids[:, prompt_len:]  # [B, L_gen]

    # out.logits is a tuple of length L_gen, each [B, V]
    eff_temp = temperature if do_sample else 1.0
    step_logprobs = []
    for t, step_logits in enumerate(out.logits):
        scaled = step_logits.float() / eff_temp
        lp = _selective_log_softmax(scaled, gen_ids[:, t])
        step_logprobs.append(lp)
    behavior_logprobs = torch.stack(step_logprobs, dim=1)  # [B, L_gen]

    # Free out.logits immediately to release VRAM
    del out

    # Build completion mask: valid up to and including first EOS token
    is_eos = gen_ids == eos_token_id
    eos_cumsum = is_eos.long().cumsum(dim=1)
    completion_mask = (eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)
    gen_lengths = completion_mask.sum(dim=1)

    full_attn_mask = torch.cat([attention_mask, completion_mask.to(attention_mask.dtype)], dim=1)
    return RolloutBatch(
        full_ids=full_ids,
        attention_mask=full_attn_mask,
        prompt_len=prompt_len,
        completion_mask=completion_mask,
        behavior_logprobs=behavior_logprobs,
        gen_lengths=gen_lengths,
    )


@torch.no_grad()
def score_dense_logprobs(
    model: torch.nn.Module,
    batch: RolloutBatch,
    temperature: float = 0.8,
    do_sample: bool = True,
    micro_batch_size: int = 8,
    return_entropy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run micro-batched dense forward pass (SWAN OFF) to compute exact log pi_dense(y_t | x, y_<t).

    Uses `logits_to_keep = gen_len + 1` and micro-batching so peak logit VRAM stays tiny (~2 GB)
    even for large batch sizes and long rollouts.
    """
    eff_temp = temperature if do_sample else 1.0
    bsz = batch.full_ids.shape[0]
    gen_len = batch.full_ids.shape[1] - batch.prompt_len
    lp_chunks = []
    ent_chunks = []

    for start in range(0, bsz, micro_batch_size):
        end = min(start + micro_batch_size, bsz)
        mb_ids = batch.full_ids[start:end]
        mb_mask = batch.attention_mask[start:end]
        mb_gen_ids = mb_ids[:, batch.prompt_len :]  # [mb, L_gen]

        outputs = model(
            input_ids=mb_ids,
            attention_mask=mb_mask,
            use_cache=False,
            logits_to_keep=gen_len + 1,
        )
        # outputs.logits has shape [mb, gen_len + 1, V]: positions [0 : gen_len] predict gen_ids
        pred_logits = outputs.logits[:, :-1, :]  # [mb, L_gen, V]
        scaled = pred_logits.float() / eff_temp
        if return_entropy:
            lp, ent = _selective_log_softmax_and_entropy(scaled, mb_gen_ids)
            lp_chunks.append(lp)
            ent_chunks.append(ent)
        else:
            lp = _selective_log_softmax(scaled, mb_gen_ids)
            lp_chunks.append(lp)
        del outputs, pred_logits, scaled

    dense_lp = torch.cat(lp_chunks, dim=0)
    if return_entropy:
        return dense_lp, torch.cat(ent_chunks, dim=0)
    return dense_lp


def compute_ratio_stats(
    dense_logprobs: torch.Tensor,
    behavior_logprobs: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float = 0.2,
) -> dict[str, float]:
    """Compute off-policy mismatch diagnostics between pi_dense and pi_behavior (SWAN)."""
    valid = completion_mask.bool()
    log_rho = (dense_logprobs - behavior_logprobs)[valid]
    abs_log_rho = log_rho.abs()
    rho = torch.exp(log_rho.clamp(-20.0, 20.0))

    # Schulman k3 unbiased non-negative KL estimator: (rho - 1) - log_rho
    k3_kl = (rho - 1.0 - log_rho).mean().item()
    clipped_frac = ((rho - 1.0).abs() > clip_eps).float().mean().item()

    return {
        "n_tokens": int(valid.sum().item()),
        "mean_abs_log_rho": abs_log_rho.mean().item(),
        "p95_abs_log_rho": torch.quantile(abs_log_rho, 0.95).item(),
        "p99_abs_log_rho": torch.quantile(abs_log_rho, 0.99).item(),
        "max_abs_log_rho": abs_log_rho.max().item(),
        "mean_rho": rho.mean().item(),
        "max_rho": rho.max().item(),
        "min_rho": rho.min().item(),
        "k3_kl": k3_kl,
        "clipped_frac_0.2": clipped_frac,
    }

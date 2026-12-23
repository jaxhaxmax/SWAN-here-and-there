from __future__ import annotations

from contextlib import contextmanager
from typing import Callable

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .basis import SWANBasis, _set_attn_impl
from .cache import SWANDynamicCache
from .config import SWANConfig

_ACTIVE_SWAN_RUNTIME: dict[str, torch.Tensor] | None = None


def _swan_sdpa_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
):
    """SWAN runtime attention (Lemmas A.1 & A.2 of arXiv:2511.18936).

    Assumes `key` and `value` have already been rotated (and pruned outside buffer b) by
    SWANDynamicCache.update(). Rotates `query` by P_QK, runs fused SDPA, and un-rotates
    `attn_output` by P_VO^T before o_proj (mathematically identical to absorbing P_VO into W_V/W_O,
    with zero weight mutation so LoRA + dense learner toggling stays effortless).
    """
    runtime = _ACTIVE_SWAN_RUNTIME
    if runtime is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    layer_idx = module.layer_idx
    p_qk_q = runtime["p_qk_q"][layer_idx]  # [N_q, d_h, d_h]
    p_vo_q = runtime["p_vo_q"][layer_idx]  # [N_q, d_h, d_h]

    # query: [B, N_q, S_q, d_h]
    q_hat = torch.einsum("bhsd,hde->bhse", query, p_qk_q)

    # attn_output from sdpa_attention_forward: [B, S_q, N_q, d_h]
    attn_output, attn_weights = sdpa_attention_forward(
        module, q_hat, key, value, attention_mask, **kwargs
    )

    # Un-rotate o = o_hat @ P_VO^T  <=>  o_d = sum_e o_hat_e * (P_VO)_{d, e}
    attn_output = torch.einsum("bshe,hde->bshd", attn_output, p_vo_q)
    return attn_output, attn_weights


ALL_ATTENTION_FUNCTIONS.register("swan_sdpa", _swan_sdpa_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register("swan_sdpa", sdpa_mask)


@contextmanager
def swan_rollout_mode(
    model: torch.nn.Module,
    basis: SWANBasis,
    swan_config: SWANConfig,
):
    """Context manager enabling SWAN rotation/pruning for rollout generation.

    Yields a `make_cache()` factory that creates a fresh SWANDynamicCache for each generate() call.
    Outside this context, model attention is cleanly restored to stock dense SDPA.
    """
    global _ACTIVE_SWAN_RUNTIME
    param = next(model.parameters())
    runtime_mats = basis.prepare_runtime(device=param.device, dtype=param.dtype)
    prev_impl = _set_attn_impl(model, "swan_sdpa")
    prev_runtime = _ACTIVE_SWAN_RUNTIME
    _ACTIVE_SWAN_RUNTIME = runtime_mats

    def make_cache() -> SWANDynamicCache:
        return SWANDynamicCache(
            runtime_mats=runtime_mats,
            swan_config=swan_config,
            model_config=model.config,
        )

    try:
        yield make_cache
    finally:
        _ACTIVE_SWAN_RUNTIME = prev_runtime
        _set_attn_impl(model, prev_impl)

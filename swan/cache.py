from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache

from .config import SWANConfig


def magnitude_prune_topk(x: torch.Tensor, k_active: int) -> torch.Tensor:
    """Keep the top-k largest-magnitude entries along the last dim (`head_dim`), zeroing the rest.

    Mathematically identical to SWAN's sparse CSR storage (Alg. 1) for forward logits, logprobs,
    and RL off-policy ratio evaluation.
    """
    head_dim = x.shape[-1]
    if k_active >= head_dim:
        return x
    _, topk_idx = torch.topk(x.abs(), k=k_active, dim=-1, sorted=False)
    pruned = torch.zeros_like(x)
    pruned.scatter_(-1, topk_idx, x.gather(-1, topk_idx))
    return pruned


class SWANDynamicCache(DynamicCache):
    """Hybrid SWAN KV-Cache implementing Algorithm 1 of arXiv:2511.18936.

    - Rotates incoming K by P_QK and incoming V by P_VO before storing.
    - Prefill (seq_len > 1) executes with dense rotated K/V (zero prefill distortion).
    - During autoregressive decode (seq_len == 1), any token exiting the trailing dense buffer
      of size `config.buffer_size` is top-k magnitude-pruned in-place once (O(1) work per step).
    """

    def __init__(
        self,
        runtime_mats: dict[str, torch.Tensor],
        swan_config: SWANConfig,
        model_config=None,
    ):
        super().__init__(config=model_config)
        self.p_qk_kv = runtime_mats["p_qk_kv"]  # [L, N_kv, d_h, d_h]
        self.p_vo_kv = runtime_mats["p_vo_kv"]  # [L, N_kv, d_h, d_h]
        self.swan_config = swan_config
        self._pruned_until: dict[int, int] = {}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # key_states, value_states: [B, N_kv, S_new, d_h]
        s_new = key_states.shape[-2]
        head_dim = key_states.shape[-1]

        # Rotate incoming K and V into SWAN basis
        k_hat = torch.einsum("bhsd,hde->bhse", key_states, self.p_qk_kv[layer_idx])
        v_hat = torch.einsum("bhsd,hde->bhse", value_states, self.p_vo_kv[layer_idx])

        k_cache, v_cache = super().update(k_hat, v_hat, layer_idx, *args, **kwargs)

        # Prune evicted historical tokens during autoregressive decode steps (Algorithm 1)
        if s_new == 1 and self.swan_config.enabled:
            k_active = self.swan_config.k_active(head_dim)
            if k_active < head_dim:
                total_len = k_cache.shape[-2]
                prune_end = total_len - self.swan_config.buffer_size
                start = self._pruned_until.get(layer_idx, 0)
                if prune_end > start:
                    if self.swan_config.prune_keys:
                        k_cache[:, :, start:prune_end, :] = magnitude_prune_topk(
                            k_cache[:, :, start:prune_end, :], k_active
                        )
                    if self.swan_config.prune_values:
                        v_cache[:, :, start:prune_end, :] = magnitude_prune_topk(
                            v_cache[:, :, start:prune_end, :], k_active
                        )
                    self._pruned_until[layer_idx] = prune_end

        return k_cache, v_cache

    def sparsity_stats(self) -> dict[str, float]:
        """Measure actual zero fractions in historical vs dense-buffer regions across all layers."""
        hist_k_zeros = 0
        hist_k_total = 0
        hist_v_zeros = 0
        hist_v_total = 0
        buf_k_zeros = 0
        buf_k_total = 0
        seq_len = 0

        for l_idx, layer in enumerate(self.layers):
            if not getattr(layer, "is_initialized", False) or layer.keys is None:
                continue
            k = layer.keys
            v = layer.values
            seq_len = k.shape[-2]
            pe = self._pruned_until.get(l_idx, 0)
            if pe > 0:
                hk = k[:, :, :pe, :]
                hv = v[:, :, :pe, :]
                hist_k_zeros += int((hk == 0).sum().item())
                hist_k_total += hk.numel()
                hist_v_zeros += int((hv == 0).sum().item())
                hist_v_total += hv.numel()
            bk = k[:, :, pe:, :]
            buf_k_zeros += int((bk == 0).sum().item())
            buf_k_total += bk.numel()

        return {
            "seq_len": float(seq_len),
            "pruned_tokens": float(self._pruned_until.get(0, 0)),
            "hist_k_zero_frac": hist_k_zeros / hist_k_total if hist_k_total > 0 else 0.0,
            "hist_v_zero_frac": hist_v_zeros / hist_v_total if hist_v_total > 0 else 0.0,
            "buf_k_zero_frac": buf_k_zeros / buf_k_total if buf_k_total > 0 else 0.0,
        }

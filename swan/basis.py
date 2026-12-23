from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask


@dataclass
class SWANBasis:
    """Offline orthogonal rotation bases P_QK and P_VO per layer and KV-head (SWAN Sec. 4.1)."""

    p_qk: torch.Tensor  # [num_layers, num_kv_heads, head_dim, head_dim]
    p_vo: torch.Tensor  # [num_layers, num_kv_heads, head_dim, head_dim]
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    model_name: str = ""
    calibration_tokens: int = 0

    @property
    def num_layers(self) -> int:
        return self.p_qk.shape[0]

    @property
    def num_key_value_groups(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    def orthogonality_error(self) -> dict[str, float]:
        """Verify ||P^T P - I||_inf in float64."""
        eye = torch.eye(self.head_dim, dtype=torch.float64)
        qk = self.p_qk.to(torch.float64)
        vo = self.p_vo.to(torch.float64)
        err_qk = (torch.matmul(qk.transpose(-1, -2), qk) - eye).abs().max().item()
        err_vo = (torch.matmul(vo.transpose(-1, -2), vo) - eye).abs().max().item()
        return {"p_qk_max_err": err_qk, "p_vo_max_err": err_vo}

    def prepare_runtime(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Pre-cast KV-head and GQA-expanded Q-head projection matrices on target device/dtype."""
        g = self.num_key_value_groups
        p_qk_kv = self.p_qk.to(device=device, dtype=dtype).contiguous()
        p_vo_kv = self.p_vo.to(device=device, dtype=dtype).contiguous()
        p_qk_q = p_qk_kv.repeat_interleave(g, dim=1).contiguous()
        p_vo_q = p_vo_kv.repeat_interleave(g, dim=1).contiguous()
        return {
            "p_qk_kv": p_qk_kv,
            "p_vo_kv": p_vo_kv,
            "p_qk_q": p_qk_q,
            "p_vo_q": p_vo_q,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "p_qk": self.p_qk.cpu(),
                "p_vo": self.p_vo.cpu(),
                "num_q_heads": self.num_q_heads,
                "num_kv_heads": self.num_kv_heads,
                "head_dim": self.head_dim,
                "model_name": self.model_name,
                "calibration_tokens": self.calibration_tokens,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SWANBasis":
        data = torch.load(path, map_location="cpu", weights_only=True)
        return cls(**data)


def _get_effective_linear_weight(linear: torch.nn.Module) -> torch.Tensor:
    """Return effective [out_features, in_features] weight, supporting plain Linear and PEFT LoRA."""
    if hasattr(linear, "base_layer"):
        weight = linear.base_layer.weight.detach().to(torch.float64)
        # Support active PEFT LoRA adapters if present
        active_adapters = getattr(linear, "active_adapters", [])
        for adapter in active_adapters:
            if adapter in getattr(linear, "lora_A", {}) and adapter in getattr(linear, "lora_B", {}):
                lora_a = linear.lora_A[adapter].weight.detach().to(torch.float64)
                lora_b = linear.lora_B[adapter].weight.detach().to(torch.float64)
                scaling = linear.scaling[adapter]
                weight = weight + (lora_b @ lora_a) * scaling
        return weight
    return linear.weight.detach().to(torch.float64)


def _find_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Locate transformer decoder layers across plain HF and PEFT-wrapped causal LMs."""
    cur = model
    for attr in ("base_model", "model"):
        if hasattr(cur, attr):
            next_mod = getattr(cur, attr)
            if hasattr(next_mod, "model") and hasattr(next_mod.model, "layers"):
                return list(next_mod.model.layers)
            if hasattr(next_mod, "layers"):
                return list(next_mod.layers)
            cur = next_mod
    if hasattr(cur, "layers"):
        return list(cur.layers)
    raise ValueError(f"Could not find decoder layers on {type(model).__name__}")


def _set_attn_impl(model: torch.nn.Module, impl: str) -> str:
    """Set _attn_implementation on model config (including nested PEFT base_model.model.config)."""
    prev = model.config._attn_implementation
    seen = set()
    cur = model
    for _ in range(4):
        if cur is None:
            break
        cfg = getattr(cur, "config", None)
        if cfg is not None and id(cfg) not in seen:
            cfg._attn_implementation = impl
            seen.add(id(cfg))
        if hasattr(cur, "base_model"):
            cur = cur.base_model
        elif hasattr(cur, "model"):
            cur = cur.model
        else:
            break
    return prev


_CALIBRATION_STATE: dict[str, object] = {}


def _swan_calibrate_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    **kwargs,
):
    """Transparent attention hook that accumulates streaming float64 Gram matrices for SWAN SVD."""
    state = _CALIBRATION_STATE
    if state.get("active", False):
        layer_idx = module.layer_idx
        valid_mask: torch.Tensor = state["valid_mask"]  # [B, S] bool on same device
        n_kv: int = state["num_kv_heads"]
        g: int = state["num_groups"]
        d_h: int = state["head_dim"]

        # query: [B, N_q, S, d_h] -> [B, N_kv, G, S, d_h]
        # key, value: [B, N_kv, S, d_h]
        # Select only non-padding tokens using valid_mask [B, S]
        bsz, _, seq_len, _ = key.shape
        mask_flat = valid_mask.reshape(-1)  # [B * S]

        # Move batch & seq together for clean masking
        k_flat = key.permute(0, 2, 1, 3).reshape(bsz * seq_len, n_kv, d_h)[mask_flat]  # [N_tok, N_kv, d_h]
        v_flat = value.permute(0, 2, 1, 3).reshape(bsz * seq_len, n_kv, d_h)[mask_flat]  # [N_tok, N_kv, d_h]
        q_flat = (
            query.reshape(bsz, n_kv, g, seq_len, d_h)
            .permute(0, 3, 2, 1, 4)
            .reshape(bsz * seq_len, g, n_kv, d_h)[mask_flat]
            .reshape(-1, n_kv, d_h)
        )  # [N_tok * G, N_kv, d_h]

        q_64 = q_flat.to(torch.float64)
        k_64 = k_flat.to(torch.float64)
        v_64 = v_flat.to(torch.float64)

        gram_qk = torch.einsum("nhd,nhe->hde", q_64, q_64) + torch.einsum("nhd,nhe->hde", k_64, k_64)
        gram_vo = torch.einsum("nhd,nhe->hde", v_64, v_64)

        state["c_qk"][layer_idx] += gram_qk.cpu()
        state["c_vo"][layer_idx] += gram_vo.cpu()
        if layer_idx == 0:
            state["tokens"] += int(mask_flat.sum().item())

    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


ALL_ATTENTION_FUNCTIONS.register("swan_calibrate", _swan_calibrate_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register("swan_calibrate", sdpa_mask)


@torch.no_grad()
def calibrate_swan_basis(
    model: torch.nn.Module,
    tokenizer,
    texts: list[str],
    max_length: int = 512,
    batch_size: int = 2,
    model_name: str = "",
) -> SWANBasis:
    """Compute exact SWAN orthogonal bases P_QK and P_VO via streaming float64 Gram eigendecomposition.

    Mathematically identical to SVD of:
      S_QK^{(l,j)} = Concat(Q_grouped^{(l,j)}, K^{(l,j)})        (post-RoPE)
      S_VO^{(l,j)} = Concat(V^{(l,j)}, W_{O,grouped}^{(l,j)T})
    from Section 4.1 of SWAN (arXiv:2511.18936).
    """
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_q_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // num_q_heads)
    num_groups = num_q_heads // num_kv_heads

    c_qk = [torch.zeros((num_kv_heads, head_dim, head_dim), dtype=torch.float64) for _ in range(num_layers)]
    c_vo = [torch.zeros((num_kv_heads, head_dim, head_dim), dtype=torch.float64) for _ in range(num_layers)]

    was_training = model.training
    model.eval()
    prev_impl = _set_attn_impl(model, "swan_calibrate")
    device = next(model.parameters()).device

    _CALIBRATION_STATE.clear()
    _CALIBRATION_STATE.update(
        {
            "active": True,
            "c_qk": c_qk,
            "c_vo": c_vo,
            "num_kv_heads": num_kv_heads,
            "num_groups": num_groups,
            "head_dim": head_dim,
            "tokens": 0,
        }
    )

    try:
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            _CALIBRATION_STATE["valid_mask"] = attention_mask.bool()
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        _CALIBRATION_STATE["active"] = False
        _set_attn_impl(model, prev_impl)
        if was_training:
            model.train()

    # Add W_{O,grouped}^T contribution to C_VO for every layer (SWAN Sec. 4.1.1 & 4.1.2)
    layers = _find_decoder_layers(model)
    for l_idx, layer in enumerate(layers):
        w_o = _get_effective_linear_weight(layer.self_attn.o_proj).cpu()  # [d_model, N_q * d_h]
        d_model = w_o.shape[0]
        # Reshape to [N_kv, G * d_model, d_h] -> matches W_{O,grouped}^{(l,j)T}
        w_o_rows = (
            w_o.reshape(d_model, num_kv_heads, num_groups, head_dim)
            .permute(1, 2, 0, 3)
            .reshape(num_kv_heads, num_groups * d_model, head_dim)
        )
        c_vo[l_idx] += torch.einsum("hnd,hne->hde", w_o_rows, w_o_rows)

    # Eigendecomposition of symmetric PSD Gram matrices == exact right singular vectors of S
    p_qk_list = []
    p_vo_list = []
    for l_idx in range(num_layers):
        _, evecs_qk = torch.linalg.eigh(c_qk[l_idx])
        _, evecs_vo = torch.linalg.eigh(c_vo[l_idx])
        # Sort by descending singular value (flip last dim)
        p_qk_list.append(evecs_qk.flip(-1).to(torch.float32))
        p_vo_list.append(evecs_vo.flip(-1).to(torch.float32))

    return SWANBasis(
        p_qk=torch.stack(p_qk_list, dim=0),
        p_vo=torch.stack(p_vo_list, dim=0),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        model_name=model_name or getattr(cfg, "_name_or_path", ""),
        calibration_tokens=int(_CALIBRATION_STATE["tokens"]),
    )

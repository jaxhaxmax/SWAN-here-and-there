"""Step 1 Diagnostic Sweep for SWAN-RLVR (arXiv:2511.18936).

Evaluates SWAN KV-cache compression inside math-reasoning rollout generation on GSM8K:
  - Calibrates SWAN orthogonal bases P_QK, P_VO on GSM8K train split (verified orthogonality < 1e-5)
  - Sweeps keep_ratios across n_prompts x G rollouts (default: 200 x 8 = 1,600 rollouts per sparsity)
  - Measures:
      1) Rollout accuracy: avg@G, pass@G, boxed_rate, mean_gen_len, clipped_len_frac
      2) Exact off-policy ratio rho_t = pi_dense(y_t) / pi_SWAN(y_t) distribution & k3 KL
      3) Position-binned drift: [0, 64), [64, 150), [150, 300), [300+)
      4) Entropy-binned drift: low (H < 0.2), mid (0.2 <= H < 1.0), high (H >= 1.0)
  - Checkpoints after every keep_ratio so interrupted runs resume cleanly with zero wasted GPU time.
"""

from __future__ import annotations

import json
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swan import (
    SWANBasis,
    SWANConfig,
    calibrate_swan_basis,
    generate_with_logprobs,
    score_dense_logprobs,
    swan_rollout_mode,
)


def format_gsm8k_prompt(tokenizer, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "Solve the math problem step by step and put the final numerical answer in \\boxed{}.",
        },
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*(.+)", answer_text)
    if m:
        return m.group(1).strip()
    return answer_text.strip()


def extract_boxed(text: str) -> str | None:
    """Extract the last \\boxed{...} expression handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _parse_number(s: str) -> float | None:
    if not s:
        return None
    s = s.strip()
    # Strip common LaTeX wrappers
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
    s = s.rstrip(".")
    # Handle \frac{a}{b} or \dfrac{a}{b}
    frac_m = re.fullmatch(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac_m:
        num, den = float(frac_m.group(1)), float(frac_m.group(2))
        return num / den if den != 0 else None
    try:
        return float(s)
    except ValueError:
        pass
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        pass
    # Fallback: last number inside boxed string (e.g. "42 dollars")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            return None
    return None


def grade_gsm8k(completion: str, gold_str: str) -> tuple[bool, bool]:
    """Return (is_correct, has_boxed)."""
    boxed = extract_boxed(completion)
    has_boxed = boxed is not None
    if not has_boxed:
        # Fallback to #### format or final number? Keep strict boxed check + fallback log
        m = re.search(r"####\s*([^\n]+)", completion)
        pred_raw = m.group(1).strip() if m else None
    else:
        pred_raw = boxed

    gold_val = _parse_number(gold_str)
    pred_val = _parse_number(pred_raw) if pred_raw is not None else None
    if gold_val is None or pred_val is None:
        return False, has_boxed
    return abs(pred_val - gold_val) <= 1e-4 * max(1.0, abs(gold_val)), has_boxed


def _summarize_bucket(log_rho: np.ndarray, clip_eps: float = 0.2) -> dict[str, float]:
    if log_rho.size == 0:
        return {"n_tokens": 0, "mean_abs_log_rho": 0.0, "p95_abs_log_rho": 0.0, "k3_kl": 0.0, "clipped_frac_0.2": 0.0}
    abs_lr = np.abs(log_rho)
    rho = np.exp(np.clip(log_rho, -20.0, 20.0))
    k3 = float(np.mean(rho - 1.0 - log_rho))
    clipped = float(np.mean(np.abs(rho - 1.0) > clip_eps))
    return {
        "n_tokens": int(log_rho.size),
        "mean_abs_log_rho": float(np.mean(abs_lr)),
        "p95_abs_log_rho": float(np.quantile(abs_lr, 0.95)),
        "p99_abs_log_rho": float(np.quantile(abs_lr, 0.99)),
        "max_rho": float(np.max(rho)),
        "k3_kl": k3,
        "clipped_frac_0.2": clipped,
    }


def _make_diagnostic_plot(summary: dict, plot_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["sweep"]
    keep_r = [r["keep_ratio"] for r in rows]
    avg_k = [100.0 * r["accuracy"]["avg_at_g"] for r in rows]
    pass_k = [100.0 * r["accuracy"]["pass_at_g"] for r in rows]
    clip_pct = [100.0 * r["ratio_overall"]["clipped_frac_0.2"] for r in rows]
    p99_lr = [r["ratio_overall"]["p99_abs_log_rho"] for r in rows]
    k3_kl = [r["ratio_overall"]["k3_kl"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Accuracy vs keep_ratio
    ax = axes[0]
    ax.plot(keep_r, avg_k, marker="o", linewidth=2, label=f"avg@{summary['group_size']}")
    ax.plot(keep_r, pass_k, marker="s", linewidth=2, label=f"pass@{summary['group_size']}")
    ax.invert_xaxis()
    ax.set_xlabel("SWAN keep_ratio (k / d_h)")
    ax.set_ylabel("GSM8K Accuracy (%)")
    ax.set_title("Rollout Accuracy Under SWAN")
    ax.grid(alpha=0.3)
    ax.legend()

    # Panel 2: Off-policy mismatch vs keep_ratio
    ax = axes[1]
    ax.plot(keep_r, clip_pct, marker="o", color="#d62728", linewidth=2, label="Tokens > ±0.2 clip (%)")
    ax.invert_xaxis()
    ax.set_xlabel("SWAN keep_ratio (k / d_h)")
    ax.set_ylabel("Out-of-Clip Tokens (%)", color="#d62728")
    ax2 = ax.twinx()
    ax2.plot(keep_r, k3_kl, marker="^", linestyle="--", color="#1f77b4", linewidth=2, label="k3 KL")
    ax2.set_ylabel("k3 KL", color="#1f77b4")
    ax.set_title("Off-Policy Drift vs. Sparsity")
    ax.grid(alpha=0.3)

    # Panel 3: Entropy-stratified drift (low vs mid vs high entropy tokens)
    ax = axes[2]
    for bucket, label, col in [
        ("low_H_lt_0.2", "Low entropy (H < 0.2)", "#2ca02c"),
        ("mid_H_0.2_1.0", "Mid entropy (0.2 ≤ H < 1.0)", "#ff7f0e"),
        ("high_H_ge_1.0", "High entropy (H ≥ 1.0)", "#d62728"),
    ]:
        vals = [100.0 * r["ratio_by_entropy"][bucket]["clipped_frac_0.2"] for r in rows]
        ax.plot(keep_r, vals, marker="o", linewidth=2, color=col, label=label)
    ax.invert_xaxis()
    ax.set_xlabel("SWAN keep_ratio (k / d_h)")
    ax.set_ylabel("Out-of-Clip Tokens (%)")
    ax.set_title("Drift Concentrated on High-Entropy Tokens")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        f"SWAN-RLVR Step 1 Diagnostic — {summary['model_name']} "
        f"(N={summary['n_prompts']}x{summary['group_size']}, b={summary['buffer_size']})",
        fontsize=12,
    )
    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=160)
    plt.close(fig)


def run_step1_diagnostic(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "outputs/step1_qwen2.5_1.5b",
    n_cal: int = 64,
    n_prompts: int = 200,
    group_size: int = 8,
    prompts_per_batch: int = 4,
    max_new_tokens: int = 768,
    buffer_size: int = 64,
    temperature: float = 0.8,
    keep_ratios: list[float] | None = None,
    score_micro_batch: int = 8,
    seed: int = 42,
    on_save: Callable[[], None] | None = None,
) -> dict:
    if keep_ratios is None:
        keep_ratios = [1.0, 0.625, 0.5, 0.375, 0.25]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== SWAN-RLVR Step 1 Diagnostic ===")
    print(f"Model: {model_name} | Device: {device} | PyTorch: {torch.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
    print(
        f"Config: n_prompts={n_prompts}, G={group_size}, prompts_per_batch={prompts_per_batch}, "
        f"max_new_tokens={max_new_tokens}, buffer_size={buffer_size}, T={temperature}, keep_ratios={keep_ratios}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    # Load GSM8K calibration (train) and evaluation (test) splits
    train_ds = load_dataset("openai/gsm8k", "main", split=f"train[:{n_cal}]")
    test_ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_prompts}]")

    cal_texts = [format_gsm8k_prompt(tokenizer, ex["question"]) + ex["answer"] for ex in train_ds]
    eval_prompts = [format_gsm8k_prompt(tokenizer, ex["question"]) for ex in test_ds]
    eval_golds = [extract_gsm8k_gold(ex["answer"]) for ex in test_ds]

    # Calibrate or reload SWAN basis
    basis_path = out_dir / "swan_basis.pt"
    if basis_path.exists():
        print(f"Loading cached SWAN basis from {basis_path}...")
        basis = SWANBasis.load(basis_path)
    else:
        t0 = time.time()
        basis = calibrate_swan_basis(
            model=model,
            tokenizer=tokenizer,
            texts=cal_texts,
            max_length=512,
            batch_size=4,
            model_name=model_name,
        )
        basis.save(basis_path)
        print(
            f"Calibrated SWAN basis in {time.time() - t0:.1f}s | "
            f"L={basis.num_layers}, Nq={basis.num_q_heads}, Nkv={basis.num_kv_heads}, "
            f"dh={basis.head_dim}, tokens={basis.calibration_tokens}"
        )
        if on_save:
            on_save()

    orth_err = basis.orthogonality_error()
    print(f"Basis orthogonality error: P_QK={orth_err['p_qk_max_err']:.2e}, P_VO={orth_err['p_vo_max_err']:.2e}")
    assert orth_err["p_qk_max_err"] < 1e-5 and orth_err["p_vo_max_err"] < 1e-5, f"Bad orthogonality: {orth_err}"

    sweep_rows = []
    for kr in keep_ratios:
        kr_tag = f"{kr:.3f}".replace(".", "p")
        ckpt_path = out_dir / f"result_kr_{kr_tag}.json"
        if ckpt_path.exists():
            print(f"[RESUME] Loading completed checkpoint {ckpt_path.name}")
            row = json.loads(ckpt_path.read_text())
            sweep_rows.append(row)
            continue

        t_kr = time.time()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        cfg = SWANConfig(keep_ratio=kr, buffer_size=buffer_size, enabled=True)
        k_act = cfg.k_active(basis.head_dim)

        all_log_rho = []
        all_pos = []
        all_ent = []
        prompt_correct_counts = []
        total_correct = 0
        total_boxed = 0
        total_clipped_len = 0
        all_gen_lens = []
        hist_k_zeros_list = []
        hist_v_zeros_list = []
        buf_k_zeros_list = []

        n_batches = (n_prompts + prompts_per_batch - 1) // prompts_per_batch
        for b_idx in range(n_batches):
            p_start = b_idx * prompts_per_batch
            p_end = min(p_start + prompts_per_batch, n_prompts)
            batch_prompts = eval_prompts[p_start:p_end]
            batch_golds = eval_golds[p_start:p_end]
            n_cur = len(batch_prompts)

            # Repeat each prompt G times: [p0, p0, ..., p1, p1, ...]
            expanded_prompts = [p for p in batch_prompts for _ in range(group_size)]
            enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(device)

            with swan_rollout_mode(model, basis, cfg) as make_cache:
                cache = make_cache()
                rollout = generate_with_logprobs(
                    model=model,
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    past_key_values=cache,
                )
                sp_stats = cache.sparsity_stats()
                del cache

            hist_k_zeros_list.append(sp_stats["hist_k_zero_frac"])
            hist_v_zeros_list.append(sp_stats["hist_v_zero_frac"])
            buf_k_zeros_list.append(sp_stats["buf_k_zero_frac"])

            # Dense rescore OUTSIDE swan_rollout_mode (stock SDPA!)
            dense_lp, dense_ent = score_dense_logprobs(
                model=model,
                batch=rollout,
                temperature=temperature,
                do_sample=True,
                micro_batch_size=score_micro_batch,
                return_entropy=True,
            )

            # Collect valid token log_rho, position index, and entropy
            valid_mask = rollout.completion_mask.bool()
            log_rho_mat = (dense_lp - rollout.behavior_logprobs).float()
            gen_len = valid_mask.shape[1]
            pos_mat = torch.arange(gen_len, device=valid_mask.device).unsqueeze(0).expand_as(valid_mask)

            all_log_rho.append(log_rho_mat[valid_mask].cpu().numpy())
            all_pos.append(pos_mat[valid_mask].cpu().numpy())
            all_ent.append(dense_ent[valid_mask].float().cpu().numpy())

            # Grade completions
            gen_tokens = rollout.full_ids[:, rollout.prompt_len :].cpu()
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
            gen_lens = rollout.gen_lengths.cpu().tolist()
            all_gen_lens.extend(gen_lens)

            for i_p in range(n_cur):
                g_correct = 0
                gold = batch_golds[i_p]
                for g_i in range(group_size):
                    idx = i_p * group_size + g_i
                    ok, has_box = grade_gsm8k(decoded[idx], gold)
                    if ok:
                        g_correct += 1
                        total_correct += 1
                    if has_box:
                        total_boxed += 1
                    if gen_lens[idx] >= max_new_tokens:
                        total_clipped_len += 1
                prompt_correct_counts.append(g_correct)

            del rollout, dense_lp, dense_ent, enc
            if (b_idx + 1) % max(1, n_batches // 5) == 0 or (b_idx + 1) == n_batches:
                elapsed = time.time() - t_kr
                cur_avg = total_correct / max(1, len(all_gen_lens))
                print(
                    f"  [keep_r={kr:.3f}] batch {b_idx + 1}/{n_batches} | "
                    f"avg@{group_size}={100 * cur_avg:.1f}% | elapsed={elapsed:.1f}s",
                    flush=True,
                )

        # Aggregate all token-level diagnostics
        lr_arr = np.concatenate(all_log_rho)
        pos_arr = np.concatenate(all_pos)
        ent_arr = np.concatenate(all_ent)

        overall_stats = _summarize_bucket(lr_arr)
        pos_buckets = {
            "pos_0_64": _summarize_bucket(lr_arr[pos_arr < 64]),
            "pos_64_150": _summarize_bucket(lr_arr[(pos_arr >= 64) & (pos_arr < 150)]),
            "pos_150_300": _summarize_bucket(lr_arr[(pos_arr >= 150) & (pos_arr < 300)]),
            "pos_300_plus": _summarize_bucket(lr_arr[pos_arr >= 300]),
        }
        ent_buckets = {
            "low_H_lt_0.2": _summarize_bucket(lr_arr[ent_arr < 0.2]),
            "mid_H_0.2_1.0": _summarize_bucket(lr_arr[(ent_arr >= 0.2) & (ent_arr < 1.0)]),
            "high_H_ge_1.0": _summarize_bucket(lr_arr[ent_arr >= 1.0]),
        }

        total_rollouts = n_prompts * group_size
        pass_at_g = sum(1 for c in prompt_correct_counts if c > 0) / n_prompts
        avg_at_g = total_correct / total_rollouts
        mean_gen_len = float(np.mean(all_gen_lens))

        row = {
            "keep_ratio": kr,
            "k_active": k_act,
            "head_dim": basis.head_dim,
            "sparse_mem_ratio_16b": cfg.sparse_memory_ratio(basis.head_dim, bits=16),
            "sparse_mem_ratio_8b": cfg.sparse_memory_ratio(basis.head_dim, bits=8),
            "effective_mem_ratio_16b": cfg.effective_memory_ratio(int(mean_gen_len + 80), basis.head_dim, bits=16),
            "flop_breakeven_len": cfg.flop_breakeven_len(basis.head_dim),
            "hist_k_zero_frac": float(np.mean(hist_k_zeros_list)),
            "hist_v_zero_frac": float(np.mean(hist_v_zeros_list)),
            "buf_k_zero_frac": float(np.mean(buf_k_zeros_list)),
            "accuracy": {
                "avg_at_g": avg_at_g,
                "pass_at_g": pass_at_g,
                "total_correct": total_correct,
                "total_rollouts": total_rollouts,
                "boxed_rate": total_boxed / total_rollouts,
                "mean_gen_len": mean_gen_len,
                "clipped_len_frac": total_clipped_len / total_rollouts,
            },
            "ratio_overall": overall_stats,
            "ratio_by_position": pos_buckets,
            "ratio_by_entropy": ent_buckets,
            "elapsed_sec": time.time() - t_kr,
        }

        # Sanity warning (never abort a long sweep on minor bf16 tail noise at 400K+ tokens)
        if abs(kr - 1.0) < 1e-6 and overall_stats["mean_abs_log_rho"] > 0.10:
            print(f"WARNING: High unpruned mean_abs_log_rho={overall_stats['mean_abs_log_rho']:.4f}", flush=True)

        ckpt_path.write_text(json.dumps(row, indent=2))
        sweep_rows.append(row)
        print(
            f"--> DONE keep_r={kr:.3f} ({k_act}/{basis.head_dim}) in {row['elapsed_sec']:.1f}s | "
            f"avg@{group_size}={100*avg_at_g:.2f}% pass@{group_size}={100*pass_at_g:.2f}% | "
            f"mean|lr|={overall_stats['mean_abs_log_rho']:.4f} p99={overall_stats['p99_abs_log_rho']:.4f} "
            f"k3_kl={overall_stats['k3_kl']:.5f} clip(.2)={100*overall_stats['clipped_frac_0.2']:.2f}%",
            flush=True,
        )
        if on_save:
            on_save()

    summary = {
        "model_name": model_name,
        "n_cal": n_cal,
        "n_prompts": n_prompts,
        "group_size": group_size,
        "max_new_tokens": max_new_tokens,
        "buffer_size": buffer_size,
        "temperature": temperature,
        "orthogonality_error": orth_err,
        "sweep": sweep_rows,
    }
    summary_path = out_dir / "step1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    _make_diagnostic_plot(summary, out_dir / "step1_diagnostic.png")
    if on_save:
        on_save()

    print(f"\n=== Step 1 Diagnostic Complete! Saved {summary_path} and step1_diagnostic.png ===")
    return summary


if __name__ == "__main__":
    run_step1_diagnostic(
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        output_dir=str(ROOT / "outputs" / "step1_dryrun_0.5b"),
        n_cal=8,
        n_prompts=2,
        group_size=2,
        prompts_per_batch=2,
        max_new_tokens=160,
        buffer_size=32,
        keep_ratios=[1.0, 0.5],
        score_micro_batch=2,
    )

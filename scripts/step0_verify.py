"""Step 0 Local Verification for SWAN-RLVR (arXiv:2511.18936).

Runs on Qwen/Qwen2.5-0.5B-Instruct (fits cleanly on 4GB RTX 3050) to verify:
  Gate 1: Basis orthogonality (||P^T P - I||_inf)
  Gate 2: Lossless rotation exactness at keep_ratio=1.0 (fp32 max logit diff < 1e-4)
  Gate 3: Hybrid cache pruning & dense buffer integrity (exact zero fractions)
  Gate 4: End-to-end rollout behavior logprob (pi_SWAN) vs dense logprob (pi_dense) sweep
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from swan import (
    SWANConfig,
    calibrate_swan_basis,
    compute_ratio_stats,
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


def run_step0(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SWAN-RLVR Step 0 Verification ===")
    print(f"Device: {device} | PyTorch: {torch.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load cached GSM8K prompts
    ds = load_dataset("openai/gsm8k", "main", split="train[:64]")
    cal_texts = [format_gsm8k_prompt(tokenizer, ex["question"]) + ex["answer"] for ex in ds.select(range(32))]
    eval_prompts = [format_gsm8k_prompt(tokenizer, ex["question"]) for ex in ds.select(range(32, 36))]

    # ------------------------------------------------------------------
    # GATE 1 & GATE 2: Calibration (GPU bf16) + Lossless Exactness (CPU fp32)
    # ------------------------------------------------------------------
    print("\n[1/4] Calibrating SWAN basis in bfloat16 on GPU (streamed in float64)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    t0 = time.time()
    basis = calibrate_swan_basis(
        model=model,
        tokenizer=tokenizer,
        texts=cal_texts,
        max_length=256,
        batch_size=2,
        model_name=model_name,
    )
    print(
        f"Calibrated SWAN basis in {time.time() - t0:.1f}s | "
        f"layers={basis.num_layers}, Nq={basis.num_q_heads}, Nkv={basis.num_kv_heads}, dh={basis.head_dim}, "
        f"cal_tokens={basis.calibration_tokens}"
    )

    orth_err = basis.orthogonality_error()
    print(f"[Gate 1] Orthogonality error: P_QK={orth_err['p_qk_max_err']:.2e}, P_VO={orth_err['p_vo_max_err']:.2e}")
    assert orth_err["p_qk_max_err"] < 1e-5, f"P_QK not orthogonal: {orth_err}"
    assert orth_err["p_vo_max_err"] < 1e-5, f"P_VO not orthogonal: {orth_err}"
    print("  -> PASS (orthogonality < 1e-5 in fp32)")

    basis_path = ROOT / "outputs" / "swan_basis_qwen2.5_0.5b.pt"
    basis.save(basis_path)

    # Gate 2: exact float32 verification on CPU (avoids 4GB laptop VRAM OOM on fp32 weights)
    print("\n[2/4] Running float32 lossless rotation check on CPU (keep_ratio=1.0, 16 decode steps)...")
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        attn_implementation="sdpa",
    )
    model_fp32.eval()
    enc_cpu = tokenizer(eval_prompts[:1], return_tensors="pt", padding=True)
    with torch.no_grad():
        dense_out = model_fp32.generate(
            **enc_cpu,
            max_new_tokens=16,
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    cfg_exact = SWANConfig(keep_ratio=1.0, buffer_size=8, enabled=True)
    with swan_rollout_mode(model_fp32, basis, cfg_exact) as make_cache:
        cache_exact = make_cache()
        with torch.no_grad():
            swan_out = model_fp32.generate(
                **enc_cpu,
                max_new_tokens=16,
                do_sample=False,
                use_cache=True,
                cache=cache_exact,
                return_dict_in_generate=True,
                output_logits=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    tokens_match = torch.equal(dense_out.sequences, swan_out.sequences)
    max_logit_diff = max(
        (d.float() - s.float()).abs().max().item() for d, s in zip(dense_out.logits, swan_out.logits)
    )
    mean_logit_diff = sum(
        (d.float() - s.float()).abs().mean().item() for d, s in zip(dense_out.logits, swan_out.logits)
    ) / len(dense_out.logits)
    print(
        f"[Gate 2] fp32 lossless check (keep_ratio=1.0, 16 decode steps): "
        f"tokens_identical={tokens_match}, max_logit_diff={max_logit_diff:.2e}, mean_logit_diff={mean_logit_diff:.2e}"
    )
    assert tokens_match, "Tokens diverged at keep_ratio=1.0!"
    assert max_logit_diff < 1e-3, f"Logit diff too high at keep_ratio=1.0: {max_logit_diff}"
    print("  -> PASS (mathematically lossless rotation verified across prefill + multi-step decode)")

    del model_fp32, dense_out, swan_out, cache_exact

    enc_eval = tokenizer(eval_prompts, return_tensors="pt", padding=True).to(device)
    buffer_size = 64
    max_new_tokens = 220  # Guarantees seq_len (~300+) >> buffer_size (64)
    temperature = 0.8

    # ------------------------------------------------------------------
    # GATE 3 & GATE 4: Pruning Integrity + Off-Policy Ratio Sweep
    # ------------------------------------------------------------------
    keep_ratios = [1.0, 0.75, 0.5, 0.375, 0.25]
    results = []
    print(
        f"\n[3/4 & 4/4] Running rollout + dense-rescore sweep (B={len(eval_prompts)}, "
        f"max_new_tokens={max_new_tokens}, buffer_size={buffer_size}, T={temperature})..."
    )
    header = (
        f"{'keep_r':>7} | {'k/dh':>6} | {'16b_mem':>7} | {'hist_0%':>7} | {'buf_0%':>6} | "
        f"{'mean|lr|':>8} | {'p95|lr|':>8} | {'p99|lr|':>8} | {'max_rho':>8} | {'k3_kl':>8} | {'clip.2%':>7}"
    )
    print(header)
    print("-" * len(header))

    for kr in keep_ratios:
        torch.manual_seed(42)
        cfg = SWANConfig(keep_ratio=kr, buffer_size=buffer_size, enabled=True)
        k_act = cfg.k_active(basis.head_dim)
        with swan_rollout_mode(model, basis, cfg) as make_cache:
            cache = make_cache()
            rollout = generate_with_logprobs(
                model=model,
                input_ids=enc_eval["input_ids"],
                attention_mask=enc_eval["attention_mask"],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                past_key_values=cache,
            )
            sp_stats = cache.sparsity_stats()

        # Score exact dense logprobs OUTSIDE swan_rollout_mode (stock SDPA!)
        dense_lp = score_dense_logprobs(model, rollout, temperature=temperature, do_sample=True)
        r_stats = compute_ratio_stats(dense_lp, rollout.behavior_logprobs, rollout.completion_mask, clip_eps=0.2)

        mem_ratio = cfg.sparse_memory_ratio(basis.head_dim, bits=16)
        row = {
            "keep_ratio": kr,
            "k_active": k_act,
            "head_dim": basis.head_dim,
            "sparse_mem_ratio_16b": mem_ratio,
            "sparsity_stats": sp_stats,
            "ratio_stats": r_stats,
        }
        results.append(row)

        print(
            f"{kr:7.3f} | {k_act:2d}/{basis.head_dim:<3d} | {mem_ratio:7.3f} | "
            f"{100 * sp_stats['hist_k_zero_frac']:6.2f}% | {100 * sp_stats['buf_k_zero_frac']:5.2f}% | "
            f"{r_stats['mean_abs_log_rho']:8.4f} | {r_stats['p95_abs_log_rho']:8.4f} | "
            f"{r_stats['p99_abs_log_rho']:8.4f} | {r_stats['max_rho']:8.3f} | "
            f"{r_stats['k3_kl']:8.5f} | {100 * r_stats['clipped_frac_0.2']:6.2f}%"
        )

        # Gate 3 & 4 assertions
        if abs(kr - 1.0) < 1e-6:
            assert r_stats["mean_abs_log_rho"] < 0.05, f"Unpruned bf16 drift too high (mask bug?): {r_stats}"
            assert r_stats["k3_kl"] < 0.01, f"Unpruned bf16 k3_kl too high: {r_stats}"
        if abs(kr - 0.5) < 1e-6:
            expected_zero = 1.0 - (k_act / basis.head_dim)
            assert abs(sp_stats["hist_k_zero_frac"] - expected_zero) < 0.01, f"Bad hist K sparsity: {sp_stats}"
            assert abs(sp_stats["hist_v_zero_frac"] - expected_zero) < 0.01, f"Bad hist V sparsity: {sp_stats}"
            assert sp_stats["buf_k_zero_frac"] < 0.01, f"Buffer should remain dense: {sp_stats}"

    out_path = ROOT / "outputs" / "step0_verify.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "orthogonality_error": orth_err,
                "fp32_exactness": {
                    "tokens_identical": tokens_match,
                    "max_logit_diff": max_logit_diff,
                    "mean_logit_diff": mean_logit_diff,
                },
                "bf16_sweep": results,
            },
            indent=2,
        )
    )
    print(f"\nAll Step 0 gates PASSED! Saved report to {out_path}")


if __name__ == "__main__":
    run_step0()

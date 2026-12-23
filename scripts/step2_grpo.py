"""Step 2 & Step 3: Controlled 3-Arm GRPO Training + LoRA Basis-Drift Audit for SWAN-RLVR.

Arms:
  1. `dense`      : Standard on-policy GRPO (stock dense attention rollouts)
  2. `naive_swan` : Rollouts via SWAN (keep_r=0.375, b=64), uncorrected dense GRPO update
  3. `tis_swan`   : Rollouts via SWAN (keep_r=0.375, b=64), IcePop-TIS token-level mismatch fix:
                    w_t = rho_t * 1[rho_min <= rho_t <= rho_max] (detached), where
                    rho_t = pi_dense(y_t) / pi_SWAN(y_t) using free saved rollout logprobs.

Includes built-in Step 3 (LoRA Basis-Drift Audit) at every checkpoint (steps 50, 100, 150):
  - Recomputes fresh SVD basis P_t from current LoRA-adapted weights
  - Measures subspace/basis drift vs frozen P_0 AND compares off-policy drift under P_0 vs P_t.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.step1_diagnostic import extract_gsm8k_gold, format_gsm8k_prompt, grade_gsm8k
from swan import (
    SWANBasis,
    SWANConfig,
    calibrate_swan_basis,
    compute_ratio_stats,
    generate_with_logprobs,
    score_dense_logprobs,
    swan_rollout_mode,
)
from swan.rollout import _selective_log_softmax


@torch.no_grad()
def evaluate_greedy_dense(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    golds: list[str],
    max_new_tokens: int = 512,
    batch_size: int = 32,
) -> dict[str, float]:
    """Fast dense greedy evaluation on held-out GSM8K test prompts."""
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    boxed = 0
    total_len = 0
    clipped = 0

    for start in range(0, len(prompts), batch_size):
        bp = prompts[start : start + batch_size]
        bg = golds[start : start + batch_size]
        enc = tokenizer(bp, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]
        out = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[:, prompt_len:].cpu()
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for text, gold, seq in zip(decoded, bg, gen_ids):
            ok, has_box = grade_gsm8k(text, gold)
            if ok:
                correct += 1
            if has_box:
                boxed += 1
            # Count non-pad/eos tokens
            eos_pos = (seq == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            seq_len = int(eos_pos[0].item() + 1) if len(eos_pos) > 0 else int(len(seq))
            total_len += seq_len
            if seq_len >= max_new_tokens:
                clipped += 1
        del enc, out

    n = len(prompts)
    return {
        "greedy_acc": correct / n,
        "correct": correct,
        "total": n,
        "boxed_rate": boxed / n,
        "mean_len": total_len / n,
        "clipped_frac": clipped / n,
    }


@torch.no_grad()
def measure_basis_drift(
    model: torch.nn.Module,
    tokenizer,
    basis_0: SWANBasis,
    cal_texts: list[str],
    probe_prompts: list[str],
    swan_cfg: SWANConfig,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
) -> dict[str, float]:
    """Step 3: Measure LoRA-induced drift of frozen basis P_0 vs freshly recomputed P_t."""
    device = next(model.parameters()).device
    model.eval()
    t0 = time.time()

    basis_t = calibrate_swan_basis(
        model=model,
        tokenizer=tokenizer,
        texts=cal_texts,
        max_length=512,
        batch_size=4,
        model_name=basis_0.model_name,
    )

    # Measure principal-subspace cosine similarity on top-k active dims (sign-invariant!)
    k = swan_cfg.k_active(basis_0.head_dim)
    qk0 = basis_0.p_qk[..., :k].to(torch.float64)  # [L, N_kv, d_h, k]
    qkt = basis_t.p_qk[..., :k].to(torch.float64)
    vo0 = basis_0.p_vo[..., :k].to(torch.float64)
    vot = basis_t.p_vo[..., :k].to(torch.float64)

    # Projection overlap: (1/k) * ||U_0^T U_t||_F^2 in [0, 1] (1.0 = identical k-dim subspace)
    qk_overlap = ((torch.matmul(qk0.transpose(-1, -2), qkt) ** 2).sum(dim=(-1, -2)) / k).mean().item()
    vo_overlap = ((torch.matmul(vo0.transpose(-1, -2), vot) ** 2).sum(dim=(-1, -2)) / k).mean().item()

    # Functional check: compare off-policy drift on probe prompts under frozen P_0 vs fresh P_t
    enc = tokenizer(probe_prompts, return_tensors="pt", padding=True).to(device)
    stats_pair = {}
    for label, b_obj in [("frozen_P0", basis_0), ("fresh_Pt", basis_t)]:
        torch.manual_seed(1234)
        with swan_rollout_mode(model, b_obj, swan_cfg) as make_cache:
            rollout = generate_with_logprobs(
                model=model,
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                past_key_values=make_cache(),
            )
        dense_lp = score_dense_logprobs(model, rollout, temperature=temperature, do_sample=True, micro_batch_size=4)
        stats_pair[label] = compute_ratio_stats(dense_lp, rollout.behavior_logprobs, rollout.completion_mask)
        del rollout, dense_lp

    return {
        "qk_top_k_subspace_overlap": qk_overlap,
        "vo_top_k_subspace_overlap": vo_overlap,
        "frozen_P0_mean_abs_log_rho": stats_pair["frozen_P0"]["mean_abs_log_rho"],
        "fresh_Pt_mean_abs_log_rho": stats_pair["fresh_Pt"]["mean_abs_log_rho"],
        "frozen_P0_clip_0.2": stats_pair["frozen_P0"]["clipped_frac_0.2"],
        "fresh_Pt_clip_0.2": stats_pair["fresh_Pt"]["clipped_frac_0.2"],
        "frozen_P0_k3_kl": stats_pair["frozen_P0"]["k3_kl"],
        "fresh_Pt_k3_kl": stats_pair["fresh_Pt"]["k3_kl"],
        "elapsed_sec": time.time() - t0,
    }


def run_grpo_arm(
    arm: str = "dense",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "outputs/step2_grpo/dense",
    basis_path: str = "",
    max_steps: int = 150,
    prompts_per_step: int = 8,
    group_size: int = 8,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    keep_ratio: float = 0.375,
    buffer_size: int = 64,
    lr: float = 1e-5,
    kl_beta: float = 0.01,
    tis_low: float = 0.5,
    tis_high: float = 2.0,
    lora_r: int = 32,
    lora_alpha: int = 64,
    backward_mb: int = 4,
    eval_every: int = 50,
    n_eval_prompts: int = 200,
    eval_batch_size: int = 32,
    n_cal: int = 64,
    seed: int = 42,
    on_save: Callable[[], None] | None = None,
) -> dict:
    assert arm in ("dense", "naive_swan", "tis_swan"), f"Invalid arm: {arm}"
    use_swan = arm in ("naive_swan", "tis_swan")
    use_tis = arm == "tis_swan"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "final_summary.json"
    if summary_path.exists():
        print(f"[RESUME] Arm '{arm}' already completed ({summary_path}). Skipping.")
        return json.loads(summary_path.read_text())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SWAN-RLVR Step 2 GRPO — Arm: {arm} ===")
    print(f"Model: {model_name} | Device: {device} | PyTorch: {torch.__version__}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {torch.cuda.mem_get_info()[0] / 1e9:.2f} GB")
    print(
        f"Config: steps={max_steps}, batch={prompts_per_step}x{group_size}, max_new_tokens={max_new_tokens}, "
        f"keep_r={keep_ratio if use_swan else 1.0}, b={buffer_size}, lr={lr}, kl_beta={kl_beta}, "
        f"tis=[{tis_low}, {tis_high}] (use_tis={use_tis})"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    base_model.config.use_cache = True

    # Datasets (deterministic shuffle so all 3 arms see identical prompt stream)
    train_ds = load_dataset("openai/gsm8k", "main", split="train")
    test_ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_eval_prompts}]")

    cal_texts = [format_gsm8k_prompt(tokenizer, train_ds[i]["question"]) + train_ds[i]["answer"] for i in range(n_cal)]
    eval_prompts = [format_gsm8k_prompt(tokenizer, ex["question"]) for ex in test_ds]
    eval_golds = [extract_gsm8k_gold(ex["answer"]) for ex in test_ds]

    # Deterministic training prompt order (skip calibration indices to avoid overlap)
    rng = random.Random(seed)
    train_indices = list(range(n_cal, len(train_ds)))
    rng.shuffle(train_indices)

    # Load or calibrate frozen base SWAN basis P_0 BEFORE wrapping with LoRA
    basis_0: SWANBasis | None = None
    swan_cfg = SWANConfig(keep_ratio=keep_ratio, buffer_size=buffer_size, enabled=use_swan)
    if use_swan:
        bpath = Path(basis_path) if basis_path else (out_dir / "swan_basis_P0.pt")
        if bpath.exists():
            print(f"Loading cached SWAN basis P_0 from {bpath}...")
            basis_0 = SWANBasis.load(bpath)
        else:
            t_cal = time.time()
            basis_0 = calibrate_swan_basis(
                model=base_model,
                tokenizer=tokenizer,
                texts=cal_texts,
                max_length=512,
                batch_size=4,
                model_name=model_name,
            )
            basis_0.save(bpath)
            print(f"Calibrated P_0 in {time.time() - t_cal:.1f}s -> saved {bpath}")
            if on_save:
                on_save()

    # Wrap base_model with LoRA (identical init across all 3 arms via seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )

    warmup_steps = min(10, max(1, max_steps // 10))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    metrics_path = out_dir / "metrics.jsonl"
    evals_path = out_dir / "evals.json"
    eval_history: list[dict] = []
    basis_drift_history: list[dict] = []
    start_step = 0

    # Auto-resume from latest saved checkpoint if present
    ckpt_dirs = sorted(out_dir.glob("ckpt_step_*"), key=lambda p: int(p.name.split("_")[-1]))
    if ckpt_dirs:
        latest = ckpt_dirs[-1]
        state_file = latest / "trainer_state.pt"
        if state_file.exists():
            start_step = int(latest.name.split("_")[-1])
            print(f"[RESUME] Loading LoRA + optimizer state from {latest} (step {start_step})...")
            adapter_state = torch.load(latest / "adapter_weights.pt", map_location=device, weights_only=True)
            model.load_state_dict(adapter_state, strict=False)
            tstate = torch.load(state_file, map_location=device, weights_only=True)
            optimizer.load_state_dict(tstate["optimizer"])
            scheduler.load_state_dict(tstate["scheduler"])
            if evals_path.exists():
                prev_e = json.loads(evals_path.read_text())
                eval_history = prev_e.get("evals", [])
                basis_drift_history = prev_e.get("basis_drift", [])

    # Step-0 baseline greedy eval (if starting fresh)
    if start_step == 0:
        t_ev = time.time()
        ev0 = evaluate_greedy_dense(
            model, tokenizer, eval_prompts, eval_golds, max_new_tokens=max_new_tokens, batch_size=eval_batch_size
        )
        ev0["step"] = 0
        eval_history.append(ev0)
        print(
            f"[EVAL step 0] greedy_acc={100 * ev0['greedy_acc']:.2f}% ({ev0['correct']}/{ev0['total']}) | "
            f"boxed={100 * ev0['boxed_rate']:.1f}% | mean_len={ev0['mean_len']:.1f} ({time.time() - t_ev:.1f}s)",
            flush=True,
        )
        evals_path.write_text(json.dumps({"evals": eval_history, "basis_drift": basis_drift_history}, indent=2))
        if on_save:
            on_save()

    # Main GRPO training loop
    t_run_start = time.time()
    for step in range(start_step + 1, max_steps + 1):
        t_step = time.time()

        # Deterministic per-step seed + prompt slice
        torch.manual_seed(seed + step * 1009)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + step * 1009)

        step_prompts = []
        step_golds = []
        for k_i in range(prompts_per_step):
            idx = train_indices[((step - 1) * prompts_per_step + k_i) % len(train_indices)]
            ex = train_ds[idx]
            step_prompts.append(format_gsm8k_prompt(tokenizer, ex["question"]))
            step_golds.append(extract_gsm8k_gold(ex["answer"]))

        expanded_prompts = [p for p in step_prompts for _ in range(group_size)]
        enc = tokenizer(expanded_prompts, return_tensors="pt", padding=True).to(device)

        # ------------------------------------------------------------------
        # 1. Rollout Generation (eval mode, no grad checkpointing, use_cache=True)
        # ------------------------------------------------------------------
        model.eval()
        model.gradient_checkpointing_disable()
        if use_swan:
            with swan_rollout_mode(model, basis_0, swan_cfg) as make_cache:
                rollout = generate_with_logprobs(
                    model=model,
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    past_key_values=make_cache(),
                )
        else:
            rollout = generate_with_logprobs(
                model=model,
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                past_key_values=None,
            )

        # ------------------------------------------------------------------
        # 2. Verifiable Reward & Group-Relative Advantages (GRPO)
        # ------------------------------------------------------------------
        gen_tokens = rollout.full_ids[:, rollout.prompt_len :].cpu()
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        rewards = []
        boxed_count = 0
        for p_i in range(prompts_per_step):
            gold = step_golds[p_i]
            for g_i in range(group_size):
                ok, has_box = grade_gsm8k(decoded[p_i * group_size + g_i], gold)
                rewards.append(1.0 if ok else 0.0)
                if has_box:
                    boxed_count += 1

        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device).view(prompts_per_step, group_size)
        g_mean = rewards_t.mean(dim=1, keepdim=True)
        g_std = rewards_t.std(dim=1, keepdim=True)
        dead_groups = (g_std.squeeze(1) < 1e-6).float().mean().item()
        # Clean zero advantage on dead groups (zero NaNs)
        adv = torch.where(g_std > 1e-6, (rewards_t - g_mean) / (g_std + 1e-8), torch.zeros_like(rewards_t))
        adv_flat = adv.reshape(-1)  # [B]

        # ------------------------------------------------------------------
        # 3. Frozen Reference Logprobs (disable LoRA adapter, zero extra VRAM)
        # ------------------------------------------------------------------
        with torch.no_grad():
            with model.disable_adapter():
                ref_lp = score_dense_logprobs(
                    model=model,
                    batch=rollout,
                    temperature=temperature,
                    do_sample=True,
                    micro_batch_size=backward_mb,
                )

        # ------------------------------------------------------------------
        # 4. Policy Gradient Update (micro-batched dense forward + backward)
        # ------------------------------------------------------------------
        model.train()
        model.gradient_checkpointing_enable()
        optimizer.zero_grad(set_to_none=True)

        bsz = rollout.full_ids.shape[0]
        gen_len = rollout.full_ids.shape[1] - rollout.prompt_len
        total_valid_tokens = float(rollout.completion_mask.sum().item())
        eff_temp = temperature

        # Accumulate diagnostics across micro-batches
        all_dense_lp_detached = []
        total_pg_loss = 0.0
        total_kl_loss = 0.0
        tis_kept_tokens = 0.0

        if total_valid_tokens > 0 and dead_groups < 1.0:
            for mb_s in range(0, bsz, backward_mb):
                mb_e = min(mb_s + backward_mb, bsz)
                mb_ids = rollout.full_ids[mb_s:mb_e]
                mb_attn = rollout.attention_mask[mb_s:mb_e]
                mb_mask = rollout.completion_mask[mb_s:mb_e].float()  # [mb, L_gen]
                mb_gen_ids = mb_ids[:, rollout.prompt_len :]
                mb_beh_lp = rollout.behavior_logprobs[mb_s:mb_e]
                mb_ref_lp = ref_lp[mb_s:mb_e]
                mb_adv = adv_flat[mb_s:mb_e].unsqueeze(1)  # [mb, 1]

                outputs = model(
                    input_ids=mb_ids,
                    attention_mask=mb_attn,
                    use_cache=False,
                    logits_to_keep=gen_len + 1,
                )
                pred_logits = outputs.logits[:, :-1, :]  # [mb, L_gen, V]
                curr_lp = _selective_log_softmax(pred_logits.float() / eff_temp, mb_gen_ids)
                all_dense_lp_detached.append(curr_lp.detach())

                # Compute exact rollout-learner mismatch ratio rho_t = pi_dense / pi_beh
                log_rho = (curr_lp.detach() - mb_beh_lp).clamp(-10.0, 10.0)
                rho = torch.exp(log_rho)

                if use_tis:
                    # IcePop-TIS: exact IS weight within [tis_low, tis_high], mask extreme outliers
                    in_band = ((rho >= tis_low) & (rho <= tis_high)).float()
                    weights = rho * in_band
                    tis_kept_tokens += float((in_band * mb_mask).sum().item())
                else:
                    weights = torch.ones_like(rho)
                    tis_kept_tokens += float(mb_mask.sum().item())

                # Token-level policy gradient loss (normalizing by total_valid_tokens across full batch)
                pg_loss_mb = -(weights * mb_adv * curr_lp * mb_mask).sum() / total_valid_tokens

                # Schulman k3 KL penalty against frozen pi_ref
                log_r_ref = (mb_ref_lp - curr_lp).clamp(-10.0, 10.0)
                k3_ref = torch.exp(log_r_ref) - 1.0 - log_r_ref
                kl_loss_mb = kl_beta * (k3_ref * mb_mask).sum() / total_valid_tokens

                loss_mb = pg_loss_mb + kl_loss_mb
                loss_mb.backward()

                total_pg_loss += float(pg_loss_mb.detach().item())
                total_kl_loss += float(kl_loss_mb.detach().item())
                del outputs, pred_logits, curr_lp, loss_mb

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                ).item()
            )
            optimizer.step()
            scheduler.step()
        else:
            # Fully dead batch (all prompts all-correct or all-wrong): skip update cleanly
            grad_norm = 0.0
            with torch.no_grad():
                dense_lp_tmp = score_dense_logprobs(
                    model, rollout, temperature=temperature, do_sample=True, micro_batch_size=backward_mb
                )
            all_dense_lp_detached.append(dense_lp_tmp)
            scheduler.step()

        dense_lp_full = torch.cat(all_dense_lp_detached, dim=0)
        ratio_diag = compute_ratio_stats(dense_lp_full, rollout.behavior_logprobs, rollout.completion_mask)

        step_log = {
            "step": step,
            "arm": arm,
            "train_reward_mean": float(rewards_t.mean().item()),
            "boxed_rate": boxed_count / float(bsz),
            "dead_group_frac": dead_groups,
            "mean_gen_len": float(rollout.gen_lengths.float().mean().item()),
            "pg_loss": total_pg_loss,
            "kl_loss": total_kl_loss,
            "grad_norm": grad_norm,
            "lr": float(scheduler.get_last_lr()[0]),
            "tis_kept_frac": tis_kept_tokens / max(1.0, total_valid_tokens),
            "rollout_mean_abs_log_rho": ratio_diag["mean_abs_log_rho"],
            "rollout_p99_abs_log_rho": ratio_diag["p99_abs_log_rho"],
            "rollout_max_rho": ratio_diag["max_rho"],
            "rollout_k3_kl": ratio_diag["k3_kl"],
            "rollout_clip_0.2": ratio_diag["clipped_frac_0.2"],
            "step_sec": time.time() - t_step,
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(step_log) + "\n")

        if step == 1 or step % 10 == 0 or step == max_steps:
            print(
                f"[{arm} step {step:3d}/{max_steps}] rew={step_log['train_reward_mean']:.3f} "
                f"dead={100*dead_groups:4.1f}% gnorm={grad_norm:.3f} "
                f"mean|lr|={ratio_diag['mean_abs_log_rho']:.4f} clip.2={100*ratio_diag['clipped_frac_0.2']:4.1f}% "
                f"tis_kept={100*step_log['tis_kept_frac']:5.1f}% ({step_log['step_sec']:.1f}s)",
                flush=True,
            )

        del rollout, ref_lp, dense_lp_full, enc

        # ------------------------------------------------------------------
        # 5. Periodic Checkpoint + Held-Out Greedy Eval + Step-3 Basis Drift
        # ------------------------------------------------------------------
        if step % eval_every == 0 or step == max_steps:
            model.eval()
            model.gradient_checkpointing_disable()

            # Save LoRA adapter weights + trainer state
            ckpt_dir = out_dir / f"ckpt_step_{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            adapter_state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
            torch.save(adapter_state, ckpt_dir / "adapter_weights.pt")
            torch.save(
                {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                ckpt_dir / "trainer_state.pt",
            )

            # Held-out dense greedy eval
            t_ev = time.time()
            ev = evaluate_greedy_dense(
                model, tokenizer, eval_prompts, eval_golds, max_new_tokens=max_new_tokens, batch_size=eval_batch_size
            )
            ev["step"] = step
            eval_history.append(ev)
            print(
                f"  >>> [EVAL {arm} step {step}] greedy_acc={100 * ev['greedy_acc']:.2f}% "
                f"({ev['correct']}/{ev['total']}) | boxed={100 * ev['boxed_rate']:.1f}% | "
                f"mean_len={ev['mean_len']:.1f} ({time.time() - t_ev:.1f}s)",
                flush=True,
            )

            # Step 3: LoRA basis-drift audit on SWAN arms
            if use_swan and basis_0 is not None:
                drift = measure_basis_drift(
                    model=model,
                    tokenizer=tokenizer,
                    basis_0=basis_0,
                    cal_texts=cal_texts,
                    probe_prompts=eval_prompts[: min(16, len(eval_prompts))],
                    swan_cfg=swan_cfg,
                    max_new_tokens=min(256, max_new_tokens),
                    temperature=temperature,
                )
                drift["step"] = step
                basis_drift_history.append(drift)
                print(
                    f"  >>> [BASIS DRIFT {arm} step {step}] QK_overlap={drift['qk_top_k_subspace_overlap']:.5f} "
                    f"VO_overlap={drift['vo_top_k_subspace_overlap']:.5f} | "
                    f"P0_clip={100*drift['frozen_P0_clip_0.2']:.2f}% vs Pt_clip={100*drift['fresh_Pt_clip_0.2']:.2f}% "
                    f"({drift['elapsed_sec']:.1f}s)",
                    flush=True,
                )

            evals_path.write_text(json.dumps({"evals": eval_history, "basis_drift": basis_drift_history}, indent=2))
            if on_save:
                on_save()

    final_summary = {
        "arm": arm,
        "model_name": model_name,
        "max_steps": max_steps,
        "keep_ratio": keep_ratio if use_swan else 1.0,
        "buffer_size": buffer_size,
        "lr": lr,
        "kl_beta": kl_beta,
        "tis_band": [tis_low, tis_high] if use_tis else None,
        "evals": eval_history,
        "basis_drift": basis_drift_history,
        "total_elapsed_sec": time.time() - t_run_start,
    }
    summary_path.write_text(json.dumps(final_summary, indent=2))
    if on_save:
        on_save()
    print(f"\n=== Arm '{arm}' COMPLETE in {final_summary['total_elapsed_sec']/60:.1f} min! Saved {summary_path} ===")
    return final_summary


if __name__ == "__main__":
    # Fast local 2-step dry-run of ALL 3 arms on Qwen2.5-0.5B-Instruct ($0 on RTX 3050)
    for test_arm in ["dense", "naive_swan", "tis_swan"]:
        run_grpo_arm(
            arm=test_arm,
            model_name="Qwen/Qwen2.5-0.5B-Instruct",
            output_dir=str(ROOT / "outputs" / f"step2_dryrun_{test_arm}"),
            basis_path=str(ROOT / "outputs" / "swan_basis_qwen2.5_0.5b.pt"),
            max_steps=2,
            prompts_per_step=2,
            group_size=2,
            max_new_tokens=96,
            keep_ratio=0.5,
            buffer_size=32,
            backward_mb=2,
            eval_every=2,
            n_eval_prompts=4,
            eval_batch_size=2,
            n_cal=8,
        )

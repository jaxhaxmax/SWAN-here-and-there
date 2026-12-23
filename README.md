# SWAN-here-and-there

Decompression-free KV-cache compression (**SWAN**, [arXiv:2511.18936](https://arxiv.org/abs/2511.18936)) inside online RLVR (**GRPO**) rollouts — from-scratch PyTorch implementation, off-policy drift diagnostics, token-level importance-sampling correction (**IcePop-TIS**), and LoRA basis-drift analysis.

## overview

Online RLVR rollouts (especially long-CoT reasoning traces) are KV-cache memory-bound. **SWAN** (Santhosh G S, Saurav Prakash & Balaraman Ravindran, IIT Madras, Nov 2025) compresses the KV cache without a decompression step by computing offline orthogonal SVD matrices ($P_{QK}, P_{VO}$) per layer/KV-head, rotating K/V vectors, keeping a trailing dense sliding buffer $b$, and magnitude-pruning older tokens (top-$k$ coordinates).

Because SWAN prunes **coordinates within tokens** rather than evicting whole tokens, token-level mask-replay methods such as *Shadow Mask Distillation* ([arXiv:2605.06850](https://arxiv.org/abs/2605.06850)) do not directly apply. Since no official SWAN codebase was public, this repo implements SWAN from scratch in PyTorch (mathematically exact rotation + zero-masking simulation, producing identical logits, logprobs, and importance ratios $\rho_t = \pi_{\text{dense}}(y_t) / \pi_{\text{SWAN}}(y_t)$ as a sparse CSR kernel) and tests three questions:

1. Where does SWAN's rollout-vs-learner mismatch ($\rho_t$) actually land across tokens and sequence positions?
2. Can lightweight **IcePop-TIS** (`w_t = rho_t * 1[0.5 <= rho_t <= 2.0]`, detached, using behavior logprobs saved for free during rollout) stabilize GRPO with zero extra forward passes?
3. Do LoRA updates during RLVR cause the frozen offline SVD basis $P_0$ to drift?

## glossary (metrics & terms used below)

- **`keep_r` / `k / d_h`:** fraction of coordinates kept per old token after rotating into SWAN's SVD basis (e.g. `0.375` = keep top `48/128` largest-magnitude entries, zero out the rest).
- **`b` (dense buffer):** number of most recent tokens kept completely unpruned (`b = 64`).
- **`16b / 8b mem`:** actual per-token KV-cache memory relative to uncompressed fp16, including sparse index overhead (`0.57` = `43%` saved; `0.38` = `62%` saved). Savings kick in below `keep_r ≈ 0.66` at 16-bit.
- **`ρ_t` ("rho") & `log ρ`:** token-level importance ratio $\pi_{\text{dense}}(y_t) / \pi_{\text{SWAN}}(y_t)$ — how much the dense learner disagrees with the compressed SWAN rollout policy on token $t$ (`ρ = 1.0`, `log ρ = 0` = exact match). `p99` / `max ρ` capture the worst tail spikes.
- **`k3 KL`:** Schulman's non-negative unbiased KL estimator $\mathbb{E}[(\rho - 1) - \log \rho]$ summarizing overall rollout-vs-learner drift (`0` = identical).
- **`clip(±0.2)`:** `%` of tokens where `ρ_t` falls outside `[0.8, 1.2]` (the standard PPO/GRPO trust region).
- **`Low-H` / `High-H`:** Shannon token entropy from the dense model — routine predictable tokens (`H < 0.2`) vs. uncertain reasoning-fork tokens (`H ≥ 1.0`).
- **`avg@8` / `pass@8` / `greedy`:** `avg@8` = average correctness across 8 sampled rollouts per prompt; `pass@8` = `%` of prompts with ≥1 correct out of 8; `greedy` = deterministic (`T = 0`) accuracy on 200 held-out GSM8K test prompts.
- **`boxed`:** `%` of completions that produced a parseable `\boxed{...}` final answer.
- **`mean_gnorm` (`max`):** average (and peak) pre-clip gradient norm across the 150 training steps.
- **`tis_kept`:** `%` of tokens kept inside the IcePop-TIS band `[0.5, 2.0]` (the remaining outlier tokens get masked to `0`).
- **`QK_overlap` / `VO_overlap`:** projection overlap in `[0, 1]` between the frozen base SVD subspace $P_0$ and a freshly recomputed $P_t$ after LoRA updates (`1.0` = zero drift).

## key results

### step 1 — off-policy drift diagnostic (`Qwen2.5-1.5B-Instruct`, GSM8K, `200 × 8` rollouts)

![Step 1 Off-Policy Drift Diagnostic](docs/step1_diagnostic.png)

| `keep_r` | `k / d_h` | 16b / 8b mem | `avg@8` | `pass@8` | `mean \|log ρ\|` | `p99 \|log ρ\|` | `max ρ` | `k3 KL` | `clip(±0.2)` | Low-H (`<0.2`) | High-H (`≥1.0`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.000` | `128/128` | `1.00 / 1.00` | `41.69%` | `89.0%` | `0.0371` | `0.384` | `148.7` | `0.0124` | `3.18%` | `0.76%` | `8.59%` |
| `0.625` | `80/128` | `0.95 / 0.63` | `40.38%` | `86.5%` | `0.0522` | `0.572` | `20.5` | `0.0142` | `6.48%` | `1.25%` | `18.71%` |
| `0.500` | `64/128` | `0.76 / 0.51` | `38.81%` | `84.0%` | `0.0812` | `0.918` | `126.2` | `0.0255` | `11.01%` | `1.94%` | `32.55%` |
| **`0.375`** | **`48/128`** | **`0.57 / 0.38`** | **`33.12%`** | **`81.0%`** | **`0.1466`** | **`1.673`** | **`162.6`** | **`0.0567`** | **`18.55%`** | **`3.27%`** | **`48.68%`** |
| `0.250` | `32/128` | `0.38 / 0.26` | `12.25%` | `49.0%` | `0.3328` | `3.182` | `614.6` | `0.1664` | `35.38%` | `6.43%` | `63.69%` |

- **High-entropy fork concentration:** at `keep_r = 0.375` (`43%` 16-bit / `62%` 8-bit KV savings), routine low-entropy tokens clip only `3.27%`, while high-entropy reasoning-fork tokens (`H ≥ 1.0`) clip **`48.68%`** (~15× higher; ~17× at `keep_r = 0.500`).
- **Length amplification:** at `keep_r = 0.375`, out-of-clip rate grows from `15.9%` (`pos 0–64`) to `18.4%` (`pos 150–300`) to `26.3%` (`pos 300+`).
- **Note on exact Algorithm 1:** because GSM8K prompts average ~85 tokens (`> b = 64`), the earliest ~20 prompt/sink tokens are pruned on decode step 1.

### step 2 & step 3 — controlled 3-arm GRPO + LoRA basis drift (`keep_r = 0.375`, `b = 64`)

![Step 2 & Step 3 Final Results](docs/step2_final_results.png)

Matched prompt stream and seeds across all 3 arms (`Qwen/Qwen2.5-1.5B-Instruct`, LoRA `r=32, α=64`, `150` steps × `8 × 8 = 64` rollouts/step, `max_new_tokens=512`, `lr=1e-5`, `kl_beta=0.01`; dense greedy eval on `200` held-out GSM8K test prompts every `50` steps):

| arm | `step 0` | `step 50` | `step 100` | **`step 150`** | `mean_len @150` | `boxed @150` | `mean_gnorm` (`max`) | `mean_clip(±0.2)` | `tis_kept` | cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | `63.0%` | `70.5%` | `74.0%` | **`74.5%`** (149/200) | `289.8` | `98.0%` | `0.1274` (`0.3210`) | `0.61%` | `100.00%` | `$5.17` |
| `naive_swan` | `63.0%` | `68.0%` | `68.0%` | **`70.0%`** (140/200) | `242.9` | `100.0%` | `0.2318` (**`1.2685`**) | `15.69%` | `100.00%` | `$6.87` |
| `tis_swan` | `63.0%` | **`73.5%`** | **`74.5%`** | **`74.5%`** (149/200) | **`284.8`** | `98.0%` | **`0.1122`** (**`0.2544`**) | `12.46%` | `95.26%` | `$7.91` |

- **`naive_swan`** drops **`-4.5 pts`** vs. dense (`70.0%` vs `74.5%`), over-compresses completions (`242.9` vs `289.8` tokens), hits `4×` gradient spikes (`max 1.2685`), and shows `7.5×` higher mean KL drift against $\pi_{\text{ref}}$ (`0.00082` vs `0.00011`).
- **`tis_swan`** drops only the worst **`4.74%`** outlier tokens (`tis_kept = 95.26%`), kills the gradient spikes (`max 0.2544`, lower than dense), cuts KL drift by `3.2×`, reaches `73.5%` by step 50 and `74.5%` by step 100, and **ties dense exactly at step 150 (`74.5%`, `149/200`)** with zero extra forward passes.
- **Step 3 — basis drift (`frozen P_0` vs. `fresh P_t`, `k = 48`):** a single offline SVD basis stays `98.6%–99.9%` aligned across all 150 LoRA steps (`tis_swan @150`: `QK_overlap = 0.99865`, `VO_overlap = 0.99604`; `naive_swan @150`: `QK_overlap = 0.99555`, `VO_overlap = 0.98592`), so per-step SVD recomputation is unnecessary.

### step 0 — local exactness verification (`Qwen2.5-0.5B-Instruct`, RTX 3050)

- **Orthogonality (`||P^T P - I||_∞`):** `P_QK = 7.52e-08`, `P_VO = 5.82e-08`.
- **Lossless rotation (`fp32`, `keep_r = 1.0`, 16 decode steps):** `tokens_identical = True`, `max_logit_diff = 9.35e-05`, `mean_logit_diff = 1.35e-05`.
- **Exact pruning & buffer (`b = 64`):** historical zero fractions matched `1 - keep_r` exactly (`0.00%–75.00%`); trailing dense buffer stayed `0.00%` zeros.
- **Implementation catch (`transformers 5.27`):** custom attention names registered in `ALL_ATTENTION_FUNCTIONS` must also register `sdpa_mask` in `ALL_MASK_ATTENTION_FUNCTIONS`, otherwise left-padded prompts silently drop their padding mask.

## repo layout

```text
.
├── swan/
│   ├── config.py        # SWANConfig + Eq. 1 memory ratio & Eq. 2 FLOP break-even
│   ├── basis.py         # LoRA-aware streaming float64 Gram-matrix SVD calibrator
│   ├── cache.py         # SWANDynamicCache (dense prefill, sliding buffer, top-k pruning)
│   ├── attention.py     # swan_sdpa registration + swan_rollout_mode context manager
│   └── rollout.py       # rollout generator (exact unwarped logprobs) + dense rescorer + entropy
├── scripts/
│   ├── step0_verify.py      # 4-gate local exactness check
│   ├── step1_diagnostic.py  # off-policy drift sweep (position & entropy stratified)
│   └── step2_grpo.py        # 3-arm GRPO trainer + Step-3 LoRA basis-drift audit
├── modal_app.py             # detached Modal runner (A100-80GB, per-sparsity/step checkpointing)
├── docs/
│   ├── step1_diagnostic.png
│   └── step2_final_results.png
└── outputs/
    ├── step0_verify.json
    ├── step1_modal/qwen2.5_1.5b_gsm8k/   # per-sparsity JSONs & summary
    └── step2_modal/{dense,naive_swan,tis_swan}/  # evals.json, final_summary.json, metrics.jsonl
```

## reproducing

```bash
# local exactness verification (Qwen2.5-0.5B-Instruct, ~1.5 min on 4GB GPU)
uv sync
uv run python scripts/step0_verify.py

# step 1 diagnostic on Modal (detached)
uv run modal run --detach modal_app.py \
  --mode step1 --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --output-dir /vol/step1/qwen2.5_1.5b_gsm8k \
  --n-prompts 200 --group-size 8 --max-new-tokens 768 --spawn

# step 2 controlled 3-arm GRPO on Modal (detached)
for ARM in dense naive_swan tis_swan; do
  uv run modal run --detach modal_app.py \
    --mode step2 --arm "$ARM" --model-name Qwen/Qwen2.5-1.5B-Instruct \
    --output-dir /vol/step2/qwen2.5_1.5b_kr0p375 \
    --basis-path /vol/step1/qwen2.5_1.5b_gsm8k/swan_basis.pt \
    --max-steps 150 --keep-ratio 0.375 --buffer-size 64 --spawn
done
```

## limitations & next steps

- **Scope of this pilot:** single seed, `1.5B` model, `N = 200` greedy GSM8K test prompts, and exact PyTorch zero-masking simulation (verifies RL optimization math rather than wall-clock GPU speedup).
- **Planned extensions:** fused Triton/vLLM sparse CSR SWAN rollout kernel for real throughput/memory gains, prompt/sink token preservation when `prompt_len > b`, long-CoT `<think>` scaling (`7B–14B`), multi-seed evaluation, and head-to-head comparison against *Shadow Mask Distillation* (`arXiv:2605.06850`).

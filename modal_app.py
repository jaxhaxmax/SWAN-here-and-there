"""Modal app for SWAN-RLVR experiments (detached --spawn ready)."""

from __future__ import annotations

import modal

app = modal.App("swan-rlvr")

vol = modal.Volume.from_name("swan-rlvr-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=5.27.0",
        "datasets>=5.0.0",
        "accelerate>=1.10.0",
        "peft>=0.18.0",
        "numpy",
        "matplotlib",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir("swan", remote_path="/root/swan")
    .add_local_dir("scripts", remote_path="/root/scripts")
)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
    single_use_containers=True,
)
def step1_diagnostic(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "/vol/step1/qwen2.5_1.5b_gsm8k",
    n_cal: int = 64,
    n_prompts: int = 200,
    group_size: int = 8,
    prompts_per_batch: int = 8,
    max_new_tokens: int = 768,
    buffer_size: int = 64,
    temperature: float = 0.8,
    keep_ratios_csv: str = "1.0,0.625,0.5,0.375,0.25",
    score_micro_batch: int = 8,
):
    import sys

    sys.path.insert(0, "/root")
    vol.reload()
    from scripts.step1_diagnostic import run_step1_diagnostic

    keep_ratios = [float(x.strip()) for x in keep_ratios_csv.split(",") if x.strip()]
    summary = run_step1_diagnostic(
        model_name=model_name,
        output_dir=output_dir,
        n_cal=n_cal,
        n_prompts=n_prompts,
        group_size=group_size,
        prompts_per_batch=prompts_per_batch,
        max_new_tokens=max_new_tokens,
        buffer_size=buffer_size,
        temperature=temperature,
        keep_ratios=keep_ratios,
        score_micro_batch=score_micro_batch,
        on_save=vol.commit,
    )
    vol.commit()
    return summary


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
    single_use_containers=True,
)
def step2_grpo_arm(
    arm: str = "dense",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "/vol/step2/qwen2.5_1.5b_kr0p375",
    basis_path: str = "/vol/step1/qwen2.5_1.5b_gsm8k/swan_basis.pt",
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
):
    import sys

    sys.path.insert(0, "/root")
    vol.reload()
    from scripts.step2_grpo import run_grpo_arm

    arm_dir = f"{output_dir.rstrip('/')}/{arm}"
    summary = run_grpo_arm(
        arm=arm,
        model_name=model_name,
        output_dir=arm_dir,
        basis_path=basis_path,
        max_steps=max_steps,
        prompts_per_step=prompts_per_step,
        group_size=group_size,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        keep_ratio=keep_ratio,
        buffer_size=buffer_size,
        lr=lr,
        kl_beta=kl_beta,
        tis_low=tis_low,
        tis_high=tis_high,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        backward_mb=backward_mb,
        eval_every=eval_every,
        n_eval_prompts=n_eval_prompts,
        eval_batch_size=eval_batch_size,
        n_cal=n_cal,
        seed=seed,
        on_save=vol.commit,
    )
    vol.commit()
    return summary


@app.local_entrypoint()
def main(
    mode: str = "step2",
    arm: str = "dense",
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    output_dir: str = "/vol/step2/qwen2.5_1.5b_kr0p375",
    basis_path: str = "/vol/step1/qwen2.5_1.5b_gsm8k/swan_basis.pt",
    n_cal: int = 64,
    n_prompts: int = 200,
    group_size: int = 8,
    prompts_per_batch: int = 8,
    prompts_per_step: int = 8,
    max_steps: int = 150,
    max_new_tokens: int = 512,
    buffer_size: int = 64,
    temperature: float = 0.8,
    keep_ratio: float = 0.375,
    keep_ratios_csv: str = "1.0,0.625,0.5,0.375,0.25",
    score_micro_batch: int = 8,
    lr: float = 1e-5,
    kl_beta: float = 0.01,
    tis_low: float = 0.5,
    tis_high: float = 2.0,
    eval_every: int = 50,
    n_eval_prompts: int = 200,
    spawn: bool = False,
):
    if mode == "step1":
        kwargs = dict(
            model_name=model_name,
            output_dir=output_dir,
            n_cal=n_cal,
            n_prompts=n_prompts,
            group_size=group_size,
            prompts_per_batch=prompts_per_batch,
            max_new_tokens=max_new_tokens,
            buffer_size=buffer_size,
            temperature=temperature,
            keep_ratios_csv=keep_ratios_csv,
            score_micro_batch=score_micro_batch,
        )
        if spawn:
            call = step1_diagnostic.spawn(**kwargs)
            print(f"Spawned step1_diagnostic (call_id={call.object_id}). Exiting local client.")
        else:
            step1_diagnostic.remote(**kwargs)
    elif mode == "step2":
        kwargs = dict(
            arm=arm,
            model_name=model_name,
            output_dir=output_dir,
            basis_path=basis_path,
            max_steps=max_steps,
            prompts_per_step=prompts_per_step,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            keep_ratio=keep_ratio,
            buffer_size=buffer_size,
            lr=lr,
            kl_beta=kl_beta,
            tis_low=tis_low,
            tis_high=tis_high,
            eval_every=eval_every,
            n_eval_prompts=n_eval_prompts,
        )
        if spawn:
            call = step2_grpo_arm.spawn(**kwargs)
            print(f"Spawned step2_grpo_arm[{arm}] (call_id={call.object_id}). Exiting local client.")
        else:
            step2_grpo_arm.remote(**kwargs)
    else:
        raise ValueError(f"Unknown mode: {mode}")

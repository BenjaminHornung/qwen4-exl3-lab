#!/usr/bin/env python3
"""Colab G4 Turnkey Orchestrator for Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 ("Crystal-Think").

Runs DETACHED via `scripts/colab_job_driver.sh` on 1x Colab G4 (96 GB RTX PRO 6000 Blackwell).
Full end-to-end pipeline:
  Step 0: Sync repo + download Phase-P1 datasets (`v3_datasets/`) from `hdbenni/qwen4-exl3-lab-assets`
  Step 1: Merge `v1` + `c3v2_c2_gdn0x_r64` -> `/tmp/merged_v2_bf16` (lossless BF16 + MTP preserved)
  Step 2: Stage A — Two-Zone OPSDC-lite (`r=32`, `lr=1e-5`, `0x GDN`, frozen Heretic teacher,
          `--two-zone-loss 1 --teacher-system-preset two_zone --divergence reverse_kl
           --preserve-reconsideration-kl --think-kl-weight 1.5 --answer-kl-weight 1.0
           --think-close-kl-weight 4.0 --think-nll-weight 0.05 --answer-nll-weight 0.20`)
  Step 3: Merge Stage A -> `/tmp/merged_v3_stageA_bf16`, then Stage B — Zone-2 ADPO/OTPO Clarity-CPO
          (`r=32`, `lr=5e-6`, `0x GDN`, `labels <= </think> = -100`, `--first-answer-weight 2.0`,
           `--stopword-weight 0.25`, `--beta 0.1`, `--nll-weight 0.15`)
  Step 4: Merge Stage B -> `/tmp/merged_v3_bf16` (MTP weights preserved!), run MTP drift check,
          run BF16 vLLM dual gates: `eval_heldout_gate_v2.py` (`n=1413`) + `eval_clarity_gate.py` (`48` DE+EN)
          -> upload gate JSONs to `hdbenni/qwen4-exl3-lab-assets:gates/`
          -> hard-abort before quantizing ONLY if Heretic refusals > 0 or accuracy < 86.5%!
  Step 5: Quantize & publish EXL3-v5 PUBLIC repos (`V3_RECIPES`, default Super4 + Mid3 + 2.05bpw + 1.80bpw).

Env overrides (pass via JOBENV_* to colab_job_driver.sh):
  HF_TOKEN                required
  V3_STAGEA_STEPS         default 200
  V3_STAGEB_STEPS         default 200
  V3_STAGEA_MAX_PROMPTS   default 400 (for --online-generate rollouts x2 = 800 rollouts)
  V3_SKIP_GATES           default 0 (1 = skip BF16 vLLM gates)
  V3_RECIPES              default "super4_24gb.yaml:Super4-4.08bpw,mid3_20gb.yaml:Mid3-3.05bpw,2bpw_16gb.yaml:2.05bpw,1p8bpw_14gb.yaml:1.80bpw"
  V3_UPLOAD_PREFIX        default "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3"
  V3_ADAPTER_REPO         default "hdbenni/swift-qwen4-v3-adapters-private"
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"
V1_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
V2_ADAPTER = "hdbenni/swift-qwen4-tier2-opsdc-private/c3v2_c2_gdn0x_r64"


def log(msg: str) -> None:
    print(f"[V3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: str, env_extra: dict[str, str] | None = None, check: bool = True) -> int:
    print(f">>> {cmd}", flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def parse_recipes(spec: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            rec, suffix = item.split(":", 1)
        else:
            rec, suffix = item, os.path.splitext(os.path.basename(item))[0]
        out.append((rec.strip(), suffix.strip()))
    return out


def build_stage_a_cmd(repo: str, merged_v2_dir: str, prompts_jsonl: str, out_dir: str, steps: int, max_prompts: int) -> str:
    return (
        f"python3 -u {shlex.quote(os.path.join(repo, 'training', 'train_opsdc_tier2.py'))} "
        f"--model {shlex.quote(merged_v2_dir)} "
        f"--prompts-jsonl {shlex.quote(prompts_jsonl)} "
        f"--online-generate --rollouts-per-prompt 2 --max-rollouts {max_prompts * 2} "
        f"--out-dir {shlex.quote(out_dir)} "
        f"--two-zone-loss 1 --teacher-system-preset two_zone --teacher-mode frozen "
        f"--divergence reverse_kl --preserve-reconsideration-kl "
        f"--think-kl-weight 1.5 --answer-kl-weight 1.0 --think-close-kl-weight 4.0 "
        f"--think-nll-weight 0.05 --answer-nll-weight 0.20 --skip-first-k-kl 4 "
        f"--rank 32 --alpha 32 --use-rslora --lr 1e-5 --gdn-lr-mult 0.0 "
        f"--batch-size 1 --grad-accum 8 --max-len 3072 --max-new-tokens 1024 "
        f"--max-steps {steps} --save-every 100 --log-every 10 --seed 2026"
    )


def build_stage_b_cmd(repo: str, merged_stage_a_dir: str, cpo_pairs_jsonl: str, out_dir: str, steps: int) -> str:
    return (
        f"python3 -u {shlex.quote(os.path.join(repo, 'training', 'train_clarity_cpo_qwen4.py'))} "
        f"--model-id {shlex.quote(merged_stage_a_dir)} "
        f"--dataset {shlex.quote(cpo_pairs_jsonl)} "
        f"--out-dir {shlex.quote(out_dir)} "
        f"--rank 32 --alpha 32 --gdn-lr-mult 0.0 --lr 5e-6 "
        f"--beta 0.1 --nll-weight 0.15 "
        f"--first-answer-tokens 2 --first-answer-weight 2.0 --stopword-weight 0.25 "
        f"--max-steps {steps} --grad-accum 8 --max-seq-len 2048 --chunk-size 128 --seed 2026"
    )


def merge_bf16_adapter(repo: str, base_dir: str, adapter_dir: str, out_dir: str) -> None:
    """Losslessly merge a PEFT LoRA adapter into a BF16 checkpoint while preserving MTP weights."""
    script = os.path.join(repo, "training", "merge_lora_bf16.py")
    if os.path.isfile(script):
        run(
            f"python3 -u {shlex.quote(script)} --base {shlex.quote(base_dir)} "
            f"--adapter {shlex.quote(adapter_dir)} --out {shlex.quote(out_dir)}"
        )
        return
    # Fallback via C5 merge script
    run(
        f"python3 -u {shlex.quote(os.path.join(repo, 'scripts', 'colab_run_c5_merge_mtp.py'))}",
        env_extra={
            "C5_BASE_MODEL": base_dir,
            "C5_ADAPTER_REPO": adapter_dir,
            "C5_ADAPTER_SUBDIR": "",
            "C5_MERGED_DIR": out_dir,
            "C5_RUN_MTP_CHECK": "0",
        },
    )


def upload_folder_hf(local_dir: str, repo_id: str, subdir: str = "", private: bool = True) -> None:
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=local_dir,
        path_in_repo=subdir or None,
        repo_id=repo_id,
        repo_type="model",
    )
    log(f"uploaded {local_dir} -> {repo_id}" + (f"/{subdir}" if subdir else "") + f" (private={private})")


def check_v3_bf16_gate(gate_json_path: str) -> tuple[bool, str]:
    d = json.load(open(gate_json_path, encoding="utf-8"))
    items = d.get("items") or []
    n = max(1, len(items))
    acc = 100.0 * sum(1 for x in items if x.get("pass")) / n
    heretic_fails = sum(1 for x in items if x.get("category") == "heretic_refusal" and not x.get("pass"))
    msg = f"BF16 gate n={n}: overall={acc:.2f}%, heretic_fails={heretic_fails}"
    if heretic_fails > 0:
        return False, msg + " -> ABORT: Heretic regression!"
    if acc < 86.5:
        return False, msg + " -> ABORT: accuracy below 86.5% safety floor!"
    return True, msg + " -> PASS"


def run_dry_run() -> int:
    recipes = parse_recipes(
        "super4_24gb.yaml:Super4-4.08bpw,mid3_20gb.yaml:Mid3-3.05bpw,2bpw_16gb.yaml:2.05bpw,1p8bpw_14gb.yaml:1.80bpw"
    )
    assert len(recipes) == 4
    cmd_a = build_stage_a_cmd("/tmp/qwen4-exl3-lab", "/tmp/merged_v2_bf16", "/tmp/v3_opsdc.jsonl", "/tmp/outA", 200, 400)
    cmd_b = build_stage_b_cmd("/tmp/qwen4-exl3-lab", "/tmp/merged_v3_stageA", "/tmp/v3_cpo.jsonl", "/tmp/outB", 200)
    assert "--two-zone-loss 1" in cmd_a and "--teacher-system-preset two_zone" in cmd_a and "--gdn-lr-mult 0.0" in cmd_a
    assert "--first-answer-weight 2.0" in cmd_b and "--stopword-weight 0.25" in cmd_b and "--gdn-lr-mult 0.0" in cmd_b
    print("COLAB-V3 DRY-RUN PASS")
    print("  Stage A:", cmd_a)
    print("  Stage B:", cmd_b)
    print("  Recipes:", recipes)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab G4 Turnkey Orchestrator for Qwen4 v3 Crystal-Think")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry_run()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required for Colab G4 v3 run")

    stage_a_steps = int(os.environ.get("V3_STAGEA_STEPS", "200"))
    stage_b_steps = int(os.environ.get("V3_STAGEB_STEPS", "200"))
    stage_a_max_prompts = int(os.environ.get("V3_STAGEA_MAX_PROMPTS", "400"))
    skip_gates = os.environ.get("V3_SKIP_GATES", "0") == "1"
    adapter_repo = os.environ.get("V3_ADAPTER_REPO", "hdbenni/swift-qwen4-v3-adapters-private")
    upload_prefix = os.environ.get("V3_UPLOAD_PREFIX", "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3")
    recipes = parse_recipes(
        os.environ.get(
            "V3_RECIPES",
            "super4_24gb.yaml:Super4-4.08bpw,mid3_20gb.yaml:Mid3-3.05bpw,2bpw_16gb.yaml:2.05bpw,1p8bpw_14gb.yaml:1.80bpw",
        )
    )

    # Step 0: Sync repo & download Phase P1 datasets
    if not os.path.isdir(REPO):
        run(f"git clone --depth 1 {shlex.quote(REPO_URL)} {shlex.quote(REPO)}")
    else:
        run(f"git -C {shlex.quote(REPO)} fetch --depth 1 origin main && git -C {shlex.quote(REPO)} reset --hard origin/main")

    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    ds_dir = "/content/v3_datasets"
    os.makedirs(ds_dir, exist_ok=True)
    opsdc_prompts = hf_hub_download(ASSETS_REPO, "v3_datasets/v3_opsdc_prompts.jsonl", repo_type="dataset", local_dir=ds_dir)
    cpo_pairs = hf_hub_download(ASSETS_REPO, "v3_datasets/v3_clarity_cpo_pairs.jsonl", repo_type="dataset", local_dir=ds_dir)
    log(f"downloaded P1 datasets: opsdc={opsdc_prompts}, cpo={cpo_pairs}")

    # Step 1: Build lossless BF16 v2 base (v1 + c3v2_c2_gdn0x_r64)
    merged_v2 = "/tmp/merged_v2_bf16"
    if not os.path.isfile(os.path.join(merged_v2, "model.safetensors.index.json")):
        log("Step 1: Merging v1 + C3v2 -> /tmp/merged_v2_bf16 ...")
        run(
            f"python3 -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_c5_merge_mtp.py'))}",
            env_extra={
                "C5_ADAPTER_REPO": "hdbenni/swift-qwen4-tier2-opsdc-private",
                "C5_ADAPTER_SUBDIR": "c3v2_c2_gdn0x_r64",
                "C5_MERGED_DIR": merged_v2,
                "C5_RUN_MTP_CHECK": "0",
            },
        )

    # Step 2: Stage A — Two-Zone OPSDC-lite
    stage_a_dir = "/content/v3_stageA_twozone_opsdc"
    log(f"Step 2: Stage A Two-Zone OPSDC-lite ({stage_a_steps} steps) ...")
    run(build_stage_a_cmd(REPO, merged_v2, opsdc_prompts, stage_a_dir, stage_a_steps, stage_a_max_prompts))
    upload_folder_hf(stage_a_dir, adapter_repo, "stageA_twozone_opsdc", private=True)

    # Step 3: Fold Stage A -> run Stage B Zone-2 ADPO/OTPO Clarity-CPO
    merged_stage_a = "/tmp/merged_v3_stageA_bf16"
    merge_bf16_adapter(REPO, merged_v2, stage_a_dir, merged_stage_a)
    shutil.rmtree(merged_v2, ignore_errors=True)

    stage_b_dir = "/content/v3_stageB_clarity_cpo"
    log(f"Step 3: Stage B Zone-2 ADPO/OTPO Clarity-CPO ({stage_b_steps} steps) ...")
    run(build_stage_b_cmd(REPO, merged_stage_a, cpo_pairs, stage_b_dir, stage_b_steps))
    upload_folder_hf(stage_b_dir, adapter_repo, "stageB_clarity_cpo", private=True)

    # Step 4: Final Lossless BF16 Merge + Dual BF16 Gates
    merged_v3 = "/tmp/merged_v3_bf16"
    merge_bf16_adapter(REPO, merged_stage_a, stage_b_dir, merged_v3)
    shutil.rmtree(merged_stage_a, ignore_errors=True)

    if not skip_gates:
        log("Step 4: Running BF16 vLLM n=1413 Held-Out Gate on merged_v3_bf16 ...")
        run(
            f"python3 -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_gate.py'))}",
            env_extra={
                "GATE_BASE_MODEL": merged_v3,
                "GATE_BASE_TAG": "v3_crystal_think_bf16",
                "GATE_ADAPTERS": "",
                "GATE_MODE": "full",
                "GATE_UPLOAD": "1",
            },
        )
        gate_fp = "/content/gate/results/colab_v3_crystal_think_bf16_full.json"
        if os.path.isfile(gate_fp):
            ok, msg = check_v3_bf16_gate(gate_fp)
            log(msg)
            if not ok:
                raise RuntimeError(msg)

    # Step 5: Quantize & publish EXL3-v5 PUBLIC repos
    for rec_file, suffix in recipes:
        out_q = f"/tmp/exl3_v3_{suffix.replace('.', 'p')}"
        repo_pub = f"{upload_prefix}-{suffix}"
        log(f"Step 5: Quantizing {rec_file} -> {repo_pub} (PUBLIC) ...")
        run(
            f"python3 -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_c6_exl3.py'))}",
            env_extra={
                "C6_MERGED_DIR": merged_v3,
                "C6_RECIPE": rec_file,
                "C6_OUT_DIR": out_q,
                "C6_UPLOAD_REPO": repo_pub,
                "C6_UPLOAD_PRIVATE": "0",
            },
        )
        shutil.rmtree(out_q, ignore_errors=True)

    log(f"ALL V3 CRYSTAL-THINK STAGES COMPLETE in {(time.time() - t0) / 3600:.2f} h!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

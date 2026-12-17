#!/usr/bin/env python3
"""C4: Tier-3 verifiable-RL GRPO + OC-GRPO + DASH pilot on top of Tier-2 OPSDC.

Runs DETACHED via scripts/colab_job_driver.sh (plain stdout logging, no interactivity).
Env (forward with JOBENV_<NAME>=... to the driver):
  HF_TOKEN            required
  C4_TIER2_ADAPTER    default hdbenni/swift-qwen4-tier2-opsdc-private
  C4_TIER2_SUBDIR     default c3v2_c2_gdn0x_r64
  C4_OUT_SUBDIR       default c4_pilot_c3v2
  C4_MAX_PROMPTS      default 300
  C4_MAX_STEPS        default 75
  C4_GROUP_SIZE       default 4
  C4_LR               default 1.5e-5
  C4_BETA             default 0.04
  C4_DASH_WEIGHT      default 0.1
  C4_SANITY_CHECK     default 1 (runs 3 greedy sanity checks; blocks upload on collapse)
  C4_TASKS            default code_mbpp_train,code_mbpp_validation,code_kodcode,math_openr1,tool_hermes
Uploads adapter + metrics ONLY if sanity check succeeds to
hdbenni/swift-qwen4-tier3-grpo-private/<C4_OUT_SUBDIR>/.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
OUT_REPO = "hdbenni/swift-qwen4-tier3-grpo-private"
BASE_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
DEFAULT_TASKS = "code_mbpp_train,code_mbpp_validation,code_kodcode,math_openr1,tool_hermes"


def log(msg: str) -> None:
    print(f"[C4] {msg}", flush=True)


def run(cmd: str) -> None:
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def sync_repo(repo_dir: str = REPO, repo_url: str = REPO_URL) -> None:
    if not os.path.isdir(repo_dir):
        run(f"git clone --depth 1 {shlex.quote(repo_url)} {shlex.quote(repo_dir)}")
    else:
        run(
            f"git -C {shlex.quote(repo_dir)} fetch --depth 1 origin main && "
            f"git -C {shlex.quote(repo_dir)} reset --hard origin/main"
        )
    run(f"git -C {shlex.quote(repo_dir)} log --oneline -1")


def build_train_cmd(
    python_exe: str,
    repo_dir: str,
    tier2_adapter: str,
    tier2_subdir: str,
    out_dir: str,
    tasks: str,
    max_prompts: str,
    max_steps: str,
    group_size: str,
    lr: str,
    beta: str,
    dash_weight: str,
    sanity_check: bool,
) -> str:
    parts = [
        shlex.quote(python_exe),
        "-u",
        shlex.quote(os.path.join(repo_dir, "training", "train_grpo_tier3.py")),
        "--model",
        shlex.quote(BASE_MODEL),
        "--tier2-adapter",
        shlex.quote(tier2_adapter),
    ]
    if tier2_subdir:
        parts.extend(["--tier2-subdir", shlex.quote(tier2_subdir)])
    parts.extend([
        "--tasks", shlex.quote(tasks),
        "--out-dir", shlex.quote(out_dir),
        "--max-prompts", shlex.quote(str(max_prompts)),
        "--max-steps", shlex.quote(str(max_steps)),
        "--group-size", shlex.quote(str(group_size)),
        "--lr", shlex.quote(str(lr)),
        "--beta", shlex.quote(str(beta)),
        "--dash-weight", shlex.quote(str(dash_weight)),
        "--save-every", "0",
        "--log-every", "5",
        "--seed", "42",
    ])
    if sanity_check:
        parts.append("--sanity-check")
    return " ".join(parts)


def main() -> None:
    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or sys.exit("HF_TOKEN required")

    tier2_adapter = os.environ.get("C4_TIER2_ADAPTER", "hdbenni/swift-qwen4-tier2-opsdc-private").strip()
    tier2_subdir = os.environ.get("C4_TIER2_SUBDIR", "c3v2_c2_gdn0x_r64").strip("/")
    out_sub = os.environ.get("C4_OUT_SUBDIR", "c4_pilot_c3v2").strip("/")
    max_prompts = os.environ.get("C4_MAX_PROMPTS", "300").strip()
    max_steps = os.environ.get("C4_MAX_STEPS", "75").strip()
    group_size = os.environ.get("C4_GROUP_SIZE", "4").strip()
    lr = os.environ.get("C4_LR", "1.5e-5").strip()
    beta = os.environ.get("C4_BETA", "0.04").strip()
    dash_weight = os.environ.get("C4_DASH_WEIGHT", "0.1").strip()
    sanity_chk = os.environ.get("C4_SANITY_CHECK", "1").strip() == "1"
    tasks = os.environ.get("C4_TASKS", DEFAULT_TASKS).strip()

    if not out_sub:
        raise RuntimeError("C4_OUT_SUBDIR must be non-empty")

    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -g && df -h / /tmp")
    log(
        f"tier2={tier2_adapter}/{tier2_subdir or '<root>'} out={out_sub} | "
        f"prompts={max_prompts} steps={max_steps} G={group_size} lr={lr} beta={beta} "
        f"dash={dash_weight} sanity={sanity_chk} | tasks={tasks}"
    )
    run(
        "pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate "
        "huggingface_hub safetensors sentencepiece tiktoken datasets sympy pytest"
    )
    sync_repo(REPO, REPO_URL)

    out_dir = f"/tmp/{out_sub}"
    cmd = build_train_cmd(
        python_exe=sys.executable,
        repo_dir=REPO,
        tier2_adapter=tier2_adapter,
        tier2_subdir=tier2_subdir,
        out_dir=out_dir,
        tasks=tasks,
        max_prompts=max_prompts,
        max_steps=max_steps,
        group_size=group_size,
        lr=lr,
        beta=beta,
        dash_weight=dash_weight,
        sanity_check=sanity_chk,
    )
    # train_grpo_tier3.py raises RuntimeError("SANITY_COLLAPSE_DETECTED: ...") and exits
    # non-zero if --sanity-check fails, preventing upload below.
    run(cmd)

    cfg_path = os.path.join(out_dir, "adapter_config.json")
    metrics_path = os.path.join(out_dir, "metrics.json")
    if not os.path.isfile(cfg_path):
        raise RuntimeError(f"missing adapter_config.json in {out_dir}; refusing upload")
    if not os.path.isfile(metrics_path):
        raise RuntimeError(f"missing metrics.json in {out_dir}; refusing upload")

    with open(metrics_path, encoding="utf-8") as f:
        summary = json.load(f)["summary"]
    print("C4_METRICS " + json.dumps(summary), flush=True)

    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(OUT_REPO, exist_ok=True, private=True)
    api.upload_folder(
        folder_path=out_dir,
        repo_id=OUT_REPO,
        path_in_repo=out_sub,
        commit_message=f"C4 GRPO adapter {out_sub} (from {tier2_adapter}/{tier2_subdir})",
    )
    log(f"uploaded -> https://huggingface.co/{OUT_REPO}/tree/main/{out_sub}")
    log(f"C4_COMPLETE sub={out_sub} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

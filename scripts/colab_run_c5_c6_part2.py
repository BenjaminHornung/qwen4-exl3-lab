#!/usr/bin/env python3
"""Self-contained Colab C5+C6 Part-2 runner (2.05bpw + 1.80bpw, sens=0).

Works both detached via scripts/colab_job_driver.sh and directly from a Colab Web-UI cell:
  - Ensures /tmp/merged_bf16_c5 is ready (reuses cached shards or runs C5 merge without touching HF base cache)
  - Sequentially quantizes & uploads:
      1. 2p05bpw_256k  (rtx4070s_2bpw_256k.yaml) -> hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-2.05bpw
      2. 1p80bpw_360k  (rtx4070s_1p8bpw_360k.yaml) -> hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-1.80bpw
"""
from __future__ import annotations

import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
MERGED_DIR = os.environ.get("C5_MERGED_DIR", "/tmp/merged_bf16_c5").strip() or "/tmp/merged_bf16_c5"
MIN_FREE_GIB = 55.0

JOBS = [
    {
        "name": "2p05bpw_256k",
        "recipe": "rtx4070s_2bpw_256k.yaml",
        "measure_sensitivity": "0",
        "out_dir": "/tmp/exl3_swift_qwen4_v2_2p05bpw",
        "upload_repo": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-2.05bpw",
    },
    {
        "name": "1p80bpw_360k",
        "recipe": "rtx4070s_1p8bpw_360k.yaml",
        "measure_sensitivity": "0",
        "out_dir": "/tmp/exl3_swift_qwen4_v2_1p80bpw",
        "upload_repo": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-1.80bpw",
    },
]


def log(msg: str) -> None:
    print(f"[C6-PART2] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def run(cmd: str, extra_env: dict[str, str] | None = None) -> int:
    print(f">>> {cmd}", flush=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        tok_path = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.isfile(tok_path):
            with open(tok_path, encoding="utf-8") as f:
                tok = f.read().strip()
    if not tok:
        sys.exit("HF_TOKEN required (env HF_TOKEN or ~/.cache/huggingface/token)")
    return tok


def sync_repo() -> str:
    here_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.abspath(here_repo) == os.path.abspath(REPO) and os.path.isdir(os.path.join(REPO, ".git")):
        rc = run(f"git -C {shlex.quote(REPO)} fetch --depth 1 origin main && git -C {shlex.quote(REPO)} reset --hard origin/main")
    elif not os.path.isdir(REPO):
        rc = run(f"git clone --depth 1 {shlex.quote(REPO_URL)} {shlex.quote(REPO)}")
    else:
        rc = run(f"git -C {shlex.quote(REPO)} fetch --depth 1 origin main && git -C {shlex.quote(REPO)} reset --hard origin/main")
    if rc != 0:
        raise RuntimeError(f"git sync failed rc={rc}")
    return REPO


def cleanup_temp_work() -> float:
    """Clean only transient work/output/xet/pip dirs; NEVER delete HF base model cache."""
    for pattern in (
        "/tmp/exl3_work_*",
        "/tmp/exl3_swift_qwen4_v2_*",
        "/tmp/exl3_nefon_*",
        "/tmp/exl3_mid3_*",
        "/tmp/exl3_super4_*",
        "/tmp/exl3_rtx4070s_*",
    ):
        for path in glob.glob(pattern):
            log(f"Cleanup removing {path}")
            shutil.rmtree(path, ignore_errors=True)
    for cache_dir in ("/root/.cache/huggingface/xet", "/root/.cache/pip"):
        shutil.rmtree(cache_dir, ignore_errors=True)
    free_gib = shutil.disk_usage("/").free / (1024 ** 3)
    log(f"Disk free on /: {free_gib:.1f} GiB")
    return free_gib


def merged_checkpoint_ready(merged_dir: str) -> bool:
    idx_path = os.path.join(merged_dir, "model.safetensors.index.json")
    cfg_path = os.path.join(merged_dir, "config.json")
    if not (os.path.isfile(idx_path) and os.path.isfile(cfg_path)):
        return False
    try:
        with open(idx_path, encoding="utf-8") as f:
            wm = json.load(f).get("weight_map") or {}
        shards = sorted(set(wm.values()))
        return bool(shards) and all(os.path.exists(os.path.join(merged_dir, s)) for s in shards)
    except Exception:
        return False


def ensure_merged_bf16(repo_dir: str, tok: str) -> None:
    if merged_checkpoint_ready(MERGED_DIR):
        log(f"Reusing ready BF16 merged checkpoint at {MERGED_DIR}")
        return
    log(f"{MERGED_DIR} missing/incomplete -> running C5 BF16 merge (check=0, force_distill=0)")
    c5_script = os.path.join(repo_dir, "scripts", "colab_run_c5_merge_mtp.py")
    env = {
        "HF_TOKEN": tok,
        "C5_ADAPTER_REPO": "hdbenni/swift-qwen4-tier2-opsdc-private",
        "C5_ADAPTER_SUBDIR": "c3v2_c2_gdn0x_r64",
        "C5_MERGED_DIR": MERGED_DIR,
        "C5_RUN_MTP_CHECK": "0",
        "C5_FORCE_MTP_DISTILL": "0",
    }
    rc = run(f"{shlex.quote(sys.executable)} -u {shlex.quote(c5_script)}", extra_env=env)
    if rc != 0 or not merged_checkpoint_ready(MERGED_DIR):
        raise RuntimeError(f"C5 merge failed (rc={rc}) for {MERGED_DIR}")


def main() -> None:
    t0 = time.time()
    tok = resolve_hf_token()
    repo_dir = sync_repo()
    cleanup_temp_work()
    ensure_merged_bf16(repo_dir, tok)

    results = []
    any_failed = False
    c6_script = os.path.join(repo_dir, "scripts", "colab_run_c6_exl3.py")

    for idx, job in enumerate(JOBS):
        name = job["name"]
        free_gib = cleanup_temp_work()
        if free_gib < MIN_FREE_GIB:
            msg = f"Insufficient disk space before {name}: {free_gib:.1f} GiB < {MIN_FREE_GIB:.1f} GiB"
            log(msg)
            results.append({"name": name, "status": "failed", "error": msg})
            any_failed = True
            break

        log(
            f"=== Starting {idx + 1}/{len(JOBS)}: {name} "
            f"(recipe={job['recipe']}, sens={job['measure_sensitivity']}) -> {job['upload_repo']} ==="
        )
        t_job = time.time()
        env = {
            "HF_TOKEN": tok,
            "C6_MERGED_DIR": MERGED_DIR,
            "C6_RECIPE": job["recipe"],
            "C6_MEASURE_SENSITIVITY": job["measure_sensitivity"],
            "C6_OUT_DIR": job["out_dir"],
            "C6_UPLOAD_REPO": job["upload_repo"],
        }
        rc = run(f"{shlex.quote(sys.executable)} -u {shlex.quote(c6_script)}", extra_env=env)
        elapsed_min = (time.time() - t_job) / 60.0
        cleanup_temp_work()

        if rc == 0:
            log(f"=== Finished {name} OK in {elapsed_min:.1f} min ===")
            results.append({"name": name, "status": "ok", "minutes": round(elapsed_min, 1), "repo": job["upload_repo"]})
        else:
            log(f"=== Failed {name} rc={rc} after {elapsed_min:.1f} min ===")
            results.append({"name": name, "status": "failed", "rc": rc, "minutes": round(elapsed_min, 1)})
            any_failed = True

    summary = {"total_minutes": round((time.time() - t0) / 60.0, 1), "results": results}
    log(f"C6_PART2_SUMMARY {json.dumps(summary)}")
    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()

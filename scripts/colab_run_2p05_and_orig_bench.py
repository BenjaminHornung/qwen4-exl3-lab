#!/usr/bin/env python3
"""Colab G4 follow-up chain after 1.80bpw:
1. Quantize & upload 2.05bpw (reusing /tmp/merged_bf16_c5 if present) to PUBLIC HF repo.
2. Free /tmp/merged_bf16_c5 + EXL3 work dirs so disk has ~200 GiB free.
3. Run full n=1413 BF16 vLLM gate on original Qwen/Qwen4-35B-A3B and upload
   gates/colab_orig_qwen4_full.json to hdbenni/qwen4-exl3-lab-assets.
4. Print a clean 3-way comparison table: Original Qwen4 vs Swift-Heretic v1 vs Swift-Heretic v2.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

REPO = "/tmp/qwen4-exl3-lab"
MERGED_DIR = "/tmp/merged_bf16_c5"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"


def log(msg: str) -> None:
    print(f"[G4-FOLLOWUP] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def run(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> int:
    log(">>> " + " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def main() -> int:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        sys.exit("ERROR: HF_TOKEN required")

    os.makedirs("/tmp", exist_ok=True)
    if os.path.isdir(REPO):
        run(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "main"])
        run(["git", "-C", REPO, "reset", "--hard", "origin/main"])
    else:
        run(["git", "clone", "--depth", "1", "https://github.com/BenjaminHornung/qwen4-exl3-lab.git", REPO])

    # 1) Ensure merged BF16 exists for 2.05bpw quant
    skip_2p05 = os.environ.get("SKIP_2P05", "0") == "1"
    if not skip_2p05:
        if not os.path.isfile(os.path.join(MERGED_DIR, "config.json")):
            log("Merged BF16 not present -> running C5 merge")
            env_m = dict(os.environ)
            env_m["C5_MERGED_DIR"] = MERGED_DIR
            run([sys.executable, "-u", f"{REPO}/scripts/colab_run_c5_c6_part2.py"], env={**env_m, "C6_PART2_ONLY_MERGE": "1"}, check=False)
        if os.path.isfile(os.path.join(MERGED_DIR, "config.json")):
            log("=== STEP 1/2: Quantize & Upload 2.05bpw (PUBLIC) ===")
            t0 = time.time()
            out_dir = "/tmp/exl3_swift_qwen4_v2_2p05bpw"
            work_dir = "/tmp/exl3_work_rtx4070s_2bpw_256k"
            shutil.rmtree(out_dir, ignore_errors=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            env_q = dict(os.environ)
            env_q.update({
                "C6_MERGED_DIR": MERGED_DIR,
                "C6_RECIPE": "rtx4070s_2bpw_256k.yaml",
                "C6_MEASURE_SENSITIVITY": "0",
                "C6_OUT_DIR": out_dir,
                "C6_WORK_DIR": work_dir,
                "C6_UPLOAD_REPO": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-2.05bpw",
                "C6_UPLOAD_PRIVATE": "0",
                "C6_CLEAN_WORK": "1",
            })
            rc = run([sys.executable, "-u", f"{REPO}/scripts/colab_run_c6_exl3.py"], env=env_q, check=False)
            shutil.rmtree(work_dir, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)
            log(f"2.05bpw finished rc={rc} in {(time.time() - t0)/60:.1f} min")
        else:
            log("WARN: /tmp/merged_bf16_c5 missing; skipping 2.05bpw")

    # 2) Free /tmp/merged_bf16_c5 so Qwen/Qwen4-35B-A3B BF16 download has plenty of disk
    if os.path.isdir(MERGED_DIR):
        log(f"Freeing {MERGED_DIR} before 3-way benchmark ...")
        shutil.rmtree(MERGED_DIR, ignore_errors=True)

    # 3) Run full n=1413 BF16 vLLM gate on original Qwen/Qwen4-35B-A3B
    log("=== STEP 2/2: Original Qwen/Qwen4-35B-A3B Full n=1413 BF16 Benchmark ===")
    t1 = time.time()
    env_g = dict(os.environ)
    env_g.update({
        "GATE_BASE_MODEL": "Qwen/Qwen4-35B-A3B",
        "GATE_BASE_TAG": "orig_qwen4",
        "GATE_MODE": "full",
        "GATE_BASE": "1",
        "GATE_ADAPTERS": "",
        "GATE_ENGINE": "merge",
        "GATE_SPEC": "mtp",
        "GATE_QUANT": "bf16",
        "GATE_UPLOAD": "1",
    })
    rc_g = run([sys.executable, "-u", f"{REPO}/scripts/colab_run_gate.py"], env=env_g, check=False)
    log(f"Original Qwen4-35B-A3B gate finished rc={rc_g} in {(time.time() - t1)/60:.1f} min")

    # 4) Print consolidated 3-way comparison table from HF assets
    try:
        from huggingface_hub import hf_hub_download
        paths = {
            "Original Qwen4-35B-A3B (BF16)": "/content/gate/results/colab_orig_qwen4_full.json",
            "Swift-Heretic v1 (BF16)": hf_hub_download(ASSETS_REPO, "gates/colab_base_full.json", repo_type="dataset", token=tok),
            "Swift-Heretic v2 (BF16, ours)": hf_hub_download(ASSETS_REPO, "gates/colab_c3v2_c2_gdn0x_r64_full.json", repo_type="dataset", token=tok),
        }
        log("=== 3-WAY BENCHMARK SUMMARY (BF16 vLLM, n=1413) ===")
        for label, fp in paths.items():
            if not os.path.exists(fp):
                log(f"  {label}: MISSING ({fp})")
                continue
            d = json.load(open(fp, encoding="utf-8"))
            items = d.get("items") or []
            n = len(items)
            acc = 100.0 * sum(1 for x in items if x.get("pass")) / max(n, 1)
            avg_out = sum(x.get("out_tokens", 0) for x in items) / max(n, 1)
            caps = sum(1 for x in items if x.get("cap_hit"))
            by = {}
            for x in items:
                c = by.setdefault(x["cat"], [0, 0, 0])
                c[0] += 1; c[1] += int(bool(x.get("pass"))); c[2] += x.get("out_tokens", 0)
            parts = " | ".join(f"{k}:{100.0*v[1]/v[0]:.1f}%({v[2]/v[0]:.0f}t)" for k, v in sorted(by.items()))
            log(f"  {label:32s}: OVERALL={acc:5.1f}% avg_out={avg_out:5.1f} caps={caps:3d} || {parts}")
    except Exception as e:
        log(f"3-way summary print warning: {e}")

    log("G4_FOLLOWUP_COMPLETE")
    return 0 if rc_g == 0 else rc_g


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Full G4 chain:
  Phase 1: Original Qwen/Qwen4-35B-A3B full n=1413 BF16 vLLM gate -> uploads
           gates/colab_orig_qwen4_full.json + prints 3-way table (Orig vs Swift v1 vs Swift v2).
  Phase 2: Free Orig Qwen4 cache -> C5 BF16 merge -> C6 2.05bpw (PUBLIC) -> C6 1.80bpw (PUBLIC).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

REPO = "/tmp/qwen4-exl3-lab"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"


def log(msg: str) -> None:
    print(f"[G4-CHAIN] {time.strftime('%H:%M:%S')} {msg}", flush=True)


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


def print_3way_table(tok: str) -> None:
    try:
        from huggingface_hub import hf_hub_download
        paths = {
            "Original Qwen4-35B-A3B (BF16)": "/content/gate/results/colab_orig_qwen4_full.json",
            "Swift-Heretic v1 (BF16)": hf_hub_download(
                ASSETS_REPO, "gates/colab_base_full.json", repo_type="dataset", token=tok),
            "Swift-Heretic v2 (BF16, ours)": hf_hub_download(
                ASSETS_REPO, "gates/colab_c3v2_c2_gdn0x_r64_full.json", repo_type="dataset", token=tok),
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
            by: dict[str, list[int]] = {}
            for x in items:
                c = by.setdefault(x["cat"], [0, 0, 0])
                c[0] += 1
                c[1] += int(bool(x.get("pass")))
                c[2] += x.get("out_tokens", 0)
            parts = " | ".join(
                f"{k}:{100.0 * v[1] / v[0]:.1f}%({v[2] / v[0]:.0f}t)" for k, v in sorted(by.items())
            )
            log(f"  {label:32s}: OVERALL={acc:5.1f}% avg_out={avg_out:5.1f} caps={caps:3d} || {parts}")
    except Exception as e:
        log(f"3-way summary warning: {e}")


def main() -> int:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        sys.exit("ERROR: HF_TOKEN required")

    if os.path.isdir(REPO):
        run(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "main"])
        run(["git", "-C", REPO, "reset", "--hard", "origin/main"])
    else:
        run(["git", "clone", "--depth", "1", "https://github.com/BenjaminHornung/qwen4-exl3-lab.git", REPO])

    # Phase 1: Original Qwen/Qwen4-35B-A3B full n=1413 BF16 vLLM gate
    t0 = time.time()
    log("=== PHASE 1/2: Original Qwen/Qwen4-35B-A3B Full n=1413 BF16 Benchmark ===")
    env1 = dict(os.environ)
    env1.update({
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
    rc1 = run([sys.executable, "-u", f"{REPO}/scripts/colab_run_gate.py"], env=env1, check=False)
    log(f"PHASE 1 finished rc={rc1} in {(time.time() - t0) / 60:.1f} min")
    print_3way_table(tok)

    # Free Original Qwen4 HF cache + gate work so full 236 GiB disk is available for C5+C6
    for p in ("/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B", "/content/gate/work"):
        if os.path.exists(p):
            log(f"Cleaning {p} ...")
            shutil.rmtree(p, ignore_errors=True)
    run(["df", "-h", "/"], check=False)

    # Phase 2: C5 BF16 merge + 2.05bpw (PUBLIC) + 1.80bpw (PUBLIC)
    t1 = time.time()
    log("=== PHASE 2/2: C5 BF16 Merge + 2.05bpw (PUBLIC) + 1.80bpw (PUBLIC) ===")
    env2 = dict(os.environ)
    env2["C6_UPLOAD_PRIVATE"] = "0"
    rc2 = run([sys.executable, "-u", f"{REPO}/scripts/colab_run_c5_c6_part2.py"], env=env2, check=False)
    log(f"PHASE 2 finished rc={rc2} in {(time.time() - t1) / 60:.1f} min")
    log(f"G4_CHAIN_COMPLETE rc1={rc1} rc2={rc2}")
    return 0 if (rc1 == 0 and rc2 == 0) else (rc2 or rc1)


if __name__ == "__main__":
    sys.exit(main())

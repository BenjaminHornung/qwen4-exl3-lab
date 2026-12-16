#!/usr/bin/env python3
"""Colab Persistent-GPU Runner for Phase C1 Mini-Pilot:
A/B/C comparison on Swift-Qwen4-35B-A3B-Uncensored-Heretic (Qwen4Moe):
  1. gdn0x_r32  : GDN=0x, QSA + Shared Expert (r=32, alpha=16, rsLoRA, lr=5e-5)
  2. gdn04x_r32 : GDN=0.4x, QSA + Shared Expert + GDN (r=32, alpha=16, rsLoRA, lr=5e-5)
  3. gdn0x_r64  : GDN=0x, QSA + Shared Expert higher rank (r=64, alpha=24, rsLoRA, lr=5e-5)
over 1 epoch (60 optimizer steps, deterministic 10% validation split) with live streaming logs.
Designed for persistent `colab new -s qwen4-gpu` sessions: does NOT terminate the VM on exit!"""
import json, os, subprocess, sys, time


def run(cmd, cwd=None):
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main():
    t0 = time.time()
    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -h && df -h / /tmp")

    run("pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate huggingface_hub safetensors sentencepiece tiktoken xgrammar")
    run("python3 -c 'import transformers, peft, bitsandbytes, torch; print(\"VERSIONS:\", torch.__version__, transformers.__version__, peft.__version__)'")

    if not os.path.isdir("/tmp/qwen4-exl3-lab"):
        run("git clone --depth 1 https://github.com/BenjaminHornung/qwen4-exl3-lab.git /tmp/qwen4-exl3-lab")
    else:
        run("git -C /tmp/qwen4-exl3-lab fetch --depth 1 origin main && git -C /tmp/qwen4-exl3-lab reset --hard origin/main")

    from huggingface_hub import HfApi, hf_hub_download
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN env var is required!")

    # Prefer the Phase L2b balanced safe mix if uploaded; fall back to tier1_fsbon_dataset.jsonl
    data_file = "tier1_v2_safe_mix.jsonl"
    try:
        data_path = hf_hub_download(
            repo_id="hdbenni/qwen4-exl3-lab-assets",
            filename=data_file,
            repo_type="dataset",
            token=tok,
        )
    except Exception:
        data_file = "tier1_fsbon_dataset.jsonl"
        data_path = hf_hub_download(
            repo_id="hdbenni/qwen4-exl3-lab-assets",
            filename=data_file,
            repo_type="dataset",
            token=tok,
        )
    print(f"[C1] Downloaded dataset ({data_file}) -> {data_path}", flush=True)

    hf_repo = "hdbenni/swift-qwen4-c1-pilots-private"
    arms = [
        ("gdn0x_r32",  "--gdn-lr-mult 0.0 --rank 32 --alpha 16 --use-rslora"),
        ("gdn04x_r32", "--gdn-lr-mult 0.4 --rank 32 --alpha 16 --use-rslora"),
        ("gdn0x_r64",  "--gdn-lr-mult 0.0 --rank 64 --alpha 24 --use-rslora"),
    ]

    only = [a for a in os.environ.get("C1_ARMS", "").split(",") if a]
    if only:
        arms = [a for a in arms if a[0] in only]
        print(f"[C1] C1_ARMS filter -> {[a[0] for a in arms]}", flush=True)

    summary = {"dataset": data_file, "arms": {}}
    for name, extra in arms:
        out_dir = f"/tmp/c1_pilot_{name}"
        print(f"\n================ C1 ARM: {name} ================", flush=True)
        cmd = (
            f"{sys.executable} /tmp/qwen4-exl3-lab/training/train_thinking_lora.py "
            f"--model OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic "
            f"--data {data_path} "
            f"--out-dir {out_dir} "
            f"--lr 5e-5 --epochs 1 --max-steps 60 --val-frac 0.1 --seed 42 "
            f"--batch-size 1 --grad-accum 16 --max-len 4096 --save-every 0 "
            f"--hf-repo {hf_repo} --hf-subdir {name} {extra}"
        )
        run(cmd)
        with open(os.path.join(out_dir, "train_metrics.json"), encoding="utf-8") as mf:
            summary["arms"][name] = json.load(mf)

    # Merge metrics of arms finished in earlier sessions (already on HF).
    for prev in ("gdn0x_r32", "gdn04x_r32", "gdn0x_r64"):
        if prev in summary["arms"]:
            continue
        try:
            p = hf_hub_download(repo_id=hf_repo, filename=f"{prev}/train_metrics.json", token=tok)
            with open(p, encoding="utf-8") as mf:
                summary["arms"][prev] = json.load(mf)
        except Exception as e:
            print(f"[C1] no earlier metrics for {prev}: {e}", flush=True)

    summary_path = "/tmp/c1_pilot_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n================ C1 PILOT SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    api = HfApi(token=tok)
    api.create_repo(hf_repo, exist_ok=True, private=True)
    api.upload_file(
        path_or_fileobj=summary_path,
        path_in_repo="c1_pilot_summary.json",
        repo_id=hf_repo,
        commit_message="Upload C1 Mini-Pilot A/B/C summary",
    )
    print(f"[C1] C1_PILOT_COMPLETE in {(time.time()-t0)/60:.1f} min! (Session kept alive for C2..C7)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Colab G4/A100 Runner for Phase C1 Mini-Pilot:
A/B/C comparison of (1) GDN=0x + rsLoRA, (2) GDN=0.4x + rsLoRA, (3) GDN=0x + MoE-Sieve 12.5% + rsLoRA
over 1 epoch (59 optimizer steps, 10% deterministic validation split) on our 1,056-row verified FS-BoN dataset.
Streams live stdout/stderr, uploads all 3 adapters + summary JSON to private HF repo, and exits cleanly!"""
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

    run("pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate huggingface_hub safetensors sentencepiece tiktoken")
    run("python3 -c 'import transformers, peft, bitsandbytes, torch; print(\"VERSIONS:\", torch.__version__, transformers.__version__, peft.__version__)'")

    if not os.path.isdir("/tmp/qwen4-exl3-lab"):
        run("git clone --depth 1 https://github.com/BenjaminHornung/qwen4-exl3-lab.git /tmp/qwen4-exl3-lab")
    else:
        run("git -C /tmp/qwen4-exl3-lab pull --ff-only")

    from huggingface_hub import HfApi, hf_hub_download
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN env var is required!")

    data_path = hf_hub_download(
        repo_id="hdbenni/qwen4-exl3-lab-assets",
        filename="tier1_fsbon_dataset.jsonl",
        repo_type="dataset",
        token=tok,
    )
    print(f"[C1] Downloaded dataset -> {data_path}", flush=True)

    hf_repo = "hdbenni/swift-qwen4-c1-pilots-private"
    arms = [
        ("gdn0x_rslora",       "--gdn-lr-mult 0.0 --moe-sieve-frac 0.0 --use-rslora"),
        ("gdn04x_rslora",      "--gdn-lr-mult 0.4 --moe-sieve-frac 0.0 --use-rslora"),
        ("gdn0x_sieve125",     "--gdn-lr-mult 0.0 --moe-sieve-frac 0.125 --use-rslora"),
    ]

    summary = {}
    for name, extra in arms:
        out_dir = f"/tmp/c1_pilot_{name}"
        print(f"\n================ C1 ARM: {name} ================", flush=True)
        cmd = (
            f"{sys.executable} /tmp/qwen4-exl3-lab/training/train_thinking_lora.py "
            f"--model OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic "
            f"--data {data_path} "
            f"--out-dir {out_dir} "
            f"--rank 32 --alpha 16 --lr 5e-5 --epochs 1 --max-steps 60 --val-frac 0.1 --seed 42 "
            f"--batch-size 1 --grad-accum 16 --max-len 4096 --save-every 0 "
            f"--hf-repo {hf_repo} --hf-subdir {name} {extra}"
        )
        run(cmd)
        with open(os.path.join(out_dir, "train_metrics.json"), encoding="utf-8") as mf:
            summary[name] = json.load(mf)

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
    print(f"[C1] C1_PILOT_COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

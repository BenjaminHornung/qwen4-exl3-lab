#!/usr/bin/env python3
"""C2: Tier-1 v2 safe SFT (1 epoch, LR 5e-5, rsLoRA) with the C1-winning LoRA config.

Env: HF_TOKEN (required), C2_ARM in {gdn0x_r32, gdn04x_r32, gdn0x_r64} (C1 winner).
Runs detached via scripts/colab_job_driver.sh; uploads adapter + metrics to
hdbenni/swift-qwen4-tier1-lora-private/c2_<arm>/.
"""
import json, os, subprocess, sys, time

ARMS = {
    "gdn0x_r32":  "--gdn-lr-mult 0.0 --rank 32 --alpha 16 --use-rslora",
    "gdn04x_r32": "--gdn-lr-mult 0.4 --rank 32 --alpha 16 --use-rslora",
    "gdn0x_r64":  "--gdn-lr-mult 0.0 --rank 64 --alpha 24 --use-rslora",
}


def run(cmd):
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def main():
    t0 = time.time()
    arm = os.environ.get("C2_ARM", "")
    if arm not in ARMS:
        raise RuntimeError(f"C2_ARM must be one of {list(ARMS)}, got {arm!r}")
    tok = os.environ.get("HF_TOKEN") or sys.exit("HF_TOKEN required")

    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate huggingface_hub safetensors sentencepiece tiktoken xgrammar")
    if not os.path.isdir("/tmp/qwen4-exl3-lab"):
        run("git clone --depth 1 https://github.com/BenjaminHornung/qwen4-exl3-lab.git /tmp/qwen4-exl3-lab")
    else:
        run("git -C /tmp/qwen4-exl3-lab fetch --depth 1 origin main && git -C /tmp/qwen4-exl3-lab reset --hard origin/main")

    from huggingface_hub import hf_hub_download
    data_path = hf_hub_download(repo_id="hdbenni/qwen4-exl3-lab-assets", filename="tier1_v2_safe_mix.jsonl",
                                repo_type="dataset", token=tok)
    out_dir = f"/tmp/c2_{arm}"
    run(
        f"{sys.executable} /tmp/qwen4-exl3-lab/training/train_thinking_lora.py "
        f"--model OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic --data {data_path} --out-dir {out_dir} "
        f"--lr 5e-5 --epochs 1 --val-frac 0.1 --seed 42 --batch-size 1 --grad-accum 16 --max-len 4096 "
        f"--save-every 0 --hf-repo hdbenni/swift-qwen4-tier1-lora-private --hf-subdir c2_{arm} {ARMS[arm]}"
    )
    with open(os.path.join(out_dir, "train_metrics.json"), encoding="utf-8") as f:
        print("C2_METRICS " + json.dumps(json.load(f)), flush=True)
    print(f"[C2] C2_COMPLETE arm={arm} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Colab H100/A100 Runner for Tier-1 Full-Backbone Thinking-LoRA (auto-terminates VM on exit!)."""
import os, subprocess, sys, time

def run(cmd, **kw):
    print(f">>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)

def main():
    t0 = time.time()
    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -h && df -h / /tmp")

    # Install exact tested dependencies (Qwen4Moe requires transformers >= 5.26.0)
    run("pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate huggingface_hub safetensors sentencepiece")

    # Clone our public lab repo
    if not os.path.isdir("/tmp/qwen4-exl3-lab"):
        run("git clone --depth 1 https://github.com/BenjaminHornung/qwen4-exl3-lab.git /tmp/qwen4-exl3-lab")
    else:
        run("git -C /tmp/qwen4-exl3-lab pull --ff-only")

    # Download our verified 1,056-row Tier-1 FS-BoN dataset from private HF repo
    from huggingface_hub import hf_hub_download
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN env var is required to download private dataset & upload LoRA!")
    data_path = hf_hub_download(
        repo_id="hdbenni/qwen4-exl3-lab-assets",
        filename="tier1_fsbon_dataset.jsonl",
        repo_type="dataset",
        token=tok,
    )
    print(f"[Colab] Downloaded dataset -> {data_path}", flush=True)

    # Train Tier-1 Full-Backbone Thinking LoRA (PLE + visual pinned to CPU RAM, 4-bit NF4 base, 0.4x GDN LR)
    cmd = (
        f"{sys.executable} /tmp/qwen4-exl3-lab/training/train_thinking_lora.py "
        f"--model OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic "
        f"--data {data_path} "
        f"--out-dir /tmp/swift_thinking_lora_t1 "
        f"--rank 32 --lr 1e-4 --gdn-lr-mult 0.4 "
        f"--epochs 2 --batch-size 1 --grad-accum 16 --max-len 4096 --save-every 50 "
        f"--hf-repo hdbenni/swift-qwen4-tier1-lora-private"
    )
    run(cmd)
    print(f"[Colab] TIER1_LORA_COLAB_COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)

if __name__ == "__main__":
    main()

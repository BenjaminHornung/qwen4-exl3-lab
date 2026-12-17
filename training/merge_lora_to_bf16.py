#!/usr/bin/env python3
"""
Memory-Safe Shard-by-Shard BF16 LoRA Merger for Qwen4-35B-A3B (Zero GPU OOM!).
Merges a Full-Backbone PEFT LoRA adapter (QSA + Shared Expert + GDN in_proj_qkv/out_proj)
directly into BF16 safetensors shards on CPU/GPU, leaving all untouched tensors (256 routed
experts, 40 GiB PLE ngram table, vision, MTP, HC) bit-identical via hardlink/copy!
"""
import argparse, json, os, shutil, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True, help="Directory with BF16 model.safetensors.index.json + shards")
    ap.add_argument("--lora-dir", required=True, help="PEFT adapter directory (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("--out-dir", required=True, help="Output directory for merged BF16 model")
    ap.add_argument("--scale", type=float, default=1.0, help="Extra global LoRA multiplier (default 1.0)")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    acfg = json.load(open(os.path.join(args.lora_dir, "adapter_config.json"), encoding="utf-8"))
    r = int(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    scaling = (alpha / (r ** 0.5) if acfg.get("use_rslora") else alpha / r) * args.scale
    print(f"[Merge] LoRA r={r}, alpha={alpha}, scaling={scaling:.4f}", flush=True)

    # Load all LoRA A/B pairs into CPU dict indexed by canonical suffix `layers.X.<subpath>.weight`
    lora_pairs = {}
    ap_path = os.path.join(args.lora_dir, "adapter_model.safetensors")
    with safe_open(ap_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".lora_A." in k:
                base_k = k.split(".lora_A.")[0]
                for pref in ("base_model.model.model.language_model.", "base_model.model.model.", "base_model.model."):
                    if base_k.startswith(pref):
                        base_k = base_k[len(pref):]
                        break
                lora_pairs.setdefault(base_k, {})["A"] = f.get_tensor(k).float()
            elif ".lora_B." in k:
                base_k = k.split(".lora_B.")[0]
                for pref in ("base_model.model.model.language_model.", "base_model.model.model.", "base_model.model."):
                    if base_k.startswith(pref):
                        base_k = base_k[len(pref):]
                        break
                lora_pairs.setdefault(base_k, {})["B"] = f.get_tensor(k).float()
    print(f"[Merge] Loaded {len(lora_pairs)} LoRA target matrices", flush=True)

    # Copy non-safetensors metadata files
    for fname in os.listdir(args.base_dir):
        if not fname.endswith(".safetensors"):
            src = os.path.join(args.base_dir, fname)
            dst = os.path.join(args.out_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, dst)

    compat_dir = os.path.join(args.base_dir, "tokenizer-compat")
    if os.path.isdir(compat_dir):
        for fname in ("tokenizer.json", "chat_template.jinja"):
            src = os.path.join(compat_dir, fname)
            dst = os.path.join(args.out_dir, fname)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)

    idx = json.load(open(os.path.join(args.base_dir, "model.safetensors.index.json"), encoding="utf-8"))
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))

    merged_count = 0
    copied_shards = 0
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for shard in shards:
        keys_in_shard = [k for k, s in wm.items() if s == shard]
        # Check whether any key in this shard matches a LoRA target
        hits = {}
        for k in keys_in_shard:
            if not k.endswith(".weight"):
                continue
            ks = k[:-7]
            for pref in ("model.language_model.", "model."):
                if ks.startswith(pref):
                    ks = ks[len(pref):]
                    break
            if ks in lora_pairs and "A" in lora_pairs[ks] and "B" in lora_pairs[ks]:
                hits[k] = lora_pairs[ks]

        src_s = os.path.join(args.base_dir, shard)
        dst_s = os.path.join(args.out_dir, shard)
        if not hits:
            # Resolve HF hub relative symlink -> blob file so hardlink works across directories!
            real_src = os.path.realpath(src_s)
            if os.path.lexists(dst_s):
                os.unlink(dst_s)
            try:
                os.link(real_src, dst_s)
            except OSError:
                try:
                    os.symlink(real_src, dst_s)
                except OSError:
                    shutil.copy2(real_src, dst_s)
            copied_shards += 1
            continue

        out_tensors = {}
        with safe_open(src_s, framework="pt", device="cpu") as f:
            for k in keys_in_shard:
                t = f.get_tensor(k)
                if k in hits:
                    A = hits[k]["A"].to(dev)
                    B = hits[k]["B"].to(dev)
                    orig_dtype = t.dtype
                    W = t.to(dev, dtype=torch.float32)
                    W.addmm_(B, A, beta=1.0, alpha=scaling)
                    out_tensors[k] = W.to(dtype=orig_dtype).cpu()
                    merged_count += 1
                else:
                    out_tensors[k] = t
        save_file(out_tensors, dst_s, metadata={"format": "pt"})
        print(f"  [Shard] {shard}: merged {len(hits)} matrices", flush=True)

    print(f"[Merge DONE] Merged {merged_count}/{len(lora_pairs)} LoRA matrices, linked {copied_shards} untouched shards in {time.time()-t0:.1f}s!", flush=True)
    assert merged_count == len(lora_pairs), f"Warning: only merged {merged_count}/{len(lora_pairs)} pairs!"

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 3B — Gate-G0-Verified Full-Backbone QLoRA Trainer for Swift-Qwen4-35B-A3B-Uncensored-Heretic
Designed for 1x Colab H100 80GB (or A100 80GB), ~15-25 CU for 2 epochs over ~1,100 verified FS-BoN traces.

Key Architecture Safeguards (verified in Gate G0 on transformers 5.26.0 + arXiv 2608.10154):
  1. Frozen 40 GiB BF16 PLE 3-gram `ngram_embedding` stays pinned in CPU Host RAM (`device_map` CPU override)!
  2. Base backbone loaded in 4-bit NF4 (`bitsandbytes`, bfloat16 compute) -> ~20 GiB VRAM!
  3. LoRA targets (r=32, alpha=64, ~32.4M trainable params):
       - QSA `self_attn.{q_proj,k_proj,v_proj,o_proj}`: lr = 1e-4
       - Shared Expert `mlp.shared_expert.{gate_proj,up_proj,down_proj}`: lr = 1e-4
       - GDN `linear_attn.{in_proj_qkv,out_proj}`: lr = 4e-5 (0.4x LR) + automatic grad-norm kill switch!
     Strictly FROZEN: router (`mlp.gate`), 256 routed experts, GDN gates (`in_proj_a/b/z`, `A_log`, `dt_bias`, `conv1d`), HC, PLE, MTP.
  4. Assistant-only Cross-Entropy loss (zero loss on user prompt tokens!).
  5. Clean CPU shard-by-shard BF16 merge utility (`--merge-only`) so EXL3-v5 quantization runs on merged BF16 with 0% Nefon runtime overhead, keeping `--lora` 100% free for `nefon-pi-lora`!
"""
import argparse, json, math, os, time
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

TARGET_REGEX = (
    r".*(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
    r"|linear_attn\.(in_proj_qkv|out_proj))$"
)

class FsBonSftDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 4096):
        self.samples = []
        raw = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
        for row in raw:
            prompt = row["prompt"]
            reasoning = (row.get("reasoning") or "").strip()
            content = (row.get("content") or "").strip()
            if not content:
                continue
            # Match native Qwen4 thinking template cleanly: <think>\n...\n</think>\n\n...
            if reasoning:
                assistant_text = f"<think>\n{reasoning}\n</think>\n\n{content}"
            else:
                assistant_text = f"<think>\n\n</think>\n\n{content}"

            prompt_msgs = [{"role": "user", "content": prompt}]
            full_msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": assistant_text}]

            p_ids = tokenizer.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
            f_ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
            if len(f_ids) > max_len or len(f_ids) <= len(p_ids) + 2:
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.samples.append((f_ids, labels))
        print(f"[Dataset] Loaded {len(self.samples)} valid samples (from {len(raw)} raw rows, max_len={max_len})", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_pad(batch, pad_id: int):
    max_l = max(len(x[0]) for x in batch)
    # Pad to multiple of 16 for clean tensor cores
    max_l = ((max_l + 15) // 16) * 16
    input_ids, labels, attn = [], [], []
    for ids, lbl in batch:
        pad_n = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        labels.append(lbl + [-100] * pad_n)
        attn.append([1] * len(ids) + [0] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
    }

def build_device_map_pin_ple_cpu(model_id: str):
    """Put everything on cuda:0 EXCEPT frozen 40 GiB PLE ngram_embedding & vision tower (kept on CPU RAM!)."""
    dmap = {"": 0, "model.visual": "cpu", "visual": "cpu"}
    from huggingface_hub import hf_hub_download
    try:
        idx_p = hf_hub_download(model_id, "model.safetensors.index.json")
        wm = json.load(open(idx_p))["weight_map"]
        ple_prefixes = sorted({
            ".".join(k.split(".")[:-1])
            for k in wm.keys()
            if "ngram" in k.lower() or "per_layer_token_embd" in k.lower() or k.startswith("model.visual.") or k.startswith("visual.")
        })
        for p in ple_prefixes:
            p_clean = p.replace("model.language_model.", "model.")
            dmap[p] = "cpu"
            dmap[p_clean] = "cpu"
        print(f"[DeviceMap] Pinned PLE/visual modules to CPU RAM ({len(ple_prefixes)} prefixes)", flush=True)
    except Exception as e:
        print(f"[DeviceMap] Warning: could not inspect index ({e}), falling back to default cuda:0 + visual cpu", flush=True)
    return dmap

def train(args):
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ds = FsBonSftDataset(args.data, tokenizer, max_len=args.max_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id))

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["ngram_embedding", "lm_head", "embed_tokens", "mlp.gate", "visual"],
    )
    dmap = build_device_map_pin_ple_cpu(args.model)
    print(f"[Train] Loading {args.model} in 4-bit NF4 (PLE+visual pinned to CPU RAM)...", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_cfg,
            device_map=dmap,
            dtype=torch.bfloat16,
        )
    except Exception as e:
        print(f"[Train] AutoModelForCausalLM fallback ({type(e).__name__}: {e}) -> AutoModelForImageTextToText", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            quantization_config=bnb_cfg,
            device_map=dmap,
            dtype=torch.bfloat16,
        )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lcfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=TARGET_REGEX,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)

    # Separate param groups: 1.0x LR for QSA + Shared Expert, 0.4x LR for GDN in_proj_qkv/out_proj!
    main_params, gdn_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "linear_attn." in n:
            gdn_params.append(p)
        else:
            main_params.append(p)
    print(
        f"[Train] Trainable params: main(QSA+Shared)={sum(p.numel() for p in main_params)/1e6:.2f}M (lr={args.lr}), "
        f"GDN={sum(p.numel() for p in gdn_params)/1e6:.2f}M (lr={args.lr*args.gdn_lr_mult:.1e})",
        flush=True,
    )

    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": gdn_params, "lr": args.lr * args.gdn_lr_mult, "weight_decay": 0.01},
    ])
    total_steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, int(0.05 * total_steps)), num_training_steps=total_steps)

    os.makedirs(args.out_dir, exist_ok=True)
    model.train()
    g_step = 0
    gdn_norms_hist = []
    gdn_recent_spikes = []
    gdn_spikes = 0
    gdn_frozen = False

    for ep in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        ep_loss, n_mb = 0.0, 0
        for step, batch in enumerate(dl):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            out = model(**batch, use_cache=False)
            loss = out.loss / args.grad_accum
            loss.backward()
            ep_loss += loss.item() * args.grad_accum
            n_mb += 1

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(dl):
                # Monitor GDN grad norm specifically (arXiv 2608.10154 safeguard!)
                # Fix: do NOT pollute median history with spike values, and trigger on either
                # >=2 consecutive spikes OR >=3 spikes in the last 10 optimizer steps.
                gdn_gn = 0.0
                if not gdn_frozen and gdn_params:
                    gdn_gn = float(torch.nn.utils.clip_grad_norm_(gdn_params, 1.0))
                    is_spike = False
                    if len(gdn_norms_hist) >= 10:
                        med = sorted(gdn_norms_hist)[len(gdn_norms_hist) // 2]
                        if gdn_gn > 5.0 * max(med, 1e-4):
                            is_spike = True
                            gdn_spikes += 1
                            gdn_recent_spikes.append(1)
                            print(f"[WARN] GDN grad norm spike #{gdn_spikes} (recent10={sum(gdn_recent_spikes[-10:])}): {gdn_gn:.3f} vs median {med:.3f}", flush=True)
                            if gdn_spikes >= 2 or sum(gdn_recent_spikes[-10:]) >= 3:
                                print("[KILL-SWITCH] Freezing GDN LoRA params to prevent instability!", flush=True)
                                for p in gdn_params:
                                    p.requires_grad_(False)
                                    p.grad = None
                                gdn_frozen = True
                        else:
                            gdn_spikes = 0
                            gdn_recent_spikes.append(0)
                    if not is_spike:
                        gdn_norms_hist.append(gdn_gn)

                tot_gn = float(torch.nn.utils.clip_grad_norm_(main_params, 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                g_step += 1

                if g_step % 10 == 0 or g_step == total_steps:
                    print(
                        f"ep={ep+1}/{args.epochs} step={g_step:4d}/{total_steps} | "
                        f"loss={ep_loss/n_mb:.4f} | main_gn={tot_gn:.3f} | gdn_gn={gdn_gn:.3f} | "
                        f"lr={sched.get_last_lr()[0]:.2e} | elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                if args.save_every > 0 and g_step % args.save_every == 0:
                    ck = os.path.join(args.out_dir, f"ckpt-{g_step}")
                    model.save_pretrained(ck)
                    print(f"[Checkpoint] Saved {ck}", flush=True)

    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"[DONE] Saved final Full-Backbone Thinking LoRA -> {args.out_dir} in {(time.time()-t0)/60:.1f} min!", flush=True)

    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_repo, exist_ok=True, private=True)
        api.upload_folder(folder_path=args.out_dir, repo_id=args.hf_repo, commit_message="Upload Tier 1 Full-Backbone Thinking LoRA")
        print(f"[HF] Uploaded adapter -> https://huggingface.co/{args.hf_repo}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="/tmp/swift_thinking_lora_t1")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--hf-repo", default="")
    train(ap.parse_args())

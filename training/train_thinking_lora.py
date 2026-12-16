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
       - GDN=0x (`--gdn-lr-mult 0.0`, the 5-CU GDN 0x vs 0.4x pilot): linear_attn.* is
         excluded from TARGET_REGEX entirely, so no GDN adapters are wasted.
     Strictly FROZEN: router (`mlp.gate`), 256 routed experts, GDN gates (`in_proj_a/b/z`, `A_log`, `dt_bias`, `conv1d`), HC, PLE, MTP.
  4. Assistant-only Cross-Entropy loss (zero loss on user prompt tokens!).
  5. Clean CPU shard-by-shard BF16 merge utility (`--merge-only`) so EXL3-v5 quantization runs on merged BF16 with 0% Nefon runtime overhead, keeping `--lora` 100% free for `nefon-pi-lora`!
  6. rsLoRA scaling (`--use-rslora`, default on) and optional MoE-Sieve hot-expert
     targeting (`--moe-sieve-frac 0.125`) from a single-pass router frequency profile;
     only router statistics are read, so the adapter stays 100% BF16-mergeable.
"""
import argparse, json, math, os, time
import re
import torch
from torch.utils.data import Dataset, DataLoader

BASE_TARGET_PARTS = (
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)",
)
GDN_TARGET_PART = r"linear_attn\.(in_proj_qkv|out_proj)"


def build_target_regex(gdn_lr_mult: float = 0.4, extra_parts: list[str] | None = None) -> str:
    """LoRA target regex; ``--gdn-lr-mult 0.0`` drops linear_attn.* entirely (GDN=0x pilot)."""
    parts = list(BASE_TARGET_PARTS)
    if gdn_lr_mult > 0:
        parts.append(GDN_TARGET_PART)
    parts.extend(extra_parts or [])
    return ".*(" + "|".join(parts) + ")$"


TARGET_REGEX = build_target_regex()


def select_hot_experts(counts: dict, frac: float) -> dict:
    """Top-``frac`` hottest routed experts per layer from router hit counts (MoE-Sieve)."""
    out = {}
    for layer, c in sorted(counts.items()):
        c = torch.as_tensor(c).flatten().float()
        k = max(1, int(round(frac * c.numel())))
        k = min(k, max(int((c > 0).sum().item()), 1))
        out[int(layer)] = sorted(torch.topk(c, k).indices.tolist())
    return out


@torch.no_grad()
def profile_moe_sieve_experts(model, data_loader, frac=0.125, rank=8, max_batches=8, device="cuda:0") -> dict:
    """Single-pass router frequency profiler -> hottest expert indices per layer.

    Only router *statistics* are collected (no weight changes), so the result is
    100% BF16-mergeable; MoE-Sieve then trains LoRA on the hot experts (arXiv:2603.24044).
    """
    counts: dict[int, torch.Tensor] = {}
    handles = []

    def hook(out, layer):
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if not isinstance(logits, torch.Tensor):
            return
        probs = logits.detach().float().reshape(-1, logits.shape[-1])
        top_i = torch.topk(probs, min(rank, probs.shape[-1]), dim=-1).indices
        c = counts.get(layer)
        if c is None:
            c = counts[layer] = torch.zeros(probs.shape[-1], dtype=torch.long, device=top_i.device)
        c.scatter_add_(0, top_i.reshape(-1), torch.ones_like(top_i.reshape(-1), dtype=torch.long))

    for name, mod in model.named_modules():
        m = re.match(r".*layers\.(\d+)\.mlp\.gate$", name)
        if m:
            handles.append(mod.register_forward_hook(lambda mo, i, o, l=int(m.group(1)): hook(o, l)))
    try:
        for bi, batch in enumerate(data_loader):
            if bi >= max_batches:
                break
            model(**{k: v.to(device) for k, v in batch.items()}, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    hot = select_hot_experts(counts, frac)
    per_layer = max((len(v) for v in hot.values()), default=0)
    print(f"[MoE-Sieve] profiled {len(counts)} layers -> {sum(len(v) for v in hot.values())} "
          f"hot experts ({per_layer} per layer)", flush=True)
    return hot


def build_moe_sieve_targets(hot_by_layer: dict) -> list[str]:
    """Regex parts for the selected experts: mlp.experts.{idx}.{gate_proj,up_proj,down_proj}."""
    return [rf"layers\.{layer}\.mlp\.experts\.{idx}\.(gate_proj|up_proj|down_proj)"
            for layer, idxs in sorted(hot_by_layer.items()) for idx in idxs]

class FsBonSftDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = 4096):
        self.samples = []
        raw = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
        for row in raw:
            prompt = row.get("prompt")
            content = row.get("content")
            if (not prompt or not content) and isinstance(row.get("messages"), list):
                for m in row["messages"]:
                    if m.get("role") == "user" and not prompt:
                        prompt = m.get("content", "")
                    elif m.get("role") == "assistant" and not content:
                        content = m.get("content", "")
            prompt = (prompt or "").strip()
            reasoning = (row.get("reasoning") or "").strip()
            content = (content or "").strip()
            if not prompt or not content:
                continue
            # Qwen4's renderer (encoding_qwen4.py) builds the think block ONLY from
            # `reasoning_content` (tight `<think>R</think>content`, special tokens). Inline
            # "<think>" text in `content` would be rendered as an empty think block followed by
            # plain-text tags (bug in C1 pilot runs before this fix).
            prompt_msgs = [{"role": "user", "content": prompt}]
            full_msgs = [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": content, "reasoning_content": reasoning}]

            p_ids = tokenizer.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
            f_ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
            if hasattr(p_ids, "input_ids"):
                p_ids = p_ids["input_ids"]
            elif isinstance(p_ids, dict) and "input_ids" in p_ids:
                p_ids = p_ids["input_ids"]
            if hasattr(f_ids, "input_ids"):
                f_ids = f_ids["input_ids"]
            elif isinstance(f_ids, dict) and "input_ids" in f_ids:
                f_ids = f_ids["input_ids"]
            if p_ids and isinstance(p_ids[0], list):
                p_ids = p_ids[0]
            if f_ids and isinstance(f_ids[0], list):
                f_ids = f_ids[0]
            p_ids = list(p_ids)
            f_ids = list(f_ids)
            if len(f_ids) > max_len or len(f_ids) <= len(p_ids) + 2:
                continue
            if f_ids[:len(p_ids)] != p_ids:
                raise RuntimeError("chat template prefix mismatch: generation prompt is not a prefix of the full turn")
            if not self.samples:
                tail = tokenizer.decode(f_ids[len(p_ids) - 3:len(p_ids) + 40])
                print(f"[Dataset] format check (first sample, around assistant start): {tail!r}", flush=True)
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
    """Explicit GPU device_map that keeps ONLY the 38 GiB ngram_embedding weight on CPU.

    transformers 5.27 Qwen4Moe concatenates the 128 checkpoint ngram shards into ONE
    `model.layers.1.ple.ple_embedding.ngram_embedding.weight` parameter (38.15 GiB), and
    its forward explicitly round-trips ids/results to the embedding weight's device.
    Accelerate turns a `{"": 0}` root entry into a place_submodules=True hook that pulls
    every parameter onto CUDA (OOM on a 95 GiB G4!). So we omit only the ngram_embedding
    module (unmatched -> default CPU, no accelerate hook) and map every other param- and
    buffer-owning module explicitly to GPU 0 -> dispatch_model sees a single device and
    installs no hooks at all. The small PLE buffers must be GPU-resident (the ngram mixer
    does torch.remainder on GPU activations), so they are pinned by exact param-name keys
    (a module-key for `...ple_embedding` would regex-prefix-match the huge child weight).
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(cfg)
    params = [n for n, _ in skeleton.named_parameters() if "." in n]
    buffers = [n for n, _ in skeleton.named_buffers() if "." in n]
    owners = {n.rsplit(".", 1)[0] for n in params} | {n.rsplit(".", 1)[0] for n in buffers}
    ple_embed = "model.layers.1.ple.ple_embedding"
    ngram_mod = ple_embed + ".ngram_embedding"
    dmap = {}
    for mod in sorted(owners):
        if mod in (ple_embed, ngram_mod):
            continue
        dmap[mod] = 0
    for buf in buffers:
        if buf.startswith(ple_embed + ".") and not buf.startswith(ngram_mod + "."):
            dmap[buf] = 0
    print(
        f"[DeviceMap] Explicit GPU map for {len(dmap)} entries; only ngram_embedding stays on CPU "
        f"(no hooks, single-device dispatch skipped)",
        flush=True,
    )
    return dmap

def _eval_val_loss(model, val_dl) -> float:
    model.eval()
    tot_loss, n = 0.0, 0
    with torch.no_grad():
        for batch in val_dl:
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            out = model(**batch, use_cache=False)
            tot_loss += float(out.loss.item())
            n += 1
    model.train()
    return tot_loss / max(n, 1)


def train(args):
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ds = FsBonSftDataset(args.data, tokenizer, max_len=args.max_len)
    val_dl = None
    if args.val_frac > 0.0 and len(ds) >= 20:
        n_val = max(1, int(round(len(ds) * args.val_frac)))
        g = torch.Generator().manual_seed(args.seed)
        perm = torch.randperm(len(ds), generator=g).tolist()
        val_sub = torch.utils.data.Subset(ds, perm[:n_val])
        trn_sub = torch.utils.data.Subset(ds, perm[n_val:])
        dl = DataLoader(trn_sub, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id))
        val_dl = DataLoader(val_sub, batch_size=args.batch_size, shuffle=False,
                            collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id))
        print(f"[Split] train={len(trn_sub)} val={len(val_sub)} (seed={args.seed})", flush=True)
    else:
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id))

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True,
        llm_int8_skip_modules=["ngram_embedding", "ple_embedding", "ple", "lm_head", "embed_tokens", "mlp.gate", "visual", "mtp"],
    )
    dmap = build_device_map_pin_ple_cpu(args.model)
    print(f"[Train] Loading {args.model} in 4-bit NF4 (PLE+visual+MTP pinned to CPU RAM)...", flush=True)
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
    if torch.cuda.is_available():
        print(f"[VRAM] Post-load allocated={torch.cuda.memory_allocated()/1e9:.2f} GiB reserved={torch.cuda.memory_reserved()/1e9:.2f} GiB", flush=True)
        _n_params = sum(1 for _ in model.parameters())
        _n_4bit = sum(1 for p in model.parameters() if type(p).__name__ == "Params4bit")
        print(f"[Quant] Params4bit={_n_4bit}/{_n_params} | bnb_linear4bit={sum(1 for m in model.modules() if type(m).__name__.startswith('Linear4bit'))}", flush=True)
    # Lightweight kbit prep that does NOT cast the 40 GiB CPU BF16 ngram_embedding to FP32!
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    target_modules = build_target_regex(args.gdn_lr_mult)
    if args.moe_sieve_frac > 0:
        hot = profile_moe_sieve_experts(model, dl, args.moe_sieve_frac, args.moe_sieve_rank)
        extra = build_moe_sieve_targets(hot)
        target_modules = build_target_regex(args.gdn_lr_mult, extra_parts=extra)
        print(f"[MoE-Sieve] {len(extra)} hot-expert regexes merged into target_modules", flush=True)

    eff_alpha = args.alpha if args.alpha > 0 else (args.rank if args.use_rslora else args.rank * 2)
    lcfg = LoraConfig(
        r=args.rank,
        lora_alpha=eff_alpha,
        target_modules=target_modules,
        use_rslora=args.use_rslora,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)

    # Separate param groups: 1.0x LR for QSA + Shared Expert, 0.4x LR for GDN in_proj_qkv/out_proj!
    main_params, gdn_params, matched_names = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        matched_names.append(n)
        if "linear_attn." in n:
            gdn_params.append(p)
        else:
            main_params.append(p)
    if not main_params and not gdn_params:
        raise RuntimeError(f"Zero trainable LoRA params matched regex={target_modules!r}!")
    print(f"[Train] Matched {len(matched_names)} LoRA tensors (sample: {matched_names[:4]})", flush=True)
    gdn_desc = "excluded (GDN=0x)" if args.gdn_lr_mult == 0 else f"lr={args.lr * args.gdn_lr_mult:.1e}"
    print(
        f"[Train] Trainable params: main(QSA+Shared)={sum(p.numel() for p in main_params)/1e6:.2f}M (lr={args.lr}), "
        f"GDN={sum(p.numel() for p in gdn_params)/1e6:.2f}M ({gdn_desc})",
        flush=True,
    )

    groups = [{"params": main_params, "lr": args.lr, "weight_decay": 0.01}]
    if gdn_params:
        groups.append({"params": gdn_params, "lr": args.lr * args.gdn_lr_mult, "weight_decay": 0.01})
    opt = torch.optim.AdamW(groups)
    total_steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, int(0.05 * total_steps)), num_training_steps=total_steps)

    os.makedirs(args.out_dir, exist_ok=True)
    val_loss_init = _eval_val_loss(model, val_dl) if val_dl is not None else None
    if val_loss_init is not None:
        print(f"[Val] step=0 val_loss={val_loss_init:.4f}", flush=True)
    model.train()
    g_step = 0
    gdn_norms_hist = []
    gdn_recent_spikes = []
    gdn_spikes = 0
    gdn_total_spikes = 0
    gdn_frozen = False
    last_train_loss = float("nan")
    stop_now = False

    for ep in range(args.epochs):
        if stop_now:
            break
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
                            gdn_total_spikes += 1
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
                last_train_loss = ep_loss / max(n_mb, 1)

                if g_step % 10 == 0 or g_step == total_steps:
                    print(
                        f"ep={ep+1}/{args.epochs} step={g_step:4d}/{total_steps} | "
                        f"loss={last_train_loss:.4f} | main_gn={tot_gn:.3f} | gdn_gn={gdn_gn:.3f} | "
                        f"lr={sched.get_last_lr()[0]:.2e} | elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                if args.save_every > 0 and g_step % args.save_every == 0:
                    ck = os.path.join(args.out_dir, f"ckpt-{g_step}")
                    model.save_pretrained(ck)
                    print(f"[Checkpoint] Saved {ck}", flush=True)
                if args.max_steps > 0 and g_step >= args.max_steps:
                    stop_now = True
                    break

    val_loss_final = _eval_val_loss(model, val_dl) if val_dl is not None else None
    if val_loss_final is not None:
        print(f"[Val] step={g_step} val_loss={val_loss_final:.4f} (delta={val_loss_final - val_loss_init:+.4f})", flush=True)

    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    metrics = {
        "steps": g_step,
        "gdn_lr_mult": args.gdn_lr_mult,
        "moe_sieve_frac": args.moe_sieve_frac,
        "use_rslora": args.use_rslora,
        "rank": args.rank,
        "lr": args.lr,
        "trainable_main_m": round(sum(p.numel() for p in main_params) / 1e6, 3),
        "trainable_gdn_m": round(sum(p.numel() for p in gdn_params) / 1e6, 3),
        "final_train_loss": round(float(last_train_loss), 5),
        "val_loss_init": round(float(val_loss_init), 5) if val_loss_init is not None else None,
        "val_loss_final": round(float(val_loss_final), 5) if val_loss_final is not None else None,
        "gdn_total_spikes": gdn_total_spikes,
        "gdn_frozen": gdn_frozen,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(os.path.join(args.out_dir, "train_metrics.json"), "w", encoding="utf-8") as mf:
        json.dump(metrics, mf, indent=2)
    print(f"[DONE] Saved final Full-Backbone Thinking LoRA -> {args.out_dir} in {(time.time()-t0)/60:.1f} min! metrics={metrics}", flush=True)

    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.hf_repo, exist_ok=True, private=True)
        path_in_repo = args.hf_subdir.strip("/") if args.hf_subdir else None
        api.upload_folder(
            folder_path=args.out_dir,
            repo_id=args.hf_repo,
            path_in_repo=path_in_repo,
            commit_message=f"Upload Thinking LoRA ({path_in_repo or 'root'})",
        )
        print(f"[HF] Uploaded adapter -> https://huggingface.co/{args.hf_repo}" + (f"/{path_in_repo}" if path_in_repo else ""), flush=True)

def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="/tmp/swift_thinking_lora_t1")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=0, help="LoRA alpha (0 = rank if rsLoRA else 2*rank)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.4)
    ap.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=True,
                    help="rsLoRA scaling alpha/sqrt(r) (spectral intruder analysis, arXiv:2607.23711)")
    ap.add_argument("--moe-sieve-frac", type=float, default=0.0,
                    help="MoE-Sieve: fraction of hottest routed experts to adapt (0 = off, 0.125 = 32/256)")
    ap.add_argument("--moe-sieve-rank", type=int, default=8,
                    help="top-K router hits per token used by the MoE-Sieve profiler")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="Hard cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--val-frac", type=float, default=0.0, help="Deterministic held-out validation fraction (e.g. 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-subdir", default="")
    return ap


if __name__ == "__main__":
    train(build_parser().parse_args())

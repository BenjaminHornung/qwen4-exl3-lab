#!/usr/bin/env python3
"""
Tier 2 OPSDC / COPD On-Policy Self-Distillation for Swift-Qwen4-35B-A3B-Uncensored-Heretic.

Student : base + Tier-1 LoRA, NO concise system prompt.
Teacher  : the same weights (same Tier-1 LoRA by default, detached) WITH an explicit
           concise-reasoning system prompt. No external model, no refusal transfer,
           no tokenizer mismatch, no English bias.
Loss     : token-level Reverse-KL(p_student || p_teacher) on STUDENT rollouts
           + small anchor NLL (keeps fluency / calibration, prevents drift).
           Optional JSD (symmetric, gradient still only through the student).

Two modes
  1. --rollouts-jsonl  (recommended, ~15-25 CU):
     Offline rollouts generated locally by Nefon or vLLM from the Tier-1 checkpoint.
     One H100 forward pass for the student and one no-grad forward for the teacher.
  2. --online-generate (~25-45 CU):
     Small-batch on-policy sampling on the H100 itself (slower, but fully closed loop).

Hard hardware rules preserved from Gate-G0 / train_thinking_lora.py:
  - 40 GiB BF16 PLE `ngram_embedding` stays pinned in CPU Host RAM (device_map CPU).
  - 4-bit NF4 base (~20 GiB VRAM), bf16 compute, lm_head/embed_tokens/mlp.gate skipped.
  - LoRA targets: QSA q/k/v/o, shared-expert gate/up/down, GDN in_proj_qkv/out_proj.
  - GDN projections get 0.4x LR + automatic grad-norm kill switch.
  - Router, 256 routed experts, GDN gates/conv1d, HC, PLE, MTP stay frozen.

Rollout JSONL schema (only prompt + response are required):
  {"id": "...", "prompt": "...", "response": "...", "system": "",
   "category": "math", "reward": 1.0, "correct": true}
"""

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

TARGET_REGEX = (
    r".*(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj)"
    r"|linear_attn\.(in_proj_qkv|out_proj))$"
)

CONCISE_SYSTEM = (
    "Be maximally concise and accurate. Use the shortest correct reasoning; skip filler. "
    "Answer simple questions directly with zero analysis. Keep the user's language "
    "(German stays German). For tool calls return only strict JSON."
)


def log(msg):
    print(msg, flush=True)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def first_present(row, names, default=None):
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return default


def normalize_rollout_row(row, idx):
    prompt = first_present(row, ("prompt", "question", "instruction", "input", "problem"))
    response = first_present(row, ("response", "completion", "output", "content", "chosen", "solution"))
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None
    prompt, response = prompt.strip(), response.strip()
    if not prompt or not response:
        return None
    return {
        "id": str(row.get("id", f"row_{idx}")),
        "prompt": prompt,
        "response": response,
        "system": str(row.get("system") or ""),
        "category": str(row.get("category") or row.get("cat") or "unknown"),
        "reward": float(row["reward"]) if "reward" in row else None,
        "correct": row.get("correct"),
    }


# --------------------------------------------------------------------------------------
# Tokenisation / batching
# --------------------------------------------------------------------------------------
def _chat_ids(tokenizer, messages, add_generation_prompt):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return list(ids)


def encode_pair(tokenizer, prompt, response, system, max_len):
    """Return (input_ids, response_start) or None. Response tokens are the suffix."""
    user = [{"role": "user", "content": prompt}]
    prefix_msgs = ([{"role": "system", "content": system}] if system else []) + user
    prefix_ids = _chat_ids(tokenizer, prefix_msgs, True)
    full_ids = _chat_ids(tokenizer, prefix_msgs + [{"role": "assistant", "content": response}], False)

    start = len(prefix_ids) if full_ids[: len(prefix_ids)] == prefix_ids else -1
    if start < 0:
        resp_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        for pos in range(len(full_ids) - len(resp_ids), -1, -1):
            if full_ids[pos:pos + len(resp_ids)] == resp_ids:
                start = pos
                break
    if start < 0 or start >= len(full_ids):
        return None
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    resp_len = len(full_ids) - start
    if resp_len < 8:
        return None
    return full_ids, start, resp_len


def encode_rollouts(rows, tokenizer, max_len, teacher_system):
    encoded = []
    for row in rows:
        student = encode_pair(tokenizer, row["prompt"], row["response"], row.get("system", ""), max_len)
        teacher = encode_pair(tokenizer, row["prompt"], row["response"], teacher_system, max_len)
        if student is None or teacher is None:
            continue
        s_ids, s_start, s_len = student
        t_ids, t_start, t_len = teacher
        s_resp, t_resp = s_ids[s_start:], t_ids[t_start:]
        n = 0
        while n < min(len(s_resp), len(t_resp)) and s_resp[n] == t_resp[n]:
            n += 1
        if n < 8:
            continue
        encoded.append({
            "id": row["id"],
            "category": row["category"],
            "s_ids": s_ids[: s_start + n],
            "s_start": s_start,
            "t_ids": t_ids[: t_start + n],
            "t_start": t_start,
            "resp_len": n,
        })
    return encoded


def collate_pairs(batch, pad_id):
    max_s = max(len(x["s_ids"]) for x in batch)
    max_t = max(len(x["t_ids"]) for x in batch)
    out = {
        "s_input_ids": [], "s_attn": [], "s_start": [], "t_input_ids": [], "t_attn": [],
        "t_start": [], "resp_len": [],
    }
    for x in batch:
        s_pad = max_s - len(x["s_ids"])
        t_pad = max_t - len(x["t_ids"])
        out["s_input_ids"].append(x["s_ids"] + [pad_id] * s_pad)
        out["s_attn"].append([1] * len(x["s_ids"]) + [0] * s_pad)
        out["t_input_ids"].append(x["t_ids"] + [pad_id] * t_pad)
        out["t_attn"].append([1] * len(x["t_ids"]) + [0] * t_pad)
        out["s_start"].append(x["s_start"])
        out["t_start"].append(x["t_start"])
        out["resp_len"].append(x["resp_len"])
    out = {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
    return out


def gather_response_logits(logits, starts, lens):
    chunks = [logits[i, st - 1: st - 1 + ln] for i, (st, ln) in enumerate(zip(starts.tolist(), lens.tolist()))]
    return torch.cat(chunks, dim=0)


def gather_response_labels(input_ids, starts, lens):
    chunks = [input_ids[i, st: st + ln] for i, (st, ln) in enumerate(zip(starts.tolist(), lens.tolist()))]
    return torch.cat(chunks, dim=0)


# --------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------
def distillation_loss(s_logits, t_logits, divergence="reverse_kl", temperature=1.0, chunk=256):
    """Token-level Reverse-KL or JSD. s_logits/t_logits are (N, vocab), already gathered."""
    if s_logits.numel() == 0:
        return s_logits.new_zeros(())
    total, count = None, 0
    for i in range(0, s_logits.shape[0], chunk):
        zs = s_logits[i:i + chunk].float() / temperature
        zt = t_logits[i:i + chunk].float() / temperature
        log_ps = F.log_softmax(zs, dim=-1)
        log_pt = F.log_softmax(zt, dim=-1)
        if divergence == "reverse_kl":
            val = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
        elif divergence == "jsd":
            ps, pt = log_ps.exp(), log_pt.exp()
            m = 0.5 * (ps + pt)
            log_m = m.log()
            val = 0.5 * ((ps * (log_ps - log_m)).sum(dim=-1) + (pt * (log_pt - log_m)).sum(dim=-1))
        else:
            raise ValueError(f"unknown divergence: {divergence}")
        # Keep the graph: accumulate the tensor, never a detached Python float.
        total = val.sum() if total is None else total + val.sum()
        count += val.numel()
    return total / max(count, 1) * (temperature ** 2)


def anchor_nll(s_logits, labels):
    return F.cross_entropy(s_logits.float(), labels.long())


def self_test_losses():
    torch.manual_seed(0)
    a = torch.randn(3, 4, 11)
    assert float(distillation_loss(a, a.clone())) < 1e-6
    b = torch.randn(3, 4, 11)
    assert float(distillation_loss(a, b)) > 1e-3
    assert abs(float(distillation_loss(a, b, "jsd")) - float(distillation_loss(b, a, "jsd"))) < 1e-4
    assert float(distillation_loss(a, a.clone(), "jsd")) < 1e-6
    labels = torch.randint(0, 11, (12,))
    logits = torch.randn(12, 11)
    nll = anchor_nll(logits, labels)
    assert abs(float(nll) - float(F.cross_entropy(logits, labels))) < 1e-5
    # Chunking must not change the mean.
    assert abs(float(distillation_loss(a, b, chunk=5)) - float(distillation_loss(a, b, chunk=256))) < 1e-5
    # The KL must stay attached to the student graph (a detached float would silently train nothing).
    g = torch.randn(2, 3, requires_grad=True)
    distillation_loss(g, torch.randn(2, 3)).backward()
    assert g.grad is not None and float(g.grad.abs().sum()) > 0


# --------------------------------------------------------------------------------------
# Model / PLE pinning
# --------------------------------------------------------------------------------------
def build_device_map_pin_ple_cpu(model_id):
    """Everything on cuda:0 EXCEPT the 40 GiB frozen PLE ngram_embedding table (CPU RAM)."""
    from transformers import AutoConfig
    from huggingface_hub import hf_hub_download

    _ = AutoConfig.from_pretrained(model_id)
    dmap = {"": 0}
    try:
        idx_p = hf_hub_download(model_id, "model.safetensors.index.json")
        weight_map = json.load(open(idx_p))["weight_map"]
        ple_prefixes = sorted({
            ".".join(k.split(".")[:-1])
            for k in weight_map
            if "ngram" in k.lower() or "per_layer_token_embd" in k.lower()
        })
        for prefix in ple_prefixes:
            dmap[prefix] = "cpu"
            dmap[prefix.replace("model.language_model.", "model.")] = "cpu"
        log(f"[DeviceMap] Pinned PLE ngram modules to CPU RAM: {ple_prefixes}")
    except Exception as exc:
        log(f"[DeviceMap] Warning: could not inspect index ({exc}); falling back to cuda:0")
    return dmap


def load_model_and_adapter(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["ngram_embedding", "lm_head", "embed_tokens", "mlp.gate"],
    )
    dmap = build_device_map_pin_ple_cpu(args.model)
    log(f"[Model] Loading {args.model} in 4-bit NF4 (PLE pinned to CPU RAM)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map=dmap,
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if hasattr(model, "config"):
        model.config.use_cache = False

    if args.tier1_adapter:
        log(f"[LoRA] Resuming Tier-1 adapter: {args.tier1_adapter}")
        model = PeftModel.from_pretrained(model, args.tier1_adapter, is_trainable=True)
    else:
        lcfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank * 2,
            target_modules=TARGET_REGEX,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
    return model, tokenizer


def param_groups(model, lr, gdn_lr_mult):
    main_params, gdn_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (gdn_params if "linear_attn." in name else main_params).append(param)
    return main_params, gdn_params


# --------------------------------------------------------------------------------------
# Online rollout generation
# --------------------------------------------------------------------------------------
def load_prompts(args):
    prompts = [{"id": f"text_{i}", "prompt": p, "category": "text"} for i, p in enumerate(args.prompt_text)]
    if args.prompts_jsonl:
        for i, row in enumerate(read_jsonl(args.prompts_jsonl)):
            prompt = first_present(row, ("prompt", "question", "instruction", "input", "problem"))
            if isinstance(prompt, str) and prompt.strip():
                prompts.append({
                    "id": str(row.get("id", f"prompt_{i}")),
                    "prompt": prompt.strip(),
                    "category": str(row.get("category") or row.get("cat") or "unknown"),
                })
    return prompts


@torch.no_grad()
def generate_online_rollouts(model, tokenizer, prompts, args):
    model.eval()
    rows = []
    for i, item in enumerate(prompts):
        msgs = [{"role": "user", "content": item["prompt"]}]
        enc = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda:0")
        out = model.generate(
            input_ids=enc,
            attention_mask=torch.ones_like(enc),
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.sample_temperature,
            top_p=0.95,
            num_return_sequences=args.rollouts_per_prompt,
            pad_token_id=tokenizer.pad_token_id,
        )
        for j, seq in enumerate(out):
            response = tokenizer.decode(seq[enc.shape[1]:], skip_special_tokens=True).strip()
            if response:
                rows.append({
                    "id": f"{item['id']}_r{j}", "prompt": item["prompt"], "response": response,
                    "category": item["category"],
                })
        if (i + 1) % 10 == 0:
            log(f"[Online] generated {len(rows)} rollouts from {i + 1}/{len(prompts)} prompts")
    model.train()
    return rows


# --------------------------------------------------------------------------------------
# Train
# --------------------------------------------------------------------------------------
def train(args):
    from transformers import get_cosine_schedule_with_warmup
    from torch.utils.data import DataLoader

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, tokenizer = load_model_and_adapter(args)
    model.train()
    model.gradient_checkpointing_enable()

    if args.online_generate:
        prompts = load_prompts(args)
        if not prompts:
            raise SystemExit("--online-generate needs --prompt-text or --prompts-jsonl")
        log(f"[Online] Generating on-policy rollouts for {len(prompts)} prompts...")
        rows = generate_online_rollouts(model, tokenizer, prompts, args)
    else:
        if not args.rollouts_jsonl:
            raise SystemExit("provide --rollouts-jsonl or --online-generate")
        raw = read_jsonl(args.rollouts_jsonl)
        rows = [r for r in (normalize_rollout_row(x, i) for i, x in enumerate(raw)) if r]
        log(f"[Offline] Loaded {len(rows)} rollouts from {args.rollouts_jsonl}")

    encoded = encode_rollouts(rows, tokenizer, args.max_len, args.teacher_system)
    if not encoded:
        raise SystemExit("no usable rollouts after tokenisation/alignment")
    log(f"[Data] {len(encoded)} aligned student/teacher pairs "
        f"(avg response tokens {sum(x['resp_len'] for x in encoded) / len(encoded):.1f})")

    dl = DataLoader(
        encoded, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda b: collate_pairs(b, tokenizer.pad_token_id),
    )

    main_params, gdn_params = param_groups(model, args.lr, args.gdn_lr_mult)
    log(f"[Train] main(QSA+Shared)={sum(p.numel() for p in main_params) / 1e6:.2f}M lr={args.lr} | "
        f"GDN={sum(p.numel() for p in gdn_params) / 1e6:.2f}M lr={args.lr * args.gdn_lr_mult:.1e}")
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": gdn_params, "lr": args.lr * args.gdn_lr_mult, "weight_decay": 0.01},
    ])
    total_steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(5, int(0.05 * total_steps)), num_training_steps=total_steps
    )

    os.makedirs(args.out_dir, exist_ok=True)
    history = []
    g_step = 0
    cum_tokens = 0
    gdn_norms, gdn_spikes, gdn_frozen = [], 0, False
    sums = {"loss": 0.0, "kl": 0.0, "nll": 0.0, "tokens": 0, "steps": 0}
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    stop = False

    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(dl):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            s_logits = gather_response_logits(
                model(input_ids=batch["s_input_ids"], attention_mask=batch["s_attn"], use_cache=False).logits,
                batch["s_start"], batch["resp_len"],
            )
            labels = gather_response_labels(batch["s_input_ids"], batch["s_start"], batch["resp_len"])

            with torch.no_grad():
                if args.teacher_mode == "base" and hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        t_out = model(input_ids=batch["t_input_ids"], attention_mask=batch["t_attn"], use_cache=False)
                else:
                    t_out = model(input_ids=batch["t_input_ids"], attention_mask=batch["t_attn"], use_cache=False)
            t_logits = gather_response_logits(t_out.logits, batch["t_start"], batch["resp_len"])
            del t_out

            kl = distillation_loss(s_logits, t_logits, args.divergence, args.kd_temperature)
            nll = anchor_nll(s_logits, labels)
            loss = kl + args.anchor_nll_weight * nll
            (loss / args.grad_accum).backward()
            del s_logits, t_logits, labels

            sums["loss"] += float(loss); sums["kl"] += float(kl); sums["nll"] += float(nll)
            sums["tokens"] += int(batch["resp_len"].sum()); sums["steps"] += 1

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(dl):
                gdn_gn = tot_gn = 0.0
                if not gdn_frozen and gdn_params:
                    gdn_gn = float(torch.nn.utils.clip_grad_norm_(gdn_params, 1.0))
                    if len(gdn_norms) >= 10:
                        med = sorted(gdn_norms)[len(gdn_norms) // 2]
                        if gdn_gn > 5.0 * max(med, 1e-4):
                            gdn_spikes += 1
                            log(f"[WARN] GDN grad-norm spike #{gdn_spikes}: {gdn_gn:.3f} vs median {med:.3f}")
                            if gdn_spikes >= 2:
                                log("[KILL-SWITCH] Freezing GDN LoRA params.")
                                for p in gdn_params:
                                    p.requires_grad_(False)
                                    p.grad = None
                                gdn_frozen = True
                        else:
                            gdn_spikes = 0
                    gdn_norms.append(gdn_gn)
                tot_gn = float(torch.nn.utils.clip_grad_norm_(main_params, 1.0))
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                g_step += 1

                cum_tokens += sums["tokens"]
                rec = {
                    "step": g_step, "epoch": epoch + 1,
                    "loss": sums["loss"] / max(sums["steps"], 1),
                    "kl": sums["kl"] / max(sums["steps"], 1),
                    "nll": sums["nll"] / max(sums["steps"], 1),
                    "resp_tokens": cum_tokens,
                    "main_gn": tot_gn, "gdn_gn": gdn_gn,
                    "lr": sched.get_last_lr()[0],
                    "elapsed_min": (time.time() - t0) / 60,
                }
                history.append(rec)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                sums = {"loss": 0.0, "kl": 0.0, "nll": 0.0, "tokens": 0, "steps": 0}

                if g_step % args.log_every == 0 or g_step == total_steps:
                    log(f"ep={epoch + 1}/{args.epochs} step={g_step:4d}/{total_steps} | "
                        f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} nll={rec['nll']:.4f} | "
                        f"main_gn={tot_gn:.3f} gdn_gn={gdn_gn:.3f} | lr={rec['lr']:.2e} | "
                        f"elapsed={rec['elapsed_min']:.1f}m")
                if args.save_every > 0 and g_step % args.save_every == 0:
                    ck = os.path.join(args.out_dir, f"ckpt-{g_step}")
                    model.save_pretrained(ck)
                    log(f"[Checkpoint] Saved {ck}")
                if args.max_steps and g_step >= args.max_steps:
                    stop = True
                    break
        if stop:
            break

    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    summary = {
        "steps": g_step,
        "epochs": args.epochs,
        "elapsed_min": (time.time() - t0) / 60,
        "gdn_frozen": gdn_frozen,
        "avg_loss": sum(h["loss"] for h in history) / max(len(history), 1),
        "avg_kl": sum(h["kl"] for h in history) / max(len(history), 1),
        "avg_nll": sum(h["nll"] for h in history) / max(len(history), 1),
        "total_resp_tokens": cum_tokens,
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": summary, "history": history}, f, indent=2)
    log(f"[DONE] Saved Tier-2 OPSDC adapter -> {args.out_dir} in {summary['elapsed_min']:.1f} min")
    log(f"[Metrics] {json.dumps(summary)}")


# --------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------
def dry_run(args):
    log("=== Tier-2 OPSDC DRY RUN (CPU, no model download) ===")
    self_test_losses()
    log("[Self-test] Reverse-KL zero at identity, positive otherwise; JSD symmetric; chunking invariant: OK")
    if args.rollouts_jsonl:
        raw = read_jsonl(args.rollouts_jsonl)
        rows = [r for r in (normalize_rollout_row(x, i) for i, x in enumerate(raw)) if r]
        cats = {}
        for row in rows:
            cats[row["category"]] = cats.get(row["category"], 0) + 1
        est_tokens = sum(len(row["response"].split()) for row in rows)
        log(f"[Rollouts] {len(rows)}/{len(raw)} usable rows | categories={cats} | ~{est_tokens} whitespace tokens")
    else:
        log("[Rollouts] none supplied (dry-run only checks CLI/loss logic)")
    log(f"[Plan] mode={'online-generate' if args.online_generate else 'offline-rollouts'} "
        f"divergence={args.divergence} kd_T={args.kd_temperature} anchor_nll={args.anchor_nll_weight} "
        f"rank={args.rank} lr={args.lr} gdn_lr_mult={args.gdn_lr_mult}")
    log(f"[Budget] offline ~15-25 CU | online ~25-45 CU (H100 80GB; PLE 40 GiB stays on CPU, "
        f"expected VRAM ~52-65 GiB)")
    log("DRY-RUN OK")


def main():
    ap = argparse.ArgumentParser(description="Tier 2 OPSDC reverse-KL/JSD self-distillation (Qwen4-35B-A3B).")
    ap.add_argument("--model", default="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
    ap.add_argument("--tier1-adapter", default="", help="Tier-1 LoRA adapter to resume from")
    ap.add_argument("--rollouts-jsonl", default="", help="offline on-policy rollouts (prompt/response)")
    ap.add_argument("--prompts-jsonl", default="", help="prompt-only JSONL for --online-generate")
    ap.add_argument("--prompt-text", action="append", default=[], help="inline prompt for --online-generate")
    ap.add_argument("--online-generate", action="store_true", help="sample rollouts on the H100 instead of JSONL")
    ap.add_argument("--out-dir", default="/tmp/opsdc_tier2")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--rollouts-per-prompt", type=int, default=2)
    ap.add_argument("--sample-temperature", type=float, default=0.7)
    ap.add_argument("--kd-temperature", type=float, default=1.0)
    ap.add_argument("--divergence", choices=["reverse_kl", "jsd"], default="reverse_kl")
    ap.add_argument("--anchor-nll-weight", type=float, default=0.05)
    ap.add_argument("--teacher-system", default=CONCISE_SYSTEM)
    ap.add_argument("--teacher-mode", choices=["same", "base"], default="same",
                    help="same = Tier-1 LoRA + concise prompt (detached); base = adapter disabled")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.online_generate and args.rollouts_jsonl:
        ap.error("choose either --rollouts-jsonl or --online-generate")
    if args.dry_run:
        dry_run(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

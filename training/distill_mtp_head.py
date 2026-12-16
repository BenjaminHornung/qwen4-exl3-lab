#!/usr/bin/env python3
"""
Lightweight MTP-only KL distillation fallback for Qwen4-35B-A3B (~1-3 CU on Colab).

Run ONLY if ``eval/check_mtp_drift_bf16.py`` triggers (MTP top-1 agreement drop > 5%
after merging / quantization).

What it does
------------
* Teacher = merged BF16 model (loaded 4-bit NF4, PLE pinned to CPU RAM). Its MTP
  next-token distribution is cached once as top-k ids + log-probs.
* Student = base model (4-bit NF4, PLE pinned) with the ENTIRE 40L trunk,
  ``embed_tokens`` and ``lm_head`` frozen. Only parameters whose name contains
  ``mtp`` are trained.
* Loss = top-k KL(teacher || student) on MTP logits (exact remainder-mass term),
  optionally + CE on the teacher argmax.
* Saves only the MTP parameters to ``--out-dir``.

Traces: pass the same held-out JSONL used by the drift check (formatted with the
Qwen4 chat template), or add freshly sampled traces with ``--generate N``.

Usage
-----
    python training/distill_mtp_head.py \
        --teacher-model /path/to/merged_bf16 --student-model /path/to/base_bf16 \
        --traces-jsonl training/tier1_fsbon_dataset.jsonl --num-traces 200 \
        --out-dir /tmp/mtp_distilled
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from eval.check_mtp_drift_bf16 import (  # noqa: E402
    build_device_map_pin_ple_cpu,
    encode_traces,
    load_traces,
    mtp_logits,
)


# ---------------------------------------------------------------------------
def mtp_module_names(model_dir: str) -> list[str]:
    """Module names containing 'mtp' (kept out of 4-bit so they stay trainable in bf16)."""
    names = set()
    try:
        idx_p = os.path.join(model_dir, "model.safetensors.index.json")
        wm = json.load(open(idx_p))["weight_map"]
        for k in wm:
            if "mtp" in k.lower() and k.endswith(".weight"):
                mod = k[: -len(".weight")]
                names.add(mod)
                for pref in ("model.language_model.", "model."):
                    if mod.startswith(pref):
                        names.add(mod[len(pref):])
    except Exception as e:  # noqa: BLE001
        print(f" !! Could not read MTP module names from index ({e})", flush=True)
    return sorted(names)


def load_4bit(model_dir: str):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=mtp_module_names(model_dir),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=bnb,
        device_map=build_device_map_pin_ple_cpu(model_dir),
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Teacher cache
# ---------------------------------------------------------------------------
def cache_teacher(teacher, seqs: list[list[int]], topk: int, path: str, dev) -> list[dict]:
    out = []
    with torch.no_grad():
        for i, ids in enumerate(seqs):
            x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            res = teacher(input_ids=x, use_cache=False, output_hidden_states=True)
            logits = mtp_logits(teacher, res.hidden_states[-1], x)
            lp = torch.log_softmax(logits.float(), dim=-1)
            k = min(topk, lp.shape[-1])
            t_logp, t_ids = torch.topk(lp, k, dim=-1)
            out.append({
                "input_ids": torch.tensor(ids, dtype=torch.int32),
                "top_ids": t_ids.to(torch.int32).cpu(),
                "top_logp": t_logp.to(torch.float16).cpu(),
            })
            if (i + 1) % 25 == 0:
                print(f"  [teacher] {i + 1}/{len(seqs)}", flush=True)
    torch.save(out, path)
    print(f"Teacher cache -> {path} ({len(out)} traces)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def topk_kl(student_logits: torch.Tensor, top_ids: torch.Tensor, top_logp: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) using the teacher's top-k and the exact remainder mass."""
    s = student_logits.float()
    logZ = torch.logsumexp(s, dim=-1, keepdim=True)
    s_top = torch.gather(s, -1, top_ids)
    logp_top = s_top - logZ
    p = top_logp.exp()
    kl_top = (p * (top_logp - logp_top)).sum(dim=-1)
    rem = (1.0 - p.sum(dim=-1)).clamp_min(1e-9)
    sum_top = logp_top.exp().sum(dim=-1)
    logp_rem = torch.log1p(-sum_top.clamp(max=1.0 - 1e-7))
    kl_rem = rem * (rem.log() - logp_rem)
    return (kl_top + kl_rem).mean()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-model", required=True, help="merged BF16 model (the target)")
    ap.add_argument("--student-model", required=True, help="base model whose MTP is distilled")
    ap.add_argument("--traces-jsonl", default=os.path.join(REPO_ROOT, "training", "tier1_fsbon_dataset.jsonl"))
    ap.add_argument("--num-traces", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--cache-dir", default="/tmp/mtp_teacher_cache")
    ap.add_argument("--out-dir", default="/tmp/mtp_distilled")
    ap.add_argument("--generate", type=int, default=0, help="extra self-generated traces to sample from the teacher")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    rows = load_traces(args.traces_jsonl, args.num_traces, args.offset)
    seqs = encode_traces(tok, rows, args.max_len)
    if not seqs:
        raise SystemExit("no usable traces")

    # ---- teacher pass (cached) -------------------------------------------
    cache_path = os.path.join(args.cache_dir, f"teacher_top{args.topk}_{len(seqs)}.pt")
    if os.path.exists(cache_path):
        cache = torch.load(cache_path, weights_only=False)
        print(f"Reusing teacher cache {cache_path}", flush=True)
    else:
        print("Loading teacher (merged, 4-bit NF4, PLE pinned to CPU RAM)...", flush=True)
        teacher = load_4bit(args.teacher_model)
        if args.generate:
            print(f"Sampling {args.generate} self-generated traces from the teacher...", flush=True)
            with torch.no_grad():
                for i in range(args.generate):
                    seed_ids = torch.tensor(seqs[i % len(seqs)], dtype=torch.long, device=device).unsqueeze(0)
                    gen = teacher.generate(seed_ids, max_new_tokens=min(256, args.max_len), do_sample=True,
                                           temperature=0.8, top_p=0.95, pad_token_id=tok.eos_token_id)
                    seqs.append(gen[0].tolist()[: args.max_len])
        cache = cache_teacher(teacher, seqs, args.topk, cache_path, device)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

    # ---- student ----------------------------------------------------------
    print("Loading student (base, 4-bit NF4, MTP kept in bf16)...", flush=True)
    student = load_4bit(args.student_model)
    mtp_params = []
    for name, p in student.named_parameters():
        trainable = "mtp" in name.lower()
        p.requires_grad_(trainable)
        if trainable:
            mtp_params.append((name, p))
    if not mtp_params:
        raise SystemExit("no MTP parameters found in the student model")
    n_train = sum(p.numel() for _, p in mtp_params)
    print(f"MTP trainable params: {n_train / 1e6:.2f} M in {len(mtp_params)} tensors", flush=True)
    print(f"Frozen: entire trunk + embed_tokens + lm_head", flush=True)

    opt = torch.optim.AdamW([p for _, p in mtp_params], lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(cache) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))

    student.train()
    g_step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        run_loss, n_mb = 0.0, 0
        for i, rec in enumerate(cache):
            ids = rec["input_ids"].long().to(device).unsqueeze(0)
            top_ids = rec["top_ids"].long().to(device)
            top_logp = rec["top_logp"].float().to(device)
            with torch.no_grad():
                res = student(input_ids=ids, use_cache=False, output_hidden_states=True)
                hidden = res.hidden_states[-1].detach()
            logits = mtp_logits(student, hidden, ids)
            loss = topk_kl(logits, top_ids, top_logp)
            if args.ce_weight > 0:
                loss = loss + args.ce_weight * torch.nn.functional.cross_entropy(logits, top_ids[:, 0])
            (loss / args.grad_accum).backward()
            run_loss += loss.item()
            n_mb += 1
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(cache):
                torch.nn.utils.clip_grad_norm_([p for _, p in mtp_params], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                g_step += 1
                if g_step % 10 == 0 or g_step == total_steps:
                    print(f"ep={ep + 1}/{args.epochs} step={g_step}/{total_steps} "
                          f"loss={run_loss / n_mb:.4f} lr={sched.get_last_lr()[0]:.2e} "
                          f"elapsed={(time.time() - t0) / 60:.1f}m", flush=True)
                run_loss, n_mb = 0.0, 0

    sd = {k: v.detach().cpu() for k, v in student.named_parameters() if "mtp" in k.lower()}
    out_path = os.path.join(args.out_dir, "mtp_distilled.safetensors")
    from safetensors.torch import save_file
    save_file(sd, out_path, metadata={"format": "pt", "kind": "mtp_only_distill"})
    json.dump({"base": args.student_model, "teacher": args.teacher_model, "traces": len(cache),
               "epochs": args.epochs, "lr": args.lr, "topk": args.topk, "out": out_path},
              open(os.path.join(args.out_dir, "mtp_distill_config.json"), "w"), indent=2)
    print(f"[DONE] MTP-only distillation saved -> {out_path} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

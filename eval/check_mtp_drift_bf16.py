#!/usr/bin/env python3
"""
Fast BF16 MTP drift check for Qwen4-35B-A3B (Colab H100/A100, ~0.5-1 CU).

Teacher-forces 200 held-out traces through two BF16 checkpoints and compares the
MTP head's top-1 next-token prediction:

    Base BF16 (pre-quant / pre-merge)   vs   Merged BF16 (post-training merge)

The ~40 GiB PLE ``ngram_embedding`` table stays pinned in CPU Host RAM exactly
like ``train_thinking_lora.py`` (``device_map`` CPU override), so a single 35B
BF16 model fits on one 80 GB GPU.

A relative top-1 agreement drop > 5% is a FAIL and triggers the MTP-only
distillation fallback (``training/distill_mtp_head.py``).

Because two BF16 models do not fit at once, Base top-1 predictions are computed
first, cached to ``--base-top1-cache`` (small int16 tensor), then Base is freed
and Merged is loaded.

Usage
-----
    python eval/check_mtp_drift_bf16.py \
        --base-model /path/to/base_bf16 --merged-model /path/to/merged_bf16 \
        --traces-jsonl training/tier1_fsbon_dataset.jsonl --num-traces 200
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)


# ---------------------------------------------------------------------------
# PLE pinning (same rule as train_thinking_lora.py)
# ---------------------------------------------------------------------------
def build_device_map_pin_ple_cpu(model_id: str) -> dict:
    """Everything on cuda:0 EXCEPT the frozen PLE ngram_embedding table (CPU Host RAM)."""
    from huggingface_hub import hf_hub_download
    dmap = {"": 0}
    try:
        idx_p = hf_hub_download(model_id, "model.safetensors.index.json")
        wm = json.load(open(idx_p))["weight_map"]
        prefixes = sorted({".".join(k.split(".")[:-1]) for k in wm
                           if "ngram" in k.lower() or "per_layer_token_embd" in k.lower()})
        for p in prefixes:
            dmap[p] = "cpu"
            dmap[p.replace("model.language_model.", "model.")] = "cpu"
        print(f"[DeviceMap] Pinned PLE ngram modules to CPU RAM: {prefixes}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[DeviceMap] Warning: could not inspect index ({e}); PLE stays on GPU", flush=True)
    return dmap


def load_bf16(model_dir: str):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map=build_device_map_pin_ple_cpu(model_dir),
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    return model


# ---------------------------------------------------------------------------
# MTP discovery + flexible forward
# ---------------------------------------------------------------------------
def find_mtp(model):
    hits = [(n, m) for n, m in model.named_modules() if "mtp" in n.lower()]
    if not hits:
        return None, None
    for n, m in reversed(hits):
        if not any("mtp" in cn.lower() for cn, _ in m.named_children()):
            return n, m
    return hits[-1]


def mtp_logits(model, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Best-effort MTP forward across Qwen4-ish signatures; returns [rows, vocab]."""
    name, mtp = find_mtp(model)
    if mtp is None:
        raise RuntimeError("No MTP module found (name containing 'mtp'); cannot check MTP drift")
    h = hidden.reshape(-1, hidden.shape[-1])
    ids = input_ids.reshape(-1)
    out = None
    attempts = [
        lambda: mtp(h, ids),
        lambda: mtp(hidden_states=h, input_ids=ids),
        lambda: mtp(h, ids, None),
        lambda: mtp(h),
        lambda: mtp[0](h, ids),
    ]
    last = None
    for fn in attempts:
        try:
            cand = fn()
            out = cand[0] if isinstance(cand, (tuple, list)) else cand
            break
        except TypeError as e:
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
            break
    if out is None:
        raise RuntimeError(f"MTP forward failed for module {name}: {last}")
    if out.dim() == 3:
        out = out.reshape(-1, out.shape[-1])
    vocab = out.shape[-1]
    if vocab != getattr(model.config, "vocab_size", vocab):
        lm = model.get_output_embeddings()
        if lm is None:
            raise RuntimeError("MTP output is hidden-size but no lm_head was found")
        out = lm(out)
    return out.float()


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------
def load_traces(path: str, num: int, offset: int) -> list[dict]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = rows[offset:offset + num]
    if len(rows) < num:
        print(f" !! Only {len(rows)} traces available (requested {num})", flush=True)
    return rows


def encode_traces(tokenizer, rows: list[dict], max_len: int) -> list[list[int]]:
    try:
        from exl3_v5.build_nariq_cal import fsbon_messages
    except Exception:  # noqa: BLE001
        def fsbon_messages(row):
            return [{"role": "user", "content": row.get("prompt") or ""}], None
    out = []
    for row in rows:
        msgs, tools = fsbon_messages(row)
        try:
            ids = tokenizer.apply_chat_template(msgs, tools=tools, tokenize=True,
                                               add_generation_prompt=False, return_dict=False)
        except Exception:  # noqa: BLE001
            ids = tokenizer.encode(row.get("prompt") or "", add_special_tokens=True)
        ids = list(ids)[:max_len]
        if len(ids) >= 4:
            out.append(ids)
    return out


# ---------------------------------------------------------------------------
def collect_mtp_top1(model, seqs: list[list[int]], tag: str) -> list[torch.Tensor]:
    """Teacher-forced MTP top-1 per position (position t predicts token t+1)."""
    out = []
    dev = next(model.parameters()).device
    with torch.no_grad():
        for i, ids in enumerate(seqs):
            x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            res = model(input_ids=x, use_cache=False, output_hidden_states=True)
            hidden = res.hidden_states[-1]
            logits = mtp_logits(model, hidden, x)
            out.append(logits.argmax(dim=-1).short().cpu())
            if (i + 1) % 25 == 0:
                print(f"  [{tag}] {i + 1}/{len(seqs)} traces", flush=True)
    return out


def agreement(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    num = den = 0
    for x, y in zip(a, b):
        n = min(x.numel(), y.numel())
        if n == 0:
            continue
        num += int((x[:n] == y[:n]).sum())
        den += n
    return num / max(den, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--merged-model", required=True)
    ap.add_argument("--traces-jsonl", default=os.path.join(REPO_ROOT, "training", "tier1_fsbon_dataset.jsonl"))
    ap.add_argument("--num-traces", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-agreement-drop", type=float, default=0.05, help="relative top-1 agreement drop that fails")
    ap.add_argument("--base-top1-cache", default=os.path.join(REPO_ROOT, "eval", "mtp_base_top1.pt"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "eval", "mtp_drift_report.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    rows = load_traces(args.traces_jsonl, args.num_traces, args.offset)
    seqs = encode_traces(tok, rows, args.max_len)
    if not seqs:
        raise SystemExit("no usable traces")
    print(f"== MTP drift: {len(seqs)} traces, max_len={args.max_len} ==", flush=True)

    if os.path.exists(args.base_top1_cache):
        base_top1 = torch.load(args.base_top1_cache, weights_only=False)
        print(f"Reusing Base top-1 cache {args.base_top1_cache}", flush=True)
    else:
        print("Loading Base BF16 (PLE pinned to CPU RAM)...", flush=True)
        base = load_bf16(args.base_model)
        base_top1 = collect_mtp_top1(base, seqs, "base")
        del base
        gc.collect()
        torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(os.path.abspath(args.base_top1_cache)), exist_ok=True)
        torch.save(base_top1, args.base_top1_cache)

    print("Loading Merged BF16 (PLE pinned to CPU RAM)...", flush=True)
    merged = load_bf16(args.merged_model)
    merged_top1 = collect_mtp_top1(merged, seqs, "merged")
    del merged
    gc.collect()
    torch.cuda.empty_cache()

    agree = agreement(base_top1, merged_top1)
    drop = 1.0 - agree  # agreement is already relative to the base predictions
    triggered = drop > args.max_agreement_drop
    report = {
        "num_traces": len(seqs),
        "top1_agreement": agree,
        "relative_drop": drop,
        "max_agreement_drop": args.max_agreement_drop,
        "triggered": triggered,
        "action": "run training/distill_mtp_head.py" if triggered else "none",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(report, open(args.out, "w", encoding="utf-8"), indent=2)
    print(f"\nMTP top-1 agreement: {agree:.4f} (relative drop {drop:.2%}, limit {args.max_agreement_drop:.2%})", flush=True)
    if triggered:
        print("MTP DRIFT GATE: FAIL -> run training/distill_mtp_head.py", flush=True)
        return 1
    print("MTP DRIFT GATE: PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

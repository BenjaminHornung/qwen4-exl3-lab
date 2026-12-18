#!/usr/bin/env python3
"""Qwen4 v3 Zone-2-Only Clarity-CPO (Contrastive Preference Optimization) Trainer.

Principle: "Datenlehrer JA, Logitlehrer NEIN" + Strict Zone-2 Masking:
  - Reference-free CPO loss on ONLY the visible Zone-2 answer tokens (strictly AFTER `</think>`):
      L_CPO = -log sigmoid(beta * (avg_logp_chosen_z2 - avg_logp_rejected_z2))
              + nll_weight * (-avg_logp_chosen_z2)
  - Every prompt token AND every Zone-1 `<think>...</think>` token (index <= pos_close)
    is masked to `-100` -> ZERO direct gradient on `<think>` shorthand compression!
  - LoRA target defaults: `r=32`, `alpha=32` (`use_rslora=True`), `gdn_lr_mult=0.0`
    (0x GDN LoRA, QSA + Shared-Expert only, matching verified Qwen4 stability).
  - Memory-efficient sequential chunked hidden-state CPO backward (`cpo_step_backward`):
    never holds `chosen` and `rejected` backbone activation graphs simultaneously;
    replays exact RNG state between detached rejected pass and grad rejected pass.

Supports `--dry-run` on CPU with a tiny toy LM verifying Zone-2 masking, exact gradient
parity vs naive full-logits autograd, and CPO loss decrease.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.build_v3_clarity_dataset import build_synthetic_dry_run_rows, filter_clarity_pair  # noqa: E402
from training.qwen4_train_common import (  # noqa: E402
    MODEL_ID,
    build_target_regex,
    load_qwen4_nf4,
    load_tokenizer,
    log,
    resolve_adapter,
)

THINK_CLOSE_STR = "</think>"

# ADPO (arXiv:2609.32445): high-frequency stopwords & punctuation whose sequence-reward
# contribution dilutes Zone-2 style learning unless downweighted.
ADPO_STOPWORD_STRINGS: tuple[str, ...] = (
    "the", "of", "and", "to", "a", "in", "is", "that", "for", "it", "on", "with", "as", "are",
    "der", "die", "das", "und", "zu", "in", "ist", "ein", "eine", "von", "mit", "auf", "für", "den",
    ".", ",", ":", ";", "\n", "\n\n",
)


def resolve_stopword_token_ids(tokenizer: Any) -> set[int]:
    """Collect single-token IDs for top EN+DE stopwords & punctuation (both bare and leading-space)."""
    ids: set[int] = set()
    for s in ADPO_STOPWORD_STRINGS:
        for variant in (s, " " + s):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(int(toks[0]))
    return ids


# ---------------------------------------------------------------------------
# Zone-2 Token-ID Boundary Resolution & Strict Label Masking
# ---------------------------------------------------------------------------
def resolve_think_close_token_id(tokenizer: Any) -> int | None:
    """Resolve `</think>` single token ID from tokenizer if present."""
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(THINK_CLOSE_STR)
        unk = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk:
            return tid
    ids = tokenizer.encode(THINK_CLOSE_STR, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])
    return None


def find_think_close_pos(
    response_ids: list[int],
    think_close_id: int | None,
    close_subseq: list[int] | None = None,
) -> int:
    """Return index of the final token of the FIRST `</think>` inside `response_ids`, or -1."""
    if think_close_id is not None:
        for i, tid in enumerate(response_ids):
            if tid == think_close_id:
                return i
    if close_subseq:
        m = len(close_subseq)
        for i in range(len(response_ids) - m + 1):
            if response_ids[i : i + m] == close_subseq:
                return i + m - 1
    return -1


def build_zone2_only_pair_tensors(
    prompt_ids: list[int],
    chosen_resp_ids: list[int],
    rejected_resp_ids: list[int],
    *,
    think_close_id: int | None,
    close_subseq: list[int] | None = None,
    max_seq_len: int = 2048,
    allow_no_think: bool = False,
    first_answer_tokens: int = 2,
    first_answer_weight: float = 2.0,
    stopword_ids: set[int] | None = None,
    stopword_weight: float = 0.25,
) -> dict[str, Any] | None:
    """Build Zone-2-only CPO tensors with OTPO/TI-DPO first-answer upweighting & ADPO stopword downweighting."""
    sw = stopword_ids or set()

    def _encode_one(resp_ids: list[int]) -> tuple[list[int], list[int], list[float], int] | None:
        pos_close = find_think_close_pos(resp_ids, think_close_id, close_subseq)
        if pos_close < 0:
            if not allow_no_think:
                return None
            zone2_start_in_resp = 0
        else:
            zone2_start_in_resp = pos_close + 1

        full_ids = (prompt_ids + resp_ids)[:max_seq_len]
        p_len = len(prompt_ids)
        z2_abs_start = p_len + zone2_start_in_resp
        if z2_abs_start >= len(full_ids):
            return None

        labels = [-100] * len(full_ids)
        weights = [0.0] * len(full_ids)
        active = 0
        for offset, idx in enumerate(range(z2_abs_start, len(full_ids))):
            tid = full_ids[idx]
            labels[idx] = tid
            if offset < first_answer_tokens:
                w = float(first_answer_weight)
            elif tid in sw:
                w = float(stopword_weight)
            else:
                w = 1.0
            weights[idx] = w
            active += 1
        if active < 2:
            return None
        return full_ids, labels, weights, active

    c_enc = _encode_one(chosen_resp_ids)
    r_enc = _encode_one(rejected_resp_ids)
    if c_enc is None or r_enc is None:
        return None
    return {
        "chosen_ids": c_enc[0],
        "chosen_labels": c_enc[1],
        "chosen_weights": c_enc[2],
        "chosen_z2_tokens": c_enc[3],
        "rejected_ids": r_enc[0],
        "rejected_labels": r_enc[1],
        "rejected_weights": r_enc[2],
        "rejected_z2_tokens": r_enc[3],
    }


# ---------------------------------------------------------------------------
# Memory-Efficient Sequential Chunked Hidden-State CPO Backward
# ---------------------------------------------------------------------------
def _extract_hidden_and_lm_head(model: nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, nn.Module]:
    """Return last hidden states `[B, T, H]` and frozen `lm_head` without materializing `[B, T, V]`."""
    base = model
    if hasattr(base, "get_base_model"):
        base = base.get_base_model()
    lm_head = (
        getattr(base, "lm_head", None)
        or (base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None)
        or getattr(model, "lm_head", None)
    )
    inner = getattr(base, "model", None) or getattr(model, "model", None)
    if lm_head is not None and inner is not None:
        # Handle both CausalLM (`model`) and Qwen4 VLM (`model.language_model`)
        lm_inner = getattr(inner, "language_model", None) or inner
        out = lm_inner(input_ids=input_ids, use_cache=False, return_dict=True)
        return out.last_hidden_state, lm_head
    raise RuntimeError("Model does not expose `.model` + `.lm_head` for chunked CPO backward")


def chunked_avg_logp(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    *,
    weights: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, int]:
    """Exact detached weighted mean log-prob over active (label != -100) shifted positions."""
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_y = labels[:, 1:].reshape(-1)
    mask = shift_y != -100
    n_active = int(mask.sum().item())
    if n_active == 0:
        return hidden.new_zeros((), dtype=torch.float32), 0

    active_h = shift_h[mask]
    active_y = shift_y[mask]
    if weights is not None:
        active_w = weights[:, 1:].reshape(-1)[mask].float()
    else:
        active_w = torch.ones(n_active, dtype=torch.float32, device=hidden.device)
    denom = float(active_w.sum().item())
    if denom <= 0.0:
        return hidden.new_zeros((), dtype=torch.float32), 0

    total_lp = hidden.new_zeros((), dtype=torch.float32)
    with torch.no_grad():
        for s in range(0, n_active, chunk_size):
            e = min(s + chunk_size, n_active)
            logits = lm_head(active_h[s:e]).float()
            tok_nll = F.cross_entropy(logits, active_y[s:e], reduction="none")
            total_lp -= (tok_nll * active_w[s:e]).sum()
    return total_lp / denom, n_active


def chunked_avg_logp_backward(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
    grad_scale: float,
    *,
    weights: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> tuple[float, int]:
    """Backpropagate `grad_scale * weighted_avg_logp(hidden, labels)` into `hidden` in chunks."""
    B, T, H = hidden.shape
    shift_y = labels[:, 1:].reshape(-1)
    mask = shift_y != -100
    n_active = int(mask.sum().item())
    if n_active == 0:
        return 0.0, 0

    flat_h = hidden[:, :-1, :].reshape(-1, H)
    active_idx = mask.nonzero(as_tuple=False).squeeze(-1)
    if weights is not None:
        active_w = weights[:, 1:].reshape(-1)[mask].float()
    else:
        active_w = torch.ones(n_active, dtype=torch.float32, device=hidden.device)
    denom = float(active_w.sum().item())
    if denom <= 0.0:
        return 0.0, 0

    grad_flat = torch.zeros_like(flat_h)
    total_lp = 0.0

    for s in range(0, n_active, chunk_size):
        e = min(s + chunk_size, n_active)
        idx_chunk = active_idx[s:e]
        h_chunk = flat_h[idx_chunk].detach().requires_grad_(True)
        y_chunk = shift_y[idx_chunk]
        w_chunk = active_w[s:e]
        logits = lm_head(h_chunk).float()
        tok_logp = -F.cross_entropy(logits, y_chunk, reduction="none")
        w_logp_sum = (tok_logp * w_chunk).sum()
        total_lp += float(w_logp_sum.detach().item())
        obj = (grad_scale / denom) * w_logp_sum
        (g_h,) = torch.autograd.grad(obj, h_chunk, retain_graph=False, create_graph=False)
        grad_flat[idx_chunk] = g_h.to(grad_flat.dtype)

    grad_full = torch.zeros_like(hidden)
    grad_full[:, :-1, :] = grad_flat.view(B, T - 1, H)
    hidden.backward(grad_full)
    return total_lp / denom, n_active


def cpo_step_backward(
    model: nn.Module,
    chosen_ids: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_labels: torch.Tensor,
    *,
    chosen_weights: torch.Tensor | None = None,
    rejected_weights: torch.Tensor | None = None,
    beta: float = 0.1,
    nll_weight: float = 0.15,
    loss_scale: float = 1.0,
    chunk_size: int = 128,
) -> dict[str, float]:
    """Exact sequential 2-pass weighted CPO backward (1 backbone activation graph live at a time)."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    with torch.no_grad():
        h_rej_det, lm_head = _extract_hidden_and_lm_head(model, rejected_ids)
        lp_rej_det, n_rej = chunked_avg_logp(
            h_rej_det, rejected_labels, lm_head, weights=rejected_weights, chunk_size=chunk_size
        )
        lp_rej_val = float(lp_rej_det.item())
    del h_rej_det

    h_ch, lm_head = _extract_hidden_and_lm_head(model, chosen_ids)
    lp_ch_det, n_ch = chunked_avg_logp(
        h_ch.detach(), chosen_labels, lm_head, weights=chosen_weights, chunk_size=chunk_size
    )
    lp_ch_val = float(lp_ch_det.item())

    margin = beta * (lp_ch_val - lp_rej_val)
    sig_neg = float(torch.sigmoid(torch.tensor(-margin, dtype=torch.float64)).item())
    dL_dlp_ch = (-beta * sig_neg - nll_weight) * loss_scale
    dL_dlp_rej = (beta * sig_neg) * loss_scale

    chunked_avg_logp_backward(
        h_ch, chosen_labels, lm_head, dL_dlp_ch, weights=chosen_weights, chunk_size=chunk_size
    )
    del h_ch

    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    h_rej, lm_head = _extract_hidden_and_lm_head(model, rejected_ids)
    chunked_avg_logp_backward(
        h_rej, rejected_labels, lm_head, dL_dlp_rej, weights=rejected_weights, chunk_size=chunk_size
    )
    del h_rej

    cpo_loss = float(F.softplus(torch.tensor(-margin, dtype=torch.float64)).item())
    nll_loss = -lp_ch_val
    total_loss = cpo_loss + nll_weight * nll_loss
    return {
        "loss": total_loss,
        "cpo_loss": cpo_loss,
        "nll_loss": nll_loss,
        "margin": lp_ch_val - lp_rej_val,
        "lp_chosen": lp_ch_val,
        "lp_rejected": lp_rej_val,
        "z2_chosen_toks": float(n_ch),
        "z2_rejected_toks": float(n_rej),
    }


# ---------------------------------------------------------------------------
# Offline CPU Toy Model & Dry-Run Self-Test
# ---------------------------------------------------------------------------
class _ToyBackbone(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, return_dict: bool = True):
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return type("Out", (), {"last_hidden_state": h})()


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32):
        super().__init__()
        self.model = _ToyBackbone(vocab, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        for p in self.lm_head.parameters():
            p.requires_grad_(False)


def run_dry_run() -> int:
    torch.manual_seed(2026)
    close_id = 5
    prompt_ids = [1, 2, 3]
    # Shared Zone-1 think `[4, 10, 11, 5]` (pos_close=3), different Zone-2 answers
    chosen_resp = [4, 10, 11, close_id, 20, 21, 22, 23]
    rejected_resp = [4, 10, 11, close_id, 30, 31, 32, 33]

    enc = build_zone2_only_pair_tensors(
        prompt_ids, chosen_resp, rejected_resp,
        think_close_id=close_id, max_seq_len=64,
    )
    assert enc is not None, "Zone-2 pair encoding failed"
    # Verify ALL prompt + Zone-1 tokens (indices 0..6, including `</think>` at index 6) are masked -100!
    assert enc["chosen_labels"][:7] == [-100] * 7, f"Zone-1 leaked into labels: {enc['chosen_labels']}"
    assert enc["chosen_labels"][7:] == [20, 21, 22, 23]
    assert enc["rejected_labels"][:7] == [-100] * 7
    assert enc["rejected_labels"][7:] == [30, 31, 32, 33]

    # Exact gradient parity check: chunked sequential CPO vs naive full-logits autograd
    m_chunk = _ToyLM()
    m_naive = _ToyLM()
    m_naive.load_state_dict(m_chunk.state_dict())

    c_ids = torch.tensor([enc["chosen_ids"]], dtype=torch.long)
    c_lbl = torch.tensor([enc["chosen_labels"]], dtype=torch.long)
    r_ids = torch.tensor([enc["rejected_ids"]], dtype=torch.long)
    r_lbl = torch.tensor([enc["rejected_labels"]], dtype=torch.long)

    m_chunk.zero_grad()
    stats = cpo_step_backward(m_chunk, c_ids, c_lbl, r_ids, r_lbl, beta=0.2, nll_weight=0.15, chunk_size=2)

    m_naive.zero_grad()
    hc = m_naive.model(c_ids).last_hidden_state
    hr = m_naive.model(r_ids).last_hidden_state
    lc = m_naive.lm_head(hc[:, :-1]).float()
    lr = m_naive.lm_head(hr[:, :-1]).float()
    yc, yr = c_lbl[:, 1:], r_lbl[:, 1:]
    lp_c = -F.cross_entropy(lc[yc != -100], yc[yc != -100], reduction="mean")
    lp_r = -F.cross_entropy(lr[yr != -100], yr[yr != -100], reduction="mean")
    loss_naive = F.softplus(-0.2 * (lp_c - lp_r)) - 0.15 * lp_c
    loss_naive.backward()

    max_diff = 0.0
    for (n1, p1), (_, p2) in zip(m_chunk.named_parameters(), m_naive.named_parameters()):
        if p1.requires_grad:
            d = float((p1.grad - p2.grad).abs().max().item())
            max_diff = max(max_diff, d)
    assert max_diff < 1e-5, f"Gradient parity mismatch: max_diff={max_diff}"

    # Verify optimizer reduces loss & widens chosen-vs-rejected margin over 6 steps
    opt = torch.optim.AdamW([p for p in m_chunk.parameters() if p.requires_grad], lr=5e-2)
    first_loss = stats["loss"]
    last_stats = stats
    for _ in range(6):
        opt.zero_grad()
        last_stats = cpo_step_backward(m_chunk, c_ids, c_lbl, r_ids, r_lbl, beta=0.2, nll_weight=0.15, chunk_size=2)
        opt.step()
    assert last_stats["loss"] < first_loss, f"Loss did not decrease: {first_loss} -> {last_stats['loss']}"
    assert last_stats["margin"] > stats["margin"], "Margin did not widen"

    # Also verify synthetic dataset rows pass filter
    synth = build_synthetic_dry_run_rows()
    passed = sum(1 for r in synth if filter_clarity_pair(r)[0])
    assert passed == len(synth), f"Synthetic filter failed: {passed}/{len(synth)}"

    print(
        f"CLARITY-CPO DRY-RUN PASS | grad_parity_max_diff={max_diff:.2e} | "
        f"loss {first_loss:.4f} -> {last_stats['loss']:.4f} | "
        f"margin {stats['margin']:+.4f} -> {last_stats['margin']:+.4f} | "
        f"synth_pairs={passed}/{len(synth)}"
    )
    return 0


# ---------------------------------------------------------------------------
# Training Loop (Colab G4 96 GB)
# ---------------------------------------------------------------------------
def encode_dataset_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    allow_no_think: bool = False,
    first_answer_tokens: int = 2,
    first_answer_weight: float = 2.0,
    stopword_weight: float = 0.25,
) -> tuple[list[dict[str, Any]], int]:
    close_id = resolve_think_close_token_id(tokenizer)
    close_subseq = tokenizer.encode(THINK_CLOSE_STR, add_special_tokens=False)
    sw_ids = resolve_stopword_token_ids(tokenizer) if stopword_weight != 1.0 else set()
    encoded: list[dict[str, Any]] = []
    skipped = 0
    for r in rows:
        msgs = []
        if r.get("system"):
            msgs.append({"role": "system", "content": r["system"]})
        msgs.append({"role": "user", "content": r["prompt"]})
        if hasattr(tokenizer, "apply_chat_template"):
            p_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            p_text = f"{r.get('system', '')}\nUser: {r['prompt']}\nAssistant: "
        p_ids = tokenizer.encode(p_text, add_special_tokens=False)
        c_ids = tokenizer.encode(r["chosen"], add_special_tokens=False)
        r_ids = tokenizer.encode(r["rejected"], add_special_tokens=False)
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None:
            if not c_ids or c_ids[-1] != eos:
                c_ids = c_ids + [eos]
            if not r_ids or r_ids[-1] != eos:
                r_ids = r_ids + [eos]
        enc = build_zone2_only_pair_tensors(
            p_ids, c_ids, r_ids,
            think_close_id=close_id,
            close_subseq=close_subseq,
            max_seq_len=max_seq_len,
            allow_no_think=allow_no_think,
            first_answer_tokens=first_answer_tokens,
            first_answer_weight=first_answer_weight,
            stopword_ids=sw_ids,
            stopword_weight=stopword_weight,
        )
        if enc is None:
            skipped += 1
        else:
            encoded.append(enc)
    return encoded, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4 v3 Zone-2-Only Clarity-CPO Trainer")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--base-adapter", default="", help="Optional LoRA adapter to resume/stack")
    ap.add_argument("--dataset", default=str(REPO_ROOT / "training" / "v3_clarity_cpo_pairs.jsonl"))
    ap.add_argument("--out-dir", default="/content/v3_clarity_cpo_lora")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.0, help="0.0 = 0x GDN LoRA (verified stable)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=0.15)
    ap.add_argument("--first-answer-tokens", type=int, default=2, help="OTPO/TI-DPO: initial Zone-2 tokens to upweight")
    ap.add_argument("--first-answer-weight", type=float, default=2.0, help="OTPO/TI-DPO: weight on initial Zone-2 tokens")
    ap.add_argument("--stopword-weight", type=float, default=0.25, help="ADPO: downweight top EN/DE stopwords & punct")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--allow-no-think", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        return run_dry_run()

    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    raw_rows = [json.loads(ln) for ln in open(args.dataset, encoding="utf-8") if ln.strip()]
    tok = load_tokenizer(args.model_id)
    samples, skipped = encode_dataset_rows(
        raw_rows, tok, args.max_seq_len,
        allow_no_think=args.allow_no_think,
        first_answer_tokens=args.first_answer_tokens,
        first_answer_weight=args.first_answer_weight,
        stopword_weight=args.stopword_weight,
    )
    log(f"[CPO] Encoded {len(samples)} Zone-2 pairs (skipped={skipped})")
    if not samples:
        raise RuntimeError("No valid Zone-2 CPO pairs after encoding!")

    model = load_qwen4_nf4(args.model_id, gradient_checkpointing=True)
    if args.base_adapter:
        ad_dir = resolve_adapter(args.base_adapter)
        model = PeftModel.from_pretrained(model, ad_dir, is_trainable=True)
        log(f"[CPO] Resumed trainable adapter from {ad_dir}")
    else:
        lcfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            use_rslora=True,
            target_modules=build_target_regex(gdn_lr_mult=args.gdn_lr_mult),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)

    trainable = [p for p in model.parameters() if p.requires_grad]
    log(f"[CPO] Trainable params: {sum(p.numel() for p in trainable) / 1e6:.2f}M (gdn_lr_mult={args.gdn_lr_mult})")
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    model.train()
    device = next(p.device for p in trainable)
    rng = random.Random(args.seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    cursor = 0

    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        # Cosine LR with 10% linear warmup
        warmup = max(1, int(0.1 * args.max_steps))
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(1, args.max_steps - warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "cpo_loss": 0.0, "nll_loss": 0.0, "margin": 0.0}
        for _ in range(args.grad_accum):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            s = samples[order[cursor]]
            cursor += 1
            st = cpo_step_backward(
                model,
                torch.tensor([s["chosen_ids"]], dtype=torch.long, device=device),
                torch.tensor([s["chosen_labels"]], dtype=torch.long, device=device),
                torch.tensor([s["rejected_ids"]], dtype=torch.long, device=device),
                torch.tensor([s["rejected_labels"]], dtype=torch.long, device=device),
                chosen_weights=torch.tensor([s["chosen_weights"]], dtype=torch.float32, device=device),
                rejected_weights=torch.tensor([s["rejected_weights"]], dtype=torch.float32, device=device),
                beta=args.beta,
                nll_weight=args.nll_weight,
                loss_scale=1.0 / args.grad_accum,
                chunk_size=args.chunk_size,
            )
            for k in agg:
                agg[k] += st[k] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == 1 or step % 10 == 0 or step == args.max_steps:
            log(
                f"[CPO step {step:3d}/{args.max_steps}] loss={agg['loss']:.4f} "
                f"cpo={agg['cpo_loss']:.4f} nll={agg['nll_loss']:.4f} "
                f"margin={agg['margin']:+.4f} lr={args.lr * lr_mult:.2e} "
                f"elapsed={time.time() - t0:.1f}s"
            )

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)
    log(f"[CPO] Saved Clarity-CPO adapter -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

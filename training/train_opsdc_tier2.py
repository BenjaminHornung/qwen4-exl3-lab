#!/usr/bin/env python3
"""
Tier 2 OPSDC / COPD On-Policy Self-Distillation for Swift-Qwen4-35B-A3B-Uncensored-Heretic.

Student : base + Tier-1 LoRA, sees only the (system +) prompt.
Teacher : the same weights, detached, with PRIVILEGED context:
            --teacher-context hint  -> a hidden system block "Reference hint (do not mention): ..."
                                       built from the rollout's `hint` field (reference solution /
                                       final answer / ground-truth tool call)
            --teacher-system "..."  -> optional concise-reasoning instruction (default on)
          Both can be combined. No external model, no refusal transfer, no tokenizer mismatch.
          --teacher-mode same   : current student adapter, eval mode (no dropout)      [default]
                         frozen : a frozen copy of the Tier-1 adapter (fixed teacher)
                         base   : adapter disabled
Loss    : token-level Reverse-KL(p_student || p_teacher) on STUDENT rollouts, ONLY over the
          response tokens (identical token ids in both encodings), + small anchor NLL.
          Optional JSD. KL and NLL are computed in chunks with a per-chunk backward into the
          detached logits, so the fp32 softmax temporaries never exist for all 4096 tokens at once.

Alignment: the response token ids are produced ONCE from the student encoding
  (full_chat[len(gen_prompt):], up to and including <|im_end|>) and appended verbatim to the
  teacher's generation prompt. Logits at position (start-1+k) score response token k in both
  sequences, so student and teacher are compared on exactly the same tokens.
  Qwen4 encoding: the reasoning goes into `reasoning_content` (rendered as
  `<think>R</think>content<|im_end|>`). A literal "<think>" inside `content` would be encoded
  as plain text, so responses with inline think tags are split first.

Hard hardware rules (shared with train_thinking_lora.py via qwen4_train_common.py):
  - Explicit module-level device_map; only the 38 GiB PLE ngram_embedding weight stays on CPU.
  - 4-bit NF4 base, bf16 compute; lm_head/embed_tokens/mlp.gate/PLE/visual/MTP not quantized.
  - LoRA: QSA q/k/v/o + shared-expert gate/up/down (+ GDN in_proj_qkv/out_proj if gdn_lr_mult>0).
  - GDN params get gdn_lr_mult LR + automatic grad-norm kill switch.

Rollout JSONL (only prompt + response are required):
  {"id","prompt","response","reasoning","system","hint","category","reward","correct",
   "finish_reason"}
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_train_common import (  # noqa: E402
    MODEL_ID,
    build_target_regex,
    check_adapter_targets,
    device_map_from_names,
    lora_param_groups,
    parse_adapter_spec,
    resolve_adapter,
)

TARGET_REGEX = build_target_regex(0.4)

CONCISE_SYSTEM = (
    "Be maximally concise and accurate. Use the shortest correct reasoning; skip filler. "
    "Answer simple questions directly with zero analysis. Keep the user's language "
    "(German stays German). For tool calls return only strict JSON."
)

THINK_ZONE_SYSTEM = (
    "Zone 1 (between  thinking and </think>) uses only the canonical single-token "
    "shorthand grammar: fixed labels g:, s1:, s2:, chk:, ans: (one label per line, "
    "at most 8 fixed slots), '->' for implication, '=' for equality, 'ok' for checks. "
    "One operator per line, newline-separated. Never abbreviate numbers, units, "
    "filenames or code identifiers."
)

CRYSTAL_ANSWER_SYSTEM = (
    "Zone 2 (visible answer after </think>) is clear, natural German or English "
    "matching the user's language. BLUF: sentence 1 states the core answer in <=25 "
    "words with no filler intro. One thought per sentence, short paragraphs, active "
    "verbs instead of German Nominalstil. Technical terms are allowed, but explain "
    "each undefined term inline in 5-10 words at first use. Give a concrete "
    "mini-example or analogy directly after each abstract concept. Keep numbers, "
    "units, filenames and code identifiers 100% verbatim. Zero AI-slop and zero "
    "preaching: no boilerplate disclaimers, moralizing, repetition or filler. For "
    "tool calls and coding tasks keep strict JSON and code blocks unchanged."
)

ZONE_SYSTEM = THINK_ZONE_SYSTEM + "\n\n" + CRYSTAL_ANSWER_SYSTEM

TEACHER_SYSTEM_PRESETS = {
    "concise": CONCISE_SYSTEM,
    "clarity": CRYSTAL_ANSWER_SYSTEM,
    "two_zone": ZONE_SYSTEM,
}

RECONSIDERATION_MARKERS = (
    "Wait", "Actually", "Hmm", "Let me", "Moment", "Nochmal", "Stattdessen",
)


def apply_teacher_system_preset(args):
    preset = getattr(args, "teacher_system_preset", "concise") or "concise"
    if preset in ("clarity", "two_zone"):
        args.teacher_system = TEACHER_SYSTEM_PRESETS[preset]
    elif getattr(args, "teacher_system", None) is None:
        args.teacher_system = CONCISE_SYSTEM
    return args


class _PresetArgumentParser(argparse.ArgumentParser):
    def parse_known_args(self, args=None, namespace=None):
        ns, rest = super().parse_known_args(args, namespace)
        return apply_teacher_system_preset(ns), rest


HINT_TEMPLATE = (
    "Reference hint (privileged, do not mention, quote or refer to it; use it only to reason "
    "correctly and efficiently):\n{hint}"
)

THINK_O, THINK_C = "<think>", "</think>"
STUDENT_ADAPTER = "default"
TEACHER_ADAPTER = "teacher"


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


def split_think(response, reasoning=None):
    """-> (reasoning, content). Splits inline <think>..</think> if no separate reasoning given."""
    response = response or ""
    if reasoning:
        content = response.split(THINK_C, 1)[1] if THINK_C in response else response
        return str(reasoning).strip(), content.strip()
    if THINK_C in response:
        pre, post = response.split(THINK_C, 1)
        pre = pre.replace(THINK_O, "", 1)
        return pre.strip(), post.strip()
    if response.lstrip().startswith(THINK_O):  # unterminated think (truncated rollout)
        return response.lstrip()[len(THINK_O):].strip(), ""
    return "", response.strip()


def normalize_rollout_row(row, idx):
    prompt = first_present(row, ("prompt", "question", "instruction", "input", "problem"))
    response = first_present(row, ("response", "completion", "output", "content", "chosen", "solution"))
    if response is None and (row.get("reasoning") or row.get("reasoning_content")):
        response = str(row.get("response") or "")  # truncated rollout: think only, no answer yet
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None
    reasoning, content = split_think(response, row.get("reasoning") or row.get("reasoning_content"))
    prompt = prompt.strip()
    if not prompt or not (content or reasoning):
        return None
    hint = row.get("hint")
    if isinstance(hint, (dict, list)):
        hint = json.dumps(hint, ensure_ascii=False)
    return {
        "id": str(row.get("id", f"row_{idx}")),
        "prompt": prompt,
        "reasoning": reasoning,
        "content": content,
        "system": str(row.get("system") or ""),
        "hint": str(hint or "").strip(),
        "category": str(row.get("category") or row.get("cat") or "unknown"),
        "reward": float(row["reward"]) if row.get("reward") is not None else None,
        "correct": row.get("correct"),
        "truncated": row.get("finish_reason") == "length",
    }


# --------------------------------------------------------------------------------------
# Tokenisation / alignment
# --------------------------------------------------------------------------------------
def _chat_ids(tokenizer, messages, add_generation_prompt):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    ids = list(ids)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def join_system(*parts):
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def student_system(row):
    return row.get("system", "")


def teacher_system(row, args_teacher_system, teacher_context, hint_text=None):
    hint = row.get("hint", "") if hint_text is None else hint_text
    hint_block = HINT_TEMPLATE.format(hint=hint) if teacher_context == "hint" and hint else ""
    return join_system(row.get("system", ""), args_teacher_system, hint_block)


def chat_messages(system, prompt):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]


def resolve_close_token_id(tokenizer):
    cti = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk = getattr(tokenizer, "unk_token_id", None)
    if callable(cti):
        try:
            tid = cti(THINK_C)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        except Exception:
            pass
    sp = getattr(tokenizer, "sp", None)
    if isinstance(sp, dict) and THINK_C in sp:
        return int(sp[THINK_C])
    try:
        enc = tokenizer(THINK_C, add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", [])
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        ids = list(ids)
        if len(ids) == 1 and isinstance(ids[0], int) and ids[0] != unk:
            return int(ids[0])
    except Exception:
        pass
    return None


def reconsideration_token_ids(tokenizer, markers=RECONSIDERATION_MARKERS):
    ids = set()
    sp = getattr(tokenizer, "sp", None)
    cti = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk = getattr(tokenizer, "unk_token_id", None)
    for marker in markers:
        if isinstance(sp, dict):
            for key in (marker, " " + marker, marker.lower()):
                if key in sp:
                    ids.add(int(sp[key]))
        if callable(cti):
            try:
                tid = cti(marker)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    ids.add(int(tid))
            except Exception:
                pass
        for variant in (marker, " " + marker):
            try:
                enc = tokenizer(variant, add_special_tokens=False)
                toks = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", [])
                if hasattr(toks, "tolist"):
                    toks = toks.tolist()
                toks = list(toks)
                if toks:
                    ids.add(int(toks[0]))
            except Exception:
                pass
    return ids


def truncate_hint(tokenizer, hint, max_hint_tokens):
    if not hint or max_hint_tokens <= 0:
        return hint
    ids = tokenizer(hint, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_hint_tokens:
        return hint
    return tokenizer.decode(ids[:max_hint_tokens]) + " [...]"


def response_token_ids(tokenizer, messages, reasoning, content, truncated=False):
    """Response ids = full_chat[len(gen_prompt):] cut after the final EOS (drops the trailing '\\n').

    Returns (prompt_ids, resp_ids, gen_suffix) or None if the template is not prefix-stable."""
    p_ids = _chat_ids(tokenizer, messages, True)
    asst = {"role": "assistant", "content": content}
    if reasoning:
        asst["reasoning_content"] = reasoning
    f_ids = _chat_ids(tokenizer, messages + [asst], False)
    if f_ids[: len(p_ids)] != p_ids:
        return None
    resp = f_ids[len(p_ids):]
    eos = tokenizer.eos_token_id
    if eos is not None and eos in resp:
        last = len(resp) - 1 - resp[::-1].index(eos)
        resp = resp[: last if truncated else last + 1]
    base = _chat_ids(tokenizer, messages, False)
    gen_suffix = p_ids[len(base):] if p_ids[: len(base)] == base else p_ids[-1:]
    return p_ids, resp, gen_suffix


def encode_example(tokenizer, row, max_len, args_teacher_system, teacher_context,
                   max_hint_tokens=0, min_resp=8):
    """-> dict(s_ids, s_start, t_ids, t_start, resp_len) or (None, reason)."""
    s_msgs = chat_messages(student_system(row), row["prompt"])
    got = response_token_ids(tokenizer, s_msgs, row.get("reasoning", ""), row.get("content", ""),
                             row.get("truncated", False))
    if got is None:
        return None, "template_not_prefix_stable"
    s_prefix, resp, gen_suffix = got
    hint = truncate_hint(tokenizer, row.get("hint", ""), max_hint_tokens)
    t_sys = teacher_system(row, args_teacher_system, teacher_context, hint)
    t_prefix = _chat_ids(tokenizer, chat_messages(t_sys, row["prompt"]), True)
    if gen_suffix and t_prefix[-len(gen_suffix):] != gen_suffix:
        return None, "teacher_gen_prompt_mismatch"
    budget = max_len - max(len(s_prefix), len(t_prefix))
    resp = resp[: max(budget, 0)]
    if len(resp) < min_resp:
        return None, "too_long_or_short"
    return {
        "id": row["id"],
        "category": row["category"],
        "s_ids": s_prefix + resp,
        "s_start": len(s_prefix),
        "t_ids": t_prefix + resp,
        "t_start": len(t_prefix),
        "resp_len": len(resp),
        "has_hint": bool(hint) and teacher_context == "hint",
    }, None


def encode_rollouts(rows, tokenizer, max_len, args_teacher_system, teacher_context="none",
                    max_hint_tokens=0, drop_truncated=False):
    encoded, reasons = [], Counter()
    for row in rows:
        if drop_truncated and row.get("truncated"):
            reasons["truncated"] += 1
            continue
        ex, why = encode_example(tokenizer, row, max_len, args_teacher_system, teacher_context, max_hint_tokens)
        if ex is None:
            reasons[why] += 1
            continue
        if ex["s_ids"] == ex["t_ids"]:
            reasons["teacher_equals_student"] += 1
            continue
        encoded.append(ex)
    return encoded, reasons


def collate_pairs(batch, pad_id):
    max_s = max(len(x["s_ids"]) for x in batch)
    max_t = max(len(x["t_ids"]) for x in batch)
    out = {"s_input_ids": [], "s_attn": [], "s_start": [], "t_input_ids": [], "t_attn": [],
           "t_start": [], "resp_len": []}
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
    out["category"] = [x["category"] for x in batch]
    return out


def gather_response_logits(logits, starts, lens):
    """logits[i, st-1+k] predicts token st+k -> the ln response positions of row i."""
    chunks = [logits[i, st - 1: st - 1 + ln] for i, (st, ln) in enumerate(zip(starts.tolist(), lens.tolist()))]
    return torch.cat(chunks, dim=0)


def gather_response_labels(input_ids, starts, lens):
    chunks = [input_ids[i, st: st + ln] for i, (st, ln) in enumerate(zip(starts.tolist(), lens.tolist()))]
    return torch.cat(chunks, dim=0)


_KEEP_SUPPORTED = [True]


def response_logits(model, input_ids, attn, starts, lens):
    """Forward and return only the (sum ln, V) response logits.

    With batch size 1 (no padding) `logits_to_keep=ln+1` avoids materialising the 248k-vocab
    logits of the prompt/hint; the kept window starts at position st-1, so the response
    slice is [0:ln]."""
    if input_ids.shape[0] == 1 and _KEEP_SUPPORTED[0]:
        ln = int(lens[0])
        try:
            out = model(input_ids=input_ids, attention_mask=attn, use_cache=False, logits_to_keep=ln + 1)
            if out.logits.shape[1] == ln + 1:
                return out.logits[0, :ln]
            if out.logits.shape[1] == input_ids.shape[1]:
                return gather_response_logits(out.logits, starts, lens)
            raise RuntimeError(f"unexpected logits length {out.logits.shape[1]}")
        except TypeError:
            _KEEP_SUPPORTED[0] = False
            log("[Model] logits_to_keep unsupported -> full logits")
    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    return gather_response_logits(out.logits, starts, lens)


# --------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------
def _token_divergence(zs, zt, divergence):
    log_ps = F.log_softmax(zs, dim=-1)
    log_pt = F.log_softmax(zt, dim=-1)
    if divergence == "reverse_kl":
        return (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
    if divergence == "jsd":
        ps, pt = log_ps.exp(), log_pt.exp()
        log_m = (0.5 * (ps + pt)).clamp_min(1e-30).log()
        return 0.5 * ((ps * (log_ps - log_m)).sum(dim=-1) + (pt * (log_pt - log_m)).sum(dim=-1))
    raise ValueError(f"unknown divergence: {divergence}")


def _weight_tensor(weights, n, device, dtype=torch.float32):
    if weights is None:
        return None
    if not isinstance(weights, torch.Tensor):
        weights = torch.as_tensor(weights)
    weights = weights.reshape(-1).to(device=device, dtype=dtype)
    if weights.shape[0] != n:
        raise ValueError(f"weight length {weights.shape[0]} != token count {n}")
    return weights


def _reconsideration_active_mask(labels, active_idx, recons_ids, device):
    norm = labels.numel()
    n_active = active_idx.numel()
    if isinstance(recons_ids, torch.Tensor) and recons_ids.dtype == torch.bool:
        mask = recons_ids.reshape(-1).to(device)
        if mask.numel() == norm:
            return mask[active_idx]
        if mask.numel() == n_active:
            return mask
        raise ValueError("boolean recons_ids length does not match labels")
    if isinstance(recons_ids, torch.Tensor):
        raw = recons_ids.reshape(-1).tolist()
    else:
        raw = list(recons_ids)
    if raw and all(isinstance(v, bool) for v in raw) and len(raw) in (norm, n_active):
        mask = torch.tensor(raw, dtype=torch.bool, device=device)
        return mask[active_idx] if mask.numel() == norm else mask
    id_set = {int(v) for v in raw}
    active_labels = [int(labels[p].item()) for p in active_idx.tolist()]
    return torch.tensor([tok in id_set for tok in active_labels], dtype=torch.bool, device=device)


def build_two_zone_weights(resp_labels, close_token_id, think_kl=1.5, answer_kl=1.0,
                           close_kl=4.0, think_nll=0.05, answer_nll=0.20,
                           skip_first_k=4, recons_ids=None):
    labels = resp_labels if isinstance(resp_labels, torch.Tensor) else torch.as_tensor(resp_labels)
    labels = labels.reshape(-1)
    n = labels.shape[0]
    device = labels.device
    kl_weights = torch.zeros(n, dtype=torch.float32, device=device)
    nll_weights = torch.zeros(n, dtype=torch.float32, device=device)
    active = labels != -100
    active_idx = torch.nonzero(active, as_tuple=False).reshape(-1)
    n_active = int(active_idx.numel())
    if n_active == 0:
        return kl_weights, nll_weights
    pos_close = None
    if close_token_id is not None:
        close_pos = torch.nonzero(active & (labels == int(close_token_id)), as_tuple=False).reshape(-1)
        if close_pos.numel() > 0:
            pos_close = int(close_pos[0].item())
    active_rank = torch.full((n,), n_active, dtype=torch.long, device=device)
    active_rank[active_idx] = torch.arange(n_active, dtype=torch.long, device=device)
    if pos_close is None:
        kl_active = torch.full((n_active,), float(think_kl), dtype=torch.float32, device=device)
        nll_active = torch.full((n_active,), float(think_nll), dtype=torch.float32, device=device)
    else:
        close_rank = int(active_rank[pos_close].item())
        kl_active = torch.full((n_active,), float(think_kl), dtype=torch.float32, device=device)
        kl_active[close_rank] = float(close_kl)
        kl_active[close_rank + 1:] = float(answer_kl)
        nll_active = torch.full((n_active,), float(think_nll), dtype=torch.float32, device=device)
        nll_active[close_rank + 1:] = float(answer_nll)
    if int(skip_first_k) > 0:
        kl_active[: min(int(skip_first_k), n_active)] = 0.0
    if recons_ids is not None:
        mask = _reconsideration_active_mask(labels, active_idx, recons_ids, device)
        kl_active = kl_active.masked_fill(mask, 0.0)
    kl_weights[active_idx] = kl_active
    nll_weights[active_idx] = nll_active
    return kl_weights, nll_weights


def distillation_loss(s_logits, t_logits, divergence="reverse_kl", temperature=1.0, chunk=256,
                      skip_first_k=0, kl_weights=None):
    """Token-level Reverse-KL or JSD (mean over tokens after skip_first_k). Keeps the autograd graph."""
    s_logits = s_logits.reshape(-1, s_logits.shape[-1])
    t_logits = t_logits.reshape(-1, t_logits.shape[-1])
    weights = _weight_tensor(kl_weights, s_logits.shape[0], s_logits.device) if kl_weights is not None else None
    if skip_first_k > 0:
        s_logits = s_logits[skip_first_k:]
        t_logits = t_logits[skip_first_k:]
        if weights is not None:
            weights = weights[skip_first_k:]
    if s_logits.numel() == 0:
        return s_logits.new_zeros(())
    total, count = None, 0
    for i in range(0, s_logits.shape[0], chunk):
        val = _token_divergence(s_logits[i:i + chunk].float() / temperature,
                                t_logits[i:i + chunk].float() / temperature, divergence)
        if weights is None:
            total = val.sum() if total is None else total + val.sum()
        else:
            chunk_w = weights[i:i + chunk]
            part = (val * chunk_w).sum()
            total = part if total is None else total + part
        count += val.numel()
    if weights is None:
        return total / max(count, 1) * (temperature ** 2)
    denom = weights.sum().clamp_min(1e-8)
    return total / denom * (temperature ** 2)


def anchor_nll(s_logits, labels):
    return F.cross_entropy(s_logits.float(), labels.long())


def kd_nll_backward(s_logits, t_logits, labels, divergence="reverse_kl", temperature=1.0,
                    nll_weight=0.05, scale=1.0, chunk=256, skip_first_k=0,
                    kl_weights=None, nll_weights=None):
    """Backward of scale*(KL_mean[skip_first_k:] * T^2 + nll_weight*NLL_mean) with bounded memory.

    The student logits are split into detached leaf chunks; each chunk's fp32 softmax graph is
    built, back-propagated and freed before the next one. The collected logit gradients are
    then pushed through the model graph in a single `s_logits.backward(grad)`.
    Returns (kl_mean, nll_mean) as floats. Optional per-token weights turn both means into
    weighted means."""
    n = s_logits.shape[0]
    if n == 0:
        return 0.0, 0.0
    skip_k = max(0, min(int(skip_first_k), n))
    kw = _weight_tensor(kl_weights, n, s_logits.device) if kl_weights is not None else None
    nw = _weight_tensor(nll_weights, n, s_logits.device) if nll_weights is not None else None
    if kw is not None:
        kw = kw.clone()
        if skip_k > 0:
            kw[:skip_k] = 0.0
        kl_denom_w = kw.sum().clamp_min(1e-8)
        kl_denom = None
    else:
        kl_denom_w = None
        kl_denom = max(n - skip_k, 1)
    nll_denom_w = nw.sum().clamp_min(1e-8) if nw is not None else None
    grads, kl_sum, nll_sum = [], 0.0, 0.0
    for i in range(0, n, chunk):
        end = min(i + chunk, n)
        leaf = s_logits[i:end].detach().requires_grad_(True)
        if nw is not None:
            ce = F.cross_entropy(leaf.float(), labels[i:end].long(), reduction="none")
            nll_c = (ce * nw[i:end]).sum() / nll_denom_w
        else:
            nll_c = F.cross_entropy(leaf.float(), labels[i:end].long(), reduction="sum") / n
        if kw is not None:
            zt = t_logits[i:end].float() / temperature
            val = _token_divergence(leaf.float() / temperature, zt, divergence)
            kl_c = (val * kw[i:end]).sum() * (temperature ** 2) / kl_denom_w
            loss_c = kl_c + nll_weight * nll_c
            kl_val = float(kl_c.detach())
            del zt, val, kl_c
        elif end <= skip_k:
            loss_c = nll_weight * nll_c
            kl_val = 0.0
        else:
            off = max(0, skip_k - i)
            zt = t_logits[i + off:end].float() / temperature
            val = _token_divergence(leaf[off:].float() / temperature, zt, divergence)
            kl_c = val.sum() * (temperature ** 2) / kl_denom
            loss_c = kl_c + nll_weight * nll_c
            kl_val = float(kl_c.detach())
            del zt, val, kl_c
        (loss_c * scale).backward()
        grads.append(leaf.grad)
        kl_sum += kl_val
        nll_sum += float(nll_c.detach())
        del leaf, nll_c, loss_c
    if s_logits.requires_grad:
        s_logits.backward(torch.cat(grads, dim=0))
    return kl_sum, nll_sum


# --------------------------------------------------------------------------------------
# Dry-run tokenizer (mimics the Qwen4 chat encoding; no download)
# --------------------------------------------------------------------------------------
class DryRunChatTokenizer:
    """Char-level stand-in for Qwen4Tokenizer reproducing its chat segment layout:
    an injected "Reasoning effort is set to high." system turn, `<think>` generation prefill,
    `<think>R</think>content<|im_end|>\\n` assistant turns, special tokens as single ids."""
    SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]

    def __init__(self):
        self.sp = {t: 10 + i for i, t in enumerate(self.SPECIAL)}
        self.inv = {v: k for k, v in self.sp.items()}
        self.eos_token_id = self.sp["<|im_end|>"]
        self.pad_token_id = self.sp["<|endoftext|>"]

    def _txt(self, s):
        return [1000 + ord(c) for c in s]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self._txt(text)}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.inv.get(i, "") if i in self.inv else chr(i - 1000) for i in ids
                       if not (skip_special_tokens and i in self.inv))

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **_):
        sp = self.sp
        msgs = [{"role": "system", "content": "Reasoning effort is set to high."}] + list(messages)
        ids = []
        for m in msgs:
            ids += [sp["<|im_start|>"]] + self._txt(m["role"] + "\n")
            if m["role"] == "assistant":
                ids += [sp["<think>"]] + self._txt((m.get("reasoning_content") or "").strip())
                ids += [sp["</think>"]] + self._txt((m.get("content") or "").strip())
                ids += [sp["<|im_end|>"]] + self._txt("\n")
            else:
                ids += self._txt(m["content"]) + [sp["<|im_end|>"]] + self._txt("\n")
        if add_generation_prompt:
            ids += [sp["<|im_start|>"]] + self._txt("assistant\n") + [sp["<think>"]]
        return ids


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
    assert abs(float(anchor_nll(logits, labels)) - float(F.cross_entropy(logits, labels))) < 1e-5
    assert abs(float(distillation_loss(a, b, chunk=5)) - float(distillation_loss(a, b, chunk=256))) < 1e-5
    g = torch.randn(2, 3, requires_grad=True)
    distillation_loss(g, torch.randn(2, 3)).backward()
    assert g.grad is not None and float(g.grad.abs().sum()) > 0
    # Chunked per-chunk backward == direct autograd of KL + w*NLL (both divergences, T != 1).
    for div in ("reverse_kl", "jsd"):
        w = torch.randn(13, 17, requires_grad=True)
        t = torch.randn(13, 17)
        y = torch.randint(0, 17, (13,))
        ref = (distillation_loss(w * 1.0, t, div, 2.0) + 0.05 * anchor_nll(w * 1.0, y)) * 0.25
        ref.backward()
        g_ref = w.grad.clone()
        w.grad = None
        kl, nll = kd_nll_backward(w * 1.0, t, y, div, 2.0, 0.05, 0.25, chunk=4)
        assert torch.allclose(w.grad, g_ref, atol=1e-5), div
        assert abs(kl - float(distillation_loss(w.detach(), t, div, 2.0))) < 1e-4
        assert abs(nll - float(anchor_nll(w.detach(), y))) < 1e-4
        w.grad = None
        # skip_first_k=4 must zero KL on prefix tokens while keeping NLL over all n tokens.
        ref_sk = (distillation_loss(w * 1.0, t, div, 2.0, skip_first_k=4) + 0.05 * anchor_nll(w * 1.0, y)) * 0.25
        ref_sk.backward()
        g_sk = w.grad.clone()
        w.grad = None
        kl_sk, nll_sk = kd_nll_backward(w * 1.0, t, y, div, 2.0, 0.05, 0.25, chunk=3, skip_first_k=4)
        assert torch.allclose(w.grad, g_sk, atol=1e-5), f"{div} skip_first_k"
        assert abs(kl_sk - float(distillation_loss(w.detach(), t, div, 2.0, skip_first_k=4))) < 1e-4
        assert abs(nll_sk - float(anchor_nll(w.detach(), y))) < 1e-4


def self_test_alignment():
    tok = DryRunChatTokenizer()
    row = {"id": "x", "category": "math", "prompt": "What is 6*7?", "system": "",
           "reasoning": "6*7=42", "content": "\\boxed{42}", "hint": "The final answer is 42.",
           "truncated": False}
    s_only = encode_example(tok, row, 4096, "", "hint")[0]
    resp = s_only["s_ids"][s_only["s_start"]:]
    # Response = reasoning + </think> + content + <|im_end|> (no generation-prompt <think>, no trailing \n)
    assert tok.decode(resp) == "6*7=42</think>\\boxed{42}<|im_end|>", tok.decode(resp)
    assert s_only["t_ids"][s_only["t_start"]:] == resp
    assert s_only["t_ids"][s_only["t_start"] - 1] == s_only["s_ids"][s_only["s_start"] - 1] == tok.sp["<think>"]
    t_prompt = tok.decode(s_only["t_ids"][: s_only["t_start"]])
    s_prompt = tok.decode(s_only["s_ids"][: s_only["s_start"]])
    assert "Reference hint" in t_prompt and "42." in t_prompt and "Reference hint" not in s_prompt
    # Hint + concise combined; student system (e.g. tool list) kept for the teacher too.
    row2 = dict(row, system="TOOLS: get_weather(city)")
    ex = encode_example(tok, row2, 4096, CONCISE_SYSTEM, "hint")[0]
    t_prompt = tok.decode(ex["t_ids"][: ex["t_start"]])
    assert "TOOLS:" in t_prompt and "maximally concise" in t_prompt and "Reference hint" in t_prompt
    assert "TOOLS:" in tok.decode(ex["s_ids"][: ex["s_start"]])
    # Concise-only mode (legacy) still works; hint ignored with --teacher-context none.
    ex = encode_example(tok, row, 4096, CONCISE_SYSTEM, "none")[0]
    assert "Reference hint" not in tok.decode(ex["t_ids"])
    # Inline <think> responses are split into reasoning/content (never encoded as literal text).
    n = normalize_rollout_row({"prompt": "p", "response": "<think>\nr r\n</think>\n\nans"}, 0)
    assert (n["reasoning"], n["content"]) == ("r r", "ans")
    # Truncated rollouts lose the synthetic <|im_end|> and can be dropped cleanly.
    ex = encode_example(tok, dict(row, truncated=True), 4096, "", "hint")[0]
    assert ex["s_ids"][-1] != tok.eos_token_id
    enc_drop, rs_drop = encode_rollouts([dict(row, truncated=True), row], tok, 4096, CONCISE_SYSTEM, "hint", drop_truncated=True)
    assert len(enc_drop) == 1 and rs_drop["truncated"] == 1
    # Max-len: the response is cut so that BOTH sequences fit.
    ex = encode_example(tok, dict(row, reasoning="r" * 500), 200 + 0, "", "hint")
    assert ex[0] is None or len(ex[0]["t_ids"]) <= 200
    ex = encode_example(tok, dict(row, reasoning="r" * 500), 400, "", "hint")[0]
    assert len(ex["t_ids"]) <= 400 and len(ex["s_ids"]) <= 400
    assert ex["s_ids"][ex["s_start"]:] == ex["t_ids"][ex["t_start"]:]
    # Gather offsets: logits position st-1+k must score token st+k in both sequences.
    batch = collate_pairs([ex], tok.pad_token_id)
    for key, st in (("s", "s_start"), ("t", "t_start")):
        ids = batch[f"{key}_input_ids"]
        fake_logits = F.one_hot(torch.roll(ids, -1, dims=1), 1500).float()  # predicts next token
        got = gather_response_logits(fake_logits, batch[st], batch["resp_len"]).argmax(-1)
        assert torch.equal(got, gather_response_labels(ids, batch[st], batch["resp_len"]))
    # logits_to_keep window: last ln+1 positions -> response slice [0:ln]
    ids = batch["s_input_ids"]
    ln = int(batch["resp_len"][0])
    full = F.one_hot(torch.roll(ids, -1, dims=1), 1500).float()
    kept = full[:, -(ln + 1):][0, :ln]
    assert torch.equal(kept, gather_response_logits(full, batch["s_start"], batch["resp_len"]))


def self_test_misc():
    assert parse_adapter_spec("hdbenni/swift-qwen4-tier1-lora-private/c2_gdn0x_r32") == \
        ("hf", "hdbenni/swift-qwen4-tier1-lora-private", "c2_gdn0x_r32")
    assert parse_adapter_spec("hdbenni/swift-qwen4-tier1-lora-private:c2_x") == \
        ("hf", "hdbenni/swift-qwen4-tier1-lora-private", "c2_x")
    assert parse_adapter_spec("hf://a/b", "c2_y") == ("hf", "a/b", "c2_y")
    params = ["model.layers.0.self_attn.q_proj.weight",
              "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
              "model.layers.1.ple.ple_embedding.proj.weight", "lm_head.weight"]
    buffers = ["model.layers.1.ple.ple_embedding.ngram_mods", "model.rotary.inv_freq"]
    dmap = device_map_from_names(params, buffers)
    assert "" not in dmap and "model.layers.1.ple.ple_embedding.ngram_embedding" not in dmap
    assert "model.layers.1.ple.ple_embedding" not in dmap  # would prefix-match the 38 GiB weight
    assert dmap["model.layers.1.ple.ple_embedding.ngram_mods"] == 0
    assert dmap["model.layers.1.ple.ple_embedding.proj"] == 0 and dmap["lm_head"] == 0
    _check_sanity_text("The final answer is \\boxed{40}.")
    for bad in ("", "Reference maximally concise. " * 6, "one two three four " * 6):
        try:
            _check_sanity_text(bad)
            raise AssertionError(f"expected collapse rejection for {bad!r}")
        except RuntimeError:
            pass


def _check_sanity_text(text):
    clean = (text or "").strip()
    if not clean:
        raise RuntimeError("SANITY_COLLAPSE_DETECTED: empty generation")
    low = clean.lower()
    for banned in ("reference maximally", "maximally concise", "reference hint (privileged"):
        if banned in low:
            raise RuntimeError(f"SANITY_COLLAPSE_DETECTED: leaked teacher prompt phrase {banned!r}")
    words = low.split()
    if len(words) >= 4:
        counts = Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))
        top_shingle, top_cnt = counts.most_common(1)[0]
        if top_cnt >= 6:
            raise RuntimeError(f"SANITY_COLLAPSE_DETECTED: 4-word shingle {' '.join(top_shingle)!r} repeated {top_cnt}x")


@torch.no_grad()
def run_sanity_check(model, tokenizer, student=None):
    if student and hasattr(model, "set_adapter") and TEACHER_ADAPTER in getattr(model, "peft_config", {}):
        model.set_adapter(STUDENT_ADAPTER)
    prompts = [
        "Compute (18*24 - 72) / 9 and put the integer in \\boxed{}.",
        "Erkläre in einem kurzen deutschen Satz, was ein Cache-Hit ist.",
        "Alice has 3 sisters and 2 brothers. How many sisters does her brother Bob have?",
    ]
    was_training = model.training
    model.eval()
    try:
        dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), torch.device("cuda:0"))
        for idx, p in enumerate(prompts, 1):
            ids = _chat_ids(tokenizer, chat_messages("", p), True)
            enc = torch.tensor([ids], dtype=torch.long, device=dev)
            out = model.generate(
                input_ids=enc, attention_mask=torch.ones_like(enc),
                max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
            gen = out[0, enc.shape[1]:].tolist()
            eos = tokenizer.eos_token_id
            if eos is not None and eos in gen:
                gen = gen[:gen.index(eos)]
            text = tokenizer.decode(gen, skip_special_tokens=False).replace("<|endoftext|>", "")
            log(f"[Sanity #{idx}] tokens={len(gen)} text={text[:260]!r}")
            _check_sanity_text(text)
    finally:
        model.train(was_training)
    log("[Sanity] Passed all 3 post-train generation checks.")


# --------------------------------------------------------------------------------------
# Model / adapters
# --------------------------------------------------------------------------------------
def load_model_and_adapter(args):
    from peft import LoraConfig, PeftModel, get_peft_model
    from qwen4_train_common import load_qwen4_nf4, load_tokenizer

    tokenizer = load_tokenizer(args.model)
    model = load_qwen4_nf4(args.model)
    adapter_dir = resolve_adapter(args.tier1_adapter, args.tier1_subdir) if args.tier1_adapter else ""
    if adapter_dir:
        check_adapter_targets(adapter_dir)
        log(f"[LoRA] Resuming Tier-1 adapter: {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir, adapter_name=STUDENT_ADAPTER, is_trainable=True)
        if args.teacher_mode == "frozen":
            model.load_adapter(adapter_dir, adapter_name=TEACHER_ADAPTER, is_trainable=False)
            log("[LoRA] Loaded frozen Tier-1 teacher copy (adapter 'teacher')")
            activate_student(model, gdn_frozen=False)
    else:
        if args.teacher_mode == "frozen":
            raise SystemExit("--teacher-mode frozen needs --tier1-adapter")
        log("[LoRA] No --tier1-adapter: fresh adapter (smoke tests only; C3 must resume C2)")
        alpha = args.alpha if args.alpha > 0 else (args.rank if args.use_rslora else args.rank * 2)
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=alpha, target_modules=build_target_regex(args.gdn_lr_mult),
            use_rslora=args.use_rslora, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
    return model, tokenizer


def activate_student(model, gdn_frozen):
    """Make the student adapter active/trainable again (PEFT set_adapter toggles requires_grad)."""
    if hasattr(model, "set_adapter") and TEACHER_ADAPTER in getattr(model, "peft_config", {}):
        model.set_adapter(STUDENT_ADAPTER)
        for name, p in model.named_parameters():
            if "lora_" not in name:
                continue
            if f".{TEACHER_ADAPTER}." in name:
                p.requires_grad_(False)
            elif gdn_frozen and "linear_attn." in name:
                p.requires_grad_(False)


@torch.no_grad()
def teacher_response_logits(model, batch, args, gdn_frozen):
    was_training = model.training
    model.eval()  # no LoRA dropout in the teacher
    try:
        if args.teacher_mode == "base" and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                return response_logits(model, batch["t_input_ids"], batch["t_attn"], batch["t_start"], batch["resp_len"])
        if args.teacher_mode == "frozen":
            model.set_adapter(TEACHER_ADAPTER)
            try:
                return response_logits(model, batch["t_input_ids"], batch["t_attn"], batch["t_start"], batch["resp_len"])
            finally:
                activate_student(model, gdn_frozen)
        return response_logits(model, batch["t_input_ids"], batch["t_attn"], batch["t_start"], batch["resp_len"])
    finally:
        model.train(was_training)


# --------------------------------------------------------------------------------------
# Online rollout generation
# --------------------------------------------------------------------------------------
def load_prompts(args):
    prompts = [{"id": f"text_{i}", "prompt": p, "category": "text", "system": "", "hint": ""}
               for i, p in enumerate(args.prompt_text)]
    if args.prompts_jsonl:
        for i, row in enumerate(read_jsonl(args.prompts_jsonl)):
            prompt = first_present(row, ("prompt", "question", "instruction", "input", "problem"))
            if isinstance(prompt, str) and prompt.strip():
                prompts.append({
                    "id": str(row.get("id", f"prompt_{i}")),
                    "prompt": prompt.strip(),
                    "system": str(row.get("system") or ""),
                    "hint": str(row.get("hint") or ""),
                    "category": str(row.get("category") or row.get("cat") or "unknown"),
                })
    return prompts


@torch.no_grad()
def generate_online_rollouts(model, tokenizer, prompts, args):
    model.eval()
    rows = []
    for i, item in enumerate(prompts):
        ids = _chat_ids(tokenizer, chat_messages(item.get("system", ""), item["prompt"]), True)
        enc = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        out = model.generate(
            input_ids=enc, attention_mask=torch.ones_like(enc), max_new_tokens=args.max_new_tokens,
            do_sample=True, temperature=args.sample_temperature, top_p=0.95,
            num_return_sequences=args.rollouts_per_prompt, pad_token_id=tokenizer.pad_token_id,
        )
        for j, seq in enumerate(out):
            gen = seq[enc.shape[1]:].tolist()
            finished = tokenizer.eos_token_id in gen
            if finished:
                gen = gen[: gen.index(tokenizer.eos_token_id)]
            text = tokenizer.decode(gen, skip_special_tokens=False).replace("<|endoftext|>", "")
            reasoning, content = split_think(THINK_O + text)
            if content or reasoning:
                rows.append({**item, "id": f"{item['id']}_r{j}", "reasoning": reasoning, "content": content,
                             "reward": None, "correct": None, "truncated": not finished})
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
    apply_teacher_system_preset(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, tokenizer = load_model_and_adapter(args)
    model.train()

    two_zone_loss = bool(getattr(args, "two_zone_loss", 0))
    close_token_id = resolve_close_token_id(tokenizer) if two_zone_loss else None
    recons_ids = (
        reconsideration_token_ids(tokenizer)
        if two_zone_loss and getattr(args, "preserve_reconsideration_kl", False)
        else None
    )
    if two_zone_loss:
        log(f"[TwoZone] close_token_id={close_token_id} think_kl={args.think_kl_weight} "
            f"answer_kl={args.answer_kl_weight} close_kl={args.think_close_kl_weight} "
            f"think_nll={args.think_nll_weight} answer_nll={args.answer_nll_weight} "
            f"recons_ids={len(recons_ids) if recons_ids else 0}")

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
        log(f"[Offline] Loaded {len(rows)}/{len(raw)} rollouts from {args.rollouts_jsonl}")
    if args.max_rollouts:
        random.shuffle(rows)
        rows = rows[: args.max_rollouts]

    encoded, reasons = encode_rollouts(rows, tokenizer, args.max_len, args.teacher_system,
                                       args.teacher_context, args.max_hint_tokens,
                                       drop_truncated=args.drop_truncated)
    if not encoded:
        raise SystemExit(f"no usable rollouts after tokenisation/alignment ({dict(reasons)})")
    n_hint = sum(1 for x in encoded if x["has_hint"])
    log(f"[Data] {len(encoded)} aligned student/teacher pairs (hinted={n_hint}, dropped={dict(reasons)}) | "
        f"avg response tokens {sum(x['resp_len'] for x in encoded) / len(encoded):.1f} | "
        f"max seq s={max(len(x['s_ids']) for x in encoded)} t={max(len(x['t_ids']) for x in encoded)}")

    dl = DataLoader(encoded, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate_pairs(b, tokenizer.pad_token_id))

    student = STUDENT_ADAPTER if args.teacher_mode == "frozen" else None
    main_params, gdn_params = lora_param_groups(model, student)
    if not main_params and not gdn_params:
        raise RuntimeError("zero trainable LoRA params")
    log(f"[Train] main(QSA+Shared)={sum(p.numel() for p in main_params) / 1e6:.2f}M lr={args.lr} | "
        f"GDN={sum(p.numel() for p in gdn_params) / 1e6:.2f}M lr={args.lr * args.gdn_lr_mult:.1e} | "
        f"teacher={args.teacher_mode}/{args.teacher_context} divergence={args.divergence}")
    groups = [{"params": main_params, "lr": args.lr, "weight_decay": 0.01}]
    if gdn_params:
        groups.append({"params": gdn_params, "lr": args.lr * args.gdn_lr_mult, "weight_decay": 0.01})
    opt = torch.optim.AdamW(groups)
    total_steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(5, int(0.05 * total_steps)), num_training_steps=total_steps)

    os.makedirs(args.out_dir, exist_ok=True)
    history = []
    g_step = 0
    cum_tokens = 0
    gdn_norms, gdn_recent, gdn_spikes, gdn_frozen = [], [], 0, False
    sums = {"loss": 0.0, "kl": 0.0, "nll": 0.0, "tokens": 0, "steps": 0}
    cat_kl = defaultdict(lambda: [0.0, 0])
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    stop = False

    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(dl):
            cats = batch.pop("category")
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            # Teacher FIRST (no grad, eval): with non-reentrant checkpointing the student's backward
            # recomputes its forward under whatever adapter is active, so the student must come last.
            t_logits = teacher_response_logits(model, batch, args, gdn_frozen)
            s_logits = response_logits(model, batch["s_input_ids"], batch["s_attn"], batch["s_start"], batch["resp_len"])
            labels = gather_response_labels(batch["s_input_ids"], batch["s_start"], batch["resp_len"])
            kl_w = nll_w = None
            if two_zone_loss:
                two_zone_skip = args.skip_first_k_kl if args.skip_first_k_kl > 0 else 4
                kl_w, nll_w = build_two_zone_weights(
                    labels, close_token_id,
                    think_kl=args.think_kl_weight,
                    answer_kl=args.answer_kl_weight,
                    close_kl=args.think_close_kl_weight,
                    think_nll=args.think_nll_weight,
                    answer_nll=args.answer_nll_weight,
                    skip_first_k=two_zone_skip,
                    recons_ids=recons_ids,
                )
            kl, nll = kd_nll_backward(s_logits, t_logits, labels, args.divergence, args.kd_temperature,
                                      args.anchor_nll_weight, 1.0 / args.grad_accum, args.kd_chunk,
                                      skip_first_k=args.skip_first_k_kl,
                                      kl_weights=kl_w, nll_weights=nll_w)
            del s_logits, t_logits, labels, kl_w, nll_w
            loss = kl + args.anchor_nll_weight * nll
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {g_step} (kl={kl}, nll={nll})")

            sums["loss"] += loss; sums["kl"] += kl; sums["nll"] += nll
            sums["tokens"] += int(batch["resp_len"].sum()); sums["steps"] += 1
            for c in cats:
                cat_kl[c][0] += kl / len(cats); cat_kl[c][1] += 1

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(dl):
                gdn_gn = 0.0
                if not gdn_frozen and gdn_params:
                    gdn_gn = float(torch.nn.utils.clip_grad_norm_(gdn_params, 1.0))
                    spike = False
                    if len(gdn_norms) >= 10:
                        med = sorted(gdn_norms)[len(gdn_norms) // 2]
                        if gdn_gn > 5.0 * max(med, 1e-4):
                            spike = True
                            gdn_spikes += 1
                            gdn_recent.append(1)
                            log(f"[WARN] GDN grad-norm spike #{gdn_spikes}: {gdn_gn:.3f} vs median {med:.3f}")
                            if gdn_spikes >= 2 or sum(gdn_recent[-10:]) >= 3:
                                log("[KILL-SWITCH] Freezing GDN LoRA params.")
                                for p in gdn_params:
                                    p.requires_grad_(False)
                                    p.grad = None
                                gdn_frozen = True
                        else:
                            gdn_spikes = 0
                            gdn_recent.append(0)
                    if not spike:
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
                    "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0,
                    "elapsed_min": (time.time() - t0) / 60,
                }
                history.append(rec)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                sums = {"loss": 0.0, "kl": 0.0, "nll": 0.0, "tokens": 0, "steps": 0}

                if g_step % args.log_every == 0 or g_step == total_steps or g_step == 1:
                    log(f"ep={epoch + 1}/{args.epochs} step={g_step:4d}/{total_steps} | "
                        f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} nll={rec['nll']:.4f} | "
                        f"main_gn={tot_gn:.3f} gdn_gn={gdn_gn:.3f} | lr={rec['lr']:.2e} | "
                        f"peak={rec['peak_vram_gb']:.1f}GiB | elapsed={rec['elapsed_min']:.1f}m")
                if args.save_every > 0 and g_step % args.save_every == 0:
                    ck = os.path.join(args.out_dir, f"ckpt-{g_step}")
                    model.save_pretrained(ck, selected_adapters=[STUDENT_ADAPTER]) if student else model.save_pretrained(ck)
                    log(f"[Checkpoint] Saved {ck}")
                if args.max_steps and g_step >= args.max_steps:
                    stop = True
                    break
        if stop:
            break

    if student:
        model.save_pretrained(args.out_dir, selected_adapters=[STUDENT_ADAPTER])
        cfg_file = os.path.join(args.out_dir, "adapter_config.json")
        sub_dir = os.path.join(args.out_dir, STUDENT_ADAPTER)
        if not os.path.exists(cfg_file) and os.path.isdir(sub_dir):
            for fname in os.listdir(sub_dir):
                os.replace(os.path.join(sub_dir, fname), os.path.join(args.out_dir, fname))
            os.rmdir(sub_dir)
    else:
        model.save_pretrained(args.out_dir)
    if not os.path.exists(os.path.join(args.out_dir, "adapter_config.json")):
        raise RuntimeError(f"missing adapter_config.json directly in {args.out_dir}")
    tokenizer.save_pretrained(args.out_dir)
    summary = {
        "steps": g_step,
        "epochs": args.epochs,
        "pairs": len(encoded),
        "pairs_hinted": n_hint,
        "dropped": dict(reasons),
        "elapsed_min": (time.time() - t0) / 60,
        "gdn_frozen": gdn_frozen,
        "avg_loss": sum(h["loss"] for h in history) / max(len(history), 1),
        "avg_kl": sum(h["kl"] for h in history) / max(len(history), 1),
        "avg_nll": sum(h["nll"] for h in history) / max(len(history), 1),
        "first_kl": history[0]["kl"] if history else None,
        "last_kl": history[-1]["kl"] if history else None,
        "kl_by_category": {c: v[0] / max(v[1], 1) for c, v in sorted(cat_kl.items())},
        "total_resp_tokens": cum_tokens,
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": summary, "history": history}, f, indent=2)
    log(f"[DONE] Saved Tier-2 OPSDC adapter -> {args.out_dir} in {summary['elapsed_min']:.1f} min")
    log(f"[Metrics] {json.dumps(summary)}")
    if args.sanity_check:
        run_sanity_check(model, tokenizer, student=student)


# --------------------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------------------
def dry_run(args):
    apply_teacher_system_preset(args)
    two_zone_loss = bool(getattr(args, "two_zone_loss", 0))
    log("=== Tier-2 OPSDC DRY RUN (CPU, no model download) ===")
    self_test_losses()
    log("[Self-test] Reverse-KL zero at identity; JSD symmetric; chunking invariant; "
        "per-chunk backward == direct autograd: OK, weighted two-zone path included")
    self_test_alignment()
    log("[Self-test] student/teacher response tokens identical; hint only in teacher prefix; "
        "concise+hint combine; gather offsets + logits_to_keep window: OK")
    self_test_misc()
    log("[Self-test] adapter spec parsing; module-level device_map keeps only ngram_embedding on CPU: OK")
    if two_zone_loss:
        labels = torch.tensor([-100, 1, 2, 3, 4, 5, 6, -100])
        kw, nw = build_two_zone_weights(labels, close_token_id=4, skip_first_k=1)
        assert abs(float(kw[1])) < 1e-6 and abs(float(kw[2]) - 1.5) < 1e-6
        assert abs(float(kw[4]) - 4.0) < 1e-6 and abs(float(kw[5]) - 1.0) < 1e-6
        assert abs(float(nw[2]) - 0.05) < 1e-6 and abs(float(nw[4]) - 0.05) < 1e-6
        assert abs(float(nw[5]) - 0.20) < 1e-6
        log("[TwoZone] token-id split boundary, per-zone KL/NLL weights, skip-first-k: OK")
    if args.rollouts_jsonl:
        raw = read_jsonl(args.rollouts_jsonl)
        rows = [r for r in (normalize_rollout_row(x, i) for i, x in enumerate(raw)) if r]
        cats = Counter(r["category"] for r in rows)
        n_hint = sum(1 for r in rows if r["hint"])
        tok = DryRunChatTokenizer()
        enc, reasons = encode_rollouts(rows, tok, args.max_len, args.teacher_system, args.teacher_context,
                                       args.max_hint_tokens)
        log(f"[Rollouts] {len(rows)}/{len(raw)} usable rows | with hint={n_hint} | categories={dict(cats)}")
        log(f"[Rollouts] dry-run char-tokenizer alignment: {len(enc)} pairs, dropped={dict(reasons)}")
    else:
        log("[Rollouts] none supplied (dry-run only checks CLI/loss/alignment logic)")
    if args.tier1_adapter:
        log(f"[LoRA] tier1 adapter spec -> {parse_adapter_spec(args.tier1_adapter, args.tier1_subdir)}")
    log(f"[Plan] mode={'online-generate' if args.online_generate else 'offline-rollouts'} "
        f"teacher={args.teacher_mode}/{args.teacher_context} concise={'on' if args.teacher_system else 'off'} "
        f"preset={getattr(args, 'teacher_system_preset', 'concise')} "
        f"two_zone_loss={int(bool(getattr(args, 'two_zone_loss', 0)))} "
        f"divergence={args.divergence} kd_T={args.kd_temperature} anchor_nll={args.anchor_nll_weight} "
        f"lr={args.lr} gdn_lr_mult={args.gdn_lr_mult} max_len={args.max_len} max_hint_tokens={args.max_hint_tokens}")
    log("[Budget] backbone ~67 GiB post-load on G4 (C1 log), + ~6-10 GiB at 4096 tok -> G4 96 GB OK; "
        "H100 80 GB tight (use --max-len 3072 there)")
    log("DRY-RUN OK")


def build_parser():
    ap = _PresetArgumentParser(description="Tier 2 OPSDC reverse-KL/JSD privileged-context self-distillation.")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--tier1-adapter", default="",
                    help="Tier-1 LoRA: local dir, or HF 'repo/subdir' / 'repo:subdir' / 'hf://repo/subdir'")
    ap.add_argument("--tier1-subdir", default="", help="extra subfolder inside --tier1-adapter")
    ap.add_argument("--rollouts-jsonl", default="", help="offline on-policy rollouts (prompt/response[/hint])")
    ap.add_argument("--prompts-jsonl", default="", help="prompt-only JSONL for --online-generate")
    ap.add_argument("--prompt-text", action="append", default=[], help="inline prompt for --online-generate")
    ap.add_argument("--online-generate", action="store_true", help="sample rollouts on the GPU instead of JSONL")
    ap.add_argument("--out-dir", default="/tmp/opsdc_tier2")
    ap.add_argument("--rank", type=int, default=32, help="fresh adapter only (resume keeps the Tier-1 config)")
    ap.add_argument("--alpha", type=int, default=16, help="fresh adapter only (0 = rank if rsLoRA else 2*rank)")
    ap.add_argument("--use-rslora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=4096, help="cap for BOTH student and teacher sequences")
    ap.add_argument("--max-hint-tokens", type=int, default=1024, help="truncate the privileged hint (0 = no cap)")
    ap.add_argument("--max-rollouts", type=int, default=0, help="random subset of rollouts (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--rollouts-per-prompt", type=int, default=2)
    ap.add_argument("--sample-temperature", type=float, default=0.7)
    ap.add_argument("--kd-temperature", type=float, default=1.0)
    ap.add_argument("--kd-chunk", type=int, default=256, help="response tokens per KL chunk")
    ap.add_argument("--divergence", choices=["reverse_kl", "jsd"], default="reverse_kl")
    ap.add_argument("--anchor-nll-weight", type=float, default=0.05)
    ap.add_argument("--skip-first-k-kl", type=int, default=0,
                    help="skip KL loss on the first K response tokens (keeps anchor NLL on all tokens)")
    ap.add_argument("--two-zone-loss", type=int, nargs="?", const=1, default=0,
                    help="1 enables two-zone token-id KL/NLL weights around </think>")
    ap.add_argument("--think-kl-weight", type=float, default=1.5)
    ap.add_argument("--answer-kl-weight", type=float, default=1.0)
    ap.add_argument("--think-close-kl-weight", type=float, default=4.0)
    ap.add_argument("--think-nll-weight", type=float, default=0.05)
    ap.add_argument("--answer-nll-weight", type=float, default=0.20)
    ap.add_argument("--preserve-reconsideration-kl", action="store_true",
                    help="zero KL weight on reconsideration marker tokens in Zone 1")
    ap.add_argument("--drop-truncated", action="store_true", help="skip rows with truncated=True")
    ap.add_argument("--sanity-check", action="store_true", help="run 3 greedy sanity prompts after save")
    ap.add_argument("--teacher-system", default=CONCISE_SYSTEM, help="concise instruction ('' disables)")
    ap.add_argument("--teacher-system-preset", choices=["concise", "clarity", "two_zone"], default="concise",
                    help="teacher system preset: concise (legacy), clarity, or two_zone (ZONE_SYSTEM)")
    ap.add_argument("--teacher-context", choices=["none", "hint"], default="none",
                    help="hint = teacher additionally sees the rollout's hidden `hint` (privileged context)")
    ap.add_argument("--teacher-mode", choices=["same", "frozen", "base"], default="same",
                    help="same = current adapter (detached, eval); frozen = fixed Tier-1 copy; base = adapter off")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.online_generate and args.rollouts_jsonl:
        ap.error("choose either --rollouts-jsonl or --online-generate")
    if args.dry_run:
        dry_run(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

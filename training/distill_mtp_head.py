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

Soft-MTP (default)
------------------
``--loss-mode soft_mtp`` builds the straight-through hidden state
``h_eff = h_target_next + (h_mtp - h_mtp.detach())`` and feeds it through a fused
cross-entropy with the frozen ``lm_head``: the forward value is the target hidden
state, the gradient flows into the MTP hidden state, and no 248K-vocab logits
tensor is kept in the autograd graph (~7.58 GiB VRAM saved).
``--loss-mode topk_kl`` keeps the teacher top-k KL described above.

Stages
------
``--stage 1`` distils against the merged BF16 teacher (4.08/3.05 bpw).
``--stage 2 --quant-target-dir DIR`` fine-tunes the MTP head directly against the
dequantized hidden states / top-k logits of the finished 2.05/1.80 bpw EXL3 quant
(``mtp_targets.pt`` / ``mtp_targets.safetensors``).
``--dry-run`` runs the CPU self-test (no model download).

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
import tempfile
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from eval.check_mtp_drift_bf16 import (  # noqa: E402
    build_device_map_pin_ple_cpu,
    encode_traces,
    find_mtp,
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
    from training.qwen4_train_common import BNB_SKIP_MODULES
    skip_modules = list(dict.fromkeys(list(BNB_SKIP_MODULES) + mtp_module_names(model_dir)))
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True,
        llm_int8_skip_modules=skip_modules,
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



def mtp_hidden(model, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """MTP head hidden output [rows, hidden] without applying lm_head (Soft-MTP needs it)."""
    name, mtp = find_mtp(model)
    if mtp is None:
        raise RuntimeError("No MTP module found (name containing 'mtp'); cannot distill the MTP head")
    h = hidden.reshape(-1, hidden.shape[-1])
    ids = input_ids.reshape(-1)
    out, last = None, None
    for fn in (lambda: mtp(h, ids), lambda: mtp(hidden_states=h, input_ids=ids),
               lambda: mtp(h, ids, None), lambda: mtp(h), lambda: mtp[0](h, ids)):
        try:
            cand = fn()
            out = cand[0] if isinstance(cand, (tuple, list)) else cand
            break
        except Exception as e:  # noqa: BLE001
            last = e
    if out is None:
        raise RuntimeError(f"MTP forward failed for module {name}: {last}")
    if out.dim() == 3:
        out = out.reshape(-1, out.shape[-1])
    return out

# ---------------------------------------------------------------------------
# Teacher cache
# ---------------------------------------------------------------------------
def cache_teacher(teacher, seqs: list[list[int]], topk: int, path: str, dev,
                  with_hidden: bool = False) -> list[dict]:
    out = []
    with torch.no_grad():
        for i, ids in enumerate(seqs):
            x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
            res = teacher(input_ids=x, use_cache=False, output_hidden_states=True)
            logits = mtp_logits(teacher, res.hidden_states[-1], x)
            lp = torch.log_softmax(logits.float(), dim=-1)
            k = min(topk, lp.shape[-1])
            t_logp, t_ids = torch.topk(lp, k, dim=-1)
            rec = {
                "input_ids": torch.tensor(ids, dtype=torch.int32),
                "top_ids": t_ids.to(torch.int32).cpu(),
                "top_logp": t_logp.to(torch.float16).cpu(),
            }
            if with_hidden:
                h_last = res.hidden_states[-1].reshape(-1, res.hidden_states[-1].shape[-1])
                rec["hidden"] = h_last.to(torch.float16).cpu()
            out.append(rec)
            if (i + 1) % 25 == 0:
                print(f"  [teacher] {i + 1}/{len(seqs)}", flush=True)
    torch.save(out, path)
    print(f"Teacher cache -> {path} ({len(out)} traces)", flush=True)
    return out


def _stacked_to_records(blob: dict) -> list[dict]:
    """[N, T] stacked target tensors -> the per-trace record format the trainer consumes."""
    ids, top_ids, top_logp = blob["input_ids"], blob["top_ids"], blob["top_logp"]
    hidden, lengths = blob.get("hidden"), blob.get("lengths")
    out = []
    for i in range(ids.shape[0]):
        n = int(lengths[i]) if lengths is not None else ids.shape[1]
        rec = {"input_ids": ids[i, :n].to(torch.int32).cpu(),
               "top_ids": top_ids[i, :n].to(torch.int32).cpu(),
               "top_logp": top_logp[i, :n].to(torch.float16).cpu()}
        if hidden is not None:
            rec["hidden"] = hidden[i, :n].to(torch.float16).cpu()
        out.append(rec)
    return out


def load_quant_targets(quant_dir: str, topk: int = 0) -> list[dict]:
    """Stage-2 targets from the finished 2.05/1.80 bpw EXL3 quant (dequantized hidden/logits).

    Accepts ``mtp_targets.pt`` (record list or stacked dict) or ``mtp_targets.safetensors``
    (stacked ``input_ids``/``top_ids``/``top_logp``[/``hidden``][/``lengths``]).
    """
    pt = os.path.join(quant_dir, "mtp_targets.pt")
    st = os.path.join(quant_dir, "mtp_targets.safetensors")
    if os.path.exists(pt):
        blob = torch.load(pt, map_location="cpu", weights_only=False)
        recs = blob if isinstance(blob, list) else _stacked_to_records(blob)
    elif os.path.exists(st):
        from safetensors.torch import load_file
        recs = _stacked_to_records(load_file(st))
    else:
        raise SystemExit(f"no mtp_targets.pt/.safetensors in {quant_dir} (needed for --stage 2)")
    if topk:
        recs = [{**r, "top_ids": r["top_ids"][:, :topk], "top_logp": r["top_logp"][:, :topk]} for r in recs]
    return recs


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



CE_CHUNK_TOKENS = 128


def soft_mtp_hidden(h0: torch.Tensor, hk: torch.Tensor, shift: int = 0) -> torch.Tensor:
    """Soft-MTP straight-through hidden state: forward value h0, gradient flows into hk.

    shift=0: ``h_eff = h0 + (hk - hk.detach())``.
    shift>0: the same identity on the tail, ``h0[:, k:] += hk - hk.detach()``
             (the paper writes it as ``h0[:, k:] += hk.detach() - hk`` for a negated hk).
    """
    if shift <= 0:
        return h0 + (hk - hk.detach())
    out = h0.clone()
    out[:, shift:] = out[:, shift:] + (hk[:, shift:] - hk[:, shift:].detach())
    return out


class _FusedLinearCE(torch.autograd.Function):
    """Cross-entropy through a frozen lm_head without keeping [tokens, vocab] alive.

    Forward runs in token chunks; only the accumulated gradient w.r.t. the hidden
    states ([tokens, hidden]) is saved for backward, so a 248K-vocab logits tensor
    is never materialized in the autograd graph (~7.58 GiB saved at 248K vocab).
    """

    @staticmethod
    def forward(ctx, h, weight, labels):
        n = h.shape[0]
        denom = (labels != -100).sum().clamp_min(1)
        w = weight.float()
        grad_h = torch.zeros_like(h, dtype=torch.float32)
        loss = torch.zeros((), dtype=torch.float32, device=h.device)
        for a in range(0, n, CE_CHUNK_TOKENS):
            hc = h[a:a + CE_CHUNK_TOKENS]
            lc = labels[a:a + CE_CHUNK_TOKENS]
            logp = torch.log_softmax(hc.float() @ w.T, dim=-1)
            m = lc != -100
            nll = -logp.gather(-1, lc.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            loss = loss + (nll * m).sum() / denom
            g = logp.exp()
            g.scatter_add_(-1, lc.clamp_min(0).unsqueeze(-1), torch.full_like(g[:, :1], -1.0))
            g = g * (m / denom).unsqueeze(-1).to(g.dtype)
            grad_h[a:a + CE_CHUNK_TOKENS] = g @ w
        ctx.save_for_backward(grad_h)
        return loss

    @staticmethod
    def backward(ctx, dl):
        (grad_h,) = ctx.saved_tensors
        return grad_h * dl, None, None


def soft_mtp_loss(lm_head_weight, h_target_next, h_mtp, labels, shift: int = 0):
    """Soft-MTP loss: fused CE on the target hidden with an ST gradient into h_mtp."""
    h_eff = soft_mtp_hidden(h_target_next.float(), h_mtp.float(), shift)
    return _FusedLinearCE.apply(h_eff, lm_head_weight, labels)


def _saved_tensor_shapes(tensor) -> list[tuple[int, ...]]:
    """Shapes of every tensor the autograd graph keeps alive (memory-audit helper)."""
    shapes, seen, stack = [], set(), [tensor.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        for t in getattr(fn, "saved_tensors", ()) or ():
            shapes.append(tuple(t.shape))
        stack.extend(n[0] for n in fn.next_functions)
    return shapes

# ---------------------------------------------------------------------------
def dry_run(args) -> int:
    """CPU self-test: Soft-MTP straight-through math + stage/loss plan (no downloads)."""
    torch.manual_seed(0)
    vocab, hid, tokens = 64, 8, 5
    weight = torch.randn(vocab, hid)
    h_tgt = torch.randn(tokens, hid)
    h_mtp = torch.randn(tokens, hid, requires_grad=True)
    labels = torch.randint(0, vocab, (tokens,))
    loss = soft_mtp_loss(weight, h_tgt, h_mtp, labels)
    saved = _saved_tensor_shapes(loss)
    assert all(s[-1] != vocab for s in saved), f"vocab-width tensor kept in the graph: {saved}"
    ref_tgt = h_tgt.clone().requires_grad_(True)
    ref = torch.nn.functional.cross_entropy(ref_tgt @ weight.T, labels)
    ref_grad, = torch.autograd.grad(ref, ref_tgt)
    loss.backward()
    assert torch.allclose(loss.detach(), ref.detach(), atol=1e-5), "soft-MTP forward != target CE"
    assert torch.allclose(h_mtp.grad, ref_grad, atol=1e-4), "ST gradient does not reach h_mtp"
    assert soft_mtp_hidden(h_tgt, h_mtp).detach().equal(h_tgt), "ST forward changed the hidden state"
    h_tail = torch.randn(tokens, hid, requires_grad=True)
    tail = soft_mtp_hidden(h_tgt, h_tail, shift=2)
    assert tail.detach().equal(h_tgt), "shifted ST forward changed the hidden state"
    tail.sum().backward()
    assert float(h_tail.grad[:, :2].abs().sum()) == 0.0
    assert float(h_tail.grad[:, 2:].abs().sum()) > 0.0

    # Stage-2 target cache round-trip (stacked tensors -> per-trace records).
    with tempfile.TemporaryDirectory() as td:
        torch.save({"input_ids": torch.randint(0, 50, (2, 4)),
                    "top_ids": torch.randint(0, vocab, (2, 4, 3)),
                    "top_logp": torch.randn(2, 4, 3),
                    "hidden": torch.randn(2, 4, hid),
                    "lengths": torch.tensor([4, 3])}, os.path.join(td, "mtp_targets.pt"))
        recs = load_quant_targets(td)
        assert len(recs) == 2 and recs[1]["hidden"].shape == (3, hid)
    print(f"[dry-run] stage={args.stage} loss_mode={args.loss_mode} "
          f"quant_target_dir={args.quant_target_dir or '-'}")
    print("[dry-run] Soft-MTP: forward = target hidden, ST gradient -> MTP hidden, no vocab logits kept")
    print("DRY-RUN OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-model", default=None, help="merged BF16 model (the target, stage 1)")
    ap.add_argument("--student-model", default=None, help="base model whose MTP is distilled")
    ap.add_argument("--traces-jsonl", default=os.path.join(REPO_ROOT, "training", "tier1_fsbon_dataset.jsonl"))
    ap.add_argument("--num-traces", type=int, default=200)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1,
                    help="1: merged BF16 teacher (4.08/3.05 bpw); 2: targets from the finished 2.05/1.80 bpw quant")
    ap.add_argument("--quant-target-dir", default="",
                    help="stage 2: dir with mtp_targets.pt/.safetensors from the finished EXL3 quant")
    ap.add_argument("--loss-mode", choices=["soft_mtp", "topk_kl"], default="soft_mtp",
                    help="soft_mtp: straight-through hidden + fused CE (arXiv:2610.38331, no 248K logits kept); "
                         "topk_kl: teacher top-k KL")
    ap.add_argument("--dry-run", action="store_true", help="CPU self-test, no model download")
    ap.add_argument("--cache-dir", default="/tmp/mtp_teacher_cache")
    ap.add_argument("--out-dir", default="/tmp/mtp_distilled")
    ap.add_argument("--generate", type=int, default=0, help="extra self-generated traces to sample from the teacher")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(args)
    if not args.student_model:
        raise SystemExit("--student-model is required")
    if args.stage == 2 and not args.quant_target_dir:
        raise SystemExit("--stage 2 needs --quant-target-dir (mtp_targets from the finished quant)")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.teacher_model or args.student_model, trust_remote_code=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    rows = load_traces(args.traces_jsonl, args.num_traces, args.offset)
    seqs = encode_traces(tok, rows, args.max_len)
    if not seqs:
        raise SystemExit("no usable traces")

    # ---- targets: BF16 teacher (stage 1) or the finished EXL3 quant (stage 2) ----
    if args.stage == 2:
        cache = load_quant_targets(args.quant_target_dir, args.topk)
        print(f"Stage 2: {len(cache)} targets from quant dir {args.quant_target_dir}", flush=True)
    else:
        if not args.teacher_model:
            raise SystemExit("--stage 1 needs --teacher-model")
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
            cache = cache_teacher(teacher, seqs, args.topk, cache_path, device,
                                  with_hidden=(args.loss_mode == "soft_mtp"))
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
            if args.loss_mode == "soft_mtp":
                if "hidden" not in rec:
                    raise SystemExit("soft_mtp needs 'hidden' in the target cache (stage-2 quant cache must include it)")
                loss = soft_mtp_loss(student.get_output_embeddings().weight, rec["hidden"].to(device),
                                     mtp_hidden(student, hidden, ids), top_ids[:, 0])
            else:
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
               "epochs": args.epochs, "lr": args.lr, "topk": args.topk, "out": out_path,
               "stage": args.stage, "loss_mode": args.loss_mode,
               "quant_target_dir": args.quant_target_dir},
              open(os.path.join(args.out_dir, "mtp_distill_config.json"), "w"), indent=2)
    print(f"[DONE] MTP-only distillation saved -> {out_path} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

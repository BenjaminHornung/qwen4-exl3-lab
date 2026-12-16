#!/usr/bin/env python3
"""
End-to-End Quantization-Parameter recovery (E2E-QP) for finished EXL3-v5 quants.

GEMQ (arXiv:2605.23078) + ProQuant RoCo (arXiv:2610.30779) + Stage-2 OPD (arXiv:2609.26708).

Only *continuous* parameters are optimized: the EXL3 per-input-channel scales
(``suh``), per-output-channel scales (``svh``), the block multiplier (``mul1``) and
the MoE router (``mlp.gate``, ~0.06% of the weights).  Trellis integer indices are
strictly frozen and the Pre-MoE RMSNorm (``post_attention_layernorm``) stays frozen
unless it is co-optimized with ``mlp.gate`` (ProQuant RoCo) -> 0% Nefon format or
runtime overhead, the checkpoint remains standard EXL3.

Stages
  1: teacher-forced End-to-End Output-KL against the BF16 teacher on a
     calibration mix (NariQ + Code + DE).
  2: On-Policy Distillation (OPD) on the 2-bit quant's own rollouts
     (``--rollouts-jsonl``), which kills 2-bit thinking loops.

Usage
  python exl3_v5/e2e_qp_recovery.py --dry-run
  python exl3_v5/e2e_qp_recovery.py --model-dir Q2.05 --teacher-dir merged_bf16 \
      --stage 1 --data nariq_cal_qwen4.safetensors
  python exl3_v5/e2e_qp_recovery.py --model-dir Q2.05 --teacher-dir merged_bf16 \
      --stage 2 --rollouts-jsonl rollouts_2bpw.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import torch

SCALE_KEYS = ("suh", "svh", "mul1")
ROUTER_KEY = "mlp.gate"
PRE_MOE_NORM_KEY = "post_attention_layernorm"


# ---------------------------------------------------------------------------
# Parameter plan: scales + router (+ opt-in norm), trellis strictly frozen
# ---------------------------------------------------------------------------
def classify_param(name: str, freeze_pre_moe_norm: bool = True, co_optimize_norm: bool = False) -> str:
    """Class of one parameter/buffer: exl3_scale | router | norm | frozen_trellis | frozen."""
    n = name.lower()
    if "trellis" in n:
        return "frozen_trellis"
    if PRE_MOE_NORM_KEY in n:
        return "norm" if (co_optimize_norm and not freeze_pre_moe_norm) else "frozen"
    parts = n.split(".")
    if any(parts[i] == "mlp" and parts[i + 1] == "gate" for i in range(len(parts) - 1)):
        return "router"
    if any(n.endswith(k) or f".{k}" in n for k in SCALE_KEYS):
        return "exl3_scale"
    return "frozen"


def build_param_plan(names, freeze_pre_moe_norm: bool = True, co_optimize_norm: bool = False) -> dict:
    """Split parameter/buffer names into trainable EXL3 scales + router (+ norm) and frozen tensors."""
    plan: dict[str, list[str]] = {"exl3_scale": [], "router": [], "norm": [],
                                  "frozen_trellis": [], "frozen": []}
    for name in names:
        plan[classify_param(name, freeze_pre_moe_norm, co_optimize_norm)].append(name)
    return plan


def trainable_groups(plan: dict, params_by_name: dict, lr_scale: float = 1e-2,
                     lr_router: float = 1e-4, lr_norm: float = 0.0) -> list[dict]:
    """AdamW groups for the plan (empty groups are omitted)."""
    groups = []
    for key, lr in (("exl3_scale", lr_scale), ("router", lr_router), ("norm", lr_norm)):
        ps = [params_by_name[n] for n in plan.get(key, []) if n in params_by_name]
        if ps:
            groups.append({"params": ps, "lr": lr})
    return groups


# ---------------------------------------------------------------------------
# End-to-End Output-KL (GEMQ) and format preservation
# ---------------------------------------------------------------------------
def output_kl(student_logits, teacher_logits, temperature: float = 1.0, mask=None):
    """KL(teacher || student) on full-vocab logits, optionally masked to response tokens."""
    t = torch.log_softmax(teacher_logits.float() / temperature, dim=-1)
    s = torch.log_softmax(student_logits.float() / temperature, dim=-1)
    kl = (t.exp() * (t - s)).sum(dim=-1)
    if mask is None:
        return kl.mean()
    m = mask.to(kl.dtype)
    return (kl * m).sum() / m.sum().clamp_min(1.0)


def _frozen_named_tensors(model):
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if "trellis" in name.lower():
            yield name, tensor


def snapshot_frozen(model) -> dict:
    """Clone every trellis tensor so format preservation can be verified afterwards."""
    return {name: t.detach().cpu().clone() for name, t in _frozen_named_tensors(model)}


def assert_frozen_intact(snapshot: dict, model) -> None:
    """Fail if any trellis integer index changed: the EXL3 format must stay bit-identical."""
    current = dict(_frozen_named_tensors(model))
    for name, before in snapshot.items():
        after = current.get(name)
        if after is None or not torch.equal(before, after.detach().cpu()):
            raise RuntimeError(f"trellis tensor changed during recovery: {name}")


# ---------------------------------------------------------------------------
# Data: stage-1 calibration mix / stage-2 OPD rollouts
# ---------------------------------------------------------------------------
def load_rollouts(path: str) -> list[dict]:
    """Read OPD rollouts: rows with a prompt and the 2-bit model's own response."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row.get("prompt") or row.get("question") or ""
            response = row.get("response") or row.get("completion") or row.get("content") or ""
            if isinstance(prompt, list):  # chat-message prompt -> keep the text
                prompt = "\n".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
            if str(prompt).strip() and str(response).strip():
                rows.append({"prompt": prompt, "response": response})
    return rows


def _stage1_batches(args, tok):
    """Teacher-forced calibration mix (NariQ + Code + DE) from a tokenized safetensors file."""
    if not args.data:
        raise SystemExit("--stage 1 needs --data (tokenized calibration mix, e.g. nariq_cal_qwen4.safetensors)")
    from safetensors.torch import load_file
    blob = load_file(args.data)
    ids, lengths = blob["input_ids"], blob.get("lengths")
    for i in range(ids.shape[0]):
        n = int(lengths[i]) if lengths is not None else ids.shape[1]
        yield {"input_ids": ids[i:i + 1, :n]}


def _stage2_batches(args, tok, max_len: int = 2048):
    """OPD tokens from the 2-bit model's own rollouts; the loss mask covers the response only."""
    for row in load_rollouts(args.rollouts_jsonl):
        p = tok(row["prompt"], return_tensors="pt").input_ids
        r = tok(row["response"], return_tensors="pt", add_special_tokens=False).input_ids
        ids = torch.cat([p, r], dim=1)[:, :max_len]
        mask = torch.zeros_like(ids)
        mask[:, p.shape[1]:] = 1
        yield {"input_ids": ids, "loss_mask": mask}


# ---------------------------------------------------------------------------
# Recovery loop (GPU, needs the real EXL3 model)
# ---------------------------------------------------------------------------
def _device_map_pin_ple_cpu(model_id: str) -> dict:
    """Everything on cuda:0 except the frozen 40 GiB PLE ngram table (CPU host RAM)."""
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
    except Exception as e:  # noqa: BLE001
        print(f" !! Could not inspect index ({e}); PLE stays on GPU", flush=True)
    return dmap


def recover(student, teacher, batches, args) -> dict:
    """Optimize only the continuous EXL3 scales (+ router/norm) under Output-KL."""
    names = [n for n, _ in list(student.named_parameters()) + list(student.named_buffers())]
    plan = build_param_plan(names, args.freeze_pre_moe_norm, args.co_optimize_norm)
    params = dict(student.named_parameters())
    groups = trainable_groups(plan, params, args.lr_scale, args.lr_router, args.lr_norm)
    if not groups:
        raise SystemExit("no trainable EXL3 scales / router found (is this an EXL3 checkpoint?)")
    print(f"[Recover] scales={len(plan['exl3_scale'])} router={len(plan['router'])} "
          f"norm={len(plan['norm'])} trellis_frozen={len(plan['frozen_trellis'])}", flush=True)
    opt = torch.optim.Adam(groups)
    snap = snapshot_frozen(student)
    dev = next(student.parameters()).device
    student.train()
    for step, batch in enumerate(batches):
        ids = batch["input_ids"].to(dev)
        mask = batch.get("loss_mask")
        with torch.no_grad():
            t_logits = teacher(input_ids=ids.to(next(teacher.parameters()).device),
                               use_cache=False).logits.to(dev)
        s_logits = student(input_ids=ids, use_cache=False).logits
        loss = output_kl(s_logits, t_logits, args.temperature,
                         None if mask is None else mask.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % max(args.log_every, 1) == 0:
            print(f"step={step + 1} kl={float(loss):.6f}", flush=True)
        if args.max_steps and step + 1 >= args.max_steps:
            break
    assert_frozen_intact(snap, student)
    print("[Recover] trellis bit-identical: format preserved", flush=True)
    return plan


# ---------------------------------------------------------------------------
# CPU self-test
# ---------------------------------------------------------------------------
class _ToyExl3Linear(torch.nn.Module):
    """Minimal EXL3 linear: frozen integer trellis + continuous suh/svh/mul1 scales."""

    def __init__(self, in_features: int, out_features: int, bits: int = 3, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        qmax = 2 ** (bits - 1) - 1
        self.register_buffer("trellis", torch.randint(
            -qmax - 1, qmax + 1, (out_features, in_features), generator=gen))
        self.suh = torch.nn.Parameter(torch.full((in_features,), 0.25))
        self.svh = torch.nn.Parameter(torch.full((out_features,), 0.5))
        self.mul1 = torch.nn.Parameter(torch.tensor(1.0))

    def weight(self):
        return self.trellis.float() * self.suh[None, :] * self.svh[:, None] * self.mul1

    def forward(self, x):
        return x @ self.weight().T


class _ToyMoE(torch.nn.Module):
    def __init__(self, d: int = 16, experts: int = 5, seed: int = 1):
        super().__init__()
        self.post_attention_layernorm = torch.nn.LayerNorm(d)
        self.gate = torch.nn.Linear(d, experts, bias=False)
        self.experts = torch.nn.ModuleList([_ToyExl3Linear(d, d, seed=seed + e) for e in range(experts)])

    def forward(self, x):
        x = self.post_attention_layernorm(x)
        w = torch.softmax(self.gate(x), dim=-1)
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            y = y + w[..., e:e + 1] * expert(x)
        return y


class _ToyModel(torch.nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16, seed: int = 0):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d)
        self.mlp = _ToyMoE(d, seed=seed)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids):
        return self.lm_head(self.mlp(self.embed(input_ids)))


def dry_run(args) -> int:
    """CPU self-test: plan, Output-KL, rollout parsing and a real 30-step recovery."""
    torch.manual_seed(0)
    teacher = _ToyModel(seed=0).eval()
    student = _ToyModel(seed=3)
    for p in teacher.parameters():
        p.requires_grad_(False)

    names = [n for n, _ in list(student.named_parameters()) + list(student.named_buffers())]
    plan = build_param_plan(names, args.freeze_pre_moe_norm, args.co_optimize_norm)
    assert plan["frozen_trellis"] and plan["exl3_scale"] and plan["router"], plan
    if args.freeze_pre_moe_norm or not args.co_optimize_norm:
        assert not plan["norm"], "Pre-MoE RMSNorm must stay frozen unless co-optimized with mlp.gate"
    else:
        assert plan["norm"], "explicit co-optimization should make the Pre-MoE RMSNorm trainable"

    ids = torch.randint(0, 32, (4, 8))
    with torch.no_grad():
        kl0 = float(output_kl(student(ids), teacher(ids)))
    snap = snapshot_frozen(student)
    opt = torch.optim.Adam(trainable_groups(plan, dict(student.named_parameters()),
                                           args.lr_scale, args.lr_router, args.lr_norm))
    for _ in range(30):
        loss = output_kl(student(ids), teacher(ids))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        kl1 = float(output_kl(student(ids), teacher(ids)))
    assert kl1 < kl0, f"Output-KL did not decrease: {kl0:.6f} -> {kl1:.6f}"
    assert_frozen_intact(snap, student)

    # Format preservation: a trellis edit must be detected.
    _name, buf = next((n, b) for n, b in student.named_buffers() if "trellis" in n.lower())
    with torch.no_grad():
        buf[0, 0] += 1
    try:
        assert_frozen_intact(snap, student)
        raise AssertionError("assert_frozen_intact missed a trellis change")
    except RuntimeError:
        pass
    with torch.no_grad():
        buf[0, 0] -= 1

    # Rollout parsing for stage-2 OPD.
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "rollouts.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": "2+2?", "response": "4"}) + "\n")
            f.write(json.dumps({"prompt": "", "response": "skip me"}) + "\n")
        rows = load_rollouts(path)
        assert len(rows) == 1 and rows[0]["response"] == "4", rows

    print(f"[dry-run] stage={args.stage} freeze_pre_moe_norm={args.freeze_pre_moe_norm} "
          f"co_optimize_norm={args.co_optimize_norm}")
    print(f"[dry-run] plan: scales={len(plan['exl3_scale'])} router={len(plan['router'])} "
          f"trellis(frozen)={len(plan['frozen_trellis'])}")
    print(f"[dry-run] Output-KL {kl0:.6f} -> {kl1:.6f}, trellis bit-identical")
    print("DRY-RUN OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="", help="finished EXL3-v5 2.05/1.80 bpw quant")
    ap.add_argument("--teacher-dir", default="", help="merged BF16 teacher")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--data", default="", help="stage 1: tokenized calibration mix (NariQ+Code+DE)")
    ap.add_argument("--rollouts-jsonl", default="", help="stage 2: the 2-bit model's own rollouts (OPD)")
    ap.add_argument("--freeze-pre-moe-norm", action=argparse.BooleanOptionalAction, default=True,
                    help="freeze post_attention_layernorm unless co-optimized with mlp.gate")
    ap.add_argument("--co-optimize-norm", action="store_true")
    ap.add_argument("--teacher-device", default="cpu", help="BF16 teacher device map (PLE stays on CPU)")
    ap.add_argument("--lr-scale", type=float, default=1e-2)
    ap.add_argument("--lr-router", type=float, default=1e-4)
    ap.add_argument("--lr-norm", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(args)
    if not args.model_dir or not args.teacher_dir:
        raise SystemExit("--model-dir and --teacher-dir are required (or use --dry-run)")
    if args.stage == 2 and not args.rollouts_jsonl:
        raise SystemExit("--stage 2 needs --rollouts-jsonl (the 2-bit model's own rollouts, OPD)")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.teacher_dir, trust_remote_code=True)
    print(f"Loading EXL3 student {args.model_dir} (continuous scales stay trainable)...", flush=True)
    student = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map=_device_map_pin_ple_cpu(args.model_dir),
        trust_remote_code=True)
    print(f"Loading BF16 teacher {args.teacher_dir} on {args.teacher_device}...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_dir, dtype=torch.bfloat16, device_map=args.teacher_device, trust_remote_code=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    batches = _stage1_batches(args, tok) if args.stage == 1 else _stage2_batches(args, tok)
    recover(student, teacher, batches, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

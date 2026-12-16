#!/usr/bin/env python3
"""Prepare a HF/PEFT LoRA adapter for the nefon-serve qwen4 engine (EXL3 Swift-Heretic).

The held-out kill-gate baseline (eval/baseline_heldout_v2_full.json, model id
"qwen4-base-nolora", port 4461) was produced by nefon-serve, NOT by the llama.cpp
fork.  nefon loads PEFT adapters directly (`--lora <dir>` with adapter_config.json +
*.safetensors, no GGUF), but its loader (csrc/runtime/model_weights.cu,
Qwen4ModelWeights::load_peft_lora) only understands the QSA attention projections
`layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj.lora_{A,B}` and SILENTLY IGNORES every
other tensor (e.g. mlp.shared_expert.*).

This script:
  1. resolves the adapter (local dir, "repo:subdir", or bare subdir of the default
     C1 pilot repo) and downloads it with huggingface_hub if needed,
  2. classifies every tensor into nefon-mapped (QSA q/k/v/o, complete quads, shapes
     checked against the engine's ModelConfig) and unmapped,
  3. measures ||scale * B @ A||_F per module group so the share of the adapter delta
     that nefon would drop is explicit,
  4. writes <out_root>/<name>/nefon/{adapter_config.json,adapter_model.safetensors}
     containing ONLY the mapped tensors, plus <out_root>/<name>/prepare_report.json.

Exit codes: 0 = everything mapped; 3 = unmapped tensors present (nefon dir is still
written, callers must opt in with --allow-partial / ALLOW_PARTIAL=1); 2 = hard error.
Run with the WSL venv that has safetensors + numpy + huggingface_hub, e.g.
  ~/AI/qwen4/venv-convert/bin/python -I prepare_nefon_lora.py gdn0x_r32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

DEFAULT_REPO = "hdbenni/swift-qwen4-c1-pilots-private"
DEFAULT_OUT_ROOT = "/home/hornung/AI/qwen4/models/lora-c-chain"

# nefon ModelConfig (include/model_config.hpp): QSA layers are every 4th layer.
QSA_LAYERS = list(range(3, 40, 4))
HIDDEN = 2048
SHAPES = {  # (A shape, B shape) with r substituted
    "q_proj": ((None, HIDDEN), (8192, None)),
    "k_proj": ((None, HIDDEN), (512, None)),
    "v_proj": ((None, HIDDEN), (512, None)),
    "o_proj": ((None, 4096), (HIDDEN, None)),
}
PREFIXES = ("base_model.model.model.language_model", "base_model.model.model",
            "model.language_model", "model")
KEY_RE = re.compile(r"^(?P<prefix>.*)\.layers\.(?P<layer>\d+)\.(?P<module>.+)\.lora_(?P<ab>[AB])\.weight$")


def resolve(spec: str, out_root: str) -> tuple[str, str]:
    """Return (name, local_dir_with_adapter_config)."""
    if os.path.isdir(spec):
        d = os.path.abspath(spec)
        return os.path.basename(d.rstrip("/")), d
    if ":" in spec:
        repo, sub = spec.split(":", 1)
    else:
        repo, sub = DEFAULT_REPO, spec
    sub = sub.strip("/")
    name = sub.replace("/", "_") or repo.split("/")[-1]
    hf_dir = os.path.join(out_root, name, "hf")
    from huggingface_hub import snapshot_download
    snapshot_download(repo, allow_patterns=[f"{sub}/*"] if sub else None, local_dir=hf_dir)
    local = os.path.join(hf_dir, sub) if sub else hf_dir
    if not os.path.exists(os.path.join(local, "adapter_config.json")):
        raise SystemExit(f"no adapter_config.json under {local}")
    return name, local


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("adapter", help="local PEFT dir | repo_id:subdir | subdir of " + DEFAULT_REPO)
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    ap.add_argument("--name", default="", help="override output name")
    ap.add_argument("--allow-partial", action="store_true",
                    help="exit 0 even if unmapped tensors are dropped")
    args = ap.parse_args()

    name, src = resolve(args.adapter, args.out_root)
    name = args.name or name
    cfg = json.load(open(os.path.join(src, "adapter_config.json"), encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    rslora = bool(cfg.get("use_rslora", False))
    scale = alpha / math.sqrt(r) if rslora else alpha / r
    if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        print("ERROR: DoRA / rank_pattern / alpha_pattern are not supported by nefon", file=sys.stderr)
        return 2

    tensors: dict[str, np.ndarray] = {}
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(src, fn), "np") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)

    mapped: dict[str, np.ndarray] = {}
    unmapped: list[str] = []
    groups: dict[tuple[int, str], dict[str, str]] = defaultdict(dict)
    for k in tensors:
        m = KEY_RE.match(k)
        if not m:
            unmapped.append(k)
            continue
        groups[(int(m["layer"]), m["module"])][m["ab"]] = k

    errors: list[str] = []
    qsa_seen: dict[int, set] = defaultdict(set)
    for (layer, module), ab in sorted(groups.items()):
        proj = module.split(".")[-1]
        is_qsa = (module.startswith("self_attn.") and module.count(".") == 1 and proj in SHAPES
                  and layer in QSA_LAYERS)
        prefix = KEY_RE.match(next(iter(ab.values())))["prefix"]
        if not is_qsa or prefix not in PREFIXES:
            unmapped.extend(ab.values())
            continue
        if set(ab) != {"A", "B"}:
            errors.append(f"layer {layer} {module}: missing lora_{'B' if 'A' in ab else 'A'}")
            continue
        (a0, a1), (b0, b1) = SHAPES[proj]
        A, B = tensors[ab["A"]], tensors[ab["B"]]
        if A.shape != (r, a1) or B.shape != (b0, r):
            errors.append(f"layer {layer} {module}: shape A{A.shape} B{B.shape} != A{(r, a1)} B{(b0, r)}")
            continue
        qsa_seen[layer].add(proj)
        for t in ab.values():
            mapped[t] = np.ascontiguousarray(tensors[t].astype(np.float32))
    for layer, projs in qsa_seen.items():
        if projs != set(SHAPES):
            errors.append(f"layer {layer}: partial QSA quad {sorted(projs)} (nefon throws)")

    # Delta-norm accounting per module group (what nefon applies vs. drops).
    def group_of(key: str) -> str:
        m = KEY_RE.match(key)
        return re.sub(r"\d+", "N", m["module"]) if m else key

    delta = defaultdict(float)
    for (layer, module), ab in groups.items():
        if set(ab) != {"A", "B"}:
            continue
        A = tensors[ab["A"]].astype(np.float32)
        B = tensors[ab["B"]].astype(np.float32)
        # ||B A||_F^2 = trace((A A^T)(B^T B)) - cheap for small r
        fro2 = float(np.sum((A @ A.T) * (B.T @ B))) * scale * scale
        delta[group_of(ab["A"])] += fro2
    mapped_groups = {group_of(k) for k in mapped}
    tot = sum(delta.values()) or 1.0
    dropped = sum(v for g, v in delta.items() if g not in mapped_groups)

    unmapped_groups = defaultdict(int)
    for k in unmapped:
        unmapped_groups[re.sub(r"\.\d+\.", ".N.", k)] += 1

    out_dir = os.path.join(args.out_root, name, "nefon")
    os.makedirs(out_dir, exist_ok=True)
    if errors:
        print("ERROR:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 2
    if not mapped:
        print("ERROR: no nefon-mappable QSA tensors in adapter", file=sys.stderr)
        return 2
    ncfg = dict(cfg)
    ncfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    ncfg["nefon_note"] = "filtered by prepare_nefon_lora.py: QSA q/k/v/o only"
    json.dump(ncfg, open(os.path.join(out_dir, "adapter_config.json"), "w"), indent=2)
    save_file(mapped, os.path.join(out_dir, "adapter_model.safetensors"))

    report = {
        "name": name, "source": src, "nefon_dir": out_dir,
        "r": r, "lora_alpha": alpha, "use_rslora": rslora, "eff_scale": round(scale, 4),
        "n_tensors": len(tensors), "n_mapped": len(mapped), "n_unmapped": len(unmapped),
        "qsa_layers_mapped": sorted(qsa_seen),
        "unmapped_groups": dict(sorted(unmapped_groups.items())),
        "delta_fro2_by_group": {g: round(v, 6) for g, v in sorted(delta.items())},
        "dropped_delta_energy_pct": round(100.0 * dropped / tot, 2),
    }
    json.dump(report, open(os.path.join(args.out_root, name, "prepare_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))
    if unmapped:
        print(f"\nWARNING: {len(unmapped)} tensors are NOT applied by nefon "
              f"({report['dropped_delta_energy_pct']}% of the adapter's ||dW||_F^2).", file=sys.stderr)
        return 0 if args.allow_partial else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

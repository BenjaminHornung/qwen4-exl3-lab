#!/usr/bin/env python3
"""
Recipe BPW / VRAM verifier + measured per-tensor sensitivity optimiser for Qwen4-35B-A3B.

Two modes
---------
1. ``--check-recipes`` (default, CPU-only, no model needed)

   Computes the exact parameter-weighted BPW of every ``exl3_v5/recipes/*.yaml``
   from the documented Qwen4-35B-A3B layout and checks it against the recipe's
   ``target_bpw``.  Also prints the estimated VRAM footprint (weights + KV +
   scratch) for the recipe's context length.

   BPW convention: ``target_bpw`` describes the *trunk* assignment in the YAML
   (routed experts + shared expert + GDN + QSA).  ``lm_head`` (``head_bits``) and
   the MTP layers (``-mb``) are reported separately and added only to the VRAM
   footprint, exactly as ExLlamaV3 treats them.

   Per-tensor EXL3 storage is modelled exactly: a 256-weight tile stores
   ``16 * K`` uint16 words (= K bits/weight) plus one fp16 ``suh`` per input
   channel and one fp16 ``svh`` per output channel, i.e.
   ``K + 16 * (in + out) / (in * out)`` bits/weight.

2. ``--measure`` (GPU, ~3-8 CU on Colab)

   Loads the merged BF16 model, captures per-family input Hessians on a bounded
   calibration set, evaluates a K=1,2,3 proxy distortion per tensor family, and
   greedily solves the marginal-distortion-per-bit knapsack to emit
   ``rtx4070s_2bpw_measured.yaml`` / ``rtx4070s_1p8bpw_measured.yaml``.

   Multi-BPW constraints enforced (Nefon):
     * routed ``gate_proj`` and ``up_proj`` of one layer share one bitwidth;
     * all 256 experts of a layer's projection share one bitwidth.

Usage
-----
    python exl3_v5/measure_sensitivity.py --check-recipes
    python exl3_v5/measure_sensitivity.py --measure --model-dir /path/to/merged_bf16 \
        --cal-data nariq_cal_qwen4.safetensors --targets 2.05 1.80
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys

# ---------------------------------------------------------------------------
# Qwen4-35B-A3B layout (from the published config; used for exact BPW math)
# ---------------------------------------------------------------------------
MODEL_SPEC = {
    "layers": 40,
    "experts": 256,
    "hidden": 2048,
    "expert_interm": 512,
    "shared_params": 0.13e9,   # always-active shared expert, total over 40L
    "gdn_params": 1.0e9,       # linear_attn (GDN), total over 40L
    "qsa_params": 0.28e9,      # self_attn (QSA), total over 40L
    "head_shape": (248320, 2048),  # lm_head / embed_tokens
    "mtp_params": 0.85e9,      # MTP layer(s), quantized with -mb
    "head_bits": 6,
    "mtp_bits": 4,
}

KV_BYTES_PER_TOKEN = 13.65 * (1 << 20) / 4096  # kvarn-k4v2: 13.65 MiB per 4K chunk


def _overhead_bpw(k: int, n: int) -> float:
    """EXL3 scale overhead in bits/weight: fp16 suh (k) + fp16 svh (n) per k*n weights."""
    return 16.0 * (k + n) / max(k * n, 1)




# ---------------------------------------------------------------------------
# Recipe parsing / model accounting
# ---------------------------------------------------------------------------
def parse_recipe(path: str) -> dict:
    """Minimal YAML reader for the recipe subset (no PyYAML dependency)."""
    out = {"target_bpw": None, "head_bits": None, "mtp_bits": None, "tensors": []}
    in_tensors = False
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if not line[0].isspace():
                key, _, val = line.partition(":")
                key, val = key.strip(), val.strip()
                if key == "tensors":
                    in_tensors = True
                elif key == "target_bpw":
                    out["target_bpw"] = float(val)
                elif key == "head_bits":
                    out["head_bits"] = int(val)
                elif key == "mtp_bits":
                    out["mtp_bits"] = int(val)
                elif key in ("achieved_bpw", "base_bits"):
                    out[key] = float(val)
                continue
            if in_tensors:
                m = re.match(r'\s*"([^"]+)"\s*:\s*([0-9.]+)', line)
                if m:
                    out["tensors"].append((m.group(1), float(m.group(2))))
    return out


def write_recipe(path: str, header: str, target_bpw: float, tensors: list[tuple[str, float]],
                 head_bits: int = 6, mtp_bits: int = 4) -> None:
    lines = [header.rstrip(), f"target_bpw: {target_bpw:.2f}", f"head_bits: {head_bits}",
             f"mtp_bits: {mtp_bits}", "tensors:"]
    for pat, bits in tensors:
        bits_s = str(int(bits)) if float(bits).is_integer() else str(bits)
        lines.append(f'  "{pat}": {bits_s}')
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def family_entries():
    """(name, numel, kind, shape) for every trunk tensor family.

    Routed experts are expanded per layer/projection (overhead is exact); dense
    families are lumped with a representative 0.04 bpw scale overhead.
    """
    s = MODEL_SPEC
    L, E, Hh, I = s["layers"], s["experts"], s["hidden"], s["expert_interm"]
    entries = []
    for l in range(L):
        for proj in ("gate_proj", "up_proj"):
            entries.append((f"model.layers.{l}.mlp.experts.*.{proj}", E * Hh * I, "routed", (Hh, I)))
        entries.append((f"model.layers.{l}.mlp.experts.*.down_proj", E * I * Hh, "routed", (I, Hh)))
        entries.append((f"model.layers.{l}.mlp.shared_expert.*", s["shared_params"] / L, "shared", None))
        entries.append((f"model.layers.{l}.linear_attn.*", s["gdn_params"] / L, "gdn", None))
        entries.append((f"model.layers.{l}.self_attn.*", s["qsa_params"] / L, "qsa", None))
    return entries




def resolve_bits(recipe: dict, key: str, default: float = 4.0) -> float:
    bits = default
    for pat, b in recipe["tensors"]:
        if fnmatch.fnmatch(key, pat):
            bits = b
    return bits


def trunk_bpw(recipe: dict, verbose: bool = False, with_overhead: bool = True):
    total_numel = 0.0
    total_bits = 0.0
    per_family: dict[str, list[float]] = {}
    for name, numel, kind, shape in family_entries():
        K = resolve_bits(recipe, name)
        ovh = (_overhead_bpw(*shape) if shape else 0.04) if with_overhead else 0.0
        bits = numel * (K + ovh)
        total_numel += numel
        total_bits += bits
        per_family.setdefault(kind, [0.0, 0.0])
        per_family[kind][0] += numel
        per_family[kind][1] += bits
    bpw = total_bits / total_numel
    if verbose:
        for k, (n, b) in per_family.items():
            print(f"    {k:8s}: {n / 1e9:7.3f} B params -> {b / n:5.3f} bpw")
    return bpw, total_numel


def full_bpw(recipe: dict) -> float:
    bpw_t, n_t = trunk_bpw(recipe)
    s = MODEL_SPEC
    k, n = s["head_shape"]
    head_bits = (recipe.get("head_bits") or s["head_bits"]) + _overhead_bpw(k, n)
    mtp_bits = (recipe.get("mtp_bits") or s["mtp_bits"]) + 0.04
    total = n_t * bpw_t + k * n * head_bits + s["mtp_params"] * mtp_bits
    return total / (n_t + k * n + s["mtp_params"])


def estimate_vram_gib(recipe: dict, context: int, kv_bytes_per_token: float = KV_BYTES_PER_TOKEN,
                     scratch_gib: float = 0.55, runtime_gib: float = 0.45) -> dict:
    """Weights VRAM for the quantized checkpoint + KV cache + scratch."""
    s = MODEL_SPEC
    bpw_t, n_t = trunk_bpw(recipe)
    k, n = s["head_shape"]
    head_bits = (recipe.get("head_bits") or s["head_bits"]) + _overhead_bpw(k, n)
    mtp_bits = (recipe.get("mtp_bits") or s["mtp_bits"]) + 0.04
    bits = n_t * bpw_t + k * n * head_bits + s["mtp_params"] * mtp_bits
    weights = bits / 8 / (1 << 30)
    kv = context * kv_bytes_per_token / (1 << 30)
    return {
        "weights_gib": weights,
        "kv_gib": kv,
        "scratch_gib": scratch_gib,
        "runtime_gib": runtime_gib,
        "total_gib": weights + kv + scratch_gib + runtime_gib,
    }


# ---------------------------------------------------------------------------
# --check-recipes
# ---------------------------------------------------------------------------
def check_recipes(recipes_dir: str, tol: float = 0.02) -> int:
    files = sorted(f for f in os.listdir(recipes_dir) if f.endswith(".yaml"))
    if not files:
        print(f"No recipes in {recipes_dir}")
        return 1
    contexts = {"super4_24gb.yaml": 360 * 1024, "mid3_16gb.yaml": 192 * 1024,
                "rtx4070s_2bpw_256k.yaml": 256 * 1024, "rtx4070s_1p8bpw_360k.yaml": 360 * 1024}
    bad = 0
    print(f"{'recipe':32s} {'target':>7s} {'nominal':>7s} {'stored':>7s} {'full':>7s} {'head':>5s} {'mtp':>4s} "
          f"{'weights':>8s} {'KV':>6s} {'total':>7s}  status")
    print("-" * 126)
    for f in files:
        path = os.path.join(recipes_dir, f)
        r = parse_recipe(path)
        if r["target_bpw"] is None:
            print(f"{f:32s}  !! missing target_bpw")
            bad += 1
            continue
        b_nom, _ = trunk_bpw(r, with_overhead=False)
        b, _ = trunk_bpw(r)
        fb = full_bpw(r)
        ctx = contexts.get(f, 128 * 1024)
        v = estimate_vram_gib(r, ctx)
        ok = abs(b_nom - r["target_bpw"]) <= tol
        bad += 0 if ok else 1
        print(f"{f:32s} {r['target_bpw']:7.3f} {b_nom:7.3f} {b:7.3f} {fb:7.3f} "
              f"{(r.get('head_bits') or MODEL_SPEC['head_bits']):5d} {(r.get('mtp_bits') or MODEL_SPEC['mtp_bits']):4d} "
              f"{v['weights_gib']:7.2f}G {v['kv_gib']:5.2f}G {v['total_gib']:6.2f}G  "
              f"{'OK' if ok else 'MISMATCH'}")
    if bad:
        print(f"\n{bad} recipe(s) outside ±{tol} bpw of target.")
    else:
        print("\nAll recipes match their target BPW within tolerance.")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------------------
# --measure (GPU)
# ---------------------------------------------------------------------------
def _hadamard_quant_proxy(w, K: int, block: int = 128) -> "torch.Tensor":
    """Cheap stand-in for EXL3: block absmax symmetric quant, K bits, no rotation."""
    import torch
    out = torch.empty_like(w)
    for a in range(0, w.shape[1], block):
        b = min(a + block, w.shape[1])
        blk = w[:, a:b]
        qmax = float(2 ** (K - 1) - 1)
        scale = blk.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        out[:, a:b] = (blk / scale).round().clamp(-qmax - 1, qmax) * scale
    return out


def _hessian_distortion(w, H, K: int) -> float:
    import torch
    with torch.no_grad():
        wq = _hadamard_quant_proxy(w.float(), K)
        E = w.float() - wq
        num = ((E @ H) * E).sum().item()
        den = ((w.float() @ H) * w.float()).sum().item()
        return max(num / max(den, 1e-30), 1e-12)


def _build_device_map_pin_ple_cpu(model_dir: str):
    """Everything on cuda:0 except the ~40 GiB PLE ngram table (CPU RAM), as in train_thinking_lora.py."""
    from transformers import AutoConfig
    from huggingface_hub import hf_hub_download
    _ = AutoConfig.from_pretrained(model_dir)
    dmap = {"": 0}
    try:
        idx_p = hf_hub_download(model_dir, "model.safetensors.index.json")
        wm = json.load(open(idx_p))["weight_map"]
        prefixes = sorted({".".join(k.split(".")[:-1]) for k in wm
                           if "ngram" in k.lower() or "per_layer_token_embd" in k.lower()})
        for p in prefixes:
            dmap[p] = "cpu"
            dmap[p.replace("model.language_model.", "model.")] = "cpu"
    except Exception as e:  # noqa: BLE001
        print(f" !! Could not inspect safetensors index ({e}); PLE stays on GPU", flush=True)
    return dmap


def _load_cal_rows(path: str, rows: int, cols: int):
    import torch
    from safetensors.torch import load_file
    d = load_file(path)
    ids, lengths = d["input_ids"], d.get("lengths")
    n = min(rows, ids.shape[0])
    if lengths is None:
        return ids[:n, :cols]
    out = torch.zeros((n, cols), dtype=torch.long)
    for i in range(n):
        m = min(cols, int(lengths[i]))
        out[i, :m] = ids[i, :m]
    return out


def measure(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"== Measuring sensitivities on {dev} ==", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        device_map=_build_device_map_pin_ple_cpu(args.model_dir),
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cal = _load_cal_rows(args.cal_data, args.cal_rows, args.cal_cols) if args.cal_data else None
    if cal is None:
        raise SystemExit("--measure needs --cal-data (build it with build_nariq_cal.py)")
    cal = cal.to(dev)

    # ---- capture per-family input Hessians --------------------------------
    H: dict[str, torch.Tensor] = {}
    captured: dict[str, int] = {}
    handles = []

    def group_of(name: str) -> str | None:
        m = re.search(r"layers\.(\d+)\.", name)
        layer = int(m.group(1)) if m else None
        if ".shared_expert." in name and layer is not None:
            return f"L{layer}.shared"
        if ".linear_attn." in name and layer is not None:
            return f"L{layer}.gdn"
        if ".self_attn." in name and layer is not None:
            return f"L{layer}.qsa"
        if ".experts." in name and layer is not None:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if name.endswith(proj):
                    fam = "gu" if proj in ("gate_proj", "up_proj") else "down"
                    return f"L{layer}.{fam}"
        return None

    def hook(mod, inp, out, name):
        g = group_of(name)
        if g is None or not inp or not isinstance(inp[0], torch.Tensor):
            return
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
        cap = args.cal_tokens
        if captured.get(g, 0) >= cap:
            return
        x = x[: cap - captured.get(g, 0)]
        if x.shape[0] == 0:
            return
        if g not in H:
            H[g] = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float32)
        H[g] += x.T @ x
        captured[g] = captured.get(g, 0) + x.shape[0]

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and group_of(name) is not None:
            handles.append(mod.register_forward_hook(lambda m, i, o, n=name: hook(m, i, o, n)))

    with torch.no_grad():
        for i in range(cal.shape[0]):
            n = int((cal[i] != tok.pad_token_id).sum()) if tok.pad_token_id is not None else cal.shape[1]
            n = max(n, 1)
            model(input_ids=cal[i:i + 1, :n].to(dev), use_cache=False)
            if (i + 1) % 16 == 0:
                print(f"  captured {i + 1}/{cal.shape[0]} rows", flush=True)
    for h in handles:
        h.remove()
    print(f"  Hessian families: {len(H)}", flush=True)

    # ---- proxy distortion per family and bit width -----------------------
    weights = dict(model.named_parameters())
    groups = []  # (name, numel, {K: distortion})
    for l in range(MODEL_SPEC["layers"]):
        for fam, proj_names in (("gu", ("gate_proj", "up_proj")), ("down", ("down_proj",))):
            g = f"L{l}.{fam}"
            if g not in H:
                continue
            numel = 0
            dist: dict[int, list[float]] = {}
            for proj in proj_names:
                for e in range(args.experts_per_layer_sample):
                    needle = f"layers.{l}.mlp.experts.{e}.{proj}.weight"
                    w = next((v for k, v in weights.items() if k.endswith(needle)), None)
                    if w is None:
                        break
                    w = w.detach().float()
                    numel += w.numel()
                    for K in (1, 2, 3):
                        dist.setdefault(K, []).append(_hessian_distortion(w, H[g], K))
            if numel:
                groups.append((g, numel, {K: sum(v) / len(v) for K, v in dist.items()}))
        for fam in ("shared", "gdn", "qsa"):
            g = f"L{l}.{fam}"
            if g not in H:
                continue
            names = [n for n in weights if f"layers.{l}." in n and group_of(n) == g]
            if not names:
                continue
            numel = sum(weights[n].numel() for n in names)
            dist = {K: sum(_hessian_distortion(weights[n].detach().float(), H[g], K) for n in names) / len(names)
                    for K in (1, 2, 3)}
            groups.append((g, numel, dist))

    # ---- greedy marginal-distortion knapsack -----------------------------
    def solve(target_bpw: float, max_bits: int = 4, min_bits: int = 1):
        budget = target_bpw * sum(n for _, n, _ in groups)
        bits = {g: min_bits for g, _, _ in groups}
        spent = sum(n * min_bits for g, n, _ in groups)
        dist = {g: d[min_bits] for g, _, d in groups}
        while True:
            best = None
            for g, n, d in groups:
                k = bits[g]
                if k >= max_bits or (k + 1) not in d:
                    continue
                gain = dist[g] - d[k + 1]
                if gain <= 0:
                    continue
                score = gain / n
                if best is None or score > best[0]:
                    best = (score, g, n, gain)
            if best is None:
                break
            _, g, n, gain = best
            if spent + n > budget:
                break
            bits[g] += 1
            spent += n
            dist[g] -= gain
        return bits

    targets = [float(t) for t in args.targets]
    out_specs = [("rtx4070s_2bpw_measured.yaml", targets[0]),
                 ("rtx4070s_1p8bpw_measured.yaml", targets[1] if len(targets) > 1 else targets[0] - 0.25)]
    os.makedirs(args.out_dir, exist_ok=True)
    for fname, target in out_specs:
        bits = solve(target)
        from collections import Counter
        bits = solve(target)
        gu = {int(g[1:].split(".")[0]): bits[g] for g in bits if g.endswith(".gu")}
        dn = {int(g[1:].split(".")[0]): bits[g] for g in bits if g.endswith(".down")}
        tensors: list[tuple[str, float]] = []
        if gu:
            base = Counter(gu.values()).most_common(1)[0][0]
            tensors.append(("*.experts.*", base))
            for l in sorted(gu):
                if gu[l] != base:
                    tensors.append((f"*.layers.{l}.mlp.experts.*.gate_proj", gu[l]))
                    tensors.append((f"*.layers.{l}.mlp.experts.*.up_proj", gu[l]))
        for l in sorted(dn):
            tensors.append((f"*.layers.{l}.mlp.experts.*.down_proj", dn[l]))
        for fam, pat in (("shared", "*.shared_expert.*"), ("gdn", "*.linear_attn.*"), ("qsa", "*.self_attn.*")):
            vals = [bits[g] for g in bits if g.endswith("." + fam)]
            if vals:
                tensors.append((pat, Counter(vals).most_common(1)[0][0]))
        r = {"target_bpw": target, "head_bits": 6, "mtp_bits": 4, "tensors": tensors}
        actual, _ = trunk_bpw(r)
        path = os.path.join(args.out_dir, fname)
        write_recipe(path, f"# MEASURED by measure_sensitivity.py -- target trunk bpw {target:.2f} "
                          f"(computed {actual:.3f}), head 6-bit, MTP -mb 4", actual, tensors)
        print(f"Wrote {path}  target={target:.3f} computed={actual:.3f}", flush=True)
    return 0


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-recipes", action="store_true", help="CPU: verify recipe BPW/VRAM (default)")
    ap.add_argument("--recipes-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipes"))
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--measure", action="store_true", help="GPU: measured sensitivity pass + knapsack")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cal-data", default=None, help="packed calibration safetensors (build_nariq_cal.py)")
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--cal-cols", type=int, default=4096)
    ap.add_argument("--cal-tokens", type=int, default=8192, help="max tokens per Hessian family")
    ap.add_argument("--experts-per-layer-sample", type=int, default=4)
    ap.add_argument("--targets", nargs="+", default=["2.05", "1.80"])
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipes"))
    args = ap.parse_args()
    if args.measure:
        if not args.model_dir:
            raise SystemExit("--measure needs --model-dir")
        return measure(args)
    return check_recipes(args.recipes_dir, args.tol)


if __name__ == "__main__":
    sys.exit(main())

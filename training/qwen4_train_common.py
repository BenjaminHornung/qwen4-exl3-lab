#!/usr/bin/env python3
"""Shared Qwen4-35B-A3B QLoRA loading helpers for the Tier-2 OPSDC and Tier-3 GRPO trainers.

This is a port of the device-map / LoRA-target logic that made the Tier-1 trainer
(`training/train_thinking_lora.py`, commits 79e6d0d + 7071aba) fit on a 95 GiB G4:

* An explicit **module-level** device_map is built from a meta skeleton. ONLY
  `model.layers.1.ple.ple_embedding.ngram_embedding.weight` (38 GiB, 160M x 128) is left
  unmapped, so it stays on CPU with no accelerate hook. Every other param/buffer-owning
  module maps to GPU 0. A `{"": 0}` root entry (the old `build_device_map_pin_ple_cpu`)
  makes accelerate install a place_submodules hook that pulls the whole model, PLE
  included, onto CUDA -> OOM.
* The small PLE buffers are pinned to GPU by **exact buffer name** (a module key for
  `...ple_embedding` would prefix-match the huge child weight).
* Params4bit / Linear4bit diagnostics after load.
* Lightweight k-bit prep: freeze + gradient checkpointing + input grads. We deliberately do
  NOT call `peft.prepare_model_for_kbit_training`, which upcasts every non-quantized
  parameter to fp32, including the 38 GiB CPU BF16 ngram table (-> 76 GiB host RAM).

The LoRA target regex is kept byte-identical to `train_thinking_lora.build_target_regex`
(tests/test_tier2_c3_cpu.py asserts this), so a Tier-1 adapter resumed here addresses the
same QSA + shared-expert (+ optional GDN) modules.
"""
from __future__ import annotations

import json
import os

import torch

MODEL_ID = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"

BASE_TARGET_PARTS = (
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)",
)
GDN_TARGET_PART = r"linear_attn\.(in_proj_qkv|out_proj)"

PLE_EMBED = "model.layers.1.ple.ple_embedding"
NGRAM_MOD = PLE_EMBED + ".ngram_embedding"

BNB_SKIP_MODULES = ["ngram_embedding", "ple_embedding", "ple", "lm_head", "embed_tokens",
                    "mlp.gate", "visual", "mtp"]


def log(msg):
    print(msg, flush=True)


def build_target_regex(gdn_lr_mult: float = 0.4, extra_parts=None) -> str:
    """LoRA target regex; ``gdn_lr_mult == 0`` drops linear_attn.* entirely (GDN=0x)."""
    parts = list(BASE_TARGET_PARTS)
    if gdn_lr_mult > 0:
        parts.append(GDN_TARGET_PART)
    parts.extend(extra_parts or [])
    return ".*(" + "|".join(parts) + ")$"


# --------------------------------------------------------------------------------------
# Device map
# --------------------------------------------------------------------------------------
def device_map_from_names(param_names, buffer_names, ple_embed=PLE_EMBED, ngram_mod=NGRAM_MOD):
    """Pure function (unit-tested on CPU): module-level GPU map that leaves only ngram_mod on CPU."""
    params = [n for n in param_names if "." in n]
    buffers = [n for n in buffer_names if "." in n]
    owners = {n.rsplit(".", 1)[0] for n in params} | {n.rsplit(".", 1)[0] for n in buffers}
    dmap = {}
    for mod in sorted(owners):
        if mod in (ple_embed, ngram_mod):
            continue
        dmap[mod] = 0
    for buf in buffers:
        if buf.startswith(ple_embed + ".") and not buf.startswith(ngram_mod + "."):
            dmap[buf] = 0
    return dmap


def build_device_map_pin_ple_cpu(model_id: str = MODEL_ID):
    """Explicit GPU device_map built from a meta skeleton (see module docstring)."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(cfg)
    dmap = device_map_from_names([n for n, _ in skeleton.named_parameters()],
                                 [n for n, _ in skeleton.named_buffers()])
    del skeleton
    if any(k == "" for k in dmap):
        raise RuntimeError("device_map must not contain a root '' entry (accelerate place_submodules hook)")
    log(f"[DeviceMap] Explicit GPU map for {len(dmap)} entries; only ngram_embedding stays on CPU "
        f"(no hooks, single-device dispatch skipped)")
    return dmap


def make_bnb_config():
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=True,
        llm_int8_skip_modules=list(BNB_SKIP_MODULES),
    )


def load_tokenizer(model_id: str = MODEL_ID):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    return tok


def load_qwen4_nf4(model_id: str = MODEL_ID, gradient_checkpointing: bool = True):
    """4-bit NF4 backbone, PLE ngram table on CPU, frozen, ready for LoRA."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    bnb_cfg = make_bnb_config()
    dmap = build_device_map_pin_ple_cpu(model_id)
    log(f"[Model] Loading {model_id} in 4-bit NF4 (only the PLE ngram_embedding weight on CPU)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_cfg,
                                                     device_map=dmap, dtype=torch.bfloat16)
    except Exception as e:  # noqa: BLE001
        log(f"[Model] AutoModelForCausalLM fallback ({type(e).__name__}: {e}) -> AutoModelForImageTextToText")
        model = AutoModelForImageTextToText.from_pretrained(model_id, quantization_config=bnb_cfg,
                                                            device_map=dmap, dtype=torch.bfloat16)
    log_load_diagnostics(model)
    for p in model.parameters():
        p.requires_grad_(False)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model


def log_load_diagnostics(model):
    if torch.cuda.is_available():
        log(f"[VRAM] Post-load allocated={torch.cuda.memory_allocated() / 1e9:.2f} GiB "
            f"reserved={torch.cuda.memory_reserved() / 1e9:.2f} GiB")
    n_params = sum(1 for _ in model.parameters())
    n_4bit = sum(1 for p in model.parameters() if type(p).__name__ == "Params4bit")
    n_lin4 = sum(1 for m in model.modules() if type(m).__name__.startswith("Linear4bit"))
    log(f"[Quant] Params4bit={n_4bit}/{n_params} | bnb_linear4bit={n_lin4}")
    for name, p in model.named_parameters():
        if name.endswith("ngram_embedding.weight"):
            log(f"[PLE] {name} device={p.device} dtype={p.dtype} shape={tuple(p.shape)}")


# --------------------------------------------------------------------------------------
# Adapter resolution / loading
# --------------------------------------------------------------------------------------
def parse_adapter_spec(spec: str, subdir: str = ""):
    """Return (kind, repo_or_path, subfolder).

    Accepted forms:
      /content/tier1_lora                                  -> local dir
      hdbenni/swift-qwen4-tier1-lora-private/c2_gdn0x_r32  -> HF repo + subfolder
      hdbenni/swift-qwen4-tier1-lora-private:c2_gdn0x_r32  -> HF repo + subfolder
      hf://hdbenni/swift-qwen4-tier1-lora-private/c2_x     -> HF repo + subfolder
      hdbenni/swift-qwen4-tier1-lora-private  (+ subdir=c2_x)
    """
    spec = (spec or "").strip()
    if not spec:
        return "none", "", ""
    if os.path.isdir(spec):
        return "local", spec, ""
    s = spec[len("hf://"):] if spec.startswith("hf://") else spec
    if ":" in s:
        repo, sub = s.split(":", 1)
    else:
        parts = [p for p in s.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"adapter spec {spec!r} is neither a local dir nor an HF repo id")
        repo, sub = "/".join(parts[:2]), "/".join(parts[2:])
    sub = "/".join(p for p in (sub.strip("/"), (subdir or "").strip("/")) if p)
    return "hf", repo, sub


def resolve_adapter(spec: str, subdir: str = "", token: str | None = None) -> str:
    """Download (if needed) and return a local directory containing adapter_config.json."""
    kind, where, sub = parse_adapter_spec(spec, subdir)
    if kind == "none":
        return ""
    if kind == "local":
        path = os.path.join(where, subdir) if subdir else where
    else:
        from huggingface_hub import snapshot_download
        token = token or os.environ.get("HF_TOKEN") or None
        allow = [f"{sub}/*"] if sub else None
        root = snapshot_download(repo_id=where, allow_patterns=allow, token=token)
        path = os.path.join(root, sub) if sub else root
        log(f"[LoRA] Downloaded adapter {where}/{sub} -> {path}")
    if not os.path.isfile(os.path.join(path, "adapter_config.json")):
        raise FileNotFoundError(f"no adapter_config.json under {path} (spec={spec!r}, subdir={subdir!r})")
    return path


def check_adapter_targets(adapter_dir: str):
    """Log the adapter's target modules and confirm they are the Tier-1 QSA + shared-expert set."""
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tm = cfg.get("target_modules")
    tm_s = tm if isinstance(tm, str) else json.dumps(tm)
    known = {build_target_regex(0.0): "QSA+shared (GDN=0x)", build_target_regex(0.4): "QSA+shared+GDN"}
    kind = known.get(tm_s)
    if kind is None:
        has_qsa = "self_attn" in tm_s and "shared_expert" in tm_s
        kind = "CUSTOM" + ("" if has_qsa else " (WARNING: no QSA/shared_expert targets!)")
    log(f"[LoRA] adapter r={cfg.get('r')} alpha={cfg.get('lora_alpha')} rslora={cfg.get('use_rslora')} "
        f"targets={kind}")
    return cfg, kind


def first_adapter_name(model):
    cfg = getattr(model, "peft_config", {}) or {}
    return next(iter(cfg), "default")


def lora_param_groups(model, adapter_name: str | None = None):
    """(main, gdn) trainable params: 1.0x QSA + shared expert, gdn_lr_mult for linear_attn.*

    With ``adapter_name`` only that adapter's LoRA tensors are returned (multi-adapter models,
    e.g. a frozen teacher copy next to the trainable student)."""
    main_params, gdn_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if adapter_name and f".{adapter_name}." not in name:
            continue
        (gdn_params if "linear_attn." in name else main_params).append(p)
    return main_params, gdn_params

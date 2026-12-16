#!/usr/bin/env python3
"""
Gate G0: Verify Qwen4MoeForConditionalGeneration (GDN + QSA + HC4 + PLE) loads natively in
Hugging Face transformers 5.x + PEFT, inspect exact module names, test Full-Backbone LoRA
(QSA + Shared Expert + GDN in/out; router & GDN gates FROZEN!), and benchmark forward+backward
speed & VRAM on RX 7900 XTX (0.00 CU!).
"""
import os, sys, time, json
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model

print("=" * 98, flush=True)
print("GATE G0: QWEN4-MOE (GDN + QSA + HC4 + PLE) TRANSFORMERS + PEFT COMPAT & SPEED CHECK", flush=True)
print("=" * 98, flush=True)
print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GiB | PyTorch: {torch.__version__} | transformers: {transformers.__version__}", flush=True)

# Load local config.json directly (instant, 0 network!)
CFG_DIR = "/mnt/e/AI/swift-heretic-exl3/out"
cfg = AutoConfig.from_pretrained(CFG_DIR)
tc = getattr(cfg, "text_config", cfg)
print(f"[G0] Config class: {type(cfg).__name__} | text_config: {type(tc).__name__}", flush=True)
print(f"[G0] hidden={tc.hidden_size}, layers={tc.num_hidden_layers}, experts={getattr(tc,'num_experts',None)}, top_k={getattr(tc,'num_experts_per_tok',None)}, hc_count={getattr(tc,'hc_count',None)}", flush=True)

# Shrink to 4-layer proxy (3 GDN + 1 QSA) keeping exact hidden=2048, 256 experts, HC=4!
tc.num_hidden_layers = 4
if hasattr(tc, "layer_types") and tc.layer_types:
    tc.layer_types = tc.layer_types[:4]
# Shrink ngram_vocab_size_base (10,000,000 * 16 * 128 * 2B = 40 GiB BF16!) for the 4L VRAM proxy
# IMPORTANT TRAINING FINDING: On 1x H100 80GB, frozen ngram_embedding (40 GiB BF16) MUST stay in CPU Host RAM!
if hasattr(tc, "ngram_vocab_size_base") and tc.ngram_vocab_size_base > 8192:
    print(f"[G0] Note: ngram_vocab_size_base={tc.ngram_vocab_size_base} (~40 GiB BF16! Must live in CPU RAM during training; shrinking to 8192 for 4L proxy)", flush=True)
    tc.ngram_vocab_size_base = 8192
if hasattr(tc, "num_nextn_predict_layers"):
    print(f"[G0] MTP layers in config: {tc.num_nextn_predict_layers}", flush=True)

t0 = time.time()
try:
    model = AutoModelForCausalLM.from_config(tc, dtype=torch.bfloat16)
    print(f"[G0] AutoModelForCausalLM.from_config(tc) OK in {time.time()-t0:.1f}s -> {type(model).__name__}", flush=True)
except Exception as e:
    print(f"[G0] AutoModelForCausalLM failed ({type(e).__name__}: {e}), trying AutoModelForImageTextToText...", flush=True)
    model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    print(f"[G0] AutoModelForImageTextToText OK in {time.time()-t0:.1f}s -> {type(model).__name__}", flush=True)

# Inspect exact module & parameter names in Layer 0 (GDN) and Layer 3 (QSA)
l0_lin = sorted({n for n, m in model.named_modules() if "layers.0." in n and isinstance(m, torch.nn.Linear)})
l3_lin = sorted({n for n, m in model.named_modules() if "layers.3." in n and isinstance(m, torch.nn.Linear)})
print(f"[G0] Layer 0 (GDN) Linear modules ({len(l0_lin)}):", [x.split("layers.0.")[1] for x in l0_lin[:20]], flush=True)
print(f"[G0] Layer 3 (QSA) Linear modules ({len(l3_lin)}):", [x.split("layers.3.")[1] for x in l3_lin[:20]], flush=True)

l0_p = [(n.split("layers.0.")[1], tuple(p.shape)) for n, p in model.named_parameters() if "layers.0." in n]
l3_p = [(n.split("layers.3.")[1], tuple(p.shape)) for n, p in model.named_parameters() if "layers.3." in n]
print(f"[G0] Layer 0 params ({len(l0_p)}): {l0_p[:22]}", flush=True)
print(f"[G0] Layer 3 params ({len(l3_p)}): {l3_p[:22]}", flush=True)

tot_p = sum(p.numel() for p in model.parameters())
print(f"[G0] 4L proxy params: {tot_p/1e9:.2f}B ({tot_p*2/1024**3:.2f} GiB BF16)", flush=True)

model = model.to("cuda")
if hasattr(model, "gradient_checkpointing_enable"):
    model.gradient_checkpointing_enable()

# Attach exact recommended Full-Backbone LoRA (QSA q/k/v/o + Shared Expert gate/up/down + GDN in_proj_qkv/out_proj; NO gates/router/experts!)
target_regex = r".*(self_attn\.(q_proj|k_proj|v_proj|o_proj)|shared_expert\.(gate_proj|up_proj|down_proj)|linear_attn\.(in_proj_qkv|in_proj_qkvz|out_proj))$"
lcfg = LoraConfig(r=32, lora_alpha=64, target_modules=target_regex, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
peft_model = get_peft_model(model, lcfg)

matched = sorted({n.split(".lora_")[0] for n, p in peft_model.named_parameters() if p.requires_grad})
trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
print(f"[G0] Matched LoRA modules ({len(matched)} in 4L):", matched[:16], flush=True)
print(f"[G0] Trainable params (4L): {trainable/1e6:.2f}M -> ~{trainable*10/1e6:.1f}M for 40L!", flush=True)

peft_model.train()
opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-4)
seq_len = 2048
inp = torch.randint(10, 50000, (1, seq_len), device="cuda")
torch.cuda.reset_peak_memory_stats()

times = []
for step in range(4):
    ts = time.time()
    opt.zero_grad(set_to_none=True)
    out = peft_model(input_ids=inp, labels=inp, use_cache=False)
    loss = out.loss
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_([p for p in peft_model.parameters() if p.requires_grad], 1.0)
    opt.step()
    torch.cuda.synchronize()
    dt = time.time() - ts
    if step >= 1:
        times.append(dt)
    print(f"  step {step}: loss={loss.item():.4f} | gnorm={float(gnorm):.4f} | dt={dt:.3f}s ({seq_len/dt:.0f} tok/s on 4L)", flush=True)

avg_dt = sum(times) / len(times)
peak_gb = torch.cuda.max_memory_allocated() / 1024**3
print(f"\n[G0-VERDICT] 4L avg={avg_dt:.3f}s ({seq_len/avg_dt:.0f} tok/s) -> est 40L RX 7900 XTX: ~{seq_len/(avg_dt*10):.0f} tok/s | est 40L H100 (~3.5x): ~{seq_len/(avg_dt*10)*3.5:.0f} tok/s", flush=True)
print(f"[G0-VERDICT] 4L peak VRAM (BF16): {peak_gb:.2f} GiB | GATE_G0=PASS", flush=True)

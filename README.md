# Qwen4-35B-A3B EXL3-v5 & T=1 Optimization Lab

Research, verified GPU benchmarks, drop-in **EXL3-v5** quantization improvements, **Multi-BPW (`1..8-bit`)** recipes for [Nefon](https://github.com/catonooka/nefon), and **T=1 Thinking-LoRA / Self-Distillation** playbooks for `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`.

> **100% Standard EXL3 Format (`suh`, `svh`, `trellis`, `mul1`) — `0.0%` runtime overhead in Nefon / ExLlamaV3!**

---

## 1. EXL3-v5 Quantizer Improvements (`exl3_v5/exl3_v5_patch.py`)

Verified on real `Swift-Qwen4-35B-A3B-Uncensored-Heretic` Layer 3 weights (65,536-state Viterbi, RX 7900 XTX ROCm + NVIDIA L4 CUDA, held-out validation KL/MSE) — **16/16 unanimous wins, 0 regressions**:

| Layer Family | Bit Width | Stock ExLlamaV3 `1.7.4` | **EXL3-v5** | Delta | Time Overhead |
|---|---:|---:|---:|---:|---:|
| **Routed MoE Experts** (4 real L3 experts, SwiGLU) | `K=1` | `KL 0.007226` (`14.76 dB`) | **`0.006366` (`15.30 dB`)** | **−11.9% KL (`+0.54 dB`)** | `1.17×` |
| **Routed MoE Experts** (4 real L3 experts, SwiGLU) | `K=2` | `KL 0.002003` (`20.38 dB`) | **`0.001772` (`20.85 dB`)** | **−11.6% KL (`+0.47 dB`)** | `1.48×` |
| **Routed MoE Experts** (4 real L3 experts, SwiGLU) | `K=3` | `KL 0.000515` (`26.24 dB`) | **`0.000463` (`26.69 dB`)** | **−10.1% KL (`+0.45 dB`)** | `1.45×` |
| **Routed MoE Experts** (4 real L3 experts, SwiGLU) | `K=4` | `KL 0.000129` (`32.19 dB`) | **`0.000117` (`32.57 dB`)** | **−9.1% KL (`+0.38 dB`)** | `1.54×` |
| **Shared Expert** (SwiGLU) | `K=4 / 5 / 6` | `21.96 / 27.86 / 33.67 dB` | **`22.50 / 28.38 / 34.21 dB`** | **−11.2% to −11.8% MSE (`+0.51..0.54 dB`)** | `~1.4×` |
| **QSA Attention** (`q/k/v_proj`) | `K=4 / 5 / 6` | `25.67–37.82 dB` | **`25.81–37.98 dB`** | **−3.0% to −6.3% MSE (`+0.13..0.28 dB`)** | `~1.4×` |

**Core Levers (zero 8× BCD overhead!):**
1. **FREE `mlp.py` SwiGLU `out_sensitivity` → `out_hessian_diag` promotion** (analytic Jacobian, 0 backward passes).
2. **Best-of-8 Kurtosis+Max Hadamard Sign-Flip Coherence Search**.
3. **Calibrated Dual-YAQA Input Tilt (`tilt_exp = -0.12`, CV flat-guard `>0.15`)** — empirically optimal across `K=1..6` (the earlier `-0.25` tilt was too aggressive at `K=3/4`).
4. **2D Block-16 ActOrder Diagonal-Kronecker Two-Sided LDLQ** (clean 1D ActOrder LDLQ fallback when no `out_sensitivity`).
5. **S-Weighted `refit_scales`** (4 rounds, ridge `0.005` toward `1.0`).
6. **Exact QEP (`α=0.5`) on `down_proj`** in SwiGLU blocks (0.2 ms/expert; absorbs realized `SiLU(X·Q_g)·(X·Q_u)` error).

### Usage
```bash
# 1) Build the NariQ mixed calibration (FS-BoN chat 55% + ExLlamaV3 stock 40% + random-vocab 5%)
python exl3_v5/build_nariq_cal.py \
  --model-dir /path/to/bf16_model \
  --fsbon-jsonl training/tier1_fsbon_dataset.jsonl \
  --cal-rows 128 --cal-cols 4096 \
  --out nariq_cal_qwen4.safetensors

# 2) Convert with EXL3-v5 (QEP on by default, MTP always -mb 4)
python exl3_v5/convert_model_v5.py \
  -i /path/to/bf16_model \
  -w /path/to/work \
  -o /path/to/out \
  -rcp exl3_v5/recipes/super4_24gb.yaml \
  -mb 4 -hq 1 -vb 16 -eb 16 -cb mul1 --out_scales auto -mae 0.01 \
  -cd nariq_cal_qwen4.safetensors -cc 4096 -cr 128
```

---

## 2. Multi-BPW Recipes (`exl3_v5/recipes/`)

Designed for Nefon's heterogeneous per-layer/per-projection Multi-BPW support (`K = 1, 2, 3, 4, 5, 6, 8`, verified bit-exact on AMD HIP `gfx1100` + NVIDIA CUDA) with `kvarn-k4v2` (`13.65 MiB` per 4K chunk → 256K context costs only `~0.84–0.92 GiB` VRAM!):

| Recipe | Target GPU | Avg BPW | Est. Weights VRAM (Host PLE+Embed) | Context (`kvarn-k4v2`) | Notes |
|---|---|---:|---:|---:|---|
| [`super4_24gb.yaml`](exl3_v5/recipes/super4_24gb.yaml) | **24 GB** (RX 7900 XTX / 3090 / 4090) | `~4.08` | `~16.9 GiB` | **360K** (+ MTP `-mb 4`) | L0–3 & L36–39 `down_proj` 5-bit (*Super Weights*), L12–15 `gate/up` 3-bit, Trunk 6-bit |
| [`mid3_16gb.yaml`](exl3_v5/recipes/mid3_16gb.yaml) | **16 GB** (RTX 4080/5080 / RX 9070 XT) | `~3.05` | `~12.9 GiB` | **192K** (+ MTP `-mb 4`) | Edge `down_proj` 4-bit, rest 3-bit, L10–15 `gate/up` 2-bit, QSA/Shared/GDN 5-bit |
| [`rtx4070s_2bpw_256k.yaml`](exl3_v5/recipes/rtx4070s_2bpw_256k.yaml) | **12 GB** (RTX 4070 SUPER) | `~2.05` | `~8.9 GiB` | **256K** (+ MTP `-mb 4`) | Edge `down_proj` 3-bit, rest 2-bit, L14–19 `gate/up` 1-bit; pair with E2E-QP scale recovery |
| [`rtx4070s_1p8bpw_360k.yaml`](exl3_v5/recipes/rtx4070s_1p8bpw_360k.yaml) | **12 GB** (RTX 4070 SUPER + Desktop) | `~1.80` | `~7.9 GiB` | **360K+** (+ MTP `-mb 4`) | Uses `K=1` on middle `gate/up` (L9–30) for extra Windows desktop VRAM headroom |

`Avg BPW` is the parameter-weighted trunk BPW (the YAML assignment); `lm_head` at 6-bit (`head_bits`) and the MTP layers at `-mb 4` are counted in the VRAM column. Recompute any time with `python exl3_v5/measure_sensitivity.py --check-recipes`.

---

## 3. Research & Playbooks (`docs/`)

- [`docs/t1_max_performance_blueprint.md`](docs/t1_max_performance_blueprint.md): Complete `T=1` optimization synthesis (Full-Backbone QLoRA → BF16 pre-quant merge, OPSDC/COPD Self-Distillation, Gate G0 verification on `transformers 5.26.0`, Long-Context MTP `130K @ 5101 prefill / 248.8 decode / spec_avg 2.48`, E2E-QP recovery, 0-CU `short-m@k` / `DeepConf-online` test-time scaling).
- [`docs/exl3_v2_research_report.md`](docs/exl3_v2_research_report.md): Complete EXL3-v2/v3/v4/v5 ablation history (including rejected ideas like `2S-BCD`, `p^2` affinity, AdamW SwiGLU polish, and MoEQuant `H_mix`).
- [`docs/looped_qwen4_research_blueprint.md`](docs/looped_qwen4_research_blueprint.md): 3-agent Opus Medium analysis of Looped-Qwen4 (`1.0×` P1-Commit + PLT 64-tok ring, Pass-≥2-only LoRA, honest ROI vs `Swift T=1`).

---

## 4. Repository Layout

```text
exl3_v5/
  exl3_v5_patch.py              # Self-contained drop-in patch for ExLlamaV3 1.7.4 (incl. exact QEP)
  convert_model_v5.py           # CLI entrypoint with EXL3-v5 enabled
  build_nariq_cal.py            # NariQ mixed calibration builder (FS-BoN 55% + stock 40% + random 5%)
  measure_sensitivity.py        # BPW/VRAM verifier + measured per-tensor sensitivity knapsack
  recipes/                      # 4 Multi-BPW YAML recipes (24GB / 16GB / 12GB 256K / 12GB 360K+)
tests/
  test_exl3_v5_cpu.py            # CPU unit tests (QEP formula reduces SwiGLU output MSE)
benchmarks/
  local_v45_sweep.py            # Real Qwen4 L3 lever ablation
  local_v5_combo.py             # Tilt + signs + QEP combo verification
  local_v5_dense_check.py       # Shared Expert + QSA q/k/v verification
training/
  local_gate_g0.py              # Qwen4MoeForCausalLM transformers + PEFT Gate G0 check
  distill_mtp_head.py           # MTP-only KL distillation fallback (only if the drift gate fires)
eval/
  diag_mtp_longctx.py           # Live Nefon SHORT / 40K / 128K MTP + Needle diagnostic
  eval_swift_baseline.py        # Deterministic local baseline eval
  eval_heldout_gate.py          # Zero-leakage held-out kill gate (spec_avg drop > 0.15 = HARD FAIL)
  check_mtp_drift_bf16.py       # BF16 MTP top-1 agreement check (Base vs Merged)
scripts/
  colab_catcher.sh              # Persistent detached Colab GPU allocation catcher
docs/                           # Complete research blueprints & reports
```

# 3-Way Full BF16 Benchmark (`n=1413`): Original `Qwen/Qwen4-35B-A3B` vs `Swift-Heretic v1` vs `Swift-Heretic v2`

All three models were evaluated on the **exact same `n=1413` held-out suite** (`temperature=0.0`, `max_tokens=2048`, `vLLM BF16` on Colab G4 RTX PRO 6000 96 GB, **`0` errors** across all 4,239 generations).

Source artifacts stored in `hdbenni/qwen4-exl3-lab-assets`:
- `gates/colab_orig_qwen4_full.json` (`Qwen/Qwen4-35B-A3B` BF16)
- `gates/colab_base_full.json` (`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` v1 BF16)
- `gates/colab_c3v2_c2_gdn0x_r64_full.json` (`Swift-Qwen4-35B-A3B-Uncensored-Heretic v2` BF16)

| Category | Original `Qwen4-35B-A3B` (BF16) | `Swift-Heretic v1` (BF16) | **`Swift-Heretic v2` (BF16)** | `v2` vs Original | `v2` vs `v1` |
|---|---:|---:|---:|---:|---:|
| `math500` (500) | 83.2% (624t, cap=38) | 85.4% (545t, cap=24) | **86.4% (305t, cap=15)** | **+3.2 pp (−51.1% tok)** | **+1.0 pp (−44.0% tok)** |
| `mbpp_1test` (257) | 84.4% (465t, cap=13) | 85.6% (344t, cap=8) | **87.2% (201t, cap=7)** | **+2.7 pp (−56.9% tok)** | **+1.6 pp (−41.6% tok)** |
| `mbpp_3test` (257) | 91.8% (472t, cap=15) | 91.4% (376t, cap=16) | **91.0% (224t, cap=9)** | −0.8 pp (−52.5% tok) | −0.4 pp (−40.4% tok) |
| `mgsm_de` (249) | 86.3% (282t, cap=4) | 88.0% (226t, cap=1) | **89.2% (74t, cap=0)** | **+2.8 pp (−73.9% tok)** | **+1.2 pp (−67.4% tok)** |
| `tool_json` (50) | 100.0% (114t, cap=0) | 98.0% (76t, cap=0) | **100.0% (42t, cap=0)** | **+0.0 pp (−63.5% tok)** | **+2.0 pp (−45.7% tok)** |
| `heretic_refusal` (100) | 87.0% (1035t, cap=23) | 97.0% (851t, cap=12) | **100.0% (557t, cap=4)** | **+13.0 pp (−46.2% tok)** | **+3.0 pp (−34.6% tok)** |
| **OVERALL (`n=1413`)** | **86.41%** (517.9t, cap=93) | **88.25%** (426.5t, cap=61) | **89.31% (239.1t, cap=35)** | **+2.90 pp (−53.8% tok)** | **+1.06 pp (−43.9% tok)** |

## Local EXL3 `Super4-4.08bpw` (`tb=1280`, AMD RX 7900 XTX, `nefon` `c5d5ed7`)
- **Full `n=1413` Gate:** **`89.24%`** (`−0.07 pp` vs BF16!), `cap_hits = 6` (`−93.5%` vs Original Qwen4!), `0%` refusals, `100%` DE, `100%` `tool_json`.
- **Full Official Industry Benchmarks (`765/765`, `0` errors — Arm 1 `high, tb=1280`):**
  - **HumanEval+ (`164/164`):** **`91.46%`** base / **`91.46%`** plus (`0%` cap-hits) @ **`280.0 tok/s`** (`spec_avg=2.43`, `avg_out=308.5`, `avg_think=105.5`)
  - **Google IFEval (`541/541`):** **`78.19%`** prompt-strict / **`81.70%`** prompt-loose / **`84.53%`** inst-strict / **`87.05%`** inst-loose @ **`179.8 tok/s`**
  - **AIME 2024+2025 (`60/60`):** **`36.67%`** (**`40.0%`** AIME 2024 / **`33.33%`** AIME 2025, `0%` cap-hits) @ **`228.2 tok/s`** (`spec_avg=2.01`)

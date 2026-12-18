# Full Official Industry Benchmarks (`765` Items/Arm, `0` Errors) — AMD RX 7900 XTX (`nefon` `c5d5ed7`)

Evaluated on full official splits (zero toy subsets, `temperature=0.0`, `max_tokens=2048`, MTP `draft_k=3`, `kvarn-k4v2`, `NEFON_M1_MIXED_BPW_FAST=1`, `NEFON_STATETIER_INT8=1`, `NEFON_PLE_PROJ_INT8=1`, `NEFON_HIP_NONTEMPORAL_W=1`):
- **HumanEval+**: `evalplus/humanevalplus` (`164/164`, base + EvalPlus oracle tests in isolated `python -I` sandbox)
- **Google IFEval**: `google/IFEval` (`541/541`, all 25 official instruction verifiers, strict & loose)
- **AIME 2024 + 2025**: full competition math (`60/60`: 30 AIME 2024 + 30 AIME 2025)

## HuggingFace Model Card Summary Table

| Benchmark (`n`) | `Swift-Heretic v1` Base (`4.08bpw`, high) | **`Swift-Heretic v2` Super4 (`high, tb=1280`)** | **`Swift-Heretic v2` Super4 (`low, tb=1280`)** | `v2 high` vs `v1` | `v2 low` vs `v1` |
|---|---:|---:|---:|---:|---:|
| **`HumanEval+`** (`164`) | 90.24% (346t, 285 t/s, spec 2.36) | **91.46%** (309t, 280 t/s, **spec 2.43**, 0% cap) | **84.15%** (193t, 286 t/s, **spec 2.52**, 0% cap) | **+1.22 pp (−10.9% tok)** | −6.09 pp (−44.3% tok) |
| **`IFEval` Prompt-Strict** (`541`) | 72.27% (966t, 13.5% cap) | **78.19%** (667t, 3.3% cap) | **77.08%** (401t, **0.4% cap**) | **+5.92 pp (−30.9% tok)** | **+4.81 pp (−58.4% tok)** |
| **`IFEval` Prompt-Loose** (`541`) | 76.52% | **81.70%** | **81.15%** | **+5.18 pp** | **+4.63 pp** |
| **`IFEval` Inst-Strict / Loose** | 80.34% / 83.45% | **84.53% / 87.05%** | **83.93% / 86.69%** | **+4.19 / +3.60 pp** | **+3.59 / +3.24 pp** |
| **`AIME 2024+2025`** (`60`) | 40.00% (46.7% / 33.3%, 1646t, 60% cap) | **36.67%** (40.0% / **33.3%**, 1100t, **0% cap**) | **31.67%** (40.0% / 23.3%, 855t, 1.7% cap) | −3.33 pp (−33.2% tok) | −8.33 pp (−48.1% tok) |

> **Key takeaway:** On full `Google IFEval` (`541/541`), even `Swift-Heretic v2 Super4` in **`low`** effort beats `Swift-Heretic v1` in **`high`** effort by **`+4.81 pp`** while using **`58.4%` fewer tokens** (`401t` vs `966t`) and cutting length-cap hits from `13.5%` down to `0.37%`! On `HumanEval+`, `v2 high` reaches **`91.46%`** at **`280 tok/s`** (`spec_avg=2.43`, `0%` cap-hits). On `AIME`, `tb=1280` caps reasoning on hard 2024 problems; leaving `tb=0` (`max_tokens=4096`) recovers full competition-math depth when needed.

## Gate 0 (48-Prompt DE+EN Clarity & Two-Zone Shorthand Check on `Super4-v2`)
- **Default (`high, tb=1280`):** `clarity_score=88.66`, `mean_think_tokens=614.2`, `mean_answer_tokens=671.5`, `mean_spec_avg=1.312`, `decode_tps=171.8`, `bluf_ok=43.8%`, `short_para=20.8%`, `header_bloat=28`, `examples=2.1%`, `refusals=0`, `preachy=0`, `slop=0.0%`.
- **Two-Zone Prompt (untrained `v2`):** `mean_think_tokens=425.1` (**−30.8%**), `answer_token_ratio=0.968`, **`mean_spec_avg=1.351` (+0.039!)**, **`decode_tps=175.3` (+3.5 t/s!)**, `header_bloat=13` (**−53.6%**), `register_bleed=4.17% (2/48)` (target for v3 Stage A + Stage B training).

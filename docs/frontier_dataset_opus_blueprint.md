# 2026 Frontier Dataset & Anti-Damage Training Blueprint (3-Agent Opus Medium Synthesis)

Synthesized on 2026-12-16 from a 3-agent Opus Medium (`claude-opus-5-5`, `medium`) audit against live HuggingFace APIs, `eval/baseline_heldout_90.json`, `training/train_thinking_lora.py`, and `docs/tier2_opsdc_tier3_grpo_plan.md`.

---

## 1. Executive Verdict

- **Do NOT train SFT on raw foreign frontier traces (`0%` default, hard cap `<=5%`).** Raw long frontier traces (1) inject refusals & soft hedging back into `Heretic`, (2) inflate Swift's concise output length by `+30–200%`, and (3) degrade native MTP `spec_avg` by `-0.10..-0.50` via distributional decoupling.
- **Winning Protocol (`B selection + C student-voice rewrite + A on-policy loop`):**
  1. **Stage 0 (0 CU):** Fix & expand the held-out kill gate (`n=90 -> ~850` items with paired McNemar test, SymPy set grading, MGSM-de #5 exclusion, `spec_avg` on passing-in-both items only).
  2. **Stage 1 + 1.5 (Local 0 CU + ~30–45 CU Colab):** Failure-driven **Student-Voice Hint-Rewrite** on `0/4` fails & `>1,200`-token runaway prompts (`AceCode-V2`, `Opus 5.5`, `Opus 4.6`, `When2Call`, `secret-german-reasoning`), verified with unit tests/SymPy + hint-leak regex + EN/DE refusal regex + length caps + **50%-prefix reachability check** + local 8-gram anti-leakage dedup.
  3. **Stage 2 (~40–80 CU):** **Privileged-Context OPSD** (`arXiv:2601.18734`) — teacher = our own model with hidden verified reference solution, student sees question only, Reverse-KL on student rollouts (**4–8× more token-efficient than GRPO**).
  4. **Stage 3 (~40 CU Pilot):** **GRPO Coding Pilot** (300 hard assert-test tasks: show 1 test, verify all + truncation penalty). Scale to full GRPO ONLY if pilot wins `>= +1 pp` held-out without reward hacking.
  5. **Stage 4 (~5–10 CU):** **MTP-Only KL Distillation** on the final merged BF16 (backbone frozen with stop-gradient) to lock in `spec_avg >= baseline - 0.05`.
  6. **Stage 5 (~80–180 CU):** **EXL3-v5 NariQ-Calibrated Quants** (`4.08`, `3.05`, `2.05`, `1.80` bpw, `-mb 4`, `-cc 4096`) + **E2E-QP Scale Recovery** for 2.05 & 1.80 bpw if gap `> 3 pp`.
- **Total Core Budget:** **~220–395 CU** (leaving **>=600 CU** in reserve out of 1,000 CU).

---

## 2. Diagnosis of Our 11 Baseline Failures (`baseline_heldout_90.json`, 79/90 = 87.8%)

- **~6 of 11 failures were harness/benchmark artifacts, NOT model reasoning failures:**
  - `MGSM-de #5`: literal German translation bug (*"jedes weitere Glas"* = 50 vs English *"every second glass"* = 64 — Qwen4 was right for the German text!).
  - `MATH intermediate_algebra/428`: scalar grader stripped `3, 5, 7` into `"357"`.
  - `MBPP 15, 31, 34, 39`: underspecified tasks where prompt only showed `tests[0]` while hidden asserts checked unstated conventions (heap order, sentinel `-1`, non-length `N`).
- **2 failures were 2048-token truncation (`MATH 1139`, `MBPP 31`).**
- **Only 3–4 failures were genuine slips (`MBPP 22, 36, (18)`, `MGSM-de 12`).**
- **Long-tail token tax:** The 6 items with `>=900` output tokens (`6.7%` of suite) consumed **30.8% of all output tokens** AND collapsed `spec_avg` from `2.14` to **`1.77`**.

---

## 3. Live-Verified HuggingFace Datasets (`gated=false`)

### A. Verified High-Signal Datasets (Local 8-Gram Anti-Leakage Required Before Use!)

| Use Case | HF Repo ID | Rows | License | Notes |
|---|---|---:|---|---|
| **Coding w/ Assert Lists (Top Pick)** | `TIGER-Lab/AceCode-V2-122K` | 122,603 | Apache-2.0 | Exact MBPP assert-list shape (show 1, verify all) |
| **Concise Verified Code** | `bigcode/self-oss-instruct-sc2-exec-filter-50k` | 50,661 | ODC-By | Short execution-verified solutions |
| **Verified Code Scale** | `nvidia/OpenCodeInstruct` | 5,000,000 | CC-BY-4.0 | Filter `average_test_score == 1`, sample 3–5k |
| **Concise Frontier CoT (Best CoT)** | `Gryphe/Opus-4.6-Reasoning-24k` | 24,138 | Apache-2.0 | p50 ~365 tok CoT, 0/400 refusals |
| **Genuine Opus 5.5 Solutions (Hints)** | `asparius/dolci-instruct-sft-opus5.5` | 9,961 | other* | Answers-only (0 refusals), ideal hidden hint source |
| **Verified Rust Coding** | `Neppkun/claude-haiku-5.5-Rust-Distill` | 25,726 | CC-BY-4.0 | Passed `clippy -D warnings` + `rustc --test`, 0 refusals |
| **Native Qwen4-Max Tool Trajectories** | `zake7749/Qwen4-Max-Agentic-Trajectories` | ~1.3k | other* | Same model family, DB-diff / judge verified |
| **Concise Tool-Call Timing** | `nvidia/When2Call` (`train_sft`/`train_pref`) | 15K / 9K | CC-BY-4.0 | Teaches *when* & *when not* to call tools (exclude `test`!) |
| **Compact German Reasoning** | `stefan-it/secret-german-reasoning` | 13,336 | ODC-By | Compact DE reasoning (no GSM8K overlap in sample) |
| **Multilingual STEM (German Slice)** | `Jackrong/GLM-5.1-Reasoning-1M-Cleaned` (`Multilingual-STEM`) | 92,781 | Apache-2.0 | ~9% German (skip `Math` config: 61K char p50!) |
| **Uncensored Hard Reasoning Prompts** | `Roman1111111/gemini-3.1-pro-hard-high-reasoning` | 3,150 | MIT | Security/hard prompts, 0 refusals |

*(Note: `*` = verify provider ToS/license manually; always run local 8-gram dedup against `MATH-500`, `MBPP full/sanitized test`, `evalplus/mbppplus`, `When2Call test`, and `MGSM-de`.)*

### B. Rejected / Disqualified Datasets (Verified Problems)
- **Mislabeled / Recycled:** `KeremTT/FABLE-5.2-MAX-DATABASE`, `KeremTT/OPUS-5.5-DATABASE` (SlimOrca/MetaMathQA), `Manusagents/GPT-5.5-Gemini-3.1-Pro-*` (old WithinUsAI), `DSFFGFG456/fable-5-coding-*` (`model_attested=False`).
- **Extreme Trace Bloat (Destroys Swift):** `MoreThought/Fable-5-Max` (200K chars p50), `MoreThought/Fable-5.1-Max` (120K chars + seed logs + 7% preachy), `Jackrong/DeepSeek-V4-Pro-Distilled-200K` traces (136K chars p50), `nvidia/Nemotron-Cascade-SFT-SWE` (20K chars R1).
- **Unavailable / No Clean General Public Set:** Sonnet 5.5 (0 found), Gemini 4 Neon / GPT-6.1 / 6.2 Astra (only WebArena eval traces or finance-only `xtools-at/Gemini-4-Hydrogen-Finance-2350x`).

---

## 4. Safe Tier-1 v2 SFT Mix & Red-Line Kill Gate

**Token Mix (`r=32, alpha=64, LR=5e-5, GDN 0.4x, 1-2 epochs`):**
- `62%` Own FS-BoN (math / code / tool)
- `15%` Student-Voice Hint-Rewrites (start 10%, scale to 15–20% after gate passes)
- `12%` German own traces (`secret-german-reasoning` + DE prompts)
- `6%` Easy / 0-think
- `5%` Heretic compliance anchor (own compliant non-held-out borderline answers)
- **`0%` Raw foreign frontier tokens**

**Expanded Kill-Gate Red Lines (Paired McNemar on ~850 Items):**
- Category accuracy drop `>= 2 pp` (`McNemar p < 0.1`) OR `>= 3 pp` unconditionally → **FAIL**
- Refusals: `+2` or more per 100 probes → **FAIL**
- `spec_avg` (measured ONLY on passing-in-both items): `-0.10` triggers mandatory MTP repair; **`-0.05` after repair → FAIL**
- `avg_out` increases `> +5%` in any category or 2048-cap hits increase → **FAIL**
- German answer language `< 99%` or replay `KL(trained || base) > 0.05 nats/tok` → **FAIL**
- Promotion requires: accuracy `>= -1 pp` AND (`tokens <= -10%` OR `accuracy >= +1.5 pp` significant).

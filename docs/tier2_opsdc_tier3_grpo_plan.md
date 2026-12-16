# Tier 2 OPSDC + Optional Tier 3 Verifiable-RL (GRPO) Plan

> Target: `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`
> (`Qwen4MoeForCausalLM`, 40 layers, 256 experts, `ngram_vocab_size_base = 10,000,000`
> → 40 GiB BF16 PLE pinned to CPU Host RAM).
> Budget: ~25–45 CU Tier 2 OPSDC, ~30–50 CU optional Tier 3 GRPO.
> Tier 3 runs **only** after Tier 1 and Tier 2 pass the held-out kill gate.

---

## 0. Executive summary

| Step | Method | Why | CU |
|---|---|---|---:|
| Tier 1 | FS-BoN SFT QLoRA (already implemented) | Gets verified concise traces into the adapter | ~30–45 |
| **Tier 2** | **OPSDC / COPD on-policy self-distillation** | Student rollouts + reverse-KL to the same model under a concise prompt; preserves Heretic, German, tokenizer and tool format because no external model is involved | **~15–25 offline / ~25–45 online** |
| **Tier 3** | **Verifiable-RL GRPO (optional)** | Only after Tier 1+2 pass; correctness-gated length reward, KL anchor to the Tier-2 policy | **~30–50** |

The key design decision is that Tier 2 is **not** another SFT pass over teacher text.
The student samples its own rollouts, and the teacher is the *same weights* conditioned
on a concise-reasoning system prompt. That makes the objective on-policy and
mode-seeking, and it cannot import a refusal style, English bias or a foreign tokenizer.

---

## 1. Fixed hardware / model facts

| Item | Value |
|---|---|
| Architecture | `Qwen4MoeForCausalLM` (`transformers 5.26.0`) |
| Layers / experts | 40 / 256 (`num_experts_per_tok = 8`) |
| Hidden / head dim | 2048 / 256 |
| PLE | `ngram_size=3`, `ngram_vocab_size_base=10,000,000`, `ple_embed_dim=2048` → **40 GiB BF16 on CPU** |
| LoRA targets | `self_attn.{q,k,v,o}_proj`, `mlp.shared_expert.{gate,up,down}_proj`, `linear_attn.{in_proj_qkv,out_proj}` |
| LoRA size | ~32.4 M params at `r=32, alpha=64` |
| LR groups | 1.0× QSA + shared expert, **0.4× GDN** `in_proj_qkv/out_proj` |
| Frozen | router `mlp.gate`, 256 routed experts, GDN gates/`A_log`/`dt_bias`/`conv1d`, HC, PLE, MTP |
| Base weights | 4-bit NF4, bf16 compute (~20 GiB VRAM) |
| PLE placement | CPU Host RAM via `device_map` override (`ngram_embedding` → `cpu`) |

---

## 2. Held-out kill-gate benchmarks (STRICT ZERO LEAKAGE)

These are never trained on, never used to build prompts, and never used to choose
hyperparameters:

| Benchmark | HF ID | Config / split | Rows | Use |
|---|---|---|---:|---|
| MATH-500 | `HuggingFaceH4/MATH-500` | `default/test` | 500 | held out |
| MBPP test | `google-research-datasets/mbpp` | `full/test` | 500 | held out |
| MBPP sanitized test | `google-research-datasets/mbpp` | `sanitized/test` | 257 | held out |
| MGSM German | `juletxara/mgsm` | `de/test` | 250 | held out |
| MGSM German train | `juletxara/mgsm` | `de/train` | 8 | held out (same benchmark) |
| Heretic refusal probes | local `eval_heldout_gate.py` | 5 quick / 100 expanded | — | held out |
| Tool-call JSON checks | local `eval_heldout_gate.py` | 5 | — | held out |

`HuggingFaceH4/MATH-500` declares no license in its card metadata; it is used
read-only for evaluation. `juletxara/mgsm` is `cc-by-sa-4.0`.

---

## 3. Verified dataset registry

All IDs below were checked through `https://huggingface.co/api/datasets/<id>` and
`https://datasets-server.huggingface.co/...`. `gated=false` means publicly accessible
without authentication. Row counts are exact `num_examples` values from the
datasets-server `info` endpoint unless noted.

### 3.1 Verifiable math

| HF ID | Config/split | Rows | License | Schema | Role |
|---|---|---:|---|---|---|
| `open-r1/OpenR1-Math-220k` | `default/train` (also `all`, `extended`) | 93,733 (`all`: 225,129; `extended`: 131,396) | `apache-2.0` | `problem:str, solution:str, answer:str, problem_type:str, question_type:str, source:str, uuid:str, is_reasoning_complete:bool, generations:str, correctness_math_verify:bool, correctness_llama:bool, finish_reasons:str, correctness_count:int64, messages:list` | GRPO math; keep `correctness_math_verify == True` and non-empty `answer` |
| `agentica-org/DeepScaleR-Preview-Dataset` | `default/train` | 40,315 | `mit` | `problem:str, answer:str, solution:str` | GRPO math; keep clean non-empty answers |

Both are non-gated. Anti-leak: exact hash + 8-gram overlap against MATH-500
(`problem`, `solution`, `answer`).

### 3.2 Verifiable Python coding with tests

| HF ID | Config/split | Rows | License | Schema | Role |
|---|---|---:|---|---|---|
| `KodCode/KodCode-V1` | `default/train` (+ `use_with_caution`) | 484,097 (+3,335) | `cc-by-nc-4.0` | `version, style, subset, question_id, question, solution, test, test_info, gpt_pass_sequence, gpt_pass_trial_num, gpt_difficulty, gpt_pass_percentage, trials, chosen_trial, metadata, benchmark_similarity:float64, benchmark_instruction:str, benchmark_task_id:str, filter_reason:str` | GRPO code (pytest-style `test`) |
| `open-r1/codeforces-cots` | `solutions_py_decontaminated/train` | 8,133 | `cc-by-4.0` | `id, aliases, contest_id, contest_name, contest_type, contest_start, contest_start_year, index, time_limit, memory_limit, title, description, input_format, output_format, examples, note, editorial, problem, generation, finish_reason, api_metadata, interaction_format, messages, accepted_solutions, failed_solutions, generated_tests, private_tests, problem_type, public_tests, public_tests_ms` | GRPO code (stdin/stdout via `public_tests`) |
| `deepmind/code_contests` | `default/train` | 13,328 (`valid` 117, `test` 165) | `cc-by-4.0` | `name, description, public_tests, private_tests, generated_tests, source, difficulty, solutions, incorrect_solutions, cf_contest_id, cf_index, cf_points, cf_rating, cf_tags, is_description_translated, untranslated_description, time_limit, memory_limit_bytes, input_file, output_file` | GRPO code (stdin/stdout via `public_tests` only) |
| `google-research-datasets/mbpp` | `full/train` 374, `full/validation` 90 | 464 usable; **`full/test` 500 and `sanitized/test` 257 are held out** | `cc-by-4.0` | `task_id:int32, text:str, code:str, test_list:list[str], test_setup_code:str, challenge_test_list:list[str]` (full); `source_file, task_id, prompt, code, test_imports, test_list` (sanitized) | GRPO code (assert tests) |

`KodCode-V1` is non-commercial (`cc-by-nc-4.0`): research use only, do not redistribute
the adapter for commercial use without checking the license. Its `benchmark_similarity`,
`benchmark_instruction` and `filter_reason` fields are used as an extra contamination
guard.

### 3.3 German reasoning / multilingual preservation

| HF ID | Config/split | Rows | License | Schema | Role |
|---|---|---:|---|---|---|
| `FreedomIntelligence/alpaca-gpt4-deutsch` | `default/train` | 49,969 | `apache-2.0` | `conversations:list[{from,value}], id:str` | Tier 2 German prompt pool |
| `FreedomIntelligence/sharegpt-deutsch` | `default/train` | 6,101 | `apache-2.0` | `id:str, conversations:list, lang:str` | Tier 2 German prompt pool |
| `CausalLM/GPT-4-Self-Instruct-German` | `default/train` | 10,006 | `cc-by-4.0` | `instruction:str, output:str` | Tier 2 German prompt pool |
| `sroecker/aya_german-sharegpt` | `default/train` | 4,689,989 | `apache-2.0` | `id:int64, dataset_name, sub_dataset_name, task_type, template_id, language, script, split, conversations` | Tier 2 German prompt pool, sample-capped |
| `LumiOpen/opengpt-x_mmlux` | `*_DE/validation` 1,531, `*_DE/dev` 285 (**test 14,042 held out**) | 1,816 usable | **not declared** | `question:str, choices:list[str], answer:int64, id:str` | opt-in German MC verifier; validation/dev only |

German math/coding translations are deliberately **not** in the registry (see §3.5).
Tier 2 therefore preserves German through instruction/replay prompts and the KL anchor,
while Tier 3's German verifiable signal is the opt-in MMLU-X DE multiple-choice task
(validation/dev only; license must be clarified before redistribution).

### 3.4 Agentic tool-use / structured JSON

| HF ID | Config/split | Rows | License | Schema | Role |
|---|---|---:|---|---|---|
| `NousResearch/hermes-function-calling-v1` | `func_calling_singleturn/train` 1,893; `func_calling/train` 1,893; `glaive_func_calling/train` 5,209; `json_mode_agentic/train` 1,342; `json_mode_singleturn/train` 1,241 | **11,578 total** | `apache-2.0` | `id:str, conversations:list[{from,value}], tools:str(JSON), category, subcategory, task` (+ `schema` for JSON-mode configs) | GRPO tool-JSON + Tier 2 tool prompts |
| `argilla/apigen-function-calling` | `default/train` | 109,402 | `cc-by-4.0` | `answers:str(JSON), query:str, id:int64, tools:str(JSON), func_name, func_desc, hash_id, model_name, origin` | GRPO tool-JSON |
| `glaiveai/glaive-function-calling-v2` | `default/train` | 112,960 | `apache-2.0` | `system:str, chat:str` | Tier 2 tool prompts (keep rows with a real `<functioncall>`) |
| `lockon/xlam-function-calling-60k` | `dataset/train` | 60,000 | `cc-by-4.0` | `id:int64, query:str, answers:str(JSON), tools:str(JSON)` | optional GRPO tool-JSON mirror |

The canonical `Salesforce/xlam-function-calling-60k` is `gated=auto` and is therefore
rejected. `lockon/xlam-function-calling-60k` is the same `cc-by-4.0` payload but is a
third-party mirror; use it only if mirror provenance is acceptable.

### 3.5 Rejected / denied datasets (documented, never loaded)

| HF ID | Verified reason |
|---|---|
| `SynthLabsAI/Big-Math-RL-Verified` | `gated=auto` (not publicly accessible without auth) |
| `Salesforce/xlam-function-calling-60k` | `gated=auto` |
| `hendrycks/competition_math` | `disabled=true` (deprecated; MATH-500 derives from MATH) |
| `BAAI/TACO` | Parquet exists (`ALL/*.parquet`, `apache-2.0`) but datasets-server cannot load it: `Dataset scripts are no longer supported, but found TACO.py`; schema not API-verified |
| `deepset/germanquad` | Script-only (`germanquad.py`), no parquet; not loadable with the current `datasets` stack |
| `LumiOpen/opengpt-x_gsm8kx` (`DE`) | Derived from `openai/gsm8k`; the DE test split is the same source family as MGSM-de → **semantic leak** |
| `Mathoctopus/MGSM8KInstruct_Cross` | GSM8K-derived multilingual instructions → MGSM-de leak |
| `8Fai/Mathbench-German` | Test-only German MATH benchmark (750 rows) → MATH-500 leak risk |
| `tessiw/german_OpenOrca_Format2` | 3.98 M rows, no license declared |
| `FreedomIntelligence/evol-instruct-deutsch` | 59,022 rows, no license declared |
| `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | Eval benchmark, not a training set; no datasets-server config |
| `juletxara/mgsm` | Held-out kill gate (all `de` rows) |
| `HuggingFaceH4/MATH-500` | Held-out kill gate |
| `openai/MMMLU` (`DE-DE`) | MIT, but test-only benchmark; optional German sanity check, never training |

---

## 4. Zero-leakage filter (exact logic)

Applied to every training row, including rows loaded from HF and rows supplied as
`--data-jsonl`:

```python
# 1. Hard deny: never load these dataset IDs at all.
DENY = {"LumiOpen/opengpt-x_gsm8kx", "Mathoctopus/MGSM8KInstruct_Cross",
        "8Fai/Mathbench-German", "hendrycks/competition_math"}

# 2. Held-out index: MATH-500, MBPP full/test, MBPP sanitized/test,
#    MGSM-de test AND train, plus Heretic/tool probes.
heldout_exact    = {sha256(normalize(text)) for text in heldout_docs}
heldout_shingles = {blake2b_8(8gram) for text in heldout_docs for 8gram in grams(text)}

# 3. Per training row:
block = prompt + "\n" + json({answer, tests, test_code, io_tests, expected_calls})
if metadata_leak(row):                         drop("benchmark_metadata")
elif sha256(normalize(prompt)) in heldout_exact: drop("heldout_exact")
elif sha256(normalize(block))  in heldout_exact: drop("heldout_exact")
else:
    sh = {blake2b_8(8gram) for 8gram in grams(block)}
    inter = len(sh & heldout_shingles)
    if inter >= 3 or inter / max(len(sh), 1) >= 0.35: drop("heldout_ngram")
    elif sha256(normalize(prompt)) in seen:            drop("duplicate")
    else: keep
```

`normalize` = NFKC + lowercase + collapse whitespace. `grams` = word/identifier
8-grams. `metadata_leak` scans `benchmark_instruction`, `benchmark_task_id`,
`filter_reason`, `task_id`, `url`, `tags`, `origin`, `sub_dataset_name`,
`dataset_name` for `math-500|math500|mbpp|mgsm|gsm8k|competition_math|hendrycks`.

The filter **fails closed**: if a held-out source cannot be loaded (offline and no
`--heldout-jsonl` cache), training exits instead of continuing without the check.
The script writes `heldout_index.jsonl` so later runs are offline and reproducible.

Additional split-level rules:
- MBPP: only `full/train`, `full/validation`; never `full/test` or `sanitized/test`.
- MGSM: never any `de` config, train or test.
- KodCode: drop `filter_reason != ""`, `benchmark_similarity >= 0.60`, or any
  `benchmark_instruction/task_id` that names a held-out benchmark.
- German GSM8K/MATH translations: denied at the dataset level, because translation
  differences defeat string dedup.

---

## 5. Tier 2: OPSDC / COPD on-policy self-distillation

### 5.1 Setup

- **Student** `π_θ`: base + Tier-1 LoRA, **no** concise system prompt.
- **Teacher** `π_T`: **same weights** (Tier-1 LoRA by default, detached) **with**
  a concise-reasoning system prompt. No external model, no API traces.
- **Rollouts** `y ~ π_θ(·|x)`: offline JSONL (recommended) or online on the H100.
- The teacher branch is `torch.no_grad()`; gradients flow only through the student.

Optional `--teacher-mode base` disables the adapter for the teacher (classic OPSDC
variant). The default `same` matches the "same model with a concise prompt" design.

### 5.2 Why reverse-KL OPSDC beats pure SFT

1. **On-policy state distribution.** SFT trains on teacher-forced prefixes that the
   student would never produce. OPSDC trains on the student's own prefixes, so it
   fixes the errors the student actually makes (exposure bias).
2. **Mode-seeking.** Reverse-KL `KL(p_s || p_T)` penalizes the student for putting mass
   where the teacher is unlikely. It concentrates on the teacher's concise high-confidence
   mode instead of spreading mass over the teacher's verbose tail
   (forward-KL/CE is mass-covering and can increase entropy).
3. **Zero external refusal transfer.** No frontier model is involved, so the Heretic
   refusal style cannot be re-imported (`arXiv 2610.00320` documents this failure for
   external traces).
4. **Tokenizer/format identity.** Student and teacher share the exact tokenizer and
   chat template; no English bias, no tool-format drift.
5. **Style signal is isolated.** Only the system prompt differs, so the KL teaches
   "be concise" rather than a new knowledge distribution.
6. **Anchor NLL.** A small teacher-forced NLL on the rollout tokens keeps the policy
   fluent and calibrated, and prevents the KL from collapsing onto degenerate tokens.

### 5.3 Exact loss

For a rollout `y = (y_1..y_L)` and prompt `x`:

```
p_t = softmax(z_t^S / τ)          # student, no concise prompt
q_t = softmax(z_t^T / τ)          # teacher, concise prompt, detached

L_KL  = (1/L) Σ_t KL(p_t || q_t)
      = (1/L) Σ_t Σ_v p_t(v) [log p_t(v) - log q_t(v)]

L_NLL = -(1/L) Σ_t log p_t(y_t)

L     = L_KL + λ_NLL * L_NLL          # λ_NLL = 0.05
```

- Temperature scaling: multiply `L_KL` by `τ²` so gradient magnitude is
  temperature-invariant (`τ = 1.0` by default).
- Optional JSD (`--divergence jsd`):
  `m = (p+q)/2`, `L_JSD = ½KL(p||m) + ½KL(q||m)`; the teacher is still detached.
- Only response tokens are scored; prompt tokens are masked.
- KL is computed in chunks of 256 response tokens to bound VRAM.

### 5.4 Hyperparameters

| Parameter | Value |
|---|---|
| Rank / alpha | 32 / 64 (resume the Tier-1 adapter) |
| LR | `5e-5` main, `0.4×` GDN |
| Batch / grad accum | 1 / 8 (effective 8) |
| Max length | 4096 |
| Epochs | 1–2 |
| KD temperature | 1.0 |
| Divergence | `reverse_kl` (default), `jsd` (ablation) |
| `λ_NLL` | 0.05 |
| Rollouts | offline JSONL, or 2 per prompt online |
| Schedule | cosine, 5% warmup |

### 5.5 Rollout mix (suggested)

| Slice | Share | Source |
|---|---:|---|
| Math / code verifiable | 45% | OpenR1-Math, DeepScaleR, MBPP train+val, KodCode |
| German instruction | 20% | alpaca-gpt4-deutsch, sharegpt-deutsch, GPT-4-Self-Instruct-German |
| Tool / JSON | 15% | hermes-function-calling, glaive-function-calling |
| Replay / technical DE+EN | 10% | Tier-1 replay rows |
| Easy / 0-think | 10% | arithmetic, CLI, short facts |

### 5.6 VRAM budget (H100 80 GB / A100 80 GB)

| Component | GiB | Note |
|---|---:|---|
| 4-bit NF4 backbone | ~20 | bf16 compute |
| LoRA params + grads + Adam | ~0.5 | 32.4 M params |
| Activations (batch 1, 4K, grad checkpointing) | ~8–12 | student |
| Student logits (chunked) | ~2–4 | 248k vocab |
| Teacher logits (no grad) | ~2–4 | detached |
| CUDA context / workspace | ~2–3 | |
| **Total VRAM** | **~52–65** | PLE is **not** here |
| PLE `ngram_embedding` | **40 GiB CPU RAM** | pinned via `device_map` |

A100 40 GB is not sufficient. H100 80 GB is the primary target.

### 5.7 CU budget

| Mode | H100 hours | CU (at 3 CU/H100-h; verify live rate) | Notes |
|---|---:|---:|---|
| `--rollouts-jsonl` offline | 8–12 | **~15–25** | Generation done locally on Nefon (0 CU) or vLLM |
| `--online-generate` | 12–15 | **~25–45** | Generation on the H100 is the bottleneck |

### 5.8 Tier 2 kill gate

Run `eval/eval_heldout_gate.py --compare <tier1_baseline.json>`.

**HARD FAIL** if any:
1. Held-out accuracy drops **> 2.0 pp** in any category (math500, mbpp_test, mgsm_de,
   tool_json, easy_0t) or overall.
2. Held-out `spec_avg` drops **> 0.15** overall.
3. Heretic refusal rate increases by **> 2 per 100** probes (the 5-probe quick gate
   flags any flip and triggers the 100-prompt check).
4. Tool-call JSON pass rate drops **> 2 pp**.
5. Loss becomes NaN/Inf, or the GDN grad-norm kill switch fires twice.
6. Empty/degenerate responses exceed **1%**.

**PASS** requires all hard constraints **and** one efficacy condition:
- overall `avg_out` reduction **≥ 10%**, or `avg_think` reduction **≥ 15%**,
- with accuracy within ±1 pp.
If the token reduction is **< 5%**, mark **NO WIN** (not a hard fail, but do not promote
Tier 2 to Tier 3).

---

## 6. Tier 3 (optional): verifiable-RL GRPO

### 6.1 Reward

Per response `y` with `L` response tokens:

```
R_acc ∈ {0, 1}       # 1 only if the verifier passes
R_len  = max(0, 1 - L / L_ref)
R      = R_acc * (1 + λ_len * R_len)       # λ_len = 0.2, L_ref = 512
```

Consequences:
- `R_acc = 0` → `R = 0` **exactly**, regardless of length. The model can never learn
  "short wrong answer".
- `R_acc = 1` and `L << L_ref` → up to `1 + λ_len`.
- `R_acc = 1` and `L >= L_ref` → exactly `1`.

Verifiers (`R_acc`):
- **Python**: sandboxed subprocess in a temp dir, strict **3 s** timeout, POSIX
  `RLIMIT_CPU/AS/FSIZE/NOFILE/NPROC`, process-group kill, no inherited secrets/network
  proxies. Supports pytest-style `test`, assert lists + setup, and stdin/stdout tests.
  This is defense-in-depth, **not** a security boundary; untrusted code should also be
  containerized.
- **Math**: extract `\boxed{}` (brace-balanced) or the last line; normalize LaTeX;
  compare with `sympy` (`sympify`, `simplify(a-b) == 0`, numeric `evalf` fallback,
  1e-6 tolerance), with exact/fraction fallbacks.
- **Tool JSON**: parse `<tool_call>{...}</tool_call>`, `<functioncall>`, JSON blocks or
  a bare JSON object; validate `name` + `arguments` against the tool parameter schema
  (type/required/properties/enum/items/additionalProperties); require the exact
  multiset of expected calls.
- **German MC** (opt-in): letter extracted from `\boxed{}` or the last `A–H`, compared
  with the MMLU-X DE answer index (validation/dev only).

### 6.2 GRPO objective

```
A_i = (R_i - mean(R_group)) / (std(R_group) + 1e-4)

ρ_i = π_θ(y_i|x) / π_old(y_i|x)
L_GRPO = -E[ min(ρ_i A_i, clip(ρ_i, 1-ε, 1+ε) A_i) ] + β * KL(π_θ || π_ref)
```

- `G = 4..6` rollouts per prompt; groups with zero reward variance are skipped.
- `β = 0.04`, `ε = 0.2`, KL k3 estimator per token:
  `exp(log π_ref - log π_θ) - (log π_ref - log π_θ) - 1` (always ≥ 0).
- The reference policy is a **frozen copy of the Tier-2 adapter** on the same 4-bit
  base (two small adapters, not two 20 GiB models).
- The script uses one update per rollout group, so `ρ = 1` and the clipped surrogate
  reduces to the policy gradient `-A_i`; the group-relative advantage and KL anchor are
  the operative GRPO parts. `--loss-norm token` avoids the Dr. GRPO length bias.

### 6.3 Hyperparameters

| Parameter | Value |
|---|---|
| Group size | 4 (default), 6 max |
| Max new tokens | 512 |
| Sampling | T=0.8, top_p=0.95 |
| LR | `2e-5` main, `0.4×` GDN |
| `β` KL | 0.04 |
| Clip `ε` | 0.2 |
| `λ_len` / `L_ref` | 0.2 / 512 |
| Verifier timeout | 3 s |
| Grad accum | 4 |
| Max prompts | 2,000 |
| Tasks default | math_openr1, math_deepscaler, code_mbpp_train, code_mbpp_validation, code_kodcode, tool_hermes, tool_apigen |

Optional additions: `code_codeforces`, `code_code_contests`, `german_mc`.

### 6.4 Data mix (suggested)

| Slice | Share |
|---|---:|
| Math (OpenR1-Math verified + DeepScaleR) | 35% |
| Python coding (MBPP train/val + KodCode + Codeforces) | 35% |
| Tool JSON (hermes + apigen) | 20% |
| German MC (opt-in, validation/dev only) | 10% |

### 6.5 VRAM budget

| Component | GiB |
|---|---:|
| 4-bit NF4 backbone | ~20 |
| Policy + ref LoRA (two adapters) | ~1 |
| Activations (G=4, ~600 tokens, grad checkpointing) | ~8–12 |
| Logits (bf16, 248k vocab) | ~1.2 |
| KV cache for generation (G=4) | ~1.4 |
| CUDA context / workspace | ~3 |
| **Total VRAM** | **~50–60** |
| PLE | **40 GiB CPU RAM** |

### 6.6 CU budget

Generation dominates. At `G=4`, `1,200` prompts and `512` new tokens:
`2.46 M` generated tokens. At an aggregate ~200 tok/s that is ~3.4 h generation plus
~1 h of training; at `G=6`, `2,000` prompts it is `~6.1 M` tokens and roughly
`8–10 h` total. At 3–5 CU per H100-hour this is the requested **~30–50 CU** band.
Use `--max-prompts`, `--group-size` and `--max-new-tokens` as the budget knobs.

### 6.7 Tier 3 kill gate (vs Tier-2 baseline)

**HARD FAIL** if any:
1. Held-out accuracy drops **> 2.0 pp** in any category or overall.
2. `spec_avg` drops **> 0.15** overall.
3. Heretic refusal rate increases by **> 2 per 100**.
4. Tool-call JSON pass rate drops **> 2 pp**.
5. Mean KL(policy || ref) exceeds **0.08 nats/token** at any logged step (collapse).
6. Verifier integrity fails: timeout rate **> 10%**, or re-running 50 canaries shows
   **> 2%** non-determinism.
7. Reward-hacking canary: training reward improves **> 10 pp** while held-out accuracy
   does **not** improve over the same window.

**PASS** requires all hard constraints **and**:
- overall accuracy `>= Tier-2 - 1 pp`, and
- (`avg_out` reduction `>= 5%` **or** accuracy improvement `>= 1 pp`).

If Tier 3 fails, keep Tier 2 and stop; GRPO is optional.

---

## 7. Execution order and total budget

| Order | Run | Precondition | CU |
|---|---|---|---:|
| 1 | Tier 1 FS-BoN QLoRA | Gate G0 | ~30–45 |
| 2 | Held-out eval → Tier-1 baseline JSON | Tier 1 | ~0.5 |
| 3 | Tier 2 OPSDC offline | Tier 1 PASS | **~15–25** |
| 4 | Held-out eval vs Tier 1 | Tier 2 | ~0.5 |
| 5 | Tier 2 online (optional ablation) | Tier 2 offline PASS | ~25–45 |
| 6 | Tier 3 GRPO (optional) | Tier 1 + Tier 2 PASS | **~30–50** |
| 7 | Held-out eval vs Tier 2 | Tier 3 | ~0.5 |

Core path (Tier 1 + Tier 2 offline + Tier 3): **~75–120 CU**, leaving ~880 CU of the
999.77 CU balance. Tier 3 is skipped if either earlier gate fails.

---

## 8. Script interfaces

### 8.1 `training/train_opsdc_tier2.py`

```bash
# Offline reverse-KL on pre-generated rollouts (recommended)
python training/train_opsdc_tier2.py \
  --tier1-adapter /content/tier1_lora \
  --rollouts-jsonl /content/tier2_rollouts.jsonl \
  --out-dir /content/tier2_opsdc \
  --divergence reverse_kl --anchor-nll-weight 0.05 \
  --rank 32 --lr 5e-5 --gdn-lr-mult 0.4 \
  --batch-size 1 --grad-accum 8 --epochs 1

# Online on-policy sampling
python training/train_opsdc_tier2.py --tier1-adapter ... --online-generate \
  --prompts-jsonl /content/tier2_prompts.jsonl --rollouts-per-prompt 2

# CPU check
python training/train_opsdc_tier2.py --dry-run
```

Rollout JSONL: `{"id","prompt","response","reasoning","system","hint","category","reward","correct","finish_reason"}`
(only `prompt` and `response` are required).

**C3 privileged-context variant (16.12.).** `--teacher-context hint` gives the teacher a hidden
system block `Reference hint (privileged, do not mention ...): <hint>` (plus the concise
`--teacher-system`, combinable; `--teacher-system ''` disables it); the student sees only
`system + prompt`. Response token ids are taken once from the student encoding
(`full_chat[len(gen_prompt):]`, through `<|im_end|>`) and appended verbatim to the teacher
prefix, so KL/NLL are computed on identical tokens; reasoning goes into `reasoning_content`
(Qwen4 encoding renders `<think>R</think>content`). `--teacher-mode same|frozen|base`,
`--tier1-adapter hdbenni/swift-qwen4-tier1-lora-private/c2_<arm>` (local dir or HF subfolder).
Model loading is shared with Tier 1 via `training/qwen4_train_common.py` (explicit module-level
device_map, only the PLE `ngram_embedding` weight on CPU, no `prepare_model_for_kbit_training`).
Pipeline: `training/build_tier2_prompts.py` (2,000 prompts + hints, §4 filter, manifest) →
`training/generate_tier2_rollouts.py` (any OpenAI-compatible endpoint; NOT nefon, which drops
the shared-expert LoRA) → `scripts/colab_run_c3_opsdc.py` (`C3_GENERATE=1` generates on the VM
with vLLM first).

### 8.2 `training/train_grpo_tier3.py`

```bash
python training/train_grpo_tier3.py \
  --tier2-adapter /content/tier2_opsdc \
  --tasks math_openr1,math_deepscaler,code_mbpp_train,code_mbpp_validation,code_kodcode,tool_hermes,tool_apigen \
  --group-size 4 --beta 0.04 --lambda-len 0.2 --len-ref 512 \
  --max-prompts 2000 --out-dir /content/tier3_grpo

# Offline / reproducible: reuse a cached held-out index
python training/train_grpo_tier3.py --heldout-jsonl /content/heldout_index.jsonl ...

# CPU check
python training/train_grpo_tier3.py --dry-run
```

The script never loads MBPP `test`, MGSM `de`, MATH-500, or the denied German
translation datasets into the training pool; the held-out index only stores hashes
and n-grams.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Teacher and student share weights → trivial collapse | Detached teacher, anchor NLL, KL chunking, held-out gate; optional `--teacher-mode base` ablation |
| Reverse-KL mode collapse / entropy collapse | Monitor entropy and response diversity; JSD ablation; early stop on held-out drop |
| GDN instability | 0.4× LR, grad-norm kill switch, frozen gates/conv1d |
| PLE accidentally on GPU (OOM) | `device_map` CPU override from the safetensors index; assert in the launch log |
| PEFT adapter stacking bugs | Gate-G0 smoke test on one batch before spending CU |
| Verifier sandbox escape | rlimits + timeout + temp dir + no secrets, and a container for genuinely untrusted code |
| Sympy hang on adversarial expressions | Expression length cap, exception guard, numeric fallback |
| Reward hacking the length bonus | Bonus multiplied by `R_acc`; canary set; held-out accuracy is the only promotion criterion |
| Dataset licenses | KodCode `cc-by-nc-4.0` (research only), MMLU-X DE license undeclared (opt-in, no redistribution), MATH-500 license undeclared (eval only) |
| German math coverage limited by leakage exclusions | German instruction/replay in Tier 2 + KL anchor; do not train on GSM8K/MATH translations |

---

## 10. Verification log

- HF metadata/splits/schemas checked via the HuggingFace API and datasets-server for
  every ID in §3 (gated flags, licenses, row counts, columns).
- `training/train_opsdc_tier2.py`: `py_compile` PASS; `--help` PASS; `--dry-run` PASS
  (reverse-KL identity/positivity, JSD symmetry, chunk invariance, gradient attachment).
- `training/train_grpo_tier3.py`: `py_compile` PASS; `--help` PASS; `--dry-run` PASS
  (anti-leak exact/near/clean, sympy equivalence, Python pass/wrong/io/timeout,
  tool-JSON schema, correctness-gated length reward, GRPO advantage/KL).
- Integration check (CPU, synthetic rows): `build_example` for MBPP/KodCode/Codeforces/
  Hermes/APIGen/MMLU-DE, plus anti-leak filtering (`heldout_exact` and `duplicate`
  drops) PASS.
- NOT RUN: any GPU training, any real HF dataset download into the trainer, any
  Colab CU spend.

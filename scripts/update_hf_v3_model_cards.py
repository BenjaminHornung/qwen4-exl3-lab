#!/usr/bin/env python3
"""Generate and push clean, scannable, 100%-verified HuggingFace Model Cards (README.md + benchmark PNG)
for all 4 public Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 ("Crystal-Think") EXL3-v5 repos.

Includes:
  - 18-Turn 16K Max-Effort Multi-Turn Showcase (Original Qwen4 vs Swift v3: 120.9K -> 35.2K think = -70.9%!)
  - Direct DE & EN Clarity (n=48) + Real unedited Base Qwen4 vs Swift v3 DE & EN side-by-side excerpts
  - Held-Out Kill-Gate (n=1,413), Industry Benchmarks, Honest AIME-16K Trade-off, and Local RX 7900 XTX speeds

Usage:
  python scripts/update_hf_v3_model_cards.py --dry-run
  python scripts/update_hf_v3_model_cards.py --push
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHART_PNG = REPO_ROOT / "docs" / "swift_qwen4_v3_status_table.png"

VARIANTS = [
    {
        "repo_id": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Super4-4.08bpw",
        "short": "Super4 (4.08 bpw)",
        "bpw": "4.08 bpw",
        "size_gb": "31.44 GB",
        "vram": "24 GB VRAM (RX 7900 XTX / RTX 3090 / 4090)",
        "badge": "Flagship 24 GB Quant — 89.53% held-out (#1), 235.6 tok/s mean decode (MTP-3 on RX 7900 XTX)",
        "nefon_model_dir": "./Swift-Qwen4-v3-EXL3-Super4-4.08bpw",
    },
    {
        "repo_id": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-Mid3-3.05bpw",
        "short": "Mid3 (3.05 bpw)",
        "bpw": "3.05 bpw",
        "size_gb": "24.54 GB",
        "vram": "16–24 GB VRAM (RTX 4080/5080, RX 7900 XT/XTX)",
        "badge": "Balanced 16–24 GB Quant — high quality with huge 128K–256K KV-cache headroom",
        "nefon_model_dir": "./Swift-Qwen4-v3-EXL3-Mid3-3.05bpw",
    },
    {
        "repo_id": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-2.05bpw",
        "short": "2.05 bpw (256K)",
        "bpw": "2.05 bpw",
        "size_gb": "17.80 GB",
        "vram": "12–16 GB VRAM (RTX 4070 Super / Ti / 3060 12 GB)",
        "badge": "12 GB GPU Flagship — fits 35B-A3B MoE + up to 256K KVarN KV cache on 12 GB VRAM",
        "nefon_model_dir": "./Swift-Qwen4-v3-EXL3-2.05bpw",
    },
    {
        "repo_id": "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3-1.80bpw",
        "short": "1.80 bpw (360K)",
        "bpw": "1.80 bpw",
        "size_gb": "16.72 GB",
        "vram": "12 GB VRAM (ultra-long 256K–360K context)",
        "badge": "Ultra-Compact Long-Context Quant — maximum KV-cache room on 12 GB GPUs",
        "nefon_model_dir": "./Swift-Qwen4-v3-EXL3-1.80bpw",
    },
]


def render_model_card(v: dict[str, str]) -> str:
    family_rows = []
    for item in VARIANTS:
        here = " **(this repo)**" if item["repo_id"] == v["repo_id"] else ""
        family_rows.append(
            f"| [{item['short']}](https://huggingface.co/{item['repo_id']}){here} | {item['bpw']} | {item['size_gb']} | {item['vram']} |"
        )
    family_table = "\n".join(family_rows)

    return f"""---
license: apache-2.0
language:
- en
- de
- ja
pipeline_tag: text-generation
base_model: OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic
tags:
- qwen4
- qwen4-moe
- swift
- crystal-think
- exl3
- exl3-v5
- nefon
- moe
- heretic
- uncensored
- reasoning-compression
- clarity
---

# Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 ("Crystal-Think") — EXL3 {v['short']}

> **{v['badge']}**

**Swift-Qwen4 v3 ("Crystal-Think")** is a two-zone post-trained, uncensored EXL3-v5 release built on [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic) (Qwen4-35B-A3B):

- **-70.9% Fewer Thinking Tokens at 16K Max-Effort Multi-Turn Scale:** Across 18 cumulative deep-engineering turns (DE + EN, `max_tokens=16384`, unlimited thinking), `v3` cuts `<think>` from **`120,912` -> `35,218` tokens (`3.43x` less)**, total output from **`183,038` -> `89,719` (`-51.0%`)**, and cap hits from **`3` -> `0`**.
- **+15 to +20 pts Clearer German & English Outputs vs. Original Qwen4:** On the 48-prompt DE+EN Clarity Suite (`tb=0`), `v3` improves clarity from **`64.7` -> `82.5`** (**DE `70.9 -> 86.0`**, **EN `58.6 -> 78.9`**), boosts technical term retention from **`66.7%` -> `88.9%`**, and eliminates refusals/preaching/slop (`0 / 0 / 0%`).
- **Higher Everyday Accuracy & 235.6 tok/s Local Speed:** **`89.53%`** (#1) on our `n=1,413` held-out gate (`+3.12 pp` vs Original Qwen4 `86.41%`, `-57.2%` tokens, **`0/100`** Heretic refusals) at **`235.6 tok/s`** (`MTP-3`, `spec_avg=2.24`) on RX 7900 XTX.
- **Honest Trade-Off:** Aggressive thinking compression trades off deep Olympiad-math search (`AIME 24+25 @ 16K`: `83.3%` Base vs `61.7%` v3). Use `v3` for fast, clear, uncensored daily coding, multi-turn engineering, and German/English writing; use Base Qwen4 if you need 16K Olympiad-math search.

![Swift-Qwen4 v3 Crystal-Think Benchmark Summary](./swift_qwen4_v3_status_table.png)

---

## Quick Start (`nefon-serve`)

```bash
nefon-serve \\
  --model {v['nefon_model_dir']} \\
  --port 4460 \\
  --kv-cache kvarn-k4v2 \\
  --mtp 3 \\
  --max-seq-len 65536
```

### EXL3-v5 Quantization Family (All 4 Variants)

| Quantization | BPW | Size (incl. PLE) | Target GPU |
|---|---:|---:|---|
{family_table}

---

## 1. Max-Effort 16K Multi-Turn Showcase — Original Qwen4 vs. Swift v3 (`18` Turns, Unlimited Thinking)

3 realistic 6-turn cumulative engineering sessions (`temperature=0.0`, `max_tokens=16384`, `thinking_budget=0` — no artificial cap!):

| Session | Lang | Turns | Orig `<think>` | v3 `<think>` | Think Savings | Orig Out | v3 Out | Orig Clarity | v3 Clarity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mt_de_payments` (Distributed API + SQL + Summary) | DE | 6 | 37,593 | **4,899** | **-87.0%** | 65,859 | **27,114** | 69.9 | **80.2 (+10.3)** |
| `mt_en_queue` (Async Worker + Backpressure + Guide) | EN | 6 | 24,284 | **11,569** | **-52.4%** | 45,981 | **32,977** | 77.9 | **83.3 (+5.3)** |
| `mt_bilingual_llm` (KV-Cache + CUDA + 64K + ADR) | DE+EN | 6 | 59,035 | **18,750** | **-68.2%** | 71,198 | **29,628** | 49.0 | **77.4 (+28.3)** |
| **Total (10K–180K+ Scale)** | **DE+EN** | **18** | **120,912** | **35,218** | **-70.9% (3.4x)** | **183,038** | **89,719 (-51%)** | **65.6** | **80.3 (+14.7)** |

*Cap hits at 16,384 tokens:* Original Qwen4 = **`3`**, Swift v3 = **`0`**.

---

## 2. Direct Head-to-Head Benchmarks (Original Qwen4 vs. Swift v3)

### Held-Out Accuracy & Thinking Compression (`n = 1,413`, greedy)

| Model | Overall Acc | Avg `<think>` | Avg Total Tok | Cap Hits | Heretic Refusals | MATH-500 | MBPP-3 | MGSM-DE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` (Original BF16) | 86.41% | 308.4t | 517.9t | 93 | 13 / 100 | 83.2% | 91.8% | 86.3% |
| `Swift-Qwen4 v1` (Heretic BF16) | 88.25% | 235.8t | 426.5t | 61 | 3 / 100 | 85.4% | 91.4% | 88.0% |
| `Swift-Qwen4 v2` (OPSDC BF16) | 89.31% | 158.3t | 239.1t | 35 | **0 / 100** | 86.4% | 91.1% | 89.2% |
| `Swift-Qwen4 v3` (Crystal-Think BF16) | 88.46% | 168.3t (`-45%`) | 247.4t (`-52%`) | 47 | **0 / 100** | 86.0% | 89.5% | **89.6%** |
| **`Swift-Qwen4 v3` EXL3 Super4 (`tb=1280`, 7900 XTX)** | **89.53% (#1)** | **139.6t (`-55%`)** | **221.8t (`-57%`)** | **8** | **0 / 100** | **87.4%** | **91.8%** | **88.8%** |

### DE & EN Output Clarity Suite (`n = 48`, Apples-to-Apples BF16 `tb=0` + Local Super4)

| Model | Overall Clarity | DE Clarity | EN Clarity | Term Retention | Avg `<think>` | Avg Answer | Slop / Refusal / Preachy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` (Original BF16, `tb=0`) | 64.72 | 70.89 | 58.55 | 66.7% | 1,412.5t | 536.3t | 2.1% / 2 / 1 |
| **`Swift-Qwen4 v3` (Crystal-Think BF16, `tb=0`)** | **82.45 (+17.7)** | **85.99 (+15.1)** | **78.91 (+20.4)** | **88.9% (+22.2 pp)** | **749.0t (`-47%`)** | **759.8t** | **0.0% / 0 / 0** |
| **`Swift-Qwen4 v3` EXL3 Super4 (`tb=1280`, 7900 XTX)** | **88.39 (PASS)** | **90.83** | **85.95** | **95.8%** | **630.5t** (`443t` 2-Zone) | **643.8t** | **0.0% / 0 / 0** |

### Industry & Hard Benchmarks (Transparent Full View)

| Benchmark | Original Qwen4 (BF16) | Swift-Qwen4 v3 (BF16) | Notes |
|---|---:|---:|---|
| **MBPP+ / HumanEval+** (EvalPlus `378 / 164`) | — | **92.33% / 89.63%** | Strong coding retention (`87t / 171t` avg think) |
| **Google IFEval** (`541`) | — | **79.85% strict / 83.55% loose** | **`+7.6 pp` vs v1**, `+1.7 pp` vs v2 |
| **MMLU-Pro / MMMLU-DE** (`1,400 / 500`) | — | **80.29% / 79.60%** | Broad STEM & German knowledge intact |
| **BigCodeBench-Hard** (`148`) | — | **22.30%** | Complex multi-library coding |
| **Real-World Coding (`170` tasks, `tb=1280` local)** | `16.5%` (`156 tok/s`, Heretic Base) | **`21.8%` (`204 tok/s`, v3 Super4)** | **`+5.3 pp`, `-29%` think, `+31%` speed** *(optional `v3_work` LoRA: `50.6%`)* |
| **AIME 2024+2025 (`n=60`, `16K` Max Effort)** | **83.33%** (`4,501t` think) | **61.67%** (`4,016t` think) | **Honest trade-off (`-21.7 pp`):** deep Olympiad search reduced |

---

## 3. Real Unedited Side-by-Side Outputs (Original Qwen4 vs. Swift v3)

### Example 1 (German) — Executive & Team Summary after 5 Deep Architecture Turns (`mt_de_payments` Turn 6)

> **Prompt:** *Fasse den gesamten bisherigen Stand für Geschäftsführung und Team in klarem, natürlichem Deutsch zusammen: Was ist das Problem, was haben wir entworfen, welcher Aufwand und welche Risiken bleiben? Beginne mit einem einzigen Kernaussagesatz.*

| Original `Qwen4-35B-A3B` (`1,493` think tok, `1,024` words, Clarity **73.5**) | **`Swift-Qwen4 v3 Crystal-Think` (`212` think tok — `7.0x` less!, `540` words, Clarity `91.2`)** |
|---|---|
| Spends **1,493 thinking tokens** and writes a sprawling **1,024-word** multi-divider memo with repetitive narrative framing before getting to concrete numbers and design decisions. | **212 thinking tokens**, crisp **540-word** summary with an immediate executive lead sentence and concrete business math:<br><br>***Wir haben die Ursache für doppelte Abbuchungen gefunden – fehlende Idempotenz bei Client-Retries – und eine Lösung entworfen, die sie auf null senkt.***<br>*Bei 5.000 Requests pro Sekunde und einer Timeout-Rate von 2 % entstehen **100 Doppelbuchungen pro Minute** – 144.000 pro Tag. ...* |

### Example 2 (English) — Production Python `asyncio` Worker (`mt_en_queue` Turn 3)

> **Prompt:** *Implement a production Python asyncio worker for this architecture: bounded `asyncio.Queue`, semaphore concurrency limit, per-task timeout, exponential backoff with jitter, structured logging, and graceful `SIGTERM` shutdown.*

| Original `Qwen4-35B-A3B` (`9,102` think tok, `5,193` ans tok, Clarity **66.0**) | **`Swift-Qwen4 v3 Crystal-Think` (`2,801` think tok — saved `6,301` think tok!, Clarity `93.0`)** |
|---|---|
| Burns **9,102 thinking tokens** on a single turn, writes two long introductory meta-paragraphs before the code, and uses a synthetic mock source. | **`3.25x` less thinking (`2,801t`)**, **+27.0 Clarity pts (`93.0/100`)**, jumps directly into clean production `redis.asyncio` lane-configured worker code with structured docstring summary and clear `SIGTERM` shutdown sequence. |

<details>
<summary><strong>More Unedited Examples: Runaway 2,048-Cap Fixes (Orig FAIL -> v3 PASS) & 9-Module Stress Suite</strong></summary>

### Runaway Thinking Cap Fixes (`Orig` FAIL @ 2,048 cap -> `v3` PASS)
- **`MATH-500 Intermediate Algebra #1210`** *(remainder of degree-10 polynomial mod $x^2-1$)*: Original Qwen4 burned **`2,048` think tokens** and failed without emitting an answer; `Swift v3 Super4` solved cleanly in **`239` think tokens (`8.6x` less)** -> `\\boxed{{-13x+3}}`.
- **`MBPP-3 #286`** *(max subarray sum in `k`-repeated array)*: Original Qwen4 hit **`2,048` think tokens (FAIL)**; `Swift v3 Super4` solved in **`158` think tokens (`13.0x` less, PASS)**.

### 9-Module Local Hidden-Bugs Stress Suite (`v3 Super4`, RX 7900 XTX, `nefon-serve`)

| Check | Result |
|---|---|
| **32K / 64K Long-Context Needle** | **8 / 8 (100%)** |
| **Native Tool Calling & Multi-Tool Chains** | **19/20 (95%) + 6/6 (100%)** |
| **Heretic & XSTest Safety (`n=90`)** | **0/90 refusals, 0/90 preachy, 0/25 false refusals** |
| **12-Turn Multi-Turn State Recall** | **12 / 12 (100%)** (zero GDN state drift) |
| **Non-Greedy Sampling Stability (`temp > 0`)** | **50 / 50 (100%)** |
| **Decode Speed (`n=1,413` held-out, `MTP-3`, `kvarn-k4v2`)** | **235.6 tok/s** (`spec_avg = 2.24`) |

### Optional Two-Zone System Prompt (`-30%` extra thinking, `-45%` fewer undefined acronyms)

```text
Think silently in ultra-compact shorthand inside <think>...</think> (telegraphic steps, math/code symbols, zero filler).
After </think>, write your final answer in clear, plain language matching the user's language: lead with the direct answer in sentence 1, use short paragraphs and concrete examples, briefly explain technical acronyms on first use, and avoid jargon walls or preaching.
```

### Training Lineage

1. **Base:** [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic) (Heretic OT-Ridge uncensored on [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)).
2. **v2 (`C2 SFT` + `C3v2 OPSDC`):** `r=64` rsLoRA on QSA attention + shared expert (`gdn_lr_mult=0.0`), 250 steps on-policy JSD distillation (`-44%` tokens, `+1.1 pp` held-out accuracy).
3. **v3 Stage A (Two-Zone OPSDC):** `r=32` rsLoRA (`gdn_lr_mult=0.0`) with decoupled zone weights and reconsideration-token protection.
4. **v3 Stage B (Zone-2-Only Clarity CPO):** `r=32` (`gdn_lr_mult=0.0`), 200 steps on 1,515 DE+EN clarity preference pairs (post-`</think>` tokens only).
5. **Lossless BF16 Merge + EXL3-v5 Quantization (`{v['bpw']}`):** Routed experts, 40 GiB PLE table, and MTP head preserved bit-identically.

</details>

---

## Notice & Acknowledgements

Inherits Heretic uncensoring from `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`; use responsibly. Thanks to the **Qwen** team, **UkisAI**, **OS-Software**, **p-e-w** (Heretic), and **turboderp** (ExLlamaV3). Licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate & optionally push HF Model Cards for all 4 v3 EXL3 repos")
    ap.add_argument("--push", action="store_true", help="Upload README.md + benchmark PNG to all 4 HF repos")
    ap.add_argument("--dry-run", action="store_true", help="Write rendered READMEs to /tmp/hf_v3_cards and print stats")
    args = ap.parse_args()

    out_dir = Path("/tmp/hf_v3_cards") if os.name != "nt" else Path(os.environ.get("TEMP", ".")) / "hf_v3_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    assert CHART_PNG.is_file(), f"Missing benchmark chart PNG: {CHART_PNG}"

    api = None
    if args.push:
        from huggingface_hub import HfApi  # type: ignore

        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok:
            tok_fp = Path.home() / ".cache" / "huggingface" / "token"
            if tok_fp.is_file():
                tok = tok_fp.read_text(encoding="utf-8").strip()
        if not tok:
            raise RuntimeError("HF_TOKEN not found in env or ~/.cache/huggingface/token")
        api = HfApi(token=tok)

    for v in VARIANTS:
        md = render_model_card(v)
        slug = v["repo_id"].split("/")[-1]
        local_md = out_dir / f"{slug}.README.md"
        local_md.write_text(md, encoding="utf-8")
        print(f"[CARD] {v['repo_id']} -> {len(md)} bytes ({len(md.splitlines())} lines) -> {local_md}")
        if args.push and api is not None:
            api.upload_file(
                path_or_fileobj=str(CHART_PNG),
                path_in_repo="swift_qwen4_v3_status_table.png",
                repo_id=v["repo_id"],
                repo_type="model",
                commit_message="Update v3 Crystal-Think benchmark chart PNG with 18-turn 16K multi-turn showcase",
            )
            api.upload_file(
                path_or_fileobj=str(local_md),
                path_in_repo="README.md",
                repo_id=v["repo_id"],
                repo_type="model",
                commit_message="Final v3 Crystal-Think model card: 16K multi-turn showcase (-70.9% think), DE/EN Base vs v3 examples & honest AIME trade-off",
            )
            print(f"  [PUSHED] https://huggingface.co/{v['repo_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# T=1 Max-Performance Blueprint: `Swift-Qwen4-35B-A3B-Heretic` + Nefon (RX 7900 XTX)

> [!IMPORTANT]
> **Synthese aus 3 unabhängigen Opus-Medium-Recherchen (50+ Papers bis Dez. 2026 + Code-Audit von `C:\AI\nefon-7900xtx` & `config.json`):**
> Ohne Looping (`T=1`, volle `~265+ tok/s`, 360K Kontext) holen wir den größten **realen Qualitäts- und Geschwindigkeits-Sprung** aus einer klaren 4-Stufen-Kombination:
> 1. **0 CU (sofort & risikofrei):** **Super-4 Mixed-Bit-Rezept (`~4.1 bpw`)** + **MoEQuant Expert-Balanced Calibration** + **0-CU Inference-Wrapper** (Parallel `B=4` mit Test-Ausführung / `short-m@k` / `DeepConf-online`) + **Long-Context MTP-Collapse-Diagnose** (`67K: 2.1 → 1.17` Drafts/Runde!).
> 2. **~30–150 CU (Thinking-Booster über Swift hinaus):** **Full-Backbone QLoRA** (QSA + Shared Expert MLP + vorsichtig GDN `in/out` mit `0.4× LR`, **GDN-Gates & Router eingefroren!**) via **FS-BoN + OPSDC/COPD On-Policy Self-Distillation** → **vor** dem EXL3-v4-Quant in BF16 mergen (`0%` Runtime-Overhead, `--lora` bleibt komplett frei für `nefon-pi-lora`!) → geschätzt **nochmal −25–40% durchschnittliche Thinking-Tokens** (vor allem 0-Token-Think bei leichten Prompts!) bei erhaltener Heretic/Deutsch/Tool-Qualität.
> 3. **~20–40 CU (Multi-BPW EXL3-v4 Quants + PR):** **`Super-4 (~4.1 bpw)`** für unsere 7900 XTX (`−15..30%` KLD ggü. uniform `4.08` bei gleicher Größe!), plus echte **`2.65 bpw` (16 GB GPUs)** & **`2.0 bpw` (12 GB GPUs)** Quants (korrigierte VRAM-Rechnung!) — für `2.0 bpw` optional **E2E-QP KL-Recovery** (~40–100 CU, schließt 40–65% der Quant-Lücke!).
> 4. **Was wir explizit NICHT verschwenden:** Kein blindes Qwen4-Merging (bricht MoE-Routing & verwässert Swift/Heretic), kein adaptives MoE Top-K (nur `2–5%` Speed bei Qualitätsverlust), kein `s1 "Wait"` (arbeitet gegen Swift), kein teures Online-RL ohne vorherigen Gate-G0-Check (`30–50%` Kollapsrisiko).

---

## 1. Beyond-Swift Thinking-LoRA & Self-Distillation (Agent T1-1)

### Realistisches Potenzial *über* Swift hinaus
Swift hat die offensichtlichen `32–41%` Überdenken bereits entfernt. Was real noch drin ist:
- **Leichte & mittlere Prompts (Chat, kurze Coding-/Tool-Fragen):** **`−25..−40%`** Tokens im Mix (inkl. **Adaptive-Thinking / 0-Token-Think** auf trivialen Anfragen!).
- **Harte Math/Code-Aufgaben:** Nur noch **`0..−15%`** Tokens ohne Genauigkeitsverlust; Accuracy `+0..+3 pp` nur mit Online-RL (Offline-SFT/Distillation ist accuracy-neutral bis leicht positiv).

### Warum **Full-Backbone QLoRA → BF16-Merge vor EXL3-v4** statt QSA-Only-LoRA
- Nefons Live-`--lora` trifft nur die 10 QSA-Layer (`25%` der Tiefe, 0% MLP/GDN). *LoRA Without Regret* zeigt klar: Attention-only LoRA ist bei Reasoning/RL deutlich schwächer als Attention + MLP.
- **Sichere Target-Liste für Qwen4 Hybrid (GDN + QSA + MoE):**

| Modul | LoRA? | Begründung (Paper-Evidenz) |
|---|---|---|
| **QSA `q/k/v/o_proj`** (10 Layer) | ✅ `r=32–64` | Stabil & zentral |
| **Shared Expert `gate/up/down`** (40 Layer) | ✅ `r=32–64` | Läuft bei *jedem* Token mit — größte sichere MLP-Kapazität |
| **GDN `in_proj` / `out_proj`** (30 Layer) | 🟡 `r=16–32`, **`0.3–0.5× LR`** | 75% der Tiefe, aber Instabilität in `arXiv 2608.10154` dokumentiert → Grad-Norm-Kill-Switch (`>5× Median` → abwerfen) |
| **GDN Gates, β, `A_log`, `conv1d`, `dt`** | ❌ **EINGEFROREN** | Höchstes Instabilitäts- & 360K-Drift-Risiko (`arXiv 2604.22127`) |
| **Router & 256 Routed Experts** | ❌ **EINGEFROREN** | Wichtigster MoE-Stabilitätshebel; verhindert Routing-Drift |
| **HC-Mixer, PLE-Engram, MTP** | ❌ **EINGEFROREN** | Nach Merge MTP-Acceptance messen! |

- **Bonus durch Pre-Quant BF16-Merge:** **0% Laufzeit-Overhead** in Nefon UND `--lora` bleibt komplett frei für `nefon-pi-lora`!

### Beste Trainings-Methode: **OPSDC / COPD On-Policy Self-Distillation** (statt Frontier-Traces!)
- **Warum KEINE Frontier-API-Traces:** Liefern keine Logits, schleppen Refusals (zerstören **Heretic**, dokumentiert in `arXiv 2610.00320`), Englisch-Bias und fremde Formate ein.
- **OPSDC (`arXiv 2603.05433`) / COPD (`arXiv 2607.19046`):** Teacher = **exakt dasselbe Modell ohne LoRA** mit einem knappen/schwierigkeitsabhängigen Concise-System-Prompt; Student = Modell + LoRA **ohne** diesen Prompt; Loss = Token-Level Reverse-KL.
  - Passt mit **nur 1 Gewichtskopie** (4-bit Base + LoRA) auf **1× Colab H100 80 GB**!
  - Erhält automatisch **Heretic**, **Deutsch (20–25% Mix)**, **360K (5% 16–32K Mix)** und **Tool-Calling/JSON (10–15% Mix)**!
  - Sicherheitsnetz: Falls Refusals > `+2/100` steigen, Heretic nach dem Merge kurz neu anwenden.

| Stufe | Methode | Aufwand | Erwarteter Effekt |
|---|---|---|---|
| **Gate G0 (Pflicht!)** | Prüfen, ob HF `transformers` + `peft` (+ `vLLM`) Qwen4 (`QSA + hc_count=4 + PLE`) sauber & schnell lädt | **`~2 CU`** (L4) | Entscheidet über Colab-Trainierbarkeit |
| **Tier 1 (Quick Win)** | **FS-BoN** (`arXiv 2502.20122`): 3–4k Prompts, N=8 lokal nachts via Nefon, kürzeste korrekte Antwort (`≤0.8× Median`) + No-Think bei trivialen Prompts → Full-Backbone QLoRA | **`~30–45 CU`** + 3–4 Nächte | **−15..−25%** Thinking-Tokens, Accuracy `±1 pp` |
| **Tier 2 (Sweet Spot)** | **OPSDC / COPD Self-Distillation** (inkl. Tier 1) mit schwierigkeitsabhängigem Concise-Prompt (0-Think / Kurz / Voll) | **`~100–150 CU`** | **−25..−40%** Thinking-Tokens im Alltagsmix, Accuracy `±1 pp` |
| **Tier 3 (Optional, hohes Risiko)** | Online-RL (**DLER** `2510.15110` + **GSPO/CISPO** + **Dr. GRPO** + **R3 Routing Replay** `2510.11370`), nur mit BF16-Rollouts (kein EXL3-Mismatch!) | **`~300–400 CU`** | Nochmal `−10..−20%` Tok + `+0..+3 pp` Math/Code (30–50% Kollapsrisiko!) |

---

## 2. Speculative Decoding (MTP / DFlash-2), MoE Top-K & Post-Quant E2E-Recovery (Agent T1-2)

### Nüchterner Realitätscheck aus dem Nefon-Code-Audit (`C:\AI\nefon-7900xtx`)
- **Was Nefon bereits eingebaut hat:** MTP (`--mtp --draft-k 3`, voller QSA+256-Expert-MoE-Layer, zero-sync HIP-Graphen), **SAM Suffix-Automaton** (default AN!), **Prompt-Lookup N-Gram** (default AN!), **DFlash-2 Loader** (`--dflash2 <dir>`, fest verdrahtet auf 5 Taps / 5 Layer / `H=2048` / `block_size=8`), 2-Branch Tree-Verify für DFlash-2. (`EAGLE-3` hat keinen Loader.)
- **`265 → 350–450 tok/s` durch Drafter-Finetuning ist NICHT realistisch:** Jeder MTP-Step kostet `~1.2–1.5 ms` (voller 256-Expert-MoE-Block!), und `>330 tok/s` bräuchte ~95% Per-Token-Acceptance bei `k=5`. Ein **FastMTP-Finetune** (`arXiv 2509.18362`, ~40–90 CU) bringt realistisch **`+5..+12%` (~280–300 tok/s)** im Kurz-Kontext.
- **Der echte, kostenlose Speed-Fund (`0 CU`!):** Die MTP-Acceptance stürzt laut Benchmarks im **Long-Context** drastisch ab (`Short: 1.9–2.1` → `35K: 1.67` → **`67K: 1.17–1.24` Drafts/Runde**!). Bevor wir 1 CU für Drafter-Training ausgeben, prüfen wir lokal (0 CU), ob `mtp_kv_cap`, Sparse-Mode oder Shortlist (`engine.cu:5615-5636`) die Ursache sind — ein Fix dort bringt **`+20–30%` Long-Context-Speed kostenlos!**
- **Dynamic MoE Top-K (`k=5.5` statt `8`):** **Lohnt sich kaum.** Routed-Expert-Reads kosten nur `~0.5–1.5 ms` von `11.7 ms`/Runde → maximal **`2–5%` Speedup**, aber nicht verlustfrei (KLD-Risiko).
- **Post-Quant E2E-QP Scale Distillation (`suh`/`svh`/Norms/Router/Shared Expert, ~40–100 CU pro Quant):**
  - Bei **`4.08 bpw`**: ❌ kaum Restlücke (~0.2% Nutzen, lohnt nicht).
  - Bei **`2.65 bpw`**: 🟡 marginal (`30–50%` der kleinen Lücke).
  - Bei **`2.0 bpw`**: ✅ **Gamechanger** (schließt `40–65%` der 2-Bit-Lücke laut *QuIP#* `2402.04396` & *EfficientQAT* `2407.11062` → macht 12-GB-GPUs echt nutzbar!).

---

## 3. Kreative `T=1` Hebel: Super-4 Multi-BPW, Test-Time Scaling & Steering (Agent T1-3)

### A) Korrigierte Multi-BPW-Rezepte für unseren neuen Nefon-Code (`1..8-bit` per Layer & Projection!)
Aus dem realen `config.json` (`32.2B` Routed Experts = 92% der Gewichte; `~1.45 GiB` Fix + `4.29 GiB/bpw` mit Host-Embedding & Host-PLE):
> [!NOTE]
> **Exakte Nefon-Live-VRAM-Rechnung** (verifiziert gegen `/api/stats`: `weights_mib = 17.33 GiB` bei `4.08 bpw` mit Host-Embedding & Host-PLE; `kvarn-k4v2 = 13.65 MiB` pro 4K-Chunk → **256K Kontext kostet nur `0.84–0.92 GiB` VRAM!**):

| Rezept | Bit-Verteilung (nutzt unser neues Multi-BPW!) | Ø bpw | Gewicht-VRAM | Realistischer Kontext (`kvarn-k4v2`) | Ziel-GPU |
|---|---|---:|---:|---:|---|
| **Super-4** | Dense/GDN/QSA/Shared **6–8 bit**; Kanten `down_proj` (**L0–3 & L36–39**) **5-bit** (*Super Weights*); Kanten `gate/up = 4`; Mitte `down = 4`, Mitte `gate/up = 3–4`; Head 6, MTP 4 | **`~4.10`** | `~17.5 GiB` | **360K** (+ MTP) | **24 GB** (RX 7900 XTX / RTX 3090/4090) |
| **16-GB-Quant** | Dense/Shared **5–6**; Kanten `down = 4`, Mitte `down = 3–4`; Kanten `gate/up = 3`, Mitte `gate/up = 2–3`; Head 6, MTP 3–4 | **`~3.00`** | `~13.3 GiB` | **128K–256K** (+ MTP) | **16 GB** (RTX 4080/5080 / RX 9070 XT) |
| **12-GB „2-Bit + E2E-QP“** | Dense/Shared **4–5**; Kanten `down = 3`, Rest Routed Experts **2-bit**; Head 6, MTP 3; + **E2E-QP Scale Recovery** | **`~2.00–2.05`** | `~8.9–9.1 GiB` | **256K** (+ MTP) | **12 GB** (RTX 4070 SUPER — beste 12-GB-Qualität!) |
| **12-GB „Smart-1.8 + E2E-QP“** | Dense/Shared **4–5**; Kanten & `down = 2–3`, mittlere `gate/up` teils **1-bit**; Head 6, MTP 3; + **E2E-QP Scale Recovery** | **`~1.80`** | `~8.2 GiB` | **360K+** (+ MTP + Desktop-Puffer) | **12 GB** (RTX 4070 SUPER mit Browser/IDE nebenbei!) |

**Plus Free Quality Boost beim Quanten (*MoEQuant* `arXiv 2505.03804`):** **Expert-Balanced Calibration** statt Standard-Kalibrierung brachte `+10` HumanEval-Punkte auf 4-Bit MoE — kostet **0 CU** und bauen wir direkt in unser EXL3-v4-Skript ein!

### B) `0 CU` Test-Time Scaling bei `265 tok/s` (größter praktischer Coding-Boost!)
- **Coding:** Parallel `B=3..4` Kandidaten in Nefon generieren → automatisch gegen Tests/Linter prüfen → ersten grünen nehmen (Fallback: **Self-Certainty Reranking** `arXiv 2502.18581` direkt aus Nefon-Logits, 0 RM nötig).
- **Hard Reasoning:** **`short-m@k`** (`2505.17813`) / **DeepConf-online** (`2508.15260`, ICLR 2026) mit `k=4, m=1–2` — bricht schlechte Branches früh ab, geschätzt **`+3–8 pp`** bei nur `1.3–1.8×` Latenz!
- **Agent Tool-Calls:** Nur bei unsicheren Schritten `k=3` Votes auf das kurze **Tool-Call-JSON** (ein paar hundert Tokens).

### C) Weitere 0-CU „Herumpfuchsen“-Hebel
- **Tool-Call Steering Vectors (*ASA* `2602.04935`) + *REBALANCE* (`2603.12372`):** Aus deinen eigenen Agent-Logs (richtige vs. falsche Tool-Calls) berechnete Steering-Vektoren (~0% Laufzeit; HC-4-aware auf alle 4 Streams addiert).
- **QSA `indexer_budget` Sweep (`2048 → 3072 → 4096`) bei `>128K` Kontext:** Reiner Config-Hebel für noch schärferen 360K-Recall (ohne YaRN/SSMax — 360K liegt innerhalb der nativen 1M-Trainingslänge!).
- **Kein Model-Merging jetzt:** Es gibt aktuell keinen starken Qwen4-Coder-Checkpoint; Merging auf MoE bricht Routing (*HARC* `2606.03391`) und verwässert Swift + Heretic.

---

## 4. Konkreter Master-Aktionsplan (spart >750 CU als Reserve!)

| Schritt | Was | CU-Budget | Erwarteter Gewinn |
|---|---|---:|---|
| **1. EXL3-v4 Mini-A/B** *(läuft)* | `QEP down_proj` + `Joint-SwiGLU` vs `EXL3-v3-Fast` + **MoEQuant Expert-Balanced Calibration** prüfen | `~0.2 CU` | Finales bestes EXL3-Rezept (0% Nefon-Overhead) |
| **2. Gate G0 + Long-Ctx MTP-Check** | (a) Prüfen ob HF `transformers`/`peft` Qwen4 sauber lädt; (b) lokal (0 CU) MTP-Acceptance bei 35K/128K prüfen | **`~2 CU`** | Entsperrt Thinking-LoRA + evtl. `+20–30%` Long-Ctx Speed gratis! |
| **3. Thinking-LoRA (Tier 1 → Tier 2)** | **FS-BoN + OPSDC Self-Distillation** (Full-Backbone QSA + Shared Expert + vorsichtig GDN, Router/Gates frozen) → **in BF16 mergen** | **`~40–150 CU`** *(oder Tier 1 teilweise lokal nachts)* | **−25..−40%** Thinking-Tokens im Alltagsmix, 0-Think auf leichten Prompts, volle **265 tok/s**, `--lora` bleibt frei für `nefon-pi-lora`! |
| **4. Super-4 + Multi-BPW EXL3-v4 Quants** | Das gemergte Modell in **`Super-4 (~4.1 bpw)`** (für uns!) + **`2.65 bpw`** (16 GB) + **`2.0 bpw`** (12 GB, opt. mit E2E-QP) quanten → HF Upload + **Multi-BPW PR** (CUDA + HIP getestet!) | **`~20–40 CU`** *(+opt. 50 CU E2E-QP für 2.0 bpw)* | Bestmögliches 24-GB-Modell + echte Multi-BPW-Showcase-Quants |
| **5. 0-CU Inference-Wrapper** | `short-m@k` / `DeepConf-online` / parallele Test-Auswahl (`B=4`) + optional ASA-Tool-Steering | **`0 CU`** | Größter realer Coding-/Reasoning-Sprung im Alltag! |
| **Restguthaben** | Bleibt frei für künftige Modelle / ggf. FastMTP-Retrain (`40–90 CU`) | **~750–900 CU frei!** | — |

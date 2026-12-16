# Looped-Qwen4-35B-A3B Deep Research Blueprint (Nefon / RX 7900 XTX)

> [!IMPORTANT]
> **Executive Verdict (Synthese aus 3 unabhängigen Opus-Medium-Recherchen über 40+ Papers bis Dez. 2026):**
> 1. **Kein statisches `T=2/3` in Produktion!** Die stärkste neue Evidenz (*Think-at-Hard*, ICML'26; *There Is No Free Loop*, Okt. 2026; `v2.2` Scorecard) zeigt: Statisches Looping auf einem großen 35B-MoE bringt gegen `Swift T=1 xhigh` nur **+0–2.5 pp** (oft im Rauschen), kostet aber massiv Durchsatz (`~265 → ~90–110 tok/s` ohne MTP bzw. `~160–200 tok/s` mit kalibriertem MTP) und erzeugt *"latent overthinking"* (Pass 2 kippt bereits korrekte Tokens wieder falsch).
> 2. **Konstanter `1.0×` VRAM bis 360K Kontext ist architektonisch sauber lösbar!** Der Überraschungsfund: Auf Qwen4 (`L12..27` = 12 GDN + 4 QSA) sind GDN-States winzig (`12.6 MB` BF16 / `25 MB` FP32 pro extra Pass); der einzige KV-Treiber sind die 4 QSA-Layer. Mit **P1-Commit + Read-Only Passes ≥2 + PLT 64-Token Private Ring** liegt der Mehrverbrauch bei **~0.25 MB (`≈1.000×` VRAM)** und Prefill bleibt unverändert bei **`T=1` (~1500 tok/s)**.
> 3. **Warum `sliderforthewin/Looped-Qwen4` v2.2 stagniert & wie echtes Loop-Awareness-Training funktioniert:** v2.2 trainiert `lora_rank=0` (nur 12.8M Bridge-Params) → Pass 2 führt dieselbe Funktion aus wie Pass 1. Der Konsens aus *Think-at-Hard*, *UpLoop* und *Relaxed Recursive Transformers*: **Pass-≥2-only LoRA** (`T=1` bleibt bit-identisch zu Stock!) + Pass-Embeddings + Per-Pass Deep-Supervision & Monotonic-Improvement-Hinge.
> 4. **Ehrlicher ROI bei ≤750 Colab CU (~40–55 H100-Stunden):** Selbst mit optimalem Training auf ~150M Tokens liegt das realistische Ceiling bei **+0–2.5 pp Macro-Accuracy** und **−10–25% Thinking-Tokens** auf strukturierten/agentischen Tasks (kaum Gewinn auf Cap-limitiertem AIME/LCB) — **und ein reiner `T=1`-LoRA-Control-Arm auf denselben Daten holt vermutlich den Großteil davon ohne jede Loop-Latenz**.
> 5. **Einziger High-ROI-Prototyp mit echtem Alleinstellungsmerkmal:** **Decode-Only, Entropy-Gated `T=2` (EGLR/TaH-Stil, ρ≈5–10% Tokens) mit `T=1`-MTP-Drafting** für **Non-Thinking / Tool-Calling / Function-Selection** (`~235–250 tok/s` statt 265 tok/s) — ODER ein reines **`T=1` Short-Trace / Agentic LoRA** (0% Speed-Verlust, 0% Engine-Risiko).

---

## 1. Constant-VRAM (`1.0×`) Architektur für Qwen4 Hybrid (GDN + QSA + 4-Stream HC)

Auf `Qwen4-35B-A3B` (40 Layer, Loop-Band `L12..L27` = **12 GDN-Layer + 4 QSA-Layer**) sieht die VRAM-Realität bei **360K Kontext** ganz anders aus als bei einem Dense-Transformer:

| Komponente im Loop-Band (`L12..27`) | Extra VRAM pro zusätzlichem Pass | Bewertung |
|---|---:|---|
| **4 QSA-Layer KV-Cache** (naiv pro Pass) | `~1.66 GB` (INT8) / `~0.50 GB` (`kvarn-k4v2`) | **Hauptproblem** bei naiver Verdopplung |
| **12 GDN-Layer Recurrent State** (524,288 Elem./Layer) | **`12.6 MB`** (BF16) / `25 MB` (FP32) + `0.6 MB` Conv | **Vernachlässigbar!** Kein VRAM-Problem, sondern Drift-/Compute-Thema |
| **PLT 64-Token Private QSA-Ring** pro Pass `r ≥ 2` | **`~0.25 MB`** (INT8, 4 Layer × 64 × 2 Heads × 256 × 2) | **≈1.000× VRAM!** |

### Kritische Literatur-Warnungen (was *nachweislich* kaputtgeht)
1. **Zero-Shot Final-Loop-KV-Reuse kollabiert katastrophal:** *LLA* (`arXiv 2607.15456`) und *LoopKV* (`arXiv 2611.04137`) zeigen auf Ouro (trainiert mit Per-Loop-KV), dass das nachträgliche Wiederverwenden nur des letzten Loop-KV **GSM8K auf `0.000`** und **RULER-16K von `71.4` auf `4.14`** abstürzen lässt. **Regel:** Die Inferenz-KV-Semantik **muss exakt so im Training gefahren werden!**
2. **Ein einzelner GDN-State, der `T`-mal pro Token upgedatet wird, ist ausgeschlossen:** Jede Iteration wendet erneut den Decay `α` und die Delta-Kontraktion `(I − βkkᵀ)` an → effektiver Decay wird `α^T` pro Token. Die auf 1 Step/Token kalibrierte Langzeit-Memory vergisst bei 100K–360K Kontext **`T×` schneller**, plus `T×` Stochastic-Rounding-Noise in Nefon (`gdn_state_store_sr`).
3. **Final-Pass-GDN-Commit bricht paralleles Training/Prefill:** Wenn Pass 1 von Token `t` den Pass-`T`-State von Token `t−1` braucht, werden Training und Prefill streng sequentiell pro Token (Chunk-Commit-Approximation erzeugt Train/Decode-Mismatch `Chunk 64 vs 1`).

### Gerankte Architektur-Optionen für Nefon

```mermaid
flowchart LR
    P0["L0..L11 Prelude<br/>(T=1, bit-identisch)"] --> L12["L12..L27 Pass 1<br/>Standard QSA+GDN<br/>COMMITS 360K KV & GDN State"]
    L12 --> Gate{"Entropy Gate /<br/>Pass r >= 2?"}
    Gate -->|"Nein (90-95% Tokens)"| Coda["L28..L39 Coda<br/>(T=1, bit-identisch)"]
    Gate -->|"Ja (5-10% harte Tokens)"| ReEntry["4-Stream HC Re-Entry<br/>X_in + tanh(g_r)*(X_out - X_in) + e_r<br/>+ Pass>=2 LoRA"]
    ReEntry --> Pass2["L12..L27 Pass 2 (Read-Only)<br/>QSA: P1-KV + 64-tok Ring (~0.25 MB)<br/>GDN: Read P1-State + Rank-1 Diag"]
    Pass2 --> Coda
```

| Rang | Design | Extra VRAM @360K | Prefill | Decode-Compute (`L12..27`) | Long-Context Safety (360K) | Nefon-Mapping |
|---:|---|---|---|---|---|---|
| **1** | **P1-Commit + Read-Only Passes ≥2 + PLT G-SWA (`arXiv 2510.24824`)** | **`~0.25 MB` (`≈1.000×`)** | **Unverändert (`T=1`, ~1500 tok/s)** | `+40%` (`T=2` statisch) / **`+6–11%` (Entropy-Gated)** | **Höchste:** Committed KV, Indexer & GDN-State sind **bit-identisch** zu Stock Qwen4! | Passt direkt auf `DualSlotRecurrentState` (`committed`/`working` in [gated_deltanet_verify.cu](file:///C:/AI/nefon-7900xtx/nefon/csrc/attention/gated_deltanet_verify.cu#L2748-L2763)) und QSA Verify-Slots ([kernel_contract.cuh](file:///C:/AI/nefon-7900xtx/nefon/include/kernel_contract.cuh#L409-L420)) |
| **2** | **P1-Commit QSA + Per-Pass GDN-State (*MixerLoop* `arXiv 2608.18230`)** | `+12.6 MB` BF16 (`≈1.001×`) | Unverändert (`T=1`, am Ende `S^(r) := S^(1)`) | Wie Rang 1 + GDN State-Write | Mittel-Hoch (Fallback falls Read-Only-GDN zu schwach ist) | Zusätzlicher 12.6-MB-State-Buffer für `L12..27` |
| **3** | **Final-Pass Overwrite (*Huginn* / *MELT* `2605.07721`)** | `1.0×` (+50-tok Window) | **`1.4–1.8×` langsamer** | Wie Rang 1 | Niedrig (Layers 28–39 sehen verschobenes KV; GDN nicht parallel trainierbar) | Hoher Umbauaufwand |

**Hyper-Connections (`hc_count=4`) beim Re-Entry `L27 → L12` (*Hyperloop* `arXiv 2604.21254`):**
- Alle **4×2048 Streams persistieren** (niemals auf 1 Stream kollabieren!).
- Zero-initialisiertes Gated Re-Entry + Per-Pass-Embedding:
  `X_in^(r+1)(L12) = X_in^(1)(L12) + tanh(g_r) ⊙ (X_out^(r)(L27) − X_in^(1)(L12)) + e_r`
  → garantiert `max_abs_logit_diff == 0` bei `T=1`.

---

## 2. Echtes Loop-Aware Post-Training innerhalb `≤ 750 Colab CU`

### Diagnose: Warum `sliderforthewin/Looped-Qwen4` v2.2 kaum gewinnt
- **v1.0** nutzte globales Rank-16-LoRA → das LoRA lernte die SFT-Daten direkt und **schloss das Loop-Gate** (max. Gate-Öffnung nur `1.9%` vs `24.69%` in v2.2). Außerdem zog der Autor den `+18.3 pp` LiveCodeBench-Claim zurück (*Bojie Li* 3-Seed-Rerun: Stock `61.1%` vs Loop `60.0%`).
- **v2.2** entfernte LoRA komplett (`lora_rank=0`, nur 12.8M Bridge-Parameter, 180 Steps auf 2,481 Zeilen) → `T=1` ist sauber bit-identisch, aber **Pass 2 und Pass 3 führen exakt dieselbe eingefrorene 16-Layer-Funktion aus wie Pass 1**. Ergebnis auf 8 Suites: `82.57%` vs `81.98%` (`+0.59 pp`, `p = 0.795`, reines Rauschen).
- Zudem ist **Swift-Heretic** ein anderer, abliterierter & bereits auf kurze Traces trainierter Checkpoint (`−32..−41%` Tokens) — ein auf Stock-Qwen4 trainierter Adapter überträgt nicht 1:1.

### Der Literatur-Konsens für ein echtes Retrofit (*TaH*, *UpLoop*, *RRT*, *LoopUS*, *RLTT*)
Die falsche Dichotomie „LoRA überall“ vs. „kein LoRA“ löst **Pass-≥2-Only LoRA**:

1. **Trainierbare Parameter (~45–65M, ~0.15% von 35B; 256 Experts, PLE, Embeddings & Coda bleiben eingefroren):**
   - Re-Entry Bridge + 4 Cross-Pass-Mixer + Pass-Embeddings `e_r` (`≈12.8M`)
   - **Pass-≥2-Only LoRA** (`r=16`, separat für Pass 2 / Pass 3, aktiviert **nur ab `r >= 2`**): QSA `Q/K/V/O` (L15/19/23/27) + GDN `in/out`-Projektionen (12 Layer) + Shared-Expert MLP (`≈30–50M`).
   - Optional: Per-Pass Router-Bias (`256 × 16 × 2 ≈ 8k` Params; *kein* Router-LoRA wegen Load-Balancing-Kollaps).
2. **VRAM auf 1× Colab H100 80 GB:** NF4-QLoRA-Basis (`~20 GB`) oder FP8-Basis (`~36 GB`) + Adapters/Adam (`<1 GB`) + Checkpointed Activations @8K (`~9–12 GB`) = **`35–50 GB` → passt komfortabel auf 1× H100 80 GB!** (BF16 `~70 GB` passt nicht.)
3. **Anti-Drift & Loop-Awareness Losses:**
   - **Bit-exaktes `T=1`:** Pass-≥2-LoRA ist bei `T=1` physisch aus → 0% Forgetting auf dem Basismodell.
   - **Deep Supervision + Monotonic Improvement Hinge (*UpLoop* `2610.25004` / *LoopUS* `2605.11011`):**
     `L = CE(T) + 0.3·CE(T−1) + λ·max(0, CE(r) − CE(r−1) + 0.05)` → zwingt Pass 2 nachweisbar besser zu sein als Pass 1.
   - **KL-Anker:** `0.1 · KL(T=2/3 ‖ Stock T=1 xhigh)` auf 20–30% allgemeinem Chat-/Tool-/IFEval-Mix.
   - **Exakte Inferenz-KV-Semantik (P1-Commit + Read-Only Pass ≥2)** bereits im Forward-Pass des Trainings!
4. **Messbare Loop-Awareness-Checks (Pflicht-Gate!):**
   - Linear Probe auf `L27`-State dekodiert den Pass-Index (`r=1` vs `r=2`).
   - Swap-Test (Pass-Embeddings/LoRAs vertauschen) verschlechtert Accuracy messbar.
   - Logit-Lens CE fällt monoton von Pass 1 → Pass 2.
   - **Entscheidender Control-Arm (`P2-Control`):** Exakt dasselbe LoRA trainiert bei **`T=1`** auf denselben Daten — nur wenn `T=2/3` diesen `T=1`-LoRA-Control statistisch signifikant schlägt (`p < 0.05`), ist der Loop selbst überhaupt den Aufwand wert!

### Realistisches Colab-Budget (≤ 750 CU, ≥ 250 CU Reserve für Quants)

| Phase | Inhalt | H100-Std. | Colab CU (~12–15/h) |
|---|---|---:|---:|
| **P0** | Best-of-4 Shortest-Correct Teacher-Traces von `Swift xhigh` (8–15k Probleme, execution-verified + 2,481 v2.2-Zeilen) | `0 h` (lokal nachts) oder `~10 h` | `0–150 CU` |
| **P1** | Bridge + Pass-Embeddings Warmup (~20M Tokens) | `~3 h` | `~40 CU` |
| **P2** | Pass-≥2-LoRA + Deep-Supervision/Hinge/KL (100–150M Tokens) | `15–20 h` | `~200–300 CU` |
| **P2-Ctrl** | **Pflicht-Kontrolle:** Identisches LoRA bei `T=1` auf denselben Daten | `8–10 h` | `~120 CU` |
| **P3** *(opt.)* | **RLTT** (`arXiv 2602.10520`, *nicht* GRPO — GRPO kollabiert laut *OrbitLM* `2610.00673`!), nur wenn `P2 > P2-Ctrl` mit `p<0.05` | `10–15 h` | `~150–200 CU` |
| **Eval** | 861-Rollout-Scorecard (`Stock` vs `T=1-LoRA` vs `Loop`) | `0–6 h` | `0–80 CU` |
| **Summe** | **P0–P2 + Control: ~30–35 h (~400–450 CU)** · **Mit P3: ~45–55 h (~550–750 CU)** | **30–55 h** | **400–750 CU** |

> [!WARNING]
> **Ehrliche Obergrenze bei ≤750 CU:** Papiere mit großen Sprüngen (*UpLoop* +6 pp, *McLeish* +12 pp, *Ouro*) nutzen **3B–7.7T Tokens Full-Parameter-Training** (`25–100×` mehr Compute als 750 CU). Mit 150M Tokens Frozen-Base-Retrofit sind **+0–2.5 pp Macro-Accuracy** und **−10–25% Thinking-Tokens** realistisch — auf Cap-limitiertem AIME/LCB eher **0%**.

---

## 3. Adaptive Looping, MTP-Synergie & Ehrliche Quality-per-Second auf RX 7900 XTX

### Warum `T=1`-Self-Drafting für `T=2` mathematisch tot ist
- Native Loop-Spec-Paper (*LoopSpec* `2609.17184` 6.8×, *LoopMax* `2612.11533` 9.9×) funktionieren nur bei **4–32 Loops**, wo ein flacher Draft ein winziger Bruchteil der Zieltiefe ist.
- Bei einem 2-Pass-Retrofit über 16/40 Layer kostet `T=1` bereits **`1 / 1.33 = 75%`** von `T=2` → theoretisches Maximum `1.33×` (im besten Fall gleichschnell wie `T=1`).
- **Unser nativer MTP-Head kostet ~1 Layer (~2.5%)** und dominiert `T=1`-Self-Drafting strikt!
- **Kritische Design-Regel:** **Immer MTP vom `T=1`-Hidden-State draften** (100% in-distribution, vermeidet den 0%-Acceptance-Kollaps aus `loopedqwen` v3.1.2) und nur im Verify-Block bei hoher Entropie `T=2` nachzünden!

### Durchsatz & Wall-Clock auf RX 7900 XTX (Baseline: `Swift T=1 + MTP ≈ 265 tok/s`, 3.000-Token-Agent-Turn)

| Modus | Geschätzter Decode | 3.000-Tok-Turn | Erwarteter Qualitäts-Delta | Urteil |
|---|---:|---:|---|---|
| **Swift `T=1` + MTP (Ist-Stand)** | **~265 tok/s** | **11.3 s** | Baseline | ✅ **Starke Default-Basis** |
| **Swift `T=1` + MTP + `T=1` Short-Trace/Agentic-LoRA** | **~265 tok/s** | **~9–11 s** | Domain-/Tool-/Conciseness-Gain ohne Loop-Steuer | ✅ **Höchster ROI / 0% Risiko** |
| **Swift `T=1` + Confidence-Triggered Review-Turn (~+25% Tok)** | **~265 tok/s** | **~14 s** | Mindestens gleichwertig/besser als statisches Looping (*No Free Loop* `2610.42030`) | ✅ **Bester Default für schwere Coding-/Math-Tasks** |
| **Entropy-Gated `T=2` (EGLR/TaH, ρ=5–10%, Decode-only, `T=1`-MTP)** | **~235–250 tok/s** | **12.0–12.8 s** | **+0–2 pp auf harten Einzel-Entscheidungen** (Non-Thinking / Tool-Calling) | 🟡 **Einziger sinnvoller Loop-Prototyp** |
| Statisches `T=2` (MTP kalibriert aktiv) | ~160–200 tok/s | 15–19 s | +0–2.5 pp (Risk: *latent overthinking*, GPQA sinkt) | ❌ Nur Offline-„Max“-Experiment |
| Statisches `T=2` (MTP aus, wie `Looped-Qwen4` ausliefert) | ~90–110 tok/s | 27–33 s | Wie oben | ❌ **Unbrauchbar gegen `T=1`+MTP** |

### Wo Looping überhaupt gegen `Swift T=1 + Review-Turn` gewinnen kann
- **Pro Looping (nur Entropy-Gated `T=2`):** Kurze Non-Thinking-Ausgaben, **Tool-Call-Auswahl / JSON-Argument-Entscheidungen / Routing**, wo man Qualität nicht einfach durch mehr Thinking-Tokens kaufen kann und der absolute Zeitaufschlag nur Millisekunden beträgt.
- **Contra Looping (`T=1` + Review-Turn gewinnt klar):** Lange `<think>`-Traces (Math/Code), Wissensfragen (`GPQA-D` fiel bei `loopedqwen` von `86.9 → 82.3`), Batch >1, langer Prefill (360K).

---

## 4. Konkrete Entscheidungs-Optionen (Bevor auch nur 1 CU verbrannt wird!)

1. **Option L0 — Kein Loop-Training; Fokus auf `T=1` (EMPFOHLEN als Baseline):**
   - Spart alle `450–750 CU` für bessere **EXL3-v4 Quants** (~5–10 CU pro 40-Layer-Run!) + gezieltes **`T=1` QSA-LoRA** (z. B. Agentic/Tool-Calling/Coding auf `Swift-Heretic`, das wir in Nefon bereits mit `0%` Geschwindigkeitsverlust & `0%` KV-Overhead unterstützen!).
2. **Option L1 — Billiger Vorab-Test (`~0–5 CU`, bevor man 450 CU investiert):**
   - Nachts lokal (oder auf 1× H100 ~2 CU): (a) Entropie-Histogramm von `Swift-Heretic` auf echten Agent-/Tool-Traces messen (wie oft feuert `ρ` wirklich?), und (b) den vorhandenen `Looped-Qwen4` v2.2 Adapter Zero-Shot im **P1-Commit Read-Only Modus** vs Per-Pass-KV auf RULER-32K/128K + Tool-Calling testen.
3. **Option L2 — Vollständiges `P0–P2 + P2-Control` Experiment (`~400–450 CU` auf H100):**
   - Trainiert `Pass-≥2-Only LoRA` + `P1-Commit + PLT 64-tok Ring` auf `Swift-Heretic` **und** den zwingenden `T=1-LoRA`-Control-Arm. Erst wenn `T=2/3` den `T=1`-Control schlägt (`p < 0.05`), folgen Nefon-C++-Integration (2 HIP-Graphen für Entropy-Gated `T=2`) und optional `P3` RLTT (`+150–200 CU`).

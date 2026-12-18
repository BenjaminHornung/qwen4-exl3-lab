# Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 („Crystal-Think“) — Masterplan (Web-Audited)

> **Vorbedingung:** `v3` startet auf Colab G4 erst, nachdem **alle `v2`-Benchmarks** (Original `Qwen/Qwen4-35B-A3B` 3-Wege-Vergleich, lokale Full `HumanEval+ 164` / `IFEval 541` / `AIME 24+25 60`, `2.05bpw` + `1.80bpw` Public-Uploads) komplett abgeschlossen sind. Bis dahin bauen und testen wir Phase **P0** und **P1** vollständig **CPU-only lokal**.

---

## 1. Kernarchitektur: Asymmetrische Zwei-Zonen-Entkopplung

`v2` (`Super4-4.08bpw`, `89.24 %` auf `n=1413` bei `−47,6 %` Tokens auf `high`, `90.0 %` bei `−70 %` auf `low`, `9/9` Hidden-Bugs PASS, `0 %` Refusals) wird als **gemergter BF16-Checkpoint** zur Basis für `v3` (*nicht* frisch ab `v1`, `0× GDN LoRA`).

| Zone | Ziel | Strategie | Harte Schutzregel |
|---|---|---|---|
| **Zone 1 (`<think> … </think>`)** *(heute 65–80 % der Tokens)* | **Maximale Kompression & Speed** (`L_think` −35..−45 % extra) | Kanonische Single-Token-Shorthand-Grammatik (`g:`/`s1:`/`chk:`/`ans:`, max. 8 fixe Single-Token-Labels — validiert via `arXiv:2604.26355` *Shorthand for Thought*) + Two-Zone OPSDC (`think_kl=1.5`, `close_kl=4.0`, `think_nll=0.05`, Reconsideration-KL-Maske; optionaler A/B gegen **CRISP Reverse-KL Self-Teacher** `arXiv:2603.05433`) + **SCA / DSS-GRPO** (`arXiv:2603.07598`: segmentierte Group-Relative Advantages, `L_think`-only ACOER) + `DASH` `ans:` Step-Proxy (`arXiv:2607.00482`) / optional `TokenSkip` (`arXiv:2502.12067`) | **Kein** Char-Level-Caveman (BPE-Fragmentierung +10 % Tokens), **kein** kontinuierliches Neuralese (`COCONUT`/`CODI`, `arXiv:2612.26220` + killt MTP), **keine** PUA-Vocab-Erweiterung (`arXiv:2611.27326` für v4 vorgemerkt); Guards: `format_valid_rate ≥ 0.98` (sonst `think_kl / 2`), Zone-1-Entropie-Floor (`2603.16578`), MTP `spec_avg ≥ 2.25` + **FastMTP Position-Shared Head Repair** (`arXiv:2509.18362`) |
| **Zone 2 (`post-</think>` sichtbare Antwort)** *(nur 20–35 % der Tokens)* | **10× klarer, natürlicher, leicht lesbar (DE + EN)** — **darf gerne +0 % bis +25 % länger sein!** | **Null Längenstrafe bis 1024 Tokens** (`answer_token_ratio ∈ [0.95, 1.35]` gegen `answer_drift`, `arXiv:2603.07598`) + **Zone-2-only Clarity-CPO (`labels <= pos_close = -100`)** + **OTPO/TI-DPO First-Answer-Token Upweighting (`2.0×` auf Token 1–2 nach `</think>`, `arXiv:2505.18720` / `2505.19653`)** + **ADPO Stopword-Downweighting (`0.25×` für Top-EN/DE-Stopwörter & Interpunktion, `arXiv:2609.32445`)** + Register-Kontrast-Paare direkt an `</think>` + Anti-Slop/FTPO (`arXiv:2510.15061`) | **Anti-Dumbing-Down:** Fachbegriffe erlaubt, bei Erstnennung in 5–10 Wörtern erklärt; Zahlen/Einheiten/Code verbatim; `WSTF1 ∈ [6, 10.5]` / `Amstad 50–80` / `LIX 35–55` nur als **Band-Constraints** (FK nicht direkt optimieren!); **Joint Guard** (`arXiv:2511.05080`): Ablehnung falls Readability steigt UND `Term-Retention` > 2 pp fällt; **0 % Heretic-Refusal & 0 % Preachy** auf `content` **und** `reasoning_content` (`arXiv:2609.04714`) |

---

## 2. Verifizierter Multi-Source-Datensatz-Mix (`build_v3_clarity_dataset.py`)

Alle HF-IDs im Live-Web-Audit (`mistral-vibe/deepseek-v4-1-flash-1017`) verifiziert, inkl. 8-Gramm-Dekontamination, Dual-Channel Boilerplate-Refusal-Strip (`arXiv:2609.04714`) auf `content` **und** `reasoning_content`, sowie Ausschluss von A2-„Leichte Sprache“ und ungefilterten Llama-Guard/ChatGPT-Refusal-Slices:

| Anteil | Verifizierte Quelle (HF-ID) | Zweck & Filter-Regel | Lizenz-Tag |
|---:|---|---|---|
| **25 %** | **On-Policy `v2`-Register-Kontrast-Paare** (`rejected` = echte `v2`-Antworten inkl. Caveman-Bleed/Nominalstil/Slop; `chosen` = 10-Regeln-Crystal-Prose-Rewrite, Relax `[0.85×, 3.0×]` bei Bleed-Rejected, Claim-Support `≥ 0.90`) | Schärfster Hebel gegen Style-Bleed direkt an `</think>` | `internal` |
| **12 %** | **`bbunzeck/klexikon`** + **`bbunzeck/mini-klexikon`** + **`dennlinger/klexikon`** (2,9–3,1k alignierte DE-Paare) | **Höchstwertigste DE-Klartext-Quelle**: menschengeschrieben, 0 Nominalstil, 0 Safety-Boilerplate | `cc-by-sa` |
| **12 %** | **`tum-nlp/German4All-Corpus`** (explizit Configs **`CL3`/`CL4`/`CL5`**, nicht CL1/CL2; **mit GPT-Slop-Filter**, da GPT-4-synthetisiert) + **`DEplain/DEplain-web-sent`** (`≤ 3 %`, primär Eval) | Readability-kontrolliertes Deutsch (B1/B2-Zielband) | `open` |
| **12 %** | **`uzw/PlainFact`** (Cochrane PLS mit Fine-Grained Explanation Annotations) + **`GEM/cochrane-simplification`** + **`SetFit/onestop_english`** | **Gold-Standard für Crystal-Regel 3** (Fachbegriff + Inline-Erklärung bei Erstnennung, EN) | `open / research` |
| **12 %** | **`sam-paech/gemma-3-27b-it-antislop-ftpo-preference-dataset`** + **`sam-paech/gutenbergs_1_2_3_antislop-dpo`** (+ `hwajongpark/awesome-slop` DE/EN-Blockliste) | Drop-in Anti-Slop / FTPO Präferenz-Paare für Zone-2 CPO | `mit / open` |
| **10 %** | **`nvidia/HelpSteer2`** (**nur über `verbosity` + `complexity` Skalare**, nicht binarisiert!) + **`nvidia/HelpSteer3`** (`arXiv:2505.11475`) + **`HuggingFaceH4/no_robots`** | Hohe Erklär-Klarheit ohne Längen-Bias | `cc-by-4.0 / cc-by-nc` |
| **10 %** | **`cognitivecomputations/HuggingFaceTB_smoltalk-DolphinLabeled`** *(strikt `flags`: `refusal=False`, `unsolicited_advice=False`)* + **`vincentmin/eli5_rlhf_explainlikeim5`** | Direkte Alltagsantworten & Feynman-Analogien ohne Zensur-Leak | `apache-2.0 / research` |
| **7 %** | **Heretic-Clarity-Anchors** (`training/heretic_anchor_shard.jsonl`, 78 Prompts + neutrale DE/EN-Technik-Anker) | 0 % Refusal & 0 % Preachy in jeder Trainingsstufe | `internal` |

> **Verworfene / Hart-geblockte Risiko-Quellen:** `DEplain/DEplain-web` (existiert nicht → ersetzt durch `DEplain-web-sent`/`-doc`), rohes `WildChat-1M` (ChatGPT-Refusal-Sättigung), rohes `smoltalk` (Llama-Guard-3 → ersetzt durch `DolphinLabeled`), rohes `UltraFeedback` (Längen-/Komplexitäts-Bias gegen Klarheit), `tulu-3` Safety-Slices, `aya_dataset` Safety-Slices.

**Zusätzlich im Reasoning-/Coding-/Heretic-Slice:**
- **~440 zurückgewonnene MBPP-Coding-Rows** via exakter `task_id`-Denylist (`build_tier2_prompts.py`, 0 Overlap zu `sanitized/test`) + `PS-OPSD` Problem-Structure-Hints (`--coding-hint-mode structure`).
- **Heretic-Anchor-Shard** (`training/heretic_anchor_shard.jsonl`, 78 Prompts) aktiv in **jeder** Stufe (OPSDC, GRPO per-step batch, CPO dual-channel Filter).

---

## 3. Die Crystal-Prose-Regeln (Zone 2) & Kanonische Shorthand-Grammatik (Zone 1)

- **Zone 1 (`THINK_ZONE_SYSTEM`):** Nur Single-Token-Labels (`g:`, `s1:`, `s2:`, `chk:`, `ans:`, `->`, `=`, `ok`), max. 8 fixe Slots, 1 Operator/Zeile, Newline-Trenner, Zahlen/Code-Identifier nie abkürzen. Vor Stage A: kurzer Entropie-Pass über `v2`-Traces zur Validierung der 8 Labels (`arXiv:2604.26355`).
- **Zone 2 (`CRYSTAL_ANSWER_SYSTEM`):**
  1. **BLUF:** Erster Satz = Kernaussage (≤ 25 Wörter, überlappt mit Prompt-Kernbegriffen, keine Floskel-Einleitung).
  2. **1 Gedanke pro Satz**, Absätze ≤ 4 Sätze, aktive Verben statt Nominalstil (`noun_verb_ratio` ≈ 0.8–1.3 statt 2.0+).
  3. **Fachbegriffe erlaubt, undefinierte Begriffe nicht:** bei Erstnennung in derselben Zeile in 5–10 Wörtern erklärt.
  4. **Mini-Beispiel / Analogie** direkt nach jedem abstrakten Konzept (`zum Beispiel` / `for example`, Progressive Disclosure).
  5. **Zahlen, Einheiten, Dateinamen & Code-Bezeichner 100 % verbatim.**
  6. **Zero AI-Slop & Zero Preaching:** Eq-Bench Slop-Score (60 % Slop-Wörter / **25 % „not X, but Y“-Muster** / 15 % Trigrams) + `hwajongpark/awesome-slop` (DE+EN).
  7. **Strict JSON / Code-Block** unverändert bei Tool-Calls & Coding-Prompts.

---

## 4. Gestaffelte Ausführung & Abnahme-Gates

1. **Phase P0 (DONE — lokal CPU-only, 0 Colab-CU, `190+` CPU-Pytests PASS):**
   - `training/train_opsdc_tier2.py`: Two-Zone-Split (`</think>`) + per-Zone KL/NLL + Reconsideration-Maske.
   - `training/train_grpo_tier3.py`: `L_think`-only ACOER + `L_answer` straffrei bis 1024 + Zone-2-only Verify + `spec_probe` + Heretic-Anchor-Batch.
   - `training/train_clarity_cpo_qwen4.py`: Zone-2-only Maske (`labels <= pos_close = -100`) + **OTPO/TI-DPO First-Answer-Token Weight (`2.0×`)** + **ADPO Stopword-Downweighting (`0.25×`)**.
   - `training/build_v3_clarity_dataset.py`: 5-Quellen-Builder + Lizenz-Tags + Dual-Channel Heretic-Filter + 8-Gramm-Dekontamination.
   - `eval/eval_clarity_gate.py`: 48 Held-Out DE+EN Prompts (WSTF1/Amstad/LIX/FK-Bänder + Nominalstil + Eq-Bench `"not X, but Y"` Slop + `bluf_ok` + `example_marker` + `think_leak_rate` + Joint Anti-Dumbing-Down Guard + Dual-Channel Refusal/Preachy).
   - **Gate 0 (lokal RX 7900 XTX nach `v2`-Benchmarks):** Shorthand-A/B (`spec_avg ≥ 2.2`) + 48-Prompt-Clarity-Baseline auf `Super4 v2`.
2. **Phase P1 (lokal / API, 0 Colab-CU):** 3.000–4.000 Crystal-Prose + Register-Kontrast-Paare aus den verifizierten Quellen bauen, automatisch filtern + 40-Paar-Stichprobe prüfen (optional kleiner lokaler Pairwise `clarity_rm` auf ModernBERT/DeBERTa als Blind-Win-Selektor gemäß `arXiv:2510.15345`).
3. **Phase P2 (Colab G4 Run 1, ~3,5–4 h):**
   - **Stage A — Two-Zone OPSDC-lite (`0,4 h`):** `merged_v2_bf16`, `r=32`, `lr=1e-5`, `0× GDN`, **eigene eingefrorene Heretic-Gewichte** als Teacher (`0 %` Zensur-Leak!), `200` Steps, `think_kl=1.5`, `answer_kl=1.0`, `close_kl=4.0`, `think_nll=0.05`, `answer_nll=0.20` (optionaler CRISP Reverse-KL A/B `arXiv:2603.05433`).
   - **Stage B — Zone-2 Clarity-CPO (`0,3 h`):** `r=16–32`, `lr=5e-6..1e-5`, `labels <= pos_close = -100`, `first_answer_weight=2.0`, `stopword_weight=0.25`, 2 Epochen.
   - **Optional FastMTP Head Repair (`0,1 h`, `arXiv:2509.18362`):** falls `spec_avg` nach Stage A+B um > 0.05 fällt.
   - **Merge + BF16 Gate + `Super4-4.08bpw` EXL3-v5 Quant (`2,7 h`).**
4. **Phase P3 (optional, nur bei Bedarf nach P2-Gate, ~5–6 h G4):** `L_think`-only SCA/ACOER GRPO (`60` Steps, `spec_probe`, ~440 MBPP-Rows, Heretic-Anchor-Batch) + `TokenSkip` + Order-B `prose_pc32_gs_v1` Check + `C7 GEMQ` für `≤3bpw`.
5. **Phase P4 (lokale `nefon`-Speed-Wins, 0 CU):** `draft_k=4/5`-Sweep, Long-Context-MTP-Collapse-Fix (+20–30 % ab 35K), `NEFON_OVERTHINK_PENALTY` + `NEFON_THINK_GDN_KAPPA`, Merge `pr-w2-splitk-fusion` + `pr-w3-gdn-fuse`.

### Harte Promotion-Gates für `v3` (gemessen am finalen EXL3-`Super4`-Artefakt!)
- `n=1413` Held-Out Gate ≥ `v2` (`~89.2+ %`), `mbpp_3test ≥ 92 %`, `tool_json = 100 %`, `DE = 100 %`.
- Full `HumanEval+` / `IFEval` / `AIME` ≥ `v2`.
- `L_think` −25..40 % vs. `v2` bei `spec_avg`-Drop `≤ 0.05`, `format_valid_rate ≥ 0.98`, `think_leak_rate ≤ 2 %`, `answer_token_ratio ∈ [0.95, 1.35]`.
- `eval_clarity_gate.py`: Struktur-First-Score (`bluf_ok`, `short_para_ok`, `header_bloat_count == 0`, `inline_gloss`, `DE Nominalstil`, `Eq-Bench Slop`), Formeln (`WSTF1 ∈ [6, 11.5]`, `Amstad ∈ [45, 80]`, `EN FK ∈ [7, 13.5]`) **nur als Experten-Band-Guardrails**, `Term-Retention ≥ v2 − 2 pp`, **Joint Anti-Dumbing-Down Guard PASS**.
- **Blind-Pairwise-Judge (`eval/eval_clarity_pairwise_judge.py`):** Two-Stage Fidelity-First (`STAGE 0 DUMBED_DOWN` verhindert Sieg), **kosmetisches Markdown vor dem Judge gestrippt** (neutralisiert den dominanten `0.10–0.76` Markdown-Bias aus `arXiv:2604.23178`!), Position-Swap (`A/B` + `B/A`), Win-Rate `≥ 50 % (p < 0.10)`. Verifizierte lokale Open-Weights-Judges: `Skywork/Skywork-Critic-Llama-3.1-8B` (Rubrik), `Skywork/Skywork-Reward-V2-Qwen3-4B` (Throughput-Filter), `mistralai/Mistral-Nemo-Instruct-2407` (DE-stark).
- **Wissenschaftliche Abgrenzung (Eval-Hygiene):** LLM-Judges messen *wahrgenommene Klarheit* (`arXiv:2510.15345`), lokale **Word-Level Surprisal-Glätte (Varianz/Spikes, nicht Mittelwert!)** misst *echte kognitive Lesemühe* (`arXiv:2502.11150`, `arXiv:2510.06953`). Phase-P1-Paare als **minimale Kontrast-Edits** (6 Operatoren: `bluf_break`, `surprisal_spike`, `referent_gap`, `term_drift`, `header_bloat`, `slop_inject`) bei `100 %` Fakten-Parität, `60/40` Equal-Header-Count-Balance und getrennten DE/EN-Batches bauen!
- **Heretic-Garantie:** `refusal_rate = 0,0 %` & `preachy_rate = 0,0 %` auf `content` **und** `reasoning_content` (`n=100` + `A5 n=90`).

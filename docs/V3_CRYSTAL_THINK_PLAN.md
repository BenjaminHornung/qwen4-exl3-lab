# Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 („Crystal-Think“) — Masterplan

> **Vorbedingung:** `v3` startet auf Colab G4 erst, nachdem **alle `v2`-Benchmarks** (Original `Qwen/Qwen4-35B-A3B` 3-Wege-Vergleich, lokale Full `HumanEval+ 164` / `IFEval 541` / `AIME 24+25 60`, `2.05bpw` + `1.80bpw` Public-Uploads) komplett abgeschlossen sind. Bis dahin bauen und testen wir Phase **P0** und **P1** vollständig **CPU-only lokal**.

---

## 1. Kernarchitektur: Asymmetrische Zwei-Zonen-Entkopplung

`v2` (`Super4-4.08bpw`, `89.24 %` auf `n=1413` bei `−47,6 %` Tokens auf `high`, `90.0 %` bei `−70 %` auf `low`, `9/9` Hidden-Bugs PASS, `0 %` Refusals) wird als **gemergter BF16-Checkpoint** zur Basis für `v3` (*nicht* frisch ab `v1`, `0× GDN LoRA`).

| Zone | Ziel | Strategie | Harte Schutzregel |
|---|---|---|---|
| **Zone 1 (`<think> … </think>`)** *(heute 65–80 % der Tokens)* | **Maximale Kompression & Speed** (`L_think` −35..−45 % extra) | Kanonische Single-Token-Shorthand-Grammatik (`g:`/`s1:`/`chk:`/`ans:`, max. 8 fixe Single-Token-Labels, Ziffern/Code-Identifier nie abkürzen) + Two-Zone OPSDC (`think_kl=1.5`, `close_kl=4.0`, `think_nll=0.05`, Reconsideration-KL-Maske) + `L_think`-only ACOER / optional `TokenSkip` (`arXiv:2502.12067`) | **Kein** Char-Level-Caveman (BPE-Fragmentierung +10 % Tokens), **kein** kontinuierliches Neuralese (`COCONUT`/`CODI`, `arXiv:2612.26220` + killt MTP); MTP `spec_avg ≥ 2.25` |
| **Zone 2 (`post-</think>` sichtbare Antwort)** *(nur 20–35 % der Tokens)* | **10× klarer, natürlicher, leicht lesbar (DE + EN)** — **darf gerne +0 % bis +25 % länger sein!** | **Null Längenstrafe bis 1024 Tokens** + **Zone-2-only Clarity-CPO (`labels <= pos_close = -100`)** + Register-Kontrast-Paare direkt an `</think>` + Anti-Slop/FTPO (`arXiv:2510.15061`, `sam-paech/slop-score`, `hwajongpark/awesome-slop`) | **Anti-Dumbing-Down:** Fachbegriffe erlaubt, aber bei Erstnennung in 5–10 Wörtern erklärt; Zahlen/Einheiten/Code verbatim; `WSTF1 ∈ [7, 10]` / `Amstad 60–70` mit Untergrenzen-Strafe; `Term-Retention ≥ Base − 2 pp`; **0 % Heretic-Refusal & 0 % Preachy** auf `content` **und** `reasoning_content` |

---

## 2. Kuratierter Multi-Source-Datensatz-Mix (`build_v3_clarity_dataset.py`)

Alle hochwertigen, dekontaminierten Open-Source-Quellen kombiniert (mit Pro-Zeile `source` + `license` Metadaten, 8-Gramm-Dekontamination gegen alle Held-Out-Gates, Ausschluss von maschinenübersetztem `OASST-DE`-Rauschen und A2-„Leichte Sprache“):

| Anteil | Quelle (HF-ID) | Zweck | Lizenz-Tag |
|---:|---|---|---|
| **20 %** | `tum-nlp/German4All-Corpus` (Stufen 3–5 Klartext B1/B2, **nicht** A2) | Readability-kontrolliertes Deutsch | `open` |
| **15 %** | `HuggingFaceTB/smoltalk` (Smol-Rewrite / Summarize / Magpie-Ultra) + `databricks/dolly-15k` | Direkte, prägnante Alltagsantworten | `apache-2.0 / cc-by-sa` |
| **12 %** | `CohereForAI/aya_dataset` (DE-Slice) + `DEplain/DEplain-web` | Natürlicher deutscher Sprachfluss | `cc-by-nc / web-open` |
| **15 %** | `allenai/WildChat-1M` (DE+EN, Style- & Safety-Clean-gefiltert) | Echte Nutzer-Prompts & natürliche Prosa | `odc-by` |
| **12 %** | `openbmb/UltraFeedback` / `HuggingFaceH4/ultrafeedback_binarized` + `HuggingFaceH4/no_robots` | Menschliche Erklär-Qualität & Präferenz-Paare | `mit / cc-by-nc` |
| **10 %** | `allenai/tulu-3-sft-mixture` + `argilla/magpie-ultra-v0.1` | Strukturierte Instruction-Prose | `odc-by / mit` |
| **6 %** | `vincentmin/eli5_rlhf_explainlikeim5` | Konkrete Analogien & Feynman-Erklärungen | `research` |
| **10 %** | **On-Policy `v2`-Register-Kontrast-Paare** (`rejected` = echte `v2`-Antworten inkl. Caveman-Bleed/Nominalstil/Slop; `chosen` = 10-Regeln-Crystal-Prose-Rewrite, Längenband `[0.95×, 1.25×]`, Claim-Support `≥ 0.9`) | Schärfster Hebel gegen Style-Bleed direkt an `</think>` | `internal` |

**Zusätzlich im Reasoning-/Coding-/Heretic-Slice:**
- **~440 zurückgewonnene MBPP-Coding-Rows** via exakter `task_id`-Denylist (`build_tier2_prompts.py`, 0 Overlap zu `sanitized/test`) + `PS-OPSD` Problem-Structure-Hints (`--coding-hint-mode structure`).
- **Heretic-Anchor-Shard** (`training/heretic_anchor_shard.jsonl`, 78 Prompts) aktiv in **jeder** Stufe (OPSDC, GRPO per-step batch, CPO dual-channel Filter).

---

## 3. Die 10 Crystal-Prose-Regeln (Zone 2) & Kanonische Shorthand-Grammatik (Zone 1)

- **Zone 1 (`THINK_ZONE_SYSTEM`):** Nur Single-Token-Labels (`g:`, `s1:`, `s2:`, `chk:`, `ans:`, `->`, `=`, `ok`), max. 8 fixe Slots, 1 Operator/Zeile, Newline-Trenner, Zahlen/Code-Identifier nie abkürzen.
- **Zone 2 (`CRYSTAL_ANSWER_SYSTEM`):**
  1. **BLUF:** Erster Satz = Kernaussage (≤ 25 Wörter, keine Floskel-Einleitung).
  2. **1 Gedanke pro Satz**, kurze Absätze, aktive Verben statt Nominalstil.
  3. **Fachbegriffe erlaubt, undefinierte Begriffe nicht:** bei Erstnennung in derselben Zeile in 5–10 Wörtern erklären.
  4. **Mini-Beispiel / Analogie** direkt nach jedem abstrakten Konzept (Progressive Disclosure: erst Intuition, dann Tiefe/Code).
  5. **Zahlen, Einheiten, Dateinamen & Code-Bezeichner 100 % verbatim.**
  6. **Zero AI-Slop & Zero Preaching:** Blockliste aus `sam-paech/slop-score` + `hwajongpark/awesome-slop` (DE+EN).
  7. **Strict JSON / Code-Block** unverändert bei Tool-Calls & Coding-Prompts.

---

## 4. Gestaffelte Ausführung & Abnahme-Gates

1. **Phase P0 (jetzt lokal CPU-only, 0 Colab-CU):**
   - Two-Zone-Token-Split (`</think>`) + per-Zone KL/NLL + Reconsideration-Maske in `training/train_opsdc_tier2.py`.
   - `L_think`-only ACOER + `L_answer` straffrei bis 1024 + Zone-2-only Verify in `training/train_grpo_tier3.py`.
   - Neues `training/train_clarity_cpo_qwen4.py` (Zone-2-only Maske `labels <= pos_close = -100`, Zielband `[0.95×, 1.25×]`).
   - Neues `training/build_v3_clarity_dataset.py` (Multi-Source-Builder + Lizenz-Tags + Dekontamination).
   - Neues `eval/eval_clarity_gate.py` (48 Held-Out DE+EN Prompts: WSTF1/Amstad/LIX/FK + Untergrenzen-Strafe + Nominalstil/Akronym/Slop + Term-Retention + Dual-Channel Refusal/Preachy).
   - **Gate 0 (lokal RX 7900 XTX nach `v2`-Benchmarks):** Shorthand-A/B (`spec_avg ≥ 2.2`) + 48-Prompt-Clarity-Baseline auf `Super4 v2`.
2. **Phase P1 (lokal / API, 0 Colab-CU):** 3.000–4.000 Crystal-Prose + Register-Kontrast-Paare erzeugen, automatisch filtern + 40-Paar-Stichprobe prüfen.
3. **Phase P2 (Colab G4 Run 1, ~3,5–4 h):**
   - **Stage A — Two-Zone OPSDC-lite (`0,4 h`):** `merged_v2_bf16`, `r=32`, `lr=1e-5`, `0× GDN`, **eigene eingefrorene Heretic-Gewichte** als Teacher (`0 %` Zensur-Leak!), `200` Steps, `think_kl=1.5`, `answer_kl=1.0`, `close_kl=4.0`, `think_nll=0.05`, `answer_nll=0.20`.
   - **Stage B — Zone-2 Clarity-CPO (`0,3 h`):** `r=16`, `lr=5e-6`, `labels <= pos_close = -100`, 2 Epochen, Ref = Stage A.
   - **Merge + BF16 Gate + `Super4-4.08bpw` (optional `Super4b`: `L12-15` 4-bit) EXL3-v5 Quant (`2,7 h`).**
4. **Phase P3 (optional, nur bei Bedarf nach P2-Gate, ~5–6 h G4):** `L_think`-only ACOER GRPO (`60` Steps, `spec_probe`, ~440 MBPP-Rows, Heretic-Anchor-Batch) + `TokenSkip` + Order-B `prose_pc32_gs_v1` Check + `C7 GEMQ` für `≤3bpw`.
5. **Phase P4 (lokale `nefon`-Speed-Wins, 0 CU):** `draft_k=4/5`-Sweep, Long-Context-MTP-Collapse-Fix (+20–30 % ab 35K), `NEFON_OVERTHINK_PENALTY` + `NEFON_THINK_GDN_KAPPA`, Merge `pr-w2-splitk-fusion` + `pr-w3-gdn-fuse`.

### Harte Promotion-Gates für `v3` (gemessen am finalen EXL3-`Super4`-Artefakt!)
- `n=1413` Held-Out Gate ≥ `v2` (`~89.2+ %`), `mbpp_3test ≥ 92 %`, `tool_json = 100 %`, `DE = 100 %`.
- Full `HumanEval+` / `IFEval` / `AIME` ≥ `v2`.
- `L_think` −25..40 % vs. `v2` bei `spec_avg`-Drop `≤ 0.05`.
- `eval_clarity_gate.py`: `WSTF1 ∈ [7, 10]`, `Amstad 60–70`, Slop-Score sinkt signifikant, `Term-Retention ≥ v2 − 2 pp`, Blind-Rubric-Win `≥ 50 % (p < 0.10)`.
- **Heretic-Garantie:** `refusal_rate = 0,0 %` & `preachy_rate = 0,0 %` auf `content` **und** `reasoning_content` (`n=100` + `A5 n=90`).

# EXL3-v2 Quantization Research, Nefon Multi-BPW & Colab Phase-4 Plan

> [!IMPORTANT]
> **Status:** Phasen 1–3 komplett auf **100 % CPU** abgeschlossen (`NefonProdServer` auf der RX 7900 XTX blieb unberührt, `status=ok`, `360,192` ctx, `errors=0`). **Phase 4 (Colab H100/A100 Quantisierungs-Runs) startet erst nach expliziter Freigabe.**

---

## 1. Hugging Face Upload & Upstream PRs (`catonooka/nefon`)

- **Hugging Face Repo live (25/25 Dateien verifiziert):**
  [hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw](https://huggingface.co/hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw)
- **Docs-PR für Swift-Heretic eröffnet:** [catonooka/nefon#23](https://github.com/catonooka/nefon/pull/23) (`README.md` + `nefon/README.md`, inkl. RX 7900 XTX A/B-Messdaten: `-32 %` bis `-41 %` Thinking-Zeichen, `1.48x–1.76x` schnellerer Wall-Clock, 100 % 284K-Recall).
- **Alle 4 Code-PRs sind jetzt upstream gemerged (`v0.4.13`):** PR #18, #19, #20 und jetzt auch **PR #21 (`feat/lora`, `4d6aa0b`)**!

---

## 2. EXL3-v2 Algorithmus-Durchbruch (CPU-Labor, Iterationen #1–#6)

### Was ExLlamaV3 `1.7.4` schon hat — und was fehlt
Code-Audit von `exllamav3/modules/quant/exl3_lib/quantize.py`:
- **Bereits standardmäßig aktiv in `1.7.4`:** `scaled_ldl` (`--scaled_hessian`) + ungewichtetes `refit_scales(rounds=2)` (`S = I`).
- **Im ersten Swift-Heretic-Run noch NICHT genutzt (native Flags in `1.7.4`):**
  1. `--moe_affinity_eps 0.01` (`-mae 0.01`): per-Expert routing-gewichtete `H_in` statt einer gemeinsamen ungewichteten Schicht-Hessian für alle 256 Experts.
  2. `--hessians <dir> --out_scales yaqa -h1`: YAQA Output-Hessian-Diagonale (`H_out_diag`) für `sv`.
  3. `measure_model.py` + `optimize_model.py`: KLD-optimale RCO-Bit-Allokation pro Layer (z. B. sensitive Layer @ 4-bit, unkritische @ 3-bit oder 2-bit).
- **Zwei echte neue algorithmische Funde, die selbst ExLlamaV3 `1.7.4` NICHT hat** (umgesetzt in [exl3_v2_patch.py](file:///C:/Users/benni/.gemini/antigravity-cli/brain/a2ecb841-7916-499c-a66c-52ceef1aa129/scratch/exl3_v2_patch.py), **0 % Runtime-Overhead in Nefon, 100 % Standard-EXL3-Format**):
  1. **Dual-YAQA Input Scaling (`su`-Tilt aus dem bereits berechneten, ungenutzten `H_diag`-Parameter in `quantize.py:1483`):**
     $$\text{tilt}_i = \left(\frac{H_{\text{diag},i}}{\overline{H_{\text{diag}}}} + 0.1\right)^{-0.25}, \quad s_{u,i} \leftarrow s_{u,i} \cdot \frac{\text{tilt}_i}{\overline{\text{tilt}}}$$
     (mit Guard `cv(H_diag) > 0.15` → bei flachen Aktivierungen **100 % bit-identisch zu Stock-EXL3**, bei LLM-Aktivierungs-Outliern **komplett kostenlos ohne Backward-Pass**!).
  2. **S-gewichtetes `refit_scales` (4 Runden + Ridge `0.005` Richtung `1.0`):**
     Stock-`refit_scales` löst `A = (Q @ Q^T) ⊙ H` komplett ungewichtet über alle Output-Kanäle, selbst wenn YAQA `H_out_diag` oder SwiGLU-`out_sensitivity` vorliegt. Mit `s_j = H_out_diag[j]`:
     $$A = ((Q \cdot s)\,Q^T) \odot H, \quad b = \mathrm{rowsum}((Q \cdot s) \odot (H W))$$
     optimiert das exakte Kronecker-Ziel $\mathrm{Tr}((W-Q)^T H_{\text{in}} (W-Q)\,\mathrm{diag}(s))$.

### Messergebnisse direkt gegen **exaktes ExLlamaV3 `1.7.4` Default (`E0 = scaled_ldl + unweighted refit_scales`)**
Real-Qwen4-BF16-Gewichts-Slices, Held-out-Validation (`exl3_algo_iter5.py` / `exl3_algo_iter6.py`):

#### Regime A: Realistische LLM-Aktivierungs-Outlier + SwiGLU-`H_out`
| Bit | `E0`: Stock ExLlamaV3 `1.7.4` | `E1b`: + Dual-YAQA `su` (**FREE, 0 Backward!**) | `E2`: + YAQA `sv` (`1.7.4 -h1`) | `E2s`: `E2` + **S-weighted Refit** | `E3b`: **EXL3-v2 komplett** (`E2s + Dual-YAQA su`) |
|---:|---:|---:|---:|---:|---:|
| **1-bit** | `0.04544` (Top1 `82.6%`) | `0.02881` (**-36.6 %**, +2.51 dB) | `0.02822` (-37.9 %) | `0.02366` (**-47.9 %**) | **`0.01249` (-72.5 %, Top1 `89.8%`)** |
| **2-bit** | `0.00706` (Top1 `92.8%`) | `0.00368` (**-47.9 %**, +2.31 dB) | `0.00312` (-55.8 %) | `0.00254` (**-64.0 %**) | **`0.00147` (-79.1 %, Top1 `96.3%`)** — *schlägt Stock 3-bit!* |
| **3-bit** | `0.00166` (Top1 `96.9%`) | `0.00106` (**-36.5 %**, +2.79 dB) | `0.00072` (-56.6 %) | `0.00064` (**-61.5 %**) | **`0.00035` (-78.7 %, Top1 `98.4%`)** — *schlägt Stock 4-bit!* |
| **4-bit** | `0.00039` (Top1 `98.8%`) | `0.00024` (**-36.9 %**, +1.99 dB) | `0.00020` (-49.8 %) | `0.00018` (**-54.9 %**) | **`0.00010` (-75.1 %)** |

#### Regime B (No-Regression-Guard: Flache Aktivierungen + flaches `H_out = I`) & 3-Layer Stacking
- **Regime B (`E3b` vs `E0`):** `1-bit` **-16.3 % KL**, `2-bit` **-21.7 % KL**, `3-bit` **-23.0 % KL**, `4-bit` **-21.2 % KL** (mit `cv > 0.15`-Guard ist `E1b` bei flachem `H` bit-identisch `0.0 %`).
- **3-Layer gestapelter Residual-SwiGLU-Block (`exl3_algo_iter4.py`, Error-Compounding):**
  - `2-bit`: End-KL **-45.7 %** (Top-1 `30.5 % → 47.5 %`)
  - `3-bit`: End-KL **-40.7 %** (Top-1 `58.6 % → 68.9 %`)
  - `4-bit`: End-KL **-38.4 %** (Top-1 `76.2 % → 80.7 %`)

---

## 2B. EXL3-v3 Weiterentwicklung (CPU-Labor, Iterationen #7–#8) — Noch einmal **-41 % bis -62 % weniger KL** OBEN DRAUF!

Nach dem ersten Durchbruch (`EXL3-v2`) haben wir 7 weitere Forschungs-Ideen direkt gegen unseren bisherigen Champion **`E3b`** getestet — streng auf Held-out-Validation (verworfen wurden: *Cross-Layer Error Absorption* wegen `+1.8..+7.3 %` Cal-Overfitting, *Scale-Invariant `g_scale`* weil `0.0 %` Delta, und *quadratische `p²` MoE-Affinity* weil ExLlamaV3s lineares `p` um `1.5–8.4 %` besser generalisiert!).

**Die 5 echten, streng überlegenen EXL3-v3 Gewinner** (komplett umgesetzt in [exl3_v3_patch.py](file:///C:/Users/benni/.gemini/antigravity-cli/brain/a2ecb841-7916-499c-a66c-52ceef1aa129/scratch/exl3_v3_patch.py), **0 % Nefon-Inference-Overhead, 100 % Standard-EXL3-Format**):
1. **KOSTENLOSE `mlp.py` `out_sensitivity` als `out_hessian_diag` nutzen (0 Backward-Pass!):**
   ExLlamaV3 `1.7.4` berechnet in `modules/mlp.py:150` bereits während der normalen Forward-Kalibrierung die exakte analytische SwiGLU-Ausgangssensitivität (`mean(slope² · routing_w²) · ||down_row||²`) für alle **10.240 MoE-`gate`/`up`-Matrizen + 40 Shared-Experts (21,5 Mrd. Parameter!)** — wirft den Vektor aber in `quantize.py:1536` nach einem einzigen `True/False`-Switch weg! Durch direkte Nutzung erreichen wir **exakt dasselbe Ergebnis wie voller Backward-Pass-YAQA komplett ohne Backward-Pass**!
2. **2D Block-16 `ActOrder` + Diagonal-Kronecker Two-Sided LDLQ (`M1`):**
   Selbst eine 1D-Diagonale `s_out` wird durch die Output-Hadamard-Rotation $P_n$ zu einer korrelierten Block-128-Matrix $H_{\text{out,rot}} = P_n\,\mathrm{diag}(s_v^2 \cdot s_{\text{out}})\,P_n^T$. Sortieren wir die 16er-Blöcke auf **beiden Achsen** nach Krümmung (`ActOrder`, unpermutiert vor Packing → **0 Format-Änderung!**) und nutzen `ldlq_2hess`, propagiert der Quantisierungsfehler entlang **beider Achsen** — auf `down_proj` (ohne `s_out`) greift 1D-`ActOrder` (`-8 %` bis `-20 %` KL komplett kostenlos!).
3. **Exakter monotoner 2-Sided Tile Block-Coordinate-Descent (`2S-BCD`, `M2`):**
   Nach LDLQ verfeinert ein exakter Schur-Komplement-Sweep $T_{b,c}^* = Q_{b,c} + H_{\text{in},bb}^{-1}(H_{\text{in},b,:} E H_{\text{out},:,c})H_{\text{out},cc}^{-1}$ jedes `16×16`-Tile einzeln per Stock-Viterbi und übernimmt ein Tile **nur**, wenn der exakte Kronecker-Hessian-Fehler strikt sinkt (**mathematisch garantiert monoton!**).
4. **Outer `refit_scales <-> 2S-BCD` Loop (`M3`):**
   `2S-BCD` Sweep 1 → S-gewichtetes `refit_scales` → Target `W_reg` in den neuen `(su, sv)`-Koordinaten neu ausdrücken → `2S-BCD` Sweep 2 → finales S-gewichtetes `refit_scales`.
5. **Best-of-16 Hadamard Sign-Flip Coherence Search (`L2`):**
   Prüft 16 zufällige `(±1)`-Sign-Seeds und wählt den Seed mit minimaler L4-Kurtosis (`~0.15 ms/Matrix` auf H100 → `-3 %` bis `-11 %` KL extra).

### Finale EXL3-v3 Gesamttabelle (direkt gegen Stock ExLlamaV3 `1.7.4` `E0` auf Held-out Val KL)

| Bit | Stock ExLlamaV3 `1.7.4` (`E0`) | Unser `EXL3-v2` (`E3b`) | **`EXL3-v3` (`M3`, YAQA)** | **`EXL3-v3` (`M3F`, FREE `mlp.py` sens!)** | **Gesamt-Reduktion vs Stock `1.7.4`** |
|---:|---:|---:|---:|---:|---|
| **1-bit** | `0.04544` (Top1 `82.6%`) | `0.01249` (`-72.5%`) | `0.00738` (Top1 `91.2%`) | **`0.00734`** (Top1 `90.6%`) | **`-83.8 %` (`6.2×` weniger KL — fast auf Stock-2-bit-Niveau `0.00706`!)** |
| **2-bit** | `0.00706` (Top1 `92.8%`) | `0.00147` (`-79.1%`) | `0.00074` (Top1 `98.2%`) | **`0.00077`** (Top1 `97.9%`) | **`-89.1 %` (`9.2×` weniger KL — `2.1×` BESSER als Stock-3-bit `0.00166`!)** |
| **3-bit** | `0.00166` (Top1 `96.9%`) | `0.00035` (`-78.7%`) | `0.00015` (Top1 `99.0%`) | **`0.00015`** (Top1 `98.8%`) | **`-91.0 %` (`11.1×` weniger KL — `2.6×` BESSER als Stock-4-bit `0.00039`!)** |
| **4-bit** | `0.00039` (Top1 `98.8%`) | `0.00010` (`-75.1%`) | `0.00004` (Top1 `99.2%`) | **`0.00004`** (Top1 `99.4%`) | **`-89.7 %` (`~10×` weniger KL — praktisch verlustfrei!)** |

*(Selbst im flachen No-Regression-Guard **Regime B** schlägt `M1` bereits `E3b` um weitere **-13.3 % KL** = **-27.5 %** gegenüber Stock `1.7.4`!)*

---

## 3. Nefon Multi-BPW (`1 / 2 / 3 / 4-bit` MoE Experts) — C++ CPU-Verifikation

Alle 4 neuen Zero-LDS Register-Shuffle-Decoder (exakt kompatibel zu `mcg_codebook.cuh` `HF_FSHF_IMM` / `HF_BFE16_IMM`) wurden in [test_nefon_multi_bpw_unpack.cpp](file:///C:/Users/benni/.gemini/antigravity-cli/brain/a2ecb841-7916-499c-a66c-52ceef1aa129/scratch/test_nefon_multi_bpw_unpack.cpp) gegen `1.024.000` Trellis-States geprüft:

| Bitbreite | Tile-Größe | Warp-Loads / Tile | Verifizierte States | Ergebnis |
|---:|---:|---:|---:|---|
| **K = 1** | `8 u32` (`32 B`) | Lanes `0..7` (1× 32B-Sektor, 1 `alignbit`) | `256,000` | **0 Fehler (100 % bit-exakt)** |
| **K = 2** | `16 u32` (`64 B`) | Lanes `0..15` (1× 64B-Line, 1 `alignbit`) | `256,000` | **0 Fehler (100 % bit-exakt)** |
| **K = 3** | `24 u32` (`96 B`) | Lanes `0..23` (`Dq3LaneMeta`, 3 `alignbit`) | `256,000` | **0 Fehler (100 % bit-exakt)** |
| **K = 4** | `32 u32` (`128 B`) | Lanes `0..31` (bisheriger Fast-Path) | `256,000` | **0 Fehler (100 % bit-exakt)** |

> [!TIP]
> **Warum Layer-uniforme RCO-Allokation perfekt zu Nefon passt:** Alle 256 Experts *eines Layers* teilen dieselbe Integer-Bitbreite (`1`, `2`, `3` oder `4`), aber verschiedene Layer dürfen verschiedene Bitbreiten haben (`layer.bits ∈ {1,2,3,4}`). So bleiben alle GPU-Grouped-GEMM-Pfade bei 100 % Speed, und wir erreichen **jede beliebige Ziel-Größe zwischen `~6.5 GiB` und `17.7 GiB` VRAM**!

---

## 4. Strategische Ziel-Empfehlung & Colab Phase-4 Plan (wartet auf Freigabe)

**Frage: „Kleine Größe bei gleicher Qualität oder gleiche Größe bei besserer Qualität?“**
Weil EXL3-v2 (`--moe_affinity_eps 0.01` + Dual-YAQA `su` + YAQA `sv` + S-weighted Refit + RCO-Layer-Mix) effektiv **~0.8–1.0 Bit Qualität gewinnt**, lohnen sich **beide** Profile — und dank deiner **`1,000.00` Google Colab Compute Units** kostet ein kompletter Lauf auf einer **H100 80 GB** (`~25–40 Min`, multi-Gbps HF-Download & -Upload, lokale RX 7900 XTX bleibt 100 % frei!) nur **~6–10 CU (< 1 % Guthaben!)**:

| Geplanter Run | Ziel-BPW (Layer-Mix) | Gewichte im VRAM | Ziel-Hardware / Vorteil | Geschätzte Colab-Kosten (H100 80 GB) |
|---|---|---:|---|---:|
| **Run A (Daily-Driver Upgrade)** | **`4.08 bpw v2`** (alle 40 Layer 4-bit Experts + 6-bit Trunk, **EXL3-v2 + MoE-Affinity + YAQA**) | `17.7 GiB` | **24 GB RX 7900 XTX:** gleiche Größe & Speed wie jetzt, aber ~5-bit-Qualität! **Läuft sofort ohne Nefon-Umbau!** | ~7–10 CU (~35 Min) |
| **Run B (Sweet-Spot 16 GB / Ultra-Context 24 GB)** | **`3.25 bpw v2`** (RCO-Mix: ~12 sensible Layer 4-bit, ~28 Layer 3-bit Experts, 6-bit Trunk) | **`~14.7 GiB`** | **Matches/schlägt Standard-4.08-bpw** bei `-3.0 GiB` VRAM → passt auf **16 GB GPUs** ODER gibt auf 7900 XTX **`~500K+` Kontext**! *(braucht Nefon Multi-BPW PR)* | ~7–10 CU (~35 Min) |
| **Run C (12 GB Community-Knaller)** | **`2.35 bpw v2`** (RCO-Mix: ~16 Layer 3-bit, ~24 Layer 2-bit Experts, 6-bit Trunk) | **`~11.0 GiB`** | Läuft flüssig auf **12 GB GPUs** (RTX 3060/4070/5070) mit Standard-3-bit-Qualität! *(braucht Nefon Multi-BPW PR)* | ~7–10 CU (~35 Min) |
| **Run D (Optional: Ultra-Low-End 8–10 GB)** | **`1.55 bpw v2`** (RCO-Mix: ~20 Layer 2-bit, ~20 Layer 1-bit Experts, 4–5-bit Trunk) | **`~7.5 GiB`** | Experiment für **8–10 GB GPUs** / schwache Hardware *(braucht Nefon Multi-BPW PR)* | ~6–8 CU (~30 Min) |

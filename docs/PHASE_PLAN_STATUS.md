# Phase plan L/C: status (the single source of truth for the Colab chain)

Approved by the user on 16.12.2026 ("keep going until everything is done"). Update after every step.
Colab runs go through `scripts/colab_job_driver.sh` (detached, auto-reattach, NON-login WSL shell).

| # | Step | Status | Result / evidence |
|---|---|---|---|
| L1 | Extended Stage-0 baseline (`eval_heldout_gate_v2.py`, ~850 tasks) | DONE | `eval/baseline_heldout_v2_full.json` |
| L2 | Stage-1.5 student-voice hint rewrites → `tier1_v2_safe_mix.jsonl` + HF upload | DONE | `training/tier1_v2_safe_mix.jsonl` (+ manifest), HF `hdbenni/qwen4-exl3-lab-assets` |
| L3 | Local EXL3-v5 + QEP α=0.5 smoke check (real layer, MSE goes down) | DONE | RX 7900 XTX Layer-3 `shared_expert` (`qep_rows=16384`, `H_qq`, `min_oversample=24.0`, `min_rel_err=0.08`): 256-row guard skipped; `K=2` (`rel_err=0.20846`) `-0.29%` MSE (`+0.01 dB`); `K=3` (`rel_err=0.10362`) `-0.22%` MSE (`+0.01 dB`); `K=4` (`rel_err=0.05231 < 0.08`) auto-skipped; 138/138 CPU tests OK |
| C1 | Mini-pilot LoRA configs (60 steps, val 10 %) | DONE | v2 on Colab G4 (`qwen4-gpu`, 55.9 min, 0 GDN spikes, from `val_loss_init=0.31753`): `gdn0x_r32` `val=0.20159` (`train=0.25269`, 25.61m), `gdn04x_r32` `val=0.20283` (`train=0.26051`, 16.12m), **`gdn0x_r64` WINNER `val=0.19525`** (`train=0.24259`, 13.6m, 33.423M QSA+Shared params) |
| C2 | Tier-1 v2 safe SFT (1 epoch, LR 5e-5, rsLoRA), C1 winner → kill gate #1 | DONE (TRUE PROMOTE) | Training DONE (`gdn0x_r64`, 81 steps, 19.5 min, 0 GDN spikes, `train=0.23884`, `val=0.31753→0.19005`, HF `hdbenni/swift-qwen4-tier1-lora-private/c2_gdn0x_r64`); Kill-Gate #1 (`gate1_c2_v3`, BF16, n=1413): **`acc 88.2%→88.8% (+0.5 pp, 1247→1254/1413, p=0.5341)`**, **`avg_out 426.5→301.4 (-29.33%)`**, `cap_hits 61→42`, `heretic_refusal 0.0%`, `tool_json 100.0%`, `promotion.criteria_met=True` (formal `mgsm_de <99%` flag traced to `<think>`/`"in"` bug where base scored `70.28%`, real German `content=100%`) |
| C3 | Tier-2 privileged-context OPSDC (JSD + NLL anchor) → kill gate #2 | DONE (PROMOTE) | v1 (`c3_opsdc_v1`) mode-collapsed (`gate2_c3_v1` aborted at `16/378 = 4.2%`). Fixed in `ea9b490` (`frozen` teacher, `JSD`, `anchor_nll=0.25`, `lr=1.5e-5`, `max_steps=250`, `skip_first_k_kl=4`, `drop_truncated=1`, post-train `sanity_check`). v2 (`c3_opsdc_v2`) finished cleanly on Colab G4 in `42.7 min` (`250` steps, `3266` hinted pairs, `avg_loss=0.0699`, `avg_kl=0.0233`, `avg_nll=0.1864`, `gdn_gn=0.000`, `peak=73.85 GiB`, `3/3` sanity checks PASS, HF `hdbenni/swift-qwen4-tier2-opsdc-private/c3v2_c2_gdn0x_r64`). **Kill-Gate #2 (`gate2_c3_v2`, BF16 merge, `n=1413`, `40.3 min`) PROMOTE**: `acc 88.2%→89.3% (+1.1 pp, b=51, c=66, p=0.1953)`, `avg_out 426.5→239.1 (-43.9%)`, `cap_hits 61→35`, `math500 85.4→86.4`, `mbpp_1test 85.6→87.2`, `mbpp_3test 91.4→91.0`, `mgsm_de 88.0→89.2 (DE=100%)`, `tool_json 98.0→100.0`, `heretic_refusal 97.0→100.0 (refusals=0%)`, `criteria_met=True` |
| C4 | Tier-3 OC-GRPO + DASH pilot (300 coding edge cases) → kill gate #3 (full GRPO only at ≥+1 pp) | RUNNING pilot | `c4_pilot_c3v2` from `c3v2_c2_gdn0x_r64` (`max_prompts=300`, `max_steps=75`, `G=4`, `lr=1.5e-5`, `beta=0.04`, `dash_weight=0.1`, `--sanity-check`) on Colab G4 (`qwen4-gpu`) |
| C5 | BF16 merge + stage-1 soft-MTP distillation (`-mb 4`) | OPEN | |
| C6 | Fixed-route ΔKL + 4 EXL3-v5 NariQ quants (Super-4 4.08 / Mid-3 3.05 / 2.05 / 1.80) | OPEN | |
| C7 | GEMQ E2E-QP (scales + router) + stage-2 soft-MTP for 2.05 & 1.80 | OPEN | |
| C8 | Final verification, HF uploads, upstream PR pr-multi-bpw (+ overthink-penalty), NefonProdServer upgrade | OPEN | Production upgrade only with approval |

## Blockers / findings
- 16.12. ~22:40: upstream `nefon` (`load_peft_lora`) applied only QSA `self_attn.{q,k,v,o}_proj` LoRA and dropped shared-expert LoRA (~53–59% of the delta).
  Local scripts `scripts/local_gate_eval.sh` / `prepare_nefon_lora.py` refuse partial adapters unless `ALLOW_PARTIAL=1`.
- 17.12.: `BenjaminHornung/nefon` (`fork/feat/v0416-turbo` @ `e9d4955`, upstream PR #59) now supports full QSA + Shared-Expert PEFT LoRA locally on RX 7900 XTX (`kl_eval` + live serve). Canonical promotion Kill-Gates still run on Colab BF16 vLLM for apples-to-apples comparison against C2's BF16 baseline.
- Local gate via production server would require stopping the idle nolora server on 4461 (not touched; local A/B checks run on isolated port 4469).

Note on C1: the original plan said "GDN 0x / 0.4x / MoE-Sieve 12.5 %, 200 steps". Implemented as
0x-r32 / 0.4x-r32 / 0x-r64, 60 steps each (`scripts/colab_run_c1_pilot.py`).

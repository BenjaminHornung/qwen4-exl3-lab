# Phase plan L/C: status (the single source of truth for the Colab chain)

Approved by the user on 16.12.2026 ("keep going until everything is done"). Update after every step.
Colab runs go through `scripts/colab_job_driver.sh` (detached, auto-reattach, NON-login WSL shell).

| # | Step | Status | Result / evidence |
|---|---|---|---|
| L1 | Extended Stage-0 baseline (`eval_heldout_gate_v2.py`, ~850 tasks) | DONE | `eval/baseline_heldout_v2_full.json` |
| L2 | Stage-1.5 student-voice hint rewrites → `tier1_v2_safe_mix.jsonl` + HF upload | DONE | `training/tier1_v2_safe_mix.jsonl` (+ manifest), HF `hdbenni/qwen4-exl3-lab-assets` |
| L3 | Local EXL3-v5 + QEP α=0.5 smoke check (real layer, MSE goes down) | OPEN | local GPU only outside 07:30–17:00 |
| C1 | Mini-pilot LoRA configs (60 steps, val 10 %) | RERUN v2 | v1 (INVALID, think-format bug, fixed in 39a0a79): gdn0x_r32 val 0.686→0.224; gdn04x_r32 0.686→0.219; r64 lost. v2 with all 3 arms: driver log /tmp/colab_c1_v2.log (WSL), waiting for G4/H100 since 22:49 |
| C2 | Tier-1 v2 safe SFT (1 epoch, LR 5e-5, rsLoRA), C1 winner → kill gate #1 | OPEN | |
| C3 | Tier-2 privileged-context OPSDC (reverse KL) → kill gate #2 | OPEN | |
| C4 | Tier-3 OC-GRPO + DASH pilot (300 coding edge cases) → kill gate #3 (full GRPO only at ≥+1 pp) | OPEN | |
| C5 | BF16 merge + stage-1 soft-MTP distillation (`-mb 4`) | OPEN | |
| C6 | Fixed-route ΔKL + 4 EXL3-v5 NariQ quants (Super-4 4.08 / Mid-3 3.05 / 2.05 / 1.80) | OPEN | |
| C7 | GEMQ E2E-QP (scales + router) + stage-2 soft-MTP for 2.05 & 1.80 | OPEN | |
| C8 | Final verification, HF uploads, upstream PR pr-multi-bpw (+ overthink-penalty), NefonProdServer upgrade | OPEN | Production upgrade only with approval |

## Blockers / findings
- 16.12. ~22:40: nefon (`load_peft_lora`) applies only QSA `self_attn.{q,k,v,o}_proj` LoRA. The shared-expert LoRA
  (~53% of the delta in gdn0x_r32) is silently dropped, so a local gate would be invalid. Kill gates and C3 rollouts
  therefore run on Colab (`scripts/colab_run_gate.py`, base measured on the same server).
  Local scripts `scripts/local_gate_eval.sh` / `prepare_nefon_lora.py` (refuse partial adapters unless `ALLOW_PARTIAL=1`).
- Local gate would require stopping the idle nolora server on 4461. Permission for that was denied, so it needs the user's approval.
- Long term (C8): nefon shared-expert LoRA hook, or deliver merged (C5) instead of a runtime LoRA.

Note on C1: the original plan said "GDN 0x / 0.4x / MoE-Sieve 12.5 %, 200 steps". Implemented as
0x-r32 / 0.4x-r32 / 0x-r64, 60 steps each (`scripts/colab_run_c1_pilot.py`).

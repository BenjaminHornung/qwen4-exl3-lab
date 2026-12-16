#!/usr/bin/env bash
# Non-production nefon-serve instance with a PEFT LoRA, runs INSIDE WSL (foreground, exec).
# Mirrors ~/AI/qwen4/start-nefon-base-4461.sh (the server that produced
# eval/baseline_heldout_v2_full.json, model id "qwen4-base-nolora") 1:1 and only adds
# --lora / changes --port and --model-id.  Keep the two in sync.
#
# usage: nefon_lora_serve.sh <nefon_lora_dir|""> <port> <model_id>
set -euo pipefail
LORA_DIR="${1:?lora dir (empty string = no LoRA)}"
PORT="${2:?port}"
MODEL_ID="${3:?model id}"
case "$PORT" in 4460|4461) echo "refusing production/baseline port $PORT" >&2; exit 2;; esac

ROCM="$HOME/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3"
export ROCM_PATH="$ROCM"
export HIP_PATH="$ROCM"
export LD_LIBRARY_PATH="$ROCM/lib:$ROCM/lib/rocm_sysdeps/lib"
export HIP_VISIBLE_DEVICES=1
export NEFON_MTP_SHORTLIST=auto
unset NEFON_KV_CACHE
export NEFON_HIP_HC_FUSED_UP=0
export NEFON_HIP_HC_DECODE_V2=0
export NEFON_HIP_GDN_WY_FUSED=0
export NEFON_QSA_PAR_TOPK=0
export NEFON_QSA_KVARN_SPLITS=0
export NEFON_QSA_KVARN_ATTEND_V2=0
export NEFON_HIP_MOE_T64_APF=0
export NEFON_MTP_ADAPTIVE=0

LORA_ARGS=()
[ -n "$LORA_DIR" ] && LORA_ARGS=(--lora "$LORA_DIR")

exec /home/hornung/AI/qwen4/builds/nefon-7900xtx/nefon-serve \
  --model /home/hornung/AI/qwen4/models/nefon-swift-heretic-exl3-4bpw \
  --ple-dir /home/hornung/AI/qwen4/models/ple/q8-current.gguf \
  "${LORA_ARGS[@]}" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --model-id "$MODEL_ID" \
  --vram-arena-mib 20200 \
  --kv-cache kvarn-k4v2 \
  --prefix-ring-gib 16 \
  --prefill-chunk 2048 \
  --mtp \
  --draft-k 3 \
  --scheduler-burst-turns 2 \
  --scheduler-max-wait-ms 15000 \
  --think-budget-from-effort

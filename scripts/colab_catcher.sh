#!/usr/bin/env bash
# Persistent Colab GPU Catcher Loop (CU-safe: ONLY retries capacity/503 allocation errors, NEVER script failures!)
# Usage: colab_catcher.sh <script.py> <log_file> [gpu_list] [max_rounds] [sleep_s] [high_mem=0|1]
set -u
SCRIPT="${1:?script required}"
LOG="${2:?log required}"
GPUS_RAW="${3:-H100,G4,A100}"
GPUS="${GPUS_RAW//,/ }"
MAX_ROUNDS="${4:-200}"
SLEEP_S="${5:-120}"
HIGH_MEM="${6:-0}"

export COLAB_CLI_ASSIGN_RETRIES=0
EXTRA_ARGS=()
if [ "$HIGH_MEM" = "1" ]; then
  EXTRA_ARGS+=(--high-mem)
fi
if [ -f "$HOME/.cache/huggingface/token" ]; then
  HF_TOK="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
  if [ -n "$HF_TOK" ]; then
    EXTRA_ARGS+=(--env "HF_TOKEN=$HF_TOK")
  fi
fi

echo "[$(date '+%F %T')] ColabCatcher started | script=$SCRIPT | gpus=($GPUS) | high_mem=$HIGH_MEM | max_rounds=$MAX_ROUNDS" > "$LOG"

for ((round=1; round<=MAX_ROUNDS; round++)); do
  for gpu in $GPUS; do
    TMP_OUT="$(mktemp)"
    echo "[$(date '+%H:%M:%S')] [round $round/$MAX_ROUNDS] Trying Colab GPU: $gpu ..." >> "$LOG"
    /home/hornung/venvs/colab-cli/bin/colab run --gpu "$gpu" "${EXTRA_ARGS[@]}" --timeout 0 "$SCRIPT" 2>&1 | tee "$TMP_OUT" >> "$LOG"
    rc=${PIPESTATUS[0]}
    if [ $rc -eq 0 ]; then
      rm -f "$TMP_OUT"
      echo "[$(date '+%F %T')] COLAB_CATCHER_SUCCESS (gpu=$gpu, round=$round)" >> "$LOG"
      exit 0
    fi
    # CU-SAFETY GUARD: if remote script actually started (saw >>> or Traceback), abort instead of burning CUs!
    if grep -qE '^>>> |Traceback \(most recent call last\):' "$TMP_OUT"; then
      rm -f "$TMP_OUT"
      echo "[$(date '+%F %T')] COLAB_CATCHER_ABORT_SCRIPT_ERROR (gpu=$gpu, rc=$rc) - refusing to retry to protect CUs!" >> "$LOG"
      exit $rc
    fi
    rm -f "$TMP_OUT"
    sleep 5
  done
  echo "[$(date '+%H:%M:%S')] Round $round exhausted (allocation unavailable); sleeping ${SLEEP_S}s..." >> "$LOG"
  sleep "$SLEEP_S"
done
echo "[$(date '+%F %T')] COLAB_CATCHER_MAX_ROUNDS_REACHED" >> "$LOG"
exit 1

#!/usr/bin/env bash
# Persistent Colab GPU Catcher & Holder (`colab new` + `colab exec`):
# Once a G4 / H100 / A100 is allocated, NEVER releases the GPU automatically!
# If the script fails or finishes, the session stays ALIVE so we can fix & re-run or
# immediately chain C2 -> C3 -> C5 -> C6 -> C7 without waiting for another GPU allocation.
# Usage: colab_catch_and_hold.sh <session_name> <script.py> <log_file> [gpu_list] [max_rounds] [sleep_s]
set -u
SESSION="${1:?session_name required}"
SCRIPT="${2:?script required}"
LOG="${3:?log_file required}"
GPUS_RAW="${4:-G4,H100,A100}"
GPUS="${GPUS_RAW//,/ }"
MAX_ROUNDS="${5:-200}"
SLEEP_S="${6:-90}"

export COLAB_CLI_ASSIGN_RETRIES=0
COLAB="/home/hornung/venvs/colab-cli/bin/colab"

ENV_ARGS=()
if [ -f "$HOME/.cache/huggingface/token" ]; then
  HF_TOK="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token")"
  if [ -n "$HF_TOK" ]; then
    ENV_ARGS+=(--env "HF_TOKEN=$HF_TOK")
  fi
fi

echo "[$(date '+%F %T')] ColabCatchAndHold started | session=$SESSION | script=$SCRIPT | gpus=($GPUS) | max_rounds=$MAX_ROUNDS | sleep=${SLEEP_S}s" > "$LOG"

ACQUIRED_GPU=""
for ((round=1; round<=MAX_ROUNDS; round++)); do
  for gpu in $GPUS; do
    echo "[$(date '+%H:%M:%S')] [round $round/$MAX_ROUNDS] Requesting persistent session '$SESSION' on GPU: $gpu ..." >> "$LOG"
    "$COLAB" new -s "$SESSION" --gpu "$gpu" >> "$LOG" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      ACQUIRED_GPU="$gpu"
      echo "[$(date '+%F %T')] COLAB_GPU_ACQUIRED (session=$SESSION, gpu=$gpu, round=$round) -- HOLDING SESSION ALIVE!" >> "$LOG"
      break 2
    fi
    sleep 5
  done
  echo "[$(date '+%H:%M:%S')] Round $round exhausted (allocation unavailable); sleeping ${SLEEP_S}s..." >> "$LOG"
  sleep "$SLEEP_S"
done

if [ -z "$ACQUIRED_GPU" ]; then
  echo "[$(date '+%F %T')] COLAB_CATCH_MAX_ROUNDS_REACHED" >> "$LOG"
  exit 1
fi

echo "[$(date '+%F %T')] Executing $SCRIPT on persistent session '$SESSION' (gpu=$ACQUIRED_GPU)..." >> "$LOG"
"$COLAB" exec -s "$SESSION" --timeout 0 "${ENV_ARGS[@]}" -f "$SCRIPT" >> "$LOG" 2>&1
rc=$?
echo "[$(date '+%F %T')] COLAB_EXEC_FINISHED (session=$SESSION, gpu=$ACQUIRED_GPU, rc=$rc) -- SESSION '$SESSION' REMAINS ALIVE!" >> "$LOG"
exit $rc

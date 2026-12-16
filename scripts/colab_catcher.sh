#!/usr/bin/env bash
# Persistent Colab GPU Catcher Loop (zero idle CU burned: `colab run` terminates VM right after script!)
# Usage: colab_catcher.sh <script.py> <log_file> [gpu_list] [max_rounds] [sleep_s]
set -u
SCRIPT="${1:?script required}"
LOG="${2:?log required}"
GPUS_RAW="${3:-L4,A100,H100,T4}"
GPUS="${GPUS_RAW//,/ }"
MAX_ROUNDS="${4:-60}"
SLEEP_S="${5:-60}"

export COLAB_CLI_ASSIGN_RETRIES=0
echo "[$(date '+%F %T')] ColabCatcher started | script=$SCRIPT | gpus=($GPUS) | max_rounds=$MAX_ROUNDS" > "$LOG"

for ((round=1; round<=MAX_ROUNDS; round++)); do
  for gpu in $GPUS; do
    echo "[$(date '+%H:%M:%S')] [round $round/$MAX_ROUNDS] Trying Colab GPU: $gpu ..." >> "$LOG"
    /home/hornung/venvs/colab-cli/bin/colab run --gpu "$gpu" --timeout 0 "$SCRIPT" >> "$LOG" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "[$(date '+%F %T')] COLAB_CATCHER_SUCCESS (gpu=$gpu, round=$round)" >> "$LOG"
      exit 0
    fi
    sleep 3
  done
  echo "[$(date '+%H:%M:%S')] Round $round exhausted; sleeping ${SLEEP_S}s before retry..." >> "$LOG"
  sleep "$SLEEP_S"
done
echo "[$(date '+%F %T')] COLAB_CATCHER_MAX_ROUNDS_REACHED" >> "$LOG"
exit 1

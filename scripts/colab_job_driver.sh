#!/usr/bin/env bash
# Robust Colab job driver (run with NON-login bash: `wsl -e bash -c ...`, the login profile breaks DNS).
# 1. ensures a persistent session (catch loop over GPU list) -- never stops it afterwards
# 2. uploads JOB script, starts it DETACHED on the VM (setsid/nohup, log in /content/jobs)
# 3. attaches colab_job_tail.py; on any disconnect it re-attaches until JOB_DONE
# Usage: colab_job_driver.sh <session> <job_name> <local_job_script.py> <local_log> [gpu_list]
set -u
SESSION="${1:?session}"; NAME="${2:?job_name}"; SCRIPT="${3:?script}"; LOG="${4:?log}"
GPUS="${5:-G4,H100,A100}"; GPUS="${GPUS//,/ }"
HERE="$(cd "$(dirname "$0")" && pwd)"
COLAB="/home/hornung/venvs/colab-cli/bin/colab"
export COLAB_CLI_ASSIGN_RETRIES=0
ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*" >> "$LOG"; }

HF_TOK="$(tr -d '\r\n' < "$HOME/.cache/huggingface/token" 2>/dev/null || true)"
ENV_ARGS=(--env "JOB_NAME=$NAME" --env "JOB_SCRIPT=/content/job_$NAME.py")
[ -n "$HF_TOK" ] && ENV_ARGS+=(--env "HF_TOKEN=$HF_TOK")
# forward extra env: any JOBENV_FOO=bar in the caller env becomes FOO=bar on the VM
while IFS='=' read -r k v; do
  [[ "$k" == JOBENV_* ]] && ENV_ARGS+=(--env "${k#JOBENV_}=$v")
done < <(env)

dns_ok() { getent hosts colab.research.google.com >/dev/null 2>&1; }
wait_dns() { until dns_ok; do say "DNS down, waiting 15s"; sleep 15; done; }

session_alive() { "$COLAB" status -s "$SESSION" 2>&1 | grep -q "Hardware:"; }

say "driver start session=$SESSION job=$NAME script=$SCRIPT gpus=($GPUS)"
wait_dns
if ! session_alive; then
  got=""
  for ((round=1; round<=300; round++)); do
    for gpu in $GPUS; do
      wait_dns
      say "round $round: requesting $gpu"
      if "$COLAB" new -s "$SESSION" --gpu "$gpu" >> "$LOG" 2>&1; then got="$gpu"; break 2; fi
      sleep 5
    done
    sleep 90
  done
  [ -z "$got" ] && { say "COLAB_CATCH_FAILED"; exit 2; }
  say "COLAB_GPU_ACQUIRED gpu=$got"
else
  say "reusing live session $SESSION"
fi

"$COLAB" upload -s "$SESSION" "$SCRIPT" "/content/job_$NAME.py" >> "$LOG" 2>&1 || { say "UPLOAD_FAILED"; exit 3; }
"$COLAB" exec -s "$SESSION" --timeout 120 "${ENV_ARGS[@]}" -f "$HERE/colab_detach_launch.py" >> "$LOG" 2>&1 || { say "LAUNCH_FAILED"; exit 4; }

for ((att=1; att<=500; att++)); do
  wait_dns
  if ! session_alive; then say "SESSION_LOST (job $NAME)"; exit 5; fi
  say "attach tail #$att"
  "$COLAB" exec -s "$SESSION" --timeout 0 --env "JOB_NAME=$NAME" -f "$HERE/colab_job_tail.py" >> "$LOG" 2>&1
  if grep -q "^JOB_DONE name=$NAME " "$LOG"; then
    rc="$(grep "^JOB_DONE name=$NAME " "$LOG" | tail -1 | sed 's/.*rc=//')"
    say "DRIVER_FINISHED job=$NAME rc=$rc (session kept alive)"
    exit "${rc:-1}"
  fi
  say "tail detached without JOB_DONE -> re-attaching in 20s"
  sleep 20
done
say "DRIVER_GAVE_UP"; exit 6

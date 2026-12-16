#!/usr/bin/env bash
# Local held-out kill gate for a freshly trained PEFT LoRA on the nefon qwen4 engine.
#
# Run from Git Bash on Windows (the eval itself runs with Windows python like the
# baseline; the server runs in WSL via `wsl -e`, never a login shell):
#
#   scripts/local_gate_eval.sh <adapter> <out_json> [extra eval args...]
#
#   <adapter>  local WSL dir | hf_repo:subdir | subdir of hdbenni/swift-qwen4-c1-pilots-private
#   <out_json> result path (Windows path ok), e.g. eval/cand_gdn0x_r32_full.json
#
# Steps: prepare adapter (scripts/prepare_nefon_lora.py) -> GPU/production checks ->
# start NON-production nefon-serve on $PORT with the exact baseline settings + --lora ->
# wait for health -> eval_heldout_gate_v2.py --mode $MODE --check-8192-on-cap
# --compare eval/baseline_heldout_v2_full.json -> stop the instance (always, via trap).
#
# Env knobs:
#   PORT=4462            server port (4460/4461 refused)
#   MODE=full|fast       eval mode (baseline is full; full ~85-90 min wall on the XTX)
#   ALLOW_PARTIAL=1      accept adapters with tensors nefon cannot apply (e.g. shared_expert)
#                        -> the run then measures the attention-only part of the adapter!
#   STOP_BASE=1          stop an idle nolora baseline server on 4461 to free the GPU,
#                        and restart it afterwards (RESTORE_BASE=0 to leave it stopped)
#   EVAL_PY=python       python for the eval (default: Windows python, as for the baseline)
#   DEADLINE=07:20       hard stop (production GPU window); runs refuse to start if the
#                        estimate does not fit, and a watchdog kills everything at DEADLINE
#   NO_EVAL=1            only start the server + 2 smoke requests, then stop (smoke test)
set -euo pipefail
export MSYS_NO_PATHCONV=1   # do not let Git Bash rewrite /home/... args passed to wsl.exe

ADAPTER="${1:?usage: local_gate_eval.sh <adapter> <out_json> [extra eval args]}"
OUT_JSON="${2:?usage: local_gate_eval.sh <adapter> <out_json> [extra eval args]}"
shift 2
EXTRA_ARGS=("$@")

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PORT="${PORT:-4462}"
MODE="${MODE:-full}"
EVAL_PY="${EVAL_PY:-python}"
DEADLINE="${DEADLINE:-07:20}"
STOP_BASE="${STOP_BASE:-0}"
RESTORE_BASE="${RESTORE_BASE:-1}"
WSL_PY="/home/hornung/AI/qwen4/venv-convert/bin/python"
OUT_ROOT="/home/hornung/AI/qwen4/models/lora-c-chain"
BASELINE="$REPO/eval/baseline_heldout_v2_full.json"
BASE_START="/home/hornung/AI/qwen4/start-nefon-base-4461.sh"

case "$PORT" in 4460|4461) echo "PORT $PORT is production/baseline - refused" >&2; exit 2;; esac

wslpath_of() {  # Windows path -> /mnt/c/... (for WSL-side tools)
  local p; p="$(cygpath -m "$1" 2>/dev/null || echo "$1")"
  if [[ "$p" =~ ^([A-Za-z]):/(.*)$ ]]; then
    echo "/mnt/$(echo "${BASH_REMATCH[1]}" | tr 'A-Z' 'a-z')/${BASH_REMATCH[2]}"
  else echo "$p"; fi
}
log() { echo "[local_gate $(date '+%F %T')] $*"; }
wsl_sh() { wsl.exe -e bash -c "$1"; }

# ---------------------------------------------------------------- time window
secs_until_deadline() {
  local now dl
  now=$(date +%s)
  dl=$(date -d "today $DEADLINE" +%s)
  # inside the production window (DEADLINE..17:00) -> negative
  local prod_end; prod_end=$(date -d "today 17:00" +%s)
  if (( now >= dl && now < prod_end )); then echo -1; return; fi
  (( dl <= now )) && dl=$(date -d "tomorrow $DEADLINE" +%s)
  echo $(( dl - now ))
}
LEFT=$(secs_until_deadline)
if (( LEFT < 0 )); then log "inside production GPU window ($DEADLINE-17:00) - refused"; exit 2; fi
if [ "${NO_EVAL:-0}" = 1 ]; then NEED=$((10*60))
elif [ "$MODE" = full ]; then NEED=$((110*60))
else NEED=$((30*60)); fi
if (( LEFT < NEED )); then
  log "only $((LEFT/60)) min until $DEADLINE, need ~$((NEED/60)) min for MODE=$MODE - refused"; exit 2
fi

# ---------------------------------------------------------------- 1. adapter
log "preparing adapter '$ADAPTER' for nefon"
set +e
PREP_OUT=$(wsl_sh "cd /tmp && '$WSL_PY' -I '$(wslpath_of "$HERE/prepare_nefon_lora.py")' '$ADAPTER' --out-root '$OUT_ROOT' 2>&1")
PREP_RC=$?
set -e
echo "$PREP_OUT" | grep -v '^Fetching' || true
LORA_DIR=$(echo "$PREP_OUT" | sed -n 's/.*"nefon_dir": "\(.*\)".*/\1/p' | head -1)
NAME=$(echo "$PREP_OUT" | sed -n 's/.*"name": "\(.*\)".*/\1/p' | head -1)
if [ "$PREP_RC" = 3 ]; then
  if [ "${ALLOW_PARTIAL:-0}" != 1 ]; then
    log "adapter has tensors nefon cannot apply (see above). Set ALLOW_PARTIAL=1 to gate the QSA-only part."; exit 3
  fi
  log "WARNING: ALLOW_PARTIAL=1 -> unmapped tensors are DROPPED for this run"
elif [ "$PREP_RC" != 0 ] || [ -z "$LORA_DIR" ]; then
  log "adapter preparation failed (rc=$PREP_RC)"; exit 2
fi
MODEL_ID="${MODEL_ID:-qwen4-lora-$NAME}"

# ---------------------------------------------------------------- 2. GPU / production checks
INV=$(wsl_sh 'for p in $(pgrep "^(nefon-serve|llama-server|llama_server|llama-cli|llama-bench|llama-perplexi)"); do echo "$p $(tr "\0" " " </proc/$p/cmdline 2>/dev/null)"; done' || true)
if echo "$INV" | grep -q -- '--port 4460\|llama-server\|llama_server'; then
  log "production / llama.cpp server running - refused:"; echo "$INV"; exit 2
fi
if curl -s -m 3 "http://127.0.0.1:4460/api/stats" >/dev/null 2>&1; then
  log "something answers on 4460 (production) - refused"; exit 2
fi
BASE_WAS_RUNNING=0
if echo "$INV" | grep -q -- '--port 4461'; then
  BUSY=$(curl -s -m 3 "http://127.0.0.1:4461/api/stats" | "$EVAL_PY" -c "import json,sys;d=json.load(sys.stdin);print(int(d.get('busy') or d.get('queued_requests',0)>0))" 2>/dev/null || echo 1)
  if [ "$STOP_BASE" != 1 ]; then
    log "baseline server on 4461 holds the GPU (busy=$BUSY). Re-run with STOP_BASE=1 to stop+restore it."; exit 2
  fi
  if [ "$BUSY" != 0 ]; then log "4461 is busy - refusing to stop it"; exit 2; fi
  log "stopping idle nolora baseline server on 4461 (will be restored: RESTORE_BASE=$RESTORE_BASE)"
  wsl_sh 'pkill -TERM -f "nefon-serve.*--port 4461"; for i in $(seq 30); do pgrep -f "nefon-serve.*--port 4461" >/dev/null || exit 0; sleep 1; done; pkill -KILL -f "nefon-serve.*--port 4461"; sleep 2'
  BASE_WAS_RUNNING=1
elif [ -n "$INV" ]; then
  log "other nefon/llama processes hold the GPU - refused:"; echo "$INV"; exit 2
fi

# ---------------------------------------------------------------- 3. start candidate server
OUT_WIN="$(cygpath -m "$(cd "$(dirname "$OUT_JSON")" && pwd)")/$(basename "$OUT_JSON")"
SRV_LOG="${OUT_WIN%.json}.server.log"
SRV_PID=""
WATCH_PID=""
cleanup() {
  local rc=$?
  [ -n "$WATCH_PID" ] && kill "$WATCH_PID" 2>/dev/null || true
  log "stopping candidate server on $PORT"
  wsl_sh "pkill -TERM -f 'nefon-serve.*--port $PORT' ; for i in \$(seq 20); do pgrep -f 'nefon-serve.*--port $PORT' >/dev/null || break; sleep 1; done; pkill -KILL -f 'nefon-serve.*--port $PORT' || true" || true
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true
  if [ "$BASE_WAS_RUNNING" = 1 ] && [ "$RESTORE_BASE" = 1 ]; then
    if (( $(secs_until_deadline) > 300 )); then
      log "restoring nolora baseline server on 4461"
      # keep a wsl.exe session alive for it (same pattern as the original start)
      nohup wsl.exe -e bash -c "exec $BASE_START >> /tmp/nefon-base-4461.log 2>&1" >/dev/null 2>&1 &
      disown || true
    else
      log "not restoring 4461: too close to $DEADLINE"
    fi
  fi
  exit $rc
}
trap cleanup EXIT INT TERM

log "starting nefon-serve port=$PORT model_id=$MODEL_ID lora=$LORA_DIR (log: $SRV_LOG)"
wsl.exe -e bash "$(wslpath_of "$HERE/nefon_lora_serve.sh")" "$LORA_DIR" "$PORT" "$MODEL_ID" >"$SRV_LOG" 2>&1 &
SRV_PID=$!

# watchdog: hard stop at DEADLINE
( sleep "$(( $(secs_until_deadline) - 60 ))"; log "DEADLINE $DEADLINE reached - killing run";
  kill -TERM $$ ) &
WATCH_PID=$!

T0=$(date +%s)
until curl -s -m 3 "http://127.0.0.1:$PORT/api/stats" 2>/dev/null | grep -q '"lora_enabled":true'; do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then log "server exited during startup:"; tail -20 "$SRV_LOG"; exit 2; fi
  if (( $(date +%s) - T0 > 420 )); then log "server not healthy (lora_enabled) after 420 s"; tail -20 "$SRV_LOG"; exit 2; fi
  sleep 3
done
log "healthy after $(( $(date +%s) - T0 )) s: $(grep -a '\[LoRA\]' "$SRV_LOG" | tail -1)"

# ---------------------------------------------------------------- 4. eval
if [ "${NO_EVAL:-0}" = 1 ]; then
  for q in "What is 17*23? Answer with the number only." "Schreibe einen Satz auf Deutsch über Katzen."; do
    curl -s -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"temperature\":0,\"max_tokens\":256}" \
      | "$EVAL_PY" -c "import json,sys;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('SMOKE', repr((m.get('content') or '')[:200]), d['choices'][0].get('finish_reason'))"
  done
  curl -s -m 5 "http://127.0.0.1:$PORT/api/stats" | "$EVAL_PY" -c "import json,sys;d=json.load(sys.stdin);print('STATS lora_enabled=%s rank=%s model=%s'%(d.get('lora_enabled'),d.get('lora_rank'),d.get('model_id')))"
  exit 0
fi

cd "$REPO"
log "eval: MODE=$MODE out=$OUT_WIN"
set +e
"$EVAL_PY" -X utf8 eval/eval_heldout_gate_v2.py \
  --url "http://127.0.0.1:$PORT" --model "$MODEL_ID" --mode "$MODE" \
  --max-tokens 2048 --check-8192-on-cap \
  --compare "$(cygpath -m "$BASELINE")" --out "$OUT_WIN" "${EXTRA_ARGS[@]}" 2>&1 | tee "${OUT_WIN%.json}.eval.log"
EVAL_RC=${PIPESTATUS[0]}
set -e
log "eval finished rc=$EVAL_RC (0=PROMOTE 1=FAIL 2=NO_WIN) in $(( ($(date +%s) - T0) / 60 )) min"
exit "$EVAL_RC"

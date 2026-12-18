#!/usr/bin/env bash
# No-Hidden-Bugs Expanded Benchmark & Deep-Stress arms wrapper.
# Isolation: ONLY port 4469. Refuses if 4469 is busy; never touches 4460/4461 or NefonProdServer.
# Env overrides: MODEL_DIR, OUT_DIR, MODE=tierA-fast|tierA-full, RUN_SAFE_ARM=1,
#                MODULES, PLAIN_MODULES, SAFE_MODULES, MAX_TOKENS, TIMEOUT, THINKING_BUDGET, SEED
set -euo pipefail

MODE="${MODE:-tierA-full}"
case "$MODE" in tierA-fast|tierA-full) ;; *) echo "ERROR: MODE must be tierA-fast or tierA-full" >&2; exit 2 ;; esac
MODEL_DIR="${MODEL_DIR:-/home/hornung/AI/qwen4/models/nefon-swift-heretic-v2-exl3-super4}"
OUT_DIR="${OUT_DIR:-/home/hornung/AI/qwen4/pr_gate_results_v0416/hidden_bugs_super4}"
RUN_SAFE_ARM="${RUN_SAFE_ARM:-0}"
MODULES="${MODULES:-A1.1,A1.3,A1.4,A2,A3,A4,A5,A6,A7}"
PLAIN_MODULES="${PLAIN_MODULES:-A1.1,A1.4}"
SAFE_MODULES="${SAFE_MODULES:-A1.3,A1.4}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
TIMEOUT="${TIMEOUT:-300}"
THINKING_BUDGET="${THINKING_BUDGET:-0}"
SEED="${SEED:-2026}"

rocm="$HOME/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3"
export ROCM_PATH="$rocm" HIP_PATH="$rocm" CMAKE_PREFIX_PATH="$rocm"
export PATH="/home/hornung/.local/share/uv/tools/cmake/lib/python3.12/site-packages/cmake/data/bin:$rocm/bin:$rocm/lib/llvm/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$rocm/lib:$rocm/lib/rocm_sysdeps/lib"
export HIP_VISIBLE_DEVICES=1
export HIP_PLATFORM=amd

PORT=4469
BASE_URL="http://127.0.0.1:${PORT}"
if ss -tln 2>/dev/null | grep -q ":${PORT} " || pgrep -af "[n]efon-serve.*${PORT}" >/dev/null 2>&1; then
  echo "ERROR: port ${PORT} already in use; aborting without touching 4460/4461 or NefonProdServer" >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PY="${PY:-/home/hornung/AI/qwen4/venv-convert/bin/python}"
BLD="/home/hornung/AI/qwen4/builds/fork-v0416-turbo"
SRV_BIN="$BLD/nefon-serve"
SUITE="$REPO/scripts/eval_hidden_bugs_suite.py"

[ -x "$SRV_BIN" ] || { echo "ERROR: missing $SRV_BIN" >&2; exit 1; }
[ -x "$PY" ] || { echo "ERROR: missing python $PY" >&2; exit 1; }
[ -f "$SUITE" ] || { echo "ERROR: missing $SUITE" >&2; exit 1; }
[ -d "$MODEL_DIR" ] || { echo "ERROR: missing MODEL_DIR $MODEL_DIR" >&2; exit 1; }
mkdir -p "$OUT_DIR"
REPORT="$OUT_DIR/hidden_bugs_arms_report.txt"
: > "$REPORT"

TURBO_ENV=(
  NEFON_MTP_NANOSPEC=0
  NEFON_PLE_PROJ_INT8=1
  NEFON_STATETIER_INT8=1
  NEFON_TIER2_EVICT=lru
  NEFON_HIP_NONTEMPORAL_W=1
  NEFON_M1_MIXED_BPW_FAST=1
)

SRV_PID=""
stop_srv() {
  if [ -n "${SRV_PID:-}" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    sleep 2
  fi
  SRV_PID=""
}
trap stop_srv EXIT INT TERM

start_srv() {
  local tag="$1" arm_type="$2"
  local srv_log="$OUT_DIR/srv_${tag}.log"
  local args=(--model "$MODEL_DIR" --model-id qwen4 --host 127.0.0.1 --port "$PORT"
              --vram-arena-mib 20000 --max-batch 1)
  case "$arm_type" in
    turbo_mtp)
      args+=(--kv-cache kvarn-k4v2 --prefix-ring-gib 4 --mtp --draft-k 3)
      env "${TURBO_ENV[@]}" "$SRV_BIN" "${args[@]}" > "$srv_log" 2>&1 &
      ;;
    turbo_plain)
      args+=(--kv-cache kvarn-k4v2 --prefix-ring-gib 4 --no-ngram-draft)
      env "${TURBO_ENV[@]}" "$SRV_BIN" "${args[@]}" > "$srv_log" 2>&1 &
      ;;
    safe_plain)
      args+=(--kv-cache int8 --no-ngram-draft)
      "$SRV_BIN" "${args[@]}" > "$srv_log" 2>&1 &
      ;;
    *) echo "ERROR: unknown arm type $arm_type" >&2; exit 2 ;;
  esac
  SRV_PID=$!
  local ready=0
  for _ in $(seq 1 180); do
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then ready=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "ERROR: server $tag exited during startup" | tee -a "$REPORT" >&2
      tail -n 40 "$srv_log" | tee -a "$REPORT" >&2 || true
      exit 1
    fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    echo "ERROR: server $tag startup timeout" | tee -a "$REPORT" >&2
    tail -n 40 "$srv_log" | tee -a "$REPORT" >&2 || true
    exit 1
  fi
  echo "=== SERVER READY arm=$tag pid=$SRV_PID port=$PORT ===" | tee -a "$REPORT"
  grep -E "\[Weights\]|\[Arena\]|\[MTP\]|\[KV\]" "$srv_log" | head -n 10 | tee -a "$REPORT" || true
}

ARM_JSONS=()
ARM_FAILED=0
run_suite() {
  local label="$1" modules="$2"
  shift 2
  local out_json="$OUT_DIR/bugs_${label}.json"
  ARM_JSONS+=("$out_json")
  echo "=== SUITE arm=$label mode=$MODE modules=$modules out=$out_json ===" | tee -a "$REPORT"
  set +e
  "$PY" "$SUITE" \
    --url "$BASE_URL" --model qwen4 --mode "$MODE" --modules "$modules" \
    --arm-label "$label" --out "$out_json" \
    --seed "$SEED" --max-tokens "$MAX_TOKENS" --thinking-budget "$THINKING_BUDGET" \
    --timeout "$TIMEOUT" "$@" 2>&1 | tee -a "$REPORT"
  local rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "=== SUITE arm=$label rc=$rc (continuing for consolidated report) ===" | tee -a "$REPORT"
    ARM_FAILED=1
  fi
}

echo "=== 1/3 super4_turbo_plain (TURBO_ENV, MTP OFF) : $PLAIN_MODULES ===" | tee -a "$REPORT"
start_srv "super4_turbo_plain" "turbo_plain"
run_suite "super4_turbo_plain" "$PLAIN_MODULES"
stop_srv

echo "=== 2/3 super4_turbo_mtp (TURBO_ENV, MTP ON, --compare-mtp-off) : $MODULES ===" | tee -a "$REPORT"
start_srv "super4_turbo_mtp" "turbo_mtp"
run_suite "super4_turbo_mtp" "$MODULES" --compare-mtp-off "$OUT_DIR/bugs_super4_turbo_plain.json"
stop_srv

if [ "$RUN_SAFE_ARM" = "1" ]; then
  echo "=== 3/3 super4_safe_plain (no TURBO_ENV, kv-cache int8) : $SAFE_MODULES ===" | tee -a "$REPORT"
  start_srv "super4_safe_plain" "safe_plain"
  run_suite "super4_safe_plain" "$SAFE_MODULES"
  stop_srv
else
  echo "=== 3/3 super4_safe_plain skipped (set RUN_SAFE_ARM=1 to enable A1.2 ablation) ===" | tee -a "$REPORT"
fi

echo "=== CONSOLIDATED HIDDEN-BUGS ARMS SUMMARY ===" | tee -a "$REPORT"
set +e
"$PY" - "${ARM_JSONS[@]}" <<'PY' 2>&1 | tee -a "$REPORT"
import json, os, sys
files = [f for f in sys.argv[1:] if f]
all_ok = bool(files)
for fp in files:
    print("")
    try:
        d = json.load(open(fp, encoding="utf-8"))
    except Exception as e:
        all_ok = False
        print(f"ARM {os.path.basename(fp)}: UNREADABLE ({e})")
        continue
    meta = d.get("meta") or {}
    arm = meta.get("arm_label") or os.path.basename(fp)
    ov = d.get("overall_verdict", "FAIL")
    all_ok = all_ok and ov == "PASS"
    print(f"ARM {arm} | mode={meta.get('mode')} | calls={meta.get('n_calls')} | OVERALL={ov}")
    for mid, m in (d.get("modules") or {}).items():
        print(f"  {mid:5s} {m.get('verdict', 'FAIL'):4s} | {m.get('summary', '')}")
    gh = (d.get("global_detectors") or {}).get("n_hits", 0)
    if gh:
        types = sorted({h.get("type") for h in (d.get("global_detectors") or {}).get("hits", [])})
        print(f"  global_detector_hits={gh} types={types}")
print(f"\nARMS_FINAL_VERDICT: {'PASS' if all_ok else 'FAIL'}")
sys.exit(0 if all_ok else 1)
PY
summary_rc=${PIPESTATUS[0]}
set -e

if [ "$summary_rc" -eq 0 ] && [ "$ARM_FAILED" -eq 0 ]; then
  echo "HIDDEN-BUGS ARMS COMPLETE: PASS" | tee -a "$REPORT"
  exit 0
fi
echo "HIDDEN-BUGS ARMS COMPLETE: FAIL" | tee -a "$REPORT" >&2
exit 1

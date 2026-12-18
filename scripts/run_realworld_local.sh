#!/usr/bin/env bash
# Isolated Local RX 7900 XTX Runner for Real-World AI Coding Benchmark (170 tasks).
# Strictly isolated on Port 4469 (never touches 4460/4461 or NefonProdServer).
# Runs Heretic-Base, Swift v1, Swift v2 Super4 (and Swift v3 Super4 if downloaded) sequentially.
set -euo pipefail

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

PY="/home/hornung/AI/qwen4/venv-convert/bin/python"
SRV_BIN="/home/hornung/AI/qwen4/builds/fork-v0416-turbo/nefon-serve"
REPO="/mnt/c/AI/qwen4-exl3-lab"
BENCH_DIR="/mnt/c/AI/realworld-ai-coding-benchmark"
OUT_DIR="${OUT_DIR:-/home/hornung/AI/qwen4/pr_gate_results_v0416/realworld_coding}"
DIFFICULTY="${DIFFICULTY:-}"
LIMIT="${LIMIT:-0}"
MAX_TOKENS="${MAX_TOKENS:-3072}"
THINKING_BUDGET="${THINKING_BUDGET:-1280}"
ARMS="${ARMS:-heretic_base,swift_v1,swift_v2_super4}"

mkdir -p "$OUT_DIR"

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

wait_ready() {
  local logf="$1"
  for ((i=1; i<=120; i++)); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "ERROR: nefon-serve exited early; tail of $logf:" >&2
      tail -n 30 "$logf" >&2 || true
      return 1
    fi
    if curl -sf "${BASE_URL}/health" >/dev/null 2>&1 || curl -sf "${BASE_URL}/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "ERROR: nefon-serve startup timeout" >&2
  return 1
}

model_path_for_arm() {
  case "$1" in
    heretic_base)     echo "/home/hornung/AI/qwen4/models/nefon-heretic-exl3-4bpw" ;;
    swift_v1)         echo "/home/hornung/AI/qwen4/models/nefon-swift-heretic-exl3-4bpw" ;;
    swift_v2_super4)  echo "/home/hornung/AI/qwen4/models/nefon-swift-heretic-v2-exl3-super4" ;;
    swift_v3_super4)  echo "/home/hornung/AI/qwen4/models/nefon-swift-heretic-v3-exl3-super4" ;;
    *) echo "" ;;
  esac
}

IFS=',' read -ra ARM_LIST <<< "$ARMS"
for arm in "${ARM_LIST[@]}"; do
  arm="$(echo "$arm" | tr -d '[:space:]')"
  [ -z "$arm" ] && continue
  mdir="$(model_path_for_arm "$arm")"
  if [ -z "$mdir" ] || [ ! -d "$mdir" ]; then
    echo "[realworld] SKIP arm=$arm (model dir missing: $mdir)"
    continue
  fi
  echo "================================================================"
  echo "[realworld $(date '+%H:%M:%S')] START arm=$arm model=$mdir"
  srv_log="$OUT_DIR/srv_${arm}.log"
  env "${TURBO_ENV[@]}" "$SRV_BIN" \
    --model "$mdir" --model-id qwen4 --host 127.0.0.1 --port "$PORT" \
    --vram-arena-mib 20000 --max-batch 1 \
    --kv-cache kvarn-k4v2 --prefix-ring-gib 4 --mtp --draft-k 3 \
    > "$srv_log" 2>&1 &
  SRV_PID=$!
  wait_ready "$srv_log"
  echo "[realworld $(date '+%H:%M:%S')] server ready on :$PORT for arm=$arm"

  extra=()
  [ -n "$DIFFICULTY" ] && extra+=(--difficulty "$DIFFICULTY")
  [ "$LIMIT" != "0" ] && extra+=(--limit "$LIMIT")

  "$PY" -u "$REPO/scripts/eval_realworld_coding.py" generate \
    --bench-dir "$BENCH_DIR" \
    --url "$BASE_URL" \
    --model qwen4 \
    --label "$arm" \
    --out "$OUT_DIR/${arm}.pred.jsonl" \
    --max-tokens "$MAX_TOKENS" \
    --thinking-budget "$THINKING_BUDGET" \
    --workers 1 \
    --resume \
    "${extra[@]}"

  stop_srv
  echo "[realworld $(date '+%H:%M:%S')] DONE arm=$arm"
done
echo "[realworld $(date '+%H:%M:%S')] ALL REQUESTED ARMS COMPLETE -> $OUT_DIR"

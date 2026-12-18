#!/usr/bin/env bash
# Official BFCL V4 Core Runner (Pure Python, Zero Paid API Keys, OpenAI-Compatible Endpoint).
# Installs `bfcl-eval` into an isolated venv (/home/hornung/AI/qwen4/venv-hardbench) so existing
# training/quantization venvs stay 100% untouched.
#
# Runs deterministic AST + executable + multi-turn + memory categories (skips ONLY `web_search`
# which requires a paid SerpAPI key). Works for BOTH Qwen4 (port 4469) and NemoChonk (port 4470+).
#
# Usage:
#   MODEL_NAME=qwen4 PORT=4469 CATEGORIES="simple_python,multiple,parallel,parallel_multiple,irrelevance,multi_turn_base,memory" \
#     bash scripts/run_bfcl_v4_local.sh
set -euo pipefail

VENV="${BFCL_VENV:-/home/hornung/AI/qwen4/venv-hardbench}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-4469}"
MODEL_NAME="${MODEL_NAME:-qwen4}"
OUT_DIR="${OUT_DIR:-/home/hornung/AI/qwen4/pr_gate_results_v0416/hard_frontier/bfcl_v4_${MODEL_NAME}}"
CATEGORIES="${CATEGORIES:-simple_python,multiple,parallel,parallel_multiple,irrelevance,multi_turn_base,memory}"
THREADS="${THREADS:-8}"
INSTALL_ONLY="${INSTALL_ONLY:-0}"

mkdir -p "$OUT_DIR"

if [ ! -x "$VENV/bin/bfcl" ]; then
  echo "[bfcl] Creating isolated venv at $VENV and installing bfcl-eval ..."
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q bfcl-eval soundfile
fi

echo "[bfcl] version/help check:"
"$VENV/bin/bfcl" --help | head -n 15

if [ "$INSTALL_ONLY" = "1" ]; then
  echo "[bfcl] INSTALL_ONLY=1 -> venv ready at $VENV"
  exit 0
fi

if ! curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: OpenAI server not reachable at http://${HOST}:${PORT}/health" >&2
  exit 1
fi

cd "$OUT_DIR"
cat > .env << EOF
LOCAL_SERVER_ENDPOINT=${HOST}
LOCAL_SERVER_PORT=${PORT}
REMOTE_OPENAI_BASE_URL=http://${HOST}:${PORT}/v1
REMOTE_OPENAI_API_KEY=sk-local
EOF

echo "[bfcl] Running BFCL V4 Core categories: $CATEGORIES (model=$MODEL_NAME, endpoint=http://${HOST}:${PORT}/v1)"
"$VENV/bin/bfcl" generate \
  --model "$MODEL_NAME" \
  --test-category "$CATEGORIES" \
  --num-threads "$THREADS" \
  --skip-server-setup

"$VENV/bin/bfcl" evaluate \
  --model "$MODEL_NAME" \
  --test-category "$CATEGORIES"

echo "[bfcl] DONE -> results in $OUT_DIR"

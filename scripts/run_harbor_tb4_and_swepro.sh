#!/usr/bin/env bash
# Official Harbor Turnkey Runner for 2026 Containerized Frontier Benchmarks:
#   - Terminal-Bench 4.1 (63 non-H100 tasks; excludes fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader)
#   - Terminal-Bench 2.0 (89 public ungated tasks)
#   - Terminal-Bench-Science 0.1 (70 zero-GPU scientific computing tasks)
#   - SWE-bench Pro V2 HARD-51 (51 real multi-file repo tasks via public GHCR images)
#
# Requirements:
#   1. Docker Engine / Docker Desktop enabled in WSL2 (`docker info` must succeed).
#   2. For Terminal-Bench 4.1 (`harborframework/terminal-bench`, gated on HF): accept terms once on HF
#      and have HF_TOKEN set. Terminal-Bench 2.0 & SWE-bench Pro V2 are ungated.
#   3. Local OpenAI-compatible server (`nefon-serve`) listening on 0.0.0.0:${PORT} so Docker containers
#      can reach `http://host.docker.internal:${PORT}/v1`!
#
# Usage:
#   SUITE=tb4_1 PORT=4469 MODEL=qwen4-v3 bash scripts/run_harbor_tb4_and_swepro.sh
#   SUITE=tb2_0 PORT=4469 MODEL=qwen4-v3 bash scripts/run_harbor_tb4_and_swepro.sh
#   SUITE=swe_pro_hard51 PORT=4469 MODEL=qwen4-v3 bash scripts/run_harbor_tb4_and_swepro.sh
#   SUITE=oracle_smoke bash scripts/run_harbor_tb4_and_swepro.sh
set -euo pipefail

SUITE="${SUITE:-tb4_1}"
PORT="${PORT:-4469}"
MODEL="${MODEL:-qwen4}"
AGENT="${AGENT:-terminus-2}"   # verified base_url support: terminus-2, mini-swe-agent, opencode (NOT cline-cli)
CONCURRENCY="${CONCURRENCY:-2}"
TRIALS="${TRIALS:-1}"
OUT_DIR="${OUT_DIR:-/home/hornung/AI/qwen4/pr_gate_results_v0416/hard_frontier/harbor_${SUITE}_${MODEL}}"

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker is not available in WSL2. Enable Docker Desktop WSL2 integration (or install docker.io) first." >&2
  exit 2
fi

HARBOR_BIN="$(command -v harbor || true)"
if [ -z "$HARBOR_BIN" ]; then
  if command -v uv >/dev/null 2>&1; then
    echo "[harbor] Installing harbor via uv tool install harbor ..."
    uv tool install harbor
    HARBOR_BIN="$HOME/.local/bin/harbor"
  else
    VENV="/home/hornung/AI/qwen4/venv-hardbench"
    [ -d "$VENV" ] || python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip harbor
    HARBOR_BIN="$VENV/bin/harbor"
  fi
fi

mkdir -p "$OUT_DIR"
export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-local}"
API_BASE="http://host.docker.internal:${PORT}/v1"

case "$SUITE" in
  oracle_smoke)
    echo "[harbor] Running -a oracle smoke check on Terminal-Bench 2.0 (1 task) ..."
    "$HARBOR_BIN" run -d harborframework/terminal-bench-2.0 -a oracle -k 1 --n-concurrent 1 -o "$OUT_DIR"
    ;;
  tb4_1)
    echo "[harbor] Running Terminal-Bench 4.1 (excluding 3 H100 tasks: fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader) ..."
    "$HARBOR_BIN" run -d terminal-bench/terminal-bench@4.1.0 \
      -a "$AGENT" -m "openai/${MODEL}" \
      --ak "api_base=${API_BASE}" \
      --exclude-task-name fp8-rmsnorm-gemm \
      --exclude-task-name jax-speedrun-gpu \
      --exclude-task-name math-eval-grader \
      -k "$TRIALS" --n-concurrent "$CONCURRENCY" -o "$OUT_DIR"
    ;;
  tb2_0)
    echo "[harbor] Running Terminal-Bench 2.0 (89 ungated tasks) ..."
    "$HARBOR_BIN" run -d harborframework/terminal-bench-2.0 \
      -a "$AGENT" -m "openai/${MODEL}" \
      --ak "api_base=${API_BASE}" \
      -k "$TRIALS" --n-concurrent "$CONCURRENCY" -o "$OUT_DIR"
    ;;
  tb_science)
    echo "[harbor] Running Terminal-Bench-Science 0.1 (70 zero-GPU tasks) ..."
    "$HARBOR_BIN" run -d harbor-framework/terminal-bench-science@v0.1.0 \
      -a "$AGENT" -m "openai/${MODEL}" \
      --ak "api_base=${API_BASE}" \
      -k "$TRIALS" --n-concurrent "$CONCURRENCY" -o "$OUT_DIR"
    ;;
  swe_pro_hard51)
    SWE_REPO="/home/hornung/AI/qwen4/SWE-bench_Pro-os"
    if [ ! -d "$SWE_REPO" ]; then
      git clone --depth 1 https://github.com/scaleapi/SWE-bench_Pro-os.git "$SWE_REPO"
    fi
    echo "[harbor] Running SWE-bench Pro V2 (public GHCR images, local Docker) ..."
    "$HARBOR_BIN" run -p "$SWE_REPO/v2/tasks" \
      -a "$AGENT" -m "openai/${MODEL}" \
      --ak "api_base=${API_BASE}" \
      -k "$TRIALS" --n-concurrent 1 -o "$OUT_DIR"
    ;;
  *)
    echo "ERROR: unknown SUITE=$SUITE (use oracle_smoke | tb4_1 | tb2_0 | tb_science | swe_pro_hard51)" >&2
    exit 2
    ;;
esac

echo "[harbor] DONE -> results in $OUT_DIR"

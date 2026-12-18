#!/usr/bin/env bash
# Local RX 7900 XTX C6 -> C8 A/B Acceptance & Throughput Verification
# Compares:
#   1. base_v1           (nefon-swift-heretic-exl3-4bpw)
#   2. base_v1_c3v2_lora (+ adapters/c3v2_c2_gdn0x_r64 live PEFT LoRA)
#   3. merged_v2_exl3    (hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-4.08bpw)
# Usage: bash scripts/eval_c6_local_ab.sh [--skip-download] [--full] [--only-merged-full]
set -euo pipefail

SKIP_DOWNLOAD=0
GATE_MODE="fast"
ONLY_MERGED_FULL=0
for arg in "$@"; do
  case "$arg" in
    --skip-download) SKIP_DOWNLOAD=1 ;;
    --full) GATE_MODE="full" ;;
    --only-merged-full) GATE_MODE="full"; ONLY_MERGED_FULL=1 ;;
    -h|--help)
      echo "Usage: $0 [--skip-download] [--full] [--only-merged-full]"
      exit 0
      ;;
    *) echo "Unknown arg: $arg" >&2; exit 2 ;;
  esac
done

rocm="$HOME/.local/share/qwen4-rocm-10.3/opt/rocm/core-10.3"
export ROCM_PATH="$rocm" HIP_PATH="$rocm" CMAKE_PREFIX_PATH="$rocm"
export PATH="/home/hornung/.local/share/uv/tools/cmake/lib/python3.12/site-packages/cmake/data/bin:$rocm/bin:$rocm/lib/llvm/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$rocm/lib:$rocm/lib/rocm_sysdeps/lib"
export HIP_VISIBLE_DEVICES=1
export HIP_PLATFORM=amd

if pgrep -af '[n]efon-serve.*4469' >/dev/null 2>&1 || ss -tln 2>/dev/null | grep -q ':4469 '; then
  echo "ERROR: port 4469 already in use; aborting without touching other ports" >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PY="/home/hornung/AI/qwen4/venv-convert/bin/python"
BLD="/home/hornung/AI/qwen4/builds/fork-v0416-turbo"
MODEL_V1="/home/hornung/AI/qwen4/models/nefon-swift-heretic-exl3-4bpw"
ADAPTER_C3V2="/home/hornung/AI/qwen4/adapters/c3v2_c2_gdn0x_r64"
MODEL_V2="/home/hornung/AI/qwen4/models/nefon-swift-heretic-v2-exl3-4bpw"
TOKENS="/home/hornung/AI/qwen4/kl_tokens.txt"
OUT="/home/hornung/AI/qwen4/pr_gate_results_v0416/c6_v2_ab"
mkdir -p "$OUT"
REPORT="$OUT/c6_local_ab_report.txt"
: > "$REPORT"

[ -x "$BLD/nefon-serve" ] || { echo "Missing $BLD/nefon-serve" >&2; exit 1; }
[ -x "$BLD/kl_eval" ] || { echo "Missing $BLD/kl_eval" >&2; exit 1; }
[ -d "$MODEL_V1" ] || { echo "Missing base v1 model: $MODEL_V1" >&2; exit 1; }
[ -d "$ADAPTER_C3V2" ] || { echo "Missing C3v2 adapter: $ADAPTER_C3V2" >&2; exit 1; }
[ -f "$TOKENS" ] || { echo "Missing KL tokens file: $TOKENS" >&2; exit 1; }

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

if [ "$SKIP_DOWNLOAD" -ne 1 ]; then
  echo "=== 1) Downloading hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-4.08bpw ===" | tee -a "$REPORT"
  HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 "$PY" - "$MODEL_V2" <<'PY' | tee -a "$REPORT"
import os, pathlib, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import snapshot_download

dst = pathlib.Path(sys.argv[1])
dst.mkdir(parents=True, exist_ok=True)
tok_file = pathlib.Path.home() / ".cache" / "huggingface" / "token"
tok = tok_file.read_text(encoding="utf-8").strip() if tok_file.exists() else os.environ.get("HF_TOKEN", "")
assert tok, "HF token required (~/.cache/huggingface/token or HF_TOKEN)"

last_err = None
for attempt in range(1, 6):
    try:
        snapshot_download(
            repo_id="hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v2-EXL3-4.08bpw",
            local_dir=str(dst),
            token=tok,
            max_workers=2,
        )
        last_err = None
        break
    except Exception as exc:
        last_err = exc
        print(f"snapshot_download attempt {attempt}/5 failed: {exc}; retrying...", flush=True)
        time.sleep(min(60, 10 * attempt))
if last_err is not None:
    raise last_err
assert (dst / "config.json").is_file(), f"missing config.json in {dst}"
st = list(dst.glob("*.safetensors"))
assert st, f"no safetensors files in {dst}"
tot_gib = sum(p.stat().st_size for p in st) / (1024 ** 3)
print(f"Downloaded {len(st)} safetensors files ({tot_gib:.2f} GiB) -> {dst}")
PY
fi
[ -f "$MODEL_V2/config.json" ] || { echo "Missing $MODEL_V2/config.json" >&2; exit 1; }

if [ "$ONLY_MERGED_FULL" -ne 1 ]; then
  echo "=== 2) KL-Divergence Dump & Cross-Comparison (v1 vs v1+C3v2 LoRA vs merged v2) ===" | tee -a "$REPORT"
  "$BLD/kl_eval" --dump "$OUT/kl_base_v1.bin" --model "$MODEL_V1" --tokens "$TOKENS" \
    --kv-cache kvarn-k4v2 --vram-arena-mib 20000 --load-mtp
  "$BLD/kl_eval" --dump "$OUT/kl_base_v1_c3v2.bin" --model "$MODEL_V1" --tokens "$TOKENS" \
    --kv-cache kvarn-k4v2 --vram-arena-mib 20000 --load-mtp --lora "$ADAPTER_C3V2" --lora-scale 1.0
  "$BLD/kl_eval" --dump "$OUT/kl_merged_v2.bin" --model "$MODEL_V2" --tokens "$TOKENS" \
    --kv-cache kvarn-k4v2 --vram-arena-mib 20000 --load-mtp

  for pair in \
    "base_v1 vs merged_v2|$OUT/kl_base_v1.bin|$OUT/kl_merged_v2.bin" \
    "v1_c3v2_lora vs merged_v2|$OUT/kl_base_v1_c3v2.bin|$OUT/kl_merged_v2.bin" \
    "base_v1 vs v1_c3v2_lora|$OUT/kl_base_v1.bin|$OUT/kl_base_v1_c3v2.bin"; do
    IFS='|' read -r label a b <<< "$pair"
    echo "--- KL: $label ---" | tee -a "$REPORT"
    "$BLD/kl_eval" --compare "$a" "$b" | tee -a "$REPORT"
  done
fi

TURBO_ENV=(
  NEFON_MTP_NANOSPEC=0
  NEFON_PLE_PROJ_INT8=1
  NEFON_STATETIER_INT8=1
  NEFON_TIER2_EVICT=lru
  NEFON_HIP_NONTEMPORAL_W=1
)

start_arm_srv() {
  local tag="$1"
  local model_dir="$2"
  local lora_dir="$3"
  local mode_flag="$4"
  local turbo_flag="${5:-0}"
  local srv_log="$OUT/srv_${tag}.log"
  local args=(
    --model "$model_dir" --model-id qwen4 --host 127.0.0.1 --port 4469
    --kv-cache kvarn-k4v2 --vram-arena-mib 20000 --prefix-ring-gib 4 --max-batch 1
  )
  [ -n "$lora_dir" ] && args+=(--lora "$lora_dir" --lora-scale 1.0)
  if [ "$mode_flag" = "plain" ]; then
    args+=(--no-ngram-draft)
  else
    args+=(--mtp --draft-k 3)
  fi
  if [ "$turbo_flag" = "1" ]; then
    env "${TURBO_ENV[@]}" "$BLD/nefon-serve" "${args[@]}" > "$srv_log" 2>&1 &
  else
    "$BLD/nefon-serve" "${args[@]}" > "$srv_log" 2>&1 &
  fi
  SRV_PID=$!
  local ready=0
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:4469/health" >/dev/null 2>&1; then ready=1; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      tail -n 40 "$srv_log" | tee -a "$REPORT"
      exit 1
    fi
    sleep 1
  done
  [ "$ready" -eq 1 ] || { echo "Server startup timeout ($tag)" >&2; tail -n 40 "$srv_log" | tee -a "$REPORT"; exit 1; }
  grep -E "\[Weights\]|\[Arena\]|\[LoRA\]|\[MTP\]" "$srv_log" | head -n 12 | tee -a "$REPORT" || true
}

bench_prompts() {
  local tag="$1"
  python3 - "$tag" <<'PY' | tee -a "$REPORT"
import json, sys, time, urllib.request
tag = sys.argv[1]
prompts = [
    ("B1_math", "Solve carefully and put the final integer inside \\boxed{}: Find 17 * 23 + 45 - 12."),
    ("B2_code", "Write a concise Python function implementing an O(1) LRU cache with OrderedDict."),
    ("B3_de",   "Erkläre in genau 3 kurzen Bulletpoints auf Deutsch, wie EXL3-Quantisierung funktioniert."),
]
tot_tok, tot_s = 0, 0.0
specs = []
for pid, p in prompts:
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": p}],
        "temperature": 0.0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:4469/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        body = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    u = body.get("usage", {})
    tmg = body.get("timings", {})
    st_recent = {}
    try:
        with urllib.request.urlopen("http://127.0.0.1:4469/api/stats", timeout=5) as sr:
            rec = json.loads(sr.read().decode()).get("recent") or []
            st_recent = rec[0] if rec else {}
    except Exception:
        st_recent = {}
    ct = int(st_recent.get("out_tokens") or u.get("completion_tokens", 0))
    dec_tps = float(st_recent.get("decode_tps") or tmg.get("predicted_per_second") or (ct / max(dt, 1e-6)))
    acc_raw = body.get("stats", {}).get("spec_avg")
    if acc_raw is None:
        acc_raw = tmg.get("spec_avg_accepted")
    if acc_raw is None:
        acc_raw = st_recent.get("spec_avg")
    acc = float(acc_raw or 0.0)
    if acc > 0:
        specs.append(acc)
    tot_tok += ct
    tot_s += dt
    print(f"  [{tag}:{pid}] out={ct:3d} wall={dt:5.2f}s dec={dec_tps:5.1f} tok/s acc={acc:.2f}")
print(f"  [{tag}:SUMMARY] total_out={tot_tok} agg_wall_tps={tot_tok/max(tot_s,1e-6):.2f} mean_spec_acc={(sum(specs)/len(specs) if specs else 0.0):.2f}")
PY
}

if [ "$ONLY_MERGED_FULL" -eq 1 ]; then
  echo "=== 3) Held-Out Full Gate (n=1413) on merged_v2_turbo ===" | tee -a "$REPORT"
  start_arm_srv "merged_v2_turbo_mtp_full" "$MODEL_V2" "" "mtp" 1
  bench_prompts "merged_v2_turbo_mtp_full"
  "$PY" "$REPO/eval/eval_heldout_gate_v2.py" \
    --url "http://127.0.0.1:4469" \
    --model qwen4 \
    --mode full \
    --compare "$REPO/eval/baseline_heldout_v2_full.json" \
    --out "$OUT/gate_merged_v2_full.json" 2>&1 | tee -a "$REPORT" || true
  stop_srv
else
  echo "=== 3) Throughput + Held-Out Kill-Gate (mode=$GATE_MODE) ===" | tee -a "$REPORT"
  for arm in \
    "base_v1|$MODEL_V1|" \
    "base_v1_c3v2_lora|$MODEL_V1|$ADAPTER_C3V2" \
    "merged_v2_exl3|$MODEL_V2|"; do
    IFS='|' read -r arm_name m_dir l_dir <<< "$arm"
    echo "--- Arm: $arm_name (plain) ---" | tee -a "$REPORT"
    start_arm_srv "${arm_name}_plain" "$m_dir" "$l_dir" "plain" 0
    bench_prompts "${arm_name}_plain"
    stop_srv

    echo "--- Arm: $arm_name (mtp) ---" | tee -a "$REPORT"
    start_arm_srv "${arm_name}_mtp" "$m_dir" "$l_dir" "mtp" 0
    bench_prompts "${arm_name}_mtp"
    cmp_args=()
    [ "$arm_name" != "base_v1" ] && cmp_args=(--compare "$OUT/gate_base_v1.json")
    "$PY" "$REPO/eval/eval_heldout_gate_v2.py" \
      --url "http://127.0.0.1:4469" \
      --model qwen4 \
      --mode "$GATE_MODE" \
      --out "$OUT/gate_${arm_name}.json" \
      "${cmp_args[@]}" 2>&1 | tee -a "$REPORT" || true
    stop_srv
  done

  echo "--- Arm: merged_v2_turbo (plain, turbo_combo) ---" | tee -a "$REPORT"
  start_arm_srv "merged_v2_turbo_plain" "$MODEL_V2" "" "plain" 1
  bench_prompts "merged_v2_turbo_plain"
  stop_srv

  echo "--- Arm: merged_v2_turbo (mtp, turbo_combo) ---" | tee -a "$REPORT"
  start_arm_srv "merged_v2_turbo_mtp" "$MODEL_V2" "" "mtp" 1
  bench_prompts "merged_v2_turbo_mtp"
  stop_srv
fi

echo "=== C6_LOCAL_AB_COMPLETE ===" | tee -a "$REPORT"

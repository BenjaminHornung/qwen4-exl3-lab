#!/usr/bin/env python3
"""Colab G4 Disk-Safe Turnkey 6-Way Runner & Independent 32B Rubric Judge for Real-World AI Coding Benchmark (170 tasks).

Disk-safe execution order (fits comfortably inside 236 GB Colab overlay, peak <= 165 GB):
  Step 0 (Fresh-VM Bootstrap):
    - Install training/eval deps (+ best-effort `exllamav3` preinstall for clean downstream G4 handoff)
    - Ensure `/content/vllm-venv` nightly vLLM with Qwen4 support via `colab_run_gate.setup_vllm("nightly")`
  Phase A/B (1x download `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic` on fresh VM, OR warm `/tmp/merged_v3_bf16`):
    - `v1` (`base`) + `v2` (`c3v2_c2_gdn0x_r64` native vLLM LoRA)
    - Build `/tmp/merged_v3_bf16` via 3 sequential shard-hardlinked BF16 merges (`v1 -> v2 -> stageA -> stageB`), pruning prior dir after each merge
    - Train modular `realworld_coding_lora` (`r=32`, `rsLoRA`, `0x GDN`, `450` steps on leak-free v2.1.0 5-track mix)
      -> upload standalone 67 MB PEFT adapter to `hdbenni/swift-qwen4-v3-adapters-private/realworld_coding_lora`
    - `v3` (`base`) + `v3_work` (native vLLM `--enable-lora` on `/tmp/merged_v3_bf16`)
    -> Delete `/tmp/merged_v3_bf16` + prune HF caches (~180 GB FREE!)
  Phase C (1x download `Qwen/Qwen4-35B-A3B`):
    - `orig` predictions (`base`) -> prune `orig` HF cache (~180 GB FREE!)
  Phase D (Independent 32B Rubric Judge, default `Qwen/Qwen2.5-32B-Instruct` BF16):
    - Pull pre-uploaded external arms (e.g., `nemochonk_95b` + any `local_*.pred.jsonl` uploaded during training)
    - Grade ALL targets identically with deterministic Python `must_pass` enforcement!
    - Run `eval_realworld_coding.py compare` -> upload all `*.graded.jsonl` + `SUMMARY.md` + `summary.json`.
    -> Prune judge cache so Colab G4 is left `~180 GB FREE`, `exllamav3`-ready & `GPU_CLEAN` for handoff!
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
BENCH_URL = "https://github.com/BenjaminHornung/realworld-ai-coding-benchmark.git"
REPO = "/tmp/qwen4-exl3-lab"
BENCH_DIR = "/tmp/realworld-ai-coding-benchmark"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"
ADAPTER_REPO = "hdbenni/swift-qwen4-v3-adapters-private"
V2_ADAPTER_REPO = "hdbenni/swift-qwen4-tier2-opsdc-private"
V2_ADAPTER_SUBDIR = "c3v2_c2_gdn0x_r64"
V3_STAGEA_SUBDIR = "stageA_twozone_opsdc"
V3_STAGEB_SUBDIR = "stageB_clarity_cpo"
WORK_LORA_SUBDIR = "realworld_coding_lora"
VLLM_VENV = "/content/vllm-venv"
VLLM_PORT = 8000
MTP_SPEC = '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
VALID_TARGETS = ("orig", "v1", "v2", "v3", "v3_work", "nemochonk_95b")
CANONICAL_COMPARE_ORDER = ("orig", "v1", "v2", "v3", "v3_work", "nemochonk_95b")


def log(msg: str) -> None:
    print(f"[RW-COLAB {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(cmd: list[str] | str, *, check: bool = True, env_extra: dict[str, str] | None = None) -> int:
    shell = isinstance(cmd, str)
    shown = cmd if shell else shlex.join(cmd)
    print(f">>> {shown}", flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(cmd, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, shown)
    return rc


def parse_targets(spec: str) -> list[str]:
    out = []
    for tok in (spec or "").split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t not in VALID_TARGETS:
            raise ValueError(f"Unknown target {t!r}; valid: {VALID_TARGETS}")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("RW_TARGETS must contain at least one target")
    return out


def build_qwen4_vllm_cmd(
    model_path: str,
    *,
    use_spec: bool = True,
    max_len: int = 8192,
    loras: dict[str, str] | None = None,
    max_lora_rank: int = 64,
) -> list[str]:
    vllm_bin = f"{VLLM_VENV}/bin/vllm"
    cmd = [
        vllm_bin,
        "serve",
        model_path,
        "--served-model-name",
        "base",
        "--host",
        "127.0.0.1",
        "--port",
        str(VLLM_PORT),
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_len),
        "--max-num-seqs",
        "24",
        "--gpu-memory-utilization",
        "0.95",
        "--language-model-only",
        "--reasoning-parser",
        "qwen4",
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]
    if use_spec and not loras:
        cmd += ["--speculative-config", MTP_SPEC]
    if loras:
        cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(max_lora_rank),
            "--max-loras",
            str(max(1, len(loras))),
            "--lora-modules",
        ] + [f"{name}={path}" for name, path in loras.items()]
    return cmd


def build_judge_vllm_cmd(model_path: str, *, max_len: int = 16384) -> list[str]:
    vllm_bin = f"{VLLM_VENV}/bin/vllm"
    return [
        vllm_bin,
        "serve",
        model_path,
        "--served-model-name",
        "judge",
        "--host",
        "127.0.0.1",
        "--port",
        str(VLLM_PORT),
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_len),
        "--max-num-seqs",
        "24",
        "--gpu-memory-utilization",
        "0.90",
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]


def build_generate_cmd(
    repo: str,
    bench_dir: str,
    label: str,
    out_path: str,
    *,
    served_model: str = "base",
    workers: int = 24,
    max_tokens: int = 3072,
    difficulty: str = "",
    limit: int = 0,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        os.path.join(repo, "scripts", "eval_realworld_coding.py"),
        "generate",
        "--bench-dir",
        bench_dir,
        "--url",
        f"http://127.0.0.1:{VLLM_PORT}",
        "--model",
        served_model,
        "--label",
        label,
        "--out",
        out_path,
        "--max-tokens",
        str(max_tokens),
        "--thinking-budget",
        "0",
        "--workers",
        str(workers),
        "--resume",
    ]
    if difficulty:
        cmd += ["--difficulty", difficulty]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    return cmd


def build_grade_cmd(
    repo: str,
    bench_dir: str,
    pred_path: str,
    out_path: str,
    *,
    workers: int = 16,
    max_tokens: int = 1024,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        os.path.join(repo, "scripts", "eval_realworld_coding.py"),
        "grade",
        "--bench-dir",
        bench_dir,
        "--predictions",
        pred_path,
        "--out",
        out_path,
        "--judge-url",
        f"http://127.0.0.1:{VLLM_PORT}",
        "--judge-model",
        "judge",
        "--max-tokens",
        str(max_tokens),
        "--workers",
        str(workers),
        "--resume",
    ]


def build_work_lora_train_cmd(
    repo: str,
    base_model_dir: str,
    data_jsonl: str,
    out_dir: str,
    *,
    max_steps: int = 450,
    lr: float = 2e-5,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        os.path.join(repo, "training", "train_thinking_lora.py"),
        "--model",
        base_model_dir,
        "--data",
        data_jsonl,
        "--out-dir",
        out_dir,
        "--rank",
        "32",
        "--alpha",
        "32",
        "--use-rslora",
        "--gdn-lr-mult",
        "0.0",
        "--lr",
        str(lr),
        "--epochs",
        "2",
        "--max-steps",
        str(max_steps),
        "--val-frac",
        "0.08",
        "--batch-size",
        "1",
        "--grad-accum",
        "16",
        "--max-len",
        "4096",
        "--save-every",
        "150",
        "--seed",
        "2026",
    ]


def _prune_hf_model_caches() -> None:
    """Safely clear all cached HF model snapshots & orphaned blobs while preserving dataset caches."""
    for p in glob.glob("/root/.cache/huggingface/hub/models--*"):
        shutil.rmtree(p, ignore_errors=True)
    keep_inodes = set()
    for ds_dir in glob.glob("/root/.cache/huggingface/hub/datasets--*") + glob.glob("/tmp/merged_*"):
        for dp, _, fns in os.walk(ds_dir):
            for fn in fns:
                try:
                    st = os.stat(os.path.realpath(os.path.join(dp, fn)))
                    keep_inodes.add((st.st_dev, st.st_ino))
                except OSError:
                    pass
    blobs_dir = "/root/.cache/huggingface/hub/blobs"
    if os.path.isdir(blobs_dir):
        for fn in os.listdir(blobs_dir):
            fp = os.path.join(blobs_dir, fn)
            try:
                if os.path.isdir(fp) and not os.path.islink(fp):
                    shutil.rmtree(fp, ignore_errors=True)
                else:
                    st = os.stat(fp)
                    if (st.st_dev, st.st_ino) not in keep_inodes:
                        os.remove(fp)
            except OSError:
                pass
    xet_dir = "/root/.cache/huggingface/xet"
    if os.path.isdir(xet_dir):
        shutil.rmtree(xet_dir, ignore_errors=True)
    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    log(f"pruned HF model caches -> / free = {free_gb:.1f} GiB")


def _start_and_wait(cmd: list[str], logfile: str, env: dict[str, str]) -> subprocess.Popen | None:
    import signal
    import urllib.request

    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    fh = open(logfile, "w", encoding="utf-8")
    print(">>> " + shlex.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if p.poll() is not None:
            fh.close()
            tail = Path(logfile).read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            print("\n".join("  | " + ln for ln in tail), flush=True)
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    log(f"vLLM ready in {(time.time() - t0)/60:.1f} min")
                    p._log_fh = fh  # type: ignore[attr-defined]
                    return p
        except Exception:
            pass
        time.sleep(8)
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except Exception:
        pass
    fh.close()
    return None


def _stop_server(p: subprocess.Popen | None) -> None:
    import signal

    if p is None:
        return
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    fh = getattr(p, "_log_fh", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    time.sleep(3)


def _fetch_adapter_only(repo_id: str, subdir: str, dst_dir: str, hf_token: str) -> str:
    """Download only adapter_config.json + adapter_model.safetensors for clean vLLM LoRA serving."""
    from huggingface_hub import hf_hub_download  # type: ignore

    os.makedirs(dst_dir, exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        rel = f"{subdir}/{fn}" if subdir else fn
        p = hf_hub_download(repo_id, rel, token=hf_token)
        shutil.copyfile(p, os.path.join(dst_dir, fn))
    return dst_dir


def _load_gate_module(repo: str):
    path = os.path.join(repo, "scripts", "colab_run_gate.py")
    spec = importlib.util.spec_from_file_location("colab_run_gate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_run_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


def _bootstrap_fresh_vm(repo: str) -> None:
    """Install training/eval deps, nightly vLLM (Qwen4), and best-effort exllamav3 for G4 handoff."""
    run_cmd("nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader", check=False)
    run_cmd("free -g && df -h / /dev/shm", check=False)
    run_cmd(
        "pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate "
        "huggingface_hub safetensors sentencepiece tiktoken xgrammar"
    )
    if os.environ.get("RW_PREINSTALL_EXLLAMAV3", "1") == "1":
        rc = run_cmd(f"{shlex.quote(sys.executable)} -m pip install -q exllamav3", check=False)
        log(f"exllamav3 preinstall rc={rc}")
    gate = _load_gate_module(repo)
    gate.setup_vllm(os.environ.get("GATE_VLLM", "nightly"))


def _merge_bf16_adapter(repo: str, base_dir: str, adapter_dir: str, out_dir: str) -> None:
    script = os.path.join(repo, "training", "merge_lora_to_bf16.py")
    run_cmd([
        sys.executable,
        "-u",
        script,
        "--base-dir",
        base_dir,
        "--lora-dir",
        adapter_dir,
        "--out-dir",
        out_dir,
    ])


def _build_merged_v3_from_v1(repo: str, v1_path: str, v2_lora_dir: str, hf_token: str) -> str:
    """Build /tmp/merged_v3_bf16 sequentially from v1_path, pruning each previous stage to keep disk <= 165 GB."""
    merged_v3 = "/tmp/merged_v3_bf16"
    if os.path.isfile(os.path.join(merged_v3, "model.safetensors.index.json")):
        return merged_v3

    merged_v2 = "/tmp/merged_v2_bf16"
    merged_stage_a = "/tmp/merged_v3_stageA_bf16"
    if not os.path.isfile(os.path.join(merged_v2, "model.safetensors.index.json")):
        log("Building /tmp/merged_v2_bf16 (v1 + c3v2_c2_gdn0x_r64) ...")
        _merge_bf16_adapter(repo, v1_path, v2_lora_dir, merged_v2)
    # Free v1 HF cache right away (untouched shards remain hardlinked inside merged_v2)
    _prune_hf_model_caches()

    stage_a_dir = _fetch_adapter_only(ADAPTER_REPO, V3_STAGEA_SUBDIR, "/content/v3_stageA_lora", hf_token)
    if not os.path.isfile(os.path.join(merged_stage_a, "model.safetensors.index.json")):
        log("Building /tmp/merged_v3_stageA_bf16 (v2 + stageA_twozone_opsdc) ...")
        _merge_bf16_adapter(repo, merged_v2, stage_a_dir, merged_stage_a)
    shutil.rmtree(merged_v2, ignore_errors=True)

    stage_b_dir = _fetch_adapter_only(ADAPTER_REPO, V3_STAGEB_SUBDIR, "/content/v3_stageB_lora", hf_token)
    log("Building /tmp/merged_v3_bf16 (stageA + stageB_clarity_cpo) ...")
    _merge_bf16_adapter(repo, merged_stage_a, stage_b_dir, merged_v3)
    shutil.rmtree(merged_stage_a, ignore_errors=True)

    if not os.path.isfile(os.path.join(merged_v3, "model.safetensors.index.json")):
        raise RuntimeError(f"Failed to produce {merged_v3}/model.safetensors.index.json")
    free_gb = shutil.disk_usage("/").free / (1024 ** 3)
    log(f"Built /tmp/merged_v3_bf16 cleanly -> / free = {free_gb:.1f} GiB")
    return merged_v3


def _ensure_work_lora(base_v3: str, hf_token: str) -> str:
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    lora_dir = "/content/v3_realworld_coding_lora"
    if not os.path.isfile(os.path.join(lora_dir, "adapter_model.safetensors")):
        try:
            _fetch_adapter_only(ADAPTER_REPO, WORK_LORA_SUBDIR, lora_dir, hf_token)
            log(f"restored {WORK_LORA_SUBDIR} from HF -> {lora_dir}")
        except Exception:
            pass
    if not os.path.isfile(os.path.join(lora_dir, "adapter_model.safetensors")):
        sft_fp = hf_hub_download(ASSETS_REPO, "v3_datasets/realworld_sft_v3_mix.jsonl", repo_type="dataset", token=hf_token)
        steps = int(os.environ.get("RW_LORA_STEPS", "450"))
        lr = float(os.environ.get("RW_LORA_LR", "2e-5"))
        log(f"Training modular Work-Coding LoRA on {base_v3} ({steps} steps, lr={lr}, 0x GDN, r=32) ...")
        run_cmd(build_work_lora_train_cmd(REPO, base_v3, sft_fp, lora_dir, max_steps=steps, lr=lr))
        rm = os.path.join(lora_dir, "README.md")
        if os.path.isfile(rm):
            txt = open(rm, encoding="utf-8", errors="replace").read().replace(base_v3, "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
            open(rm, "w", encoding="utf-8").write(txt)
        api = HfApi(token=hf_token)
        api.create_repo(ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=lora_dir, path_in_repo=WORK_LORA_SUBDIR, repo_id=ADAPTER_REPO, repo_type="model")
        log(f"uploaded modular Work-Coding LoRA -> {ADAPTER_REPO}/{WORK_LORA_SUBDIR}")
    # Strip any tokenizer files from lora_dir copy for vLLM
    clean_dir = "/content/v3_realworld_coding_lora_vllm"
    os.makedirs(clean_dir, exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(os.path.join(lora_dir, fn), os.path.join(clean_dir, fn))
    return clean_dir


def run_dry_run() -> int:
    targets = parse_targets("orig,v1,v2,v3,v3_work,nemochonk_95b")
    assert targets == ["orig", "v1", "v2", "v3", "v3_work", "nemochonk_95b"]
    qcmd = build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", use_spec=True, loras=None)
    qcmd_lora = build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", use_spec=True, loras={"v3_work": "/tmp/lora"})
    jcmd = build_judge_vllm_cmd("/tmp/judge_qwen25_32b")
    gcmd = build_generate_cmd(REPO, BENCH_DIR, "v3_work", "/tmp/v3_work.pred.jsonl", served_model="v3_work", workers=24)
    grcmd = build_grade_cmd(REPO, BENCH_DIR, "/tmp/v3_work.pred.jsonl", "/tmp/v3_work.graded.jsonl", workers=16)
    lcmd = build_work_lora_train_cmd(REPO, "/tmp/merged_v3_bf16", "/tmp/rw_sft.jsonl", "/tmp/out_lora", max_steps=450)
    assert "--reasoning-parser" in qcmd and '"method":"mtp"' in shlex.join(qcmd)
    assert "--enable-lora" in qcmd_lora and '"method":"mtp"' not in shlex.join(qcmd_lora)
    assert "--language-model-only" not in jcmd and "--reasoning-parser" not in jcmd
    assert "--workers 24" in shlex.join(gcmd) and "--model v3_work" in shlex.join(gcmd)
    assert "--workers 16" in shlex.join(grcmd)
    assert "--gdn-lr-mult 0.0" in shlex.join(lcmd) and "--rank 32" in shlex.join(lcmd)
    print("COLAB-REALWORLD DRY-RUN PASS")
    print("  targets:", targets)
    print("  qwen4_cmd:", shlex.join(qcmd))
    print("  judge_cmd:", shlex.join(jcmd))
    print("  work_lora_cmd:", shlex.join(lcmd))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab G4 Disk-Safe 6-Way Real-World AI Coding Benchmark Runner & 32B Judge")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry_run()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required")

    targets = parse_targets(os.environ.get("RW_TARGETS", "v1,v2,v3,v3_work,orig,nemochonk_95b"))
    workers = int(os.environ.get("RW_WORKERS", "24"))
    judge_workers = int(os.environ.get("RW_JUDGE_WORKERS", "16"))
    judge_model = os.environ.get("RW_JUDGE_MODEL", "Qwen/Qwen2.5-32B-Instruct")
    difficulty = os.environ.get("RW_DIFFICULTY", "").strip()
    limit = int(os.environ.get("RW_LIMIT", "0"))
    hf_prefix = os.environ.get("RW_HF_PREFIX", "realworld_coding_v3").strip("/")
    skip_hf = os.environ.get("RW_SKIP_EXISTING_HF", "1") == "1"
    grade_extra_local = os.environ.get("RW_GRADE_EXTRA_LOCAL", "1") == "1"

    work_dir = "/content/realworld_coding_v3"
    os.makedirs(work_dir, exist_ok=True)

    # Sync repo first so bootstrap can reuse scripts/colab_run_gate.py
    if not os.path.isdir(REPO):
        run_cmd(["git", "clone", "--depth", "1", REPO_URL, REPO])
    else:
        run_cmd(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "main"], check=False)
        run_cmd(["git", "-C", REPO, "reset", "--hard", "origin/main"], check=False)

    # Step 0: Fresh-VM bootstrap (transformers/peft/exllamav3 + nightly vLLM venv)
    _bootstrap_fresh_vm(REPO)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # type: ignore

    # Fetch private benchmark JSONLs securely from our private HF assets repo (zero GitHub auth needed on Colab!)
    os.makedirs(BENCH_DIR, exist_ok=True)
    for fn in ("prompts_only.jsonl", "tasks.jsonl"):
        dst = os.path.join(BENCH_DIR, fn)
        if not os.path.isfile(dst):
            src = hf_hub_download(ASSETS_REPO, f"realworld_coding_bench/{fn}", repo_type="dataset", token=hf_token)
            shutil.copyfile(src, dst)
    log(f"loaded private benchmark files into {BENCH_DIR}")

    api = HfApi(token=hf_token)

    def _list_hf_files() -> set[str]:
        try:
            return {f.rfilename for f in api.repo_info(ASSETS_REPO, repo_type="dataset").siblings}
        except Exception:
            return set()

    existing_hf = _list_hf_files()
    pred_files: dict[str, str] = {}

    def _has_pred(t: str) -> bool:
        pred_fp = os.path.join(work_dir, f"{t}.pred.jsonl")
        meta_fp = pred_fp + ".meta.json"
        remote_pred = f"{hf_prefix}/{t}.pred.jsonl"
        remote_meta = f"{hf_prefix}/{t}.pred.jsonl.meta.json"
        if os.path.isfile(pred_fp):
            pred_files[t] = pred_fp
            return True
        if skip_hf and remote_pred in existing_hf:
            log(f"reusing {remote_pred} from HF")
            shutil.copyfile(hf_hub_download(ASSETS_REPO, remote_pred, repo_type="dataset", token=hf_token), pred_fp)
            if remote_meta in existing_hf:
                shutil.copyfile(hf_hub_download(ASSETS_REPO, remote_meta, repo_type="dataset", token=hf_token), meta_fp)
            pred_files[t] = pred_fp
            return True
        return False

    def _upload_pred(t: str) -> None:
        pred_fp = os.path.join(work_dir, f"{t}.pred.jsonl")
        meta_fp = pred_fp + ".meta.json"
        api.upload_file(path_or_fileobj=pred_fp, path_in_repo=f"{hf_prefix}/{t}.pred.jsonl", repo_id=ASSETS_REPO, repo_type="dataset")
        if os.path.isfile(meta_fp):
            api.upload_file(path_or_fileobj=meta_fp, path_in_repo=f"{hf_prefix}/{t}.pred.jsonl.meta.json", repo_id=ASSETS_REPO, repo_type="dataset")
        pred_files[t] = pred_fp
        log(f"uploaded predictions for target={t}")

    def _serve_and_run_group(group_tag: str, base_model_path: str, runs: list[tuple[str, str]], loras: dict[str, str] | None = None, max_rank: int = 64) -> None:
        env = dict(os.environ, VLLM_LOGGING_LEVEL="INFO", HF_HUB_OFFLINE="1")
        srv = _start_and_wait(
            build_qwen4_vllm_cmd(base_model_path, use_spec=True, loras=loras, max_lora_rank=max_rank),
            os.path.join(work_dir, f"vllm_{group_tag}_spec.log"),
            env,
        )
        if srv is None:
            srv = _start_and_wait(
                build_qwen4_vllm_cmd(base_model_path, use_spec=False, loras=loras, max_lora_rank=max_rank),
                os.path.join(work_dir, f"vllm_{group_tag}_nospec.log"),
                env,
            )
        if srv is None:
            raise RuntimeError(f"vLLM failed to start for group={group_tag}")
        try:
            for label, served_name in runs:
                pred_fp = os.path.join(work_dir, f"{label}.pred.jsonl")
                run_cmd(build_generate_cmd(REPO, BENCH_DIR, label, pred_fp, served_model=served_name, workers=workers, difficulty=difficulty, limit=limit))
                _upload_pred(label)
        finally:
            _stop_server(srv)

    def _run_v3_group(base_v3: str, do_v3: bool, do_v3_work: bool) -> None:
        loras_a: dict[str, str] = {}
        runs_a: list[tuple[str, str]] = []
        if do_v3_work:
            loras_a["v3_work"] = _ensure_work_lora(base_v3, hf_token)
        if do_v3:
            runs_a.append(("v3", "base"))
        if do_v3_work:
            runs_a.append(("v3_work", "v3_work"))
        if runs_a:
            _serve_and_run_group("v3_group", base_v3, runs_a, loras=loras_a or None, max_rank=32)

    # Check which targets still need predictions
    need_v1 = "v1" in targets and not _has_pred("v1")
    need_v2 = "v2" in targets and not _has_pred("v2")
    need_v3 = "v3" in targets and not _has_pred("v3")
    need_v3_work = "v3_work" in targets and not _has_pred("v3_work")
    need_orig = "orig" in targets and not _has_pred("orig")
    if "nemochonk_95b" in targets:
        _has_pred("nemochonk_95b")

    base_v3 = "/tmp/merged_v3_bf16"
    v3_already_hot = os.path.isfile(os.path.join(base_v3, "model.safetensors.index.json"))

    if v3_already_hot:
        # Warm-VM fast path: run v3/v3_work first, free /tmp/merged_v3_bf16, then download v1
        if need_v3 or need_v3_work:
            _run_v3_group(base_v3, need_v3, need_v3_work)
        log("Freeing warm /tmp/merged_v3_bf16 ...")
        shutil.rmtree(base_v3, ignore_errors=True)
        _prune_hf_model_caches()
        if need_v1 or need_v2:
            v1_path = snapshot_download("OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic", token=hf_token, max_workers=16)
            loras_b: dict[str, str] = {}
            runs_b: list[tuple[str, str]] = []
            if need_v2:
                loras_b["v2"] = _fetch_adapter_only(V2_ADAPTER_REPO, V2_ADAPTER_SUBDIR, "/content/v2_lora_vllm", hf_token)
            if need_v1:
                runs_b.append(("v1", "base"))
            if need_v2:
                runs_b.append(("v2", "v2"))
            _serve_and_run_group("v1_v2_group", v1_path, runs_b, loras=loras_b or None, max_rank=64)
            _prune_hf_model_caches()
    else:
        # Fresh-VM single-download path: 1x download v1 -> run v1 & v2 -> merge v3 -> train v3_work -> run v3 & v3_work!
        if need_v1 or need_v2 or need_v3 or need_v3_work:
            v1_path = snapshot_download("OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic", token=hf_token, max_workers=16)
            v2_lora_dir = _fetch_adapter_only(V2_ADAPTER_REPO, V2_ADAPTER_SUBDIR, "/content/v2_lora_vllm", hf_token)
            if need_v1 or need_v2:
                loras_b = {"v2": v2_lora_dir} if need_v2 else {}
                runs_b = []
                if need_v1:
                    runs_b.append(("v1", "base"))
                if need_v2:
                    runs_b.append(("v2", "v2"))
                _serve_and_run_group("v1_v2_group", v1_path, runs_b, loras=loras_b or None, max_rank=64)
            if need_v3 or need_v3_work:
                base_v3 = _build_merged_v3_from_v1(REPO, v1_path, v2_lora_dir, hf_token)
                _run_v3_group(base_v3, need_v3, need_v3_work)
                log("Freeing /tmp/merged_v3_bf16 after v3 + v3_work completion ...")
                shutil.rmtree(base_v3, ignore_errors=True)
                _prune_hf_model_caches()
            else:
                _prune_hf_model_caches()

    # Phase C: orig (1x download Qwen/Qwen4-35B-A3B)
    if need_orig:
        orig_path = snapshot_download("Qwen/Qwen4-35B-A3B", token=hf_token, max_workers=16)
        _serve_and_run_group("orig_group", orig_path, [("orig", "base")], loras=None)
        _prune_hf_model_caches()

    # Refresh HF listing before Phase D so we pick up any external/local predictions uploaded during training!
    existing_hf = _list_hf_files()
    ordered_targets = [t for t in CANONICAL_COMPARE_ORDER if t in targets]
    if "nemochonk_95b" in ordered_targets and "nemochonk_95b" not in pred_files:
        _has_pred("nemochonk_95b")
    if grade_extra_local:
        extra_locals = sorted(
            fn[len(hf_prefix) + 1 : -len(".pred.jsonl")]
            for fn in existing_hf
            if fn.startswith(f"{hf_prefix}/local_") and fn.endswith(".pred.jsonl")
        )
        for et in extra_locals:
            if et not in ordered_targets and _has_pred(et):
                ordered_targets.append(et)
                log(f"auto-included extra local EXL3 prediction arm for 32B judging: {et}")

    missing_preds = [t for t in ordered_targets if t not in pred_files]
    if missing_preds:
        raise RuntimeError(f"Missing predictions before Phase D grading: {missing_preds}")

    # Phase D: Independent 32B Rubric Judge on ALL targets!
    graded_files: list[str] = []
    need_grade: list[str] = []
    for target in ordered_targets:
        gr_fp = os.path.join(work_dir, f"{target}.graded.jsonl")
        remote_gr = f"{hf_prefix}/{target}.graded.jsonl"
        if skip_hf and remote_gr in existing_hf and not os.path.isfile(gr_fp):
            log(f"reusing graded {remote_gr} from HF")
            shutil.copyfile(hf_hub_download(ASSETS_REPO, remote_gr, repo_type="dataset", token=hf_token), gr_fp)
        if os.path.isfile(gr_fp) and sum(1 for ln in open(gr_fp, encoding="utf-8") if ln.strip()) >= (limit or 170):
            graded_files.append(gr_fp)
        else:
            need_grade.append(target)
            graded_files.append(gr_fp)

    if need_grade:
        log(f"Downloading independent 32B rubric judge: {judge_model} (grading {len(need_grade)} targets: {need_grade})")
        judge_dir = snapshot_download(judge_model, token=hf_token, max_workers=16)
        env = dict(os.environ, VLLM_LOGGING_LEVEL="INFO", HF_HUB_OFFLINE="1")
        jsrv = _start_and_wait(build_judge_vllm_cmd(judge_dir), os.path.join(work_dir, "vllm_judge.log"), env)
        if jsrv is None:
            raise RuntimeError(f"Judge vLLM failed to start for {judge_model}")
        try:
            for target in need_grade:
                gr_fp = os.path.join(work_dir, f"{target}.graded.jsonl")
                remote_gr = f"{hf_prefix}/{target}.graded.jsonl"
                rc = run_cmd(build_grade_cmd(REPO, BENCH_DIR, pred_files[target], gr_fp, workers=judge_workers), check=False)
                if not os.path.isfile(gr_fp):
                    raise RuntimeError(f"Grading produced no output file for target={target} (rc={rc})")
                api.upload_file(path_or_fileobj=gr_fp, path_in_repo=remote_gr, repo_id=ASSETS_REPO, repo_type="dataset")
                log(f"uploaded graded results for target={target} (rc={rc})")
        finally:
            _stop_server(jsrv)
            _prune_hf_model_caches()

    # Phase E: Consolidated compare & upload
    md_fp = os.path.join(work_dir, "SUMMARY.md")
    js_fp = os.path.join(work_dir, "summary.json")
    run_cmd([
        sys.executable, "-u", os.path.join(REPO, "scripts", "eval_realworld_coding.py"),
        "compare", "--runs", *graded_files, "--markdown-out", md_fp, "--json-out", js_fp,
    ])
    api.upload_file(path_or_fileobj=md_fp, path_in_repo=f"{hf_prefix}/SUMMARY.md", repo_id=ASSETS_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=js_fp, path_in_repo=f"{hf_prefix}/summary.json", repo_id=ASSETS_REPO, repo_type="dataset")
    run_cmd("df -h / /dev/shm && nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader", check=False)
    log(f"ALL {len(ordered_targets)}-WAY REAL-WORLD CODING BENCHMARKS & 32B RUBRIC GRADING COMPLETE! G4 DISK CLEAN & HANDOFF-READY!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

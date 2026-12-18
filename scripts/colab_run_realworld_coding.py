#!/usr/bin/env python3
"""Colab G4 Turnkey 4-Way Runner & Independent 32B Rubric Judge for Real-World AI Coding Benchmark (170 tasks).

Repo: https://github.com/BenjaminHornung/realworld-ai-coding-benchmark
Runs DETACHED via `scripts/colab_job_driver.sh` on 1x Colab G4 (96 GB RTX PRO 6000 Blackwell).

Pipeline:
  1. Clones/updates `realworld-ai-coding-benchmark` to `/tmp/realworld-ai-coding-benchmark`.
  2. For each target in `RW_TARGETS` (default `orig,v1,v2,v3`):
     - Reuses existing `realworld_coding_v3/<target>.pred.jsonl` on HF if `RW_SKIP_EXISTING_HF=1`.
     - Resolves lossless BF16 checkpoint (reuses `/tmp/merged_v3_bf16`, `/tmp/merged_v2_bf16`,
       `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic`, or `Qwen/Qwen4-35B-A3B`).
     - Launches `vLLM` BF16 + MTP (`--max-num-seqs 32`, `--max-model-len 16384`).
     - Runs `scripts/eval_realworld_coding.py generate --workers 24` strictly blind on `prompts_only.jsonl`.
     - Uploads `<target>.pred.jsonl` + `<target>.pred.jsonl.meta.json` to HF immediately!
  3. Stops Qwen4 server, frees temp caches, launches independent strong Judge (`RW_JUDGE_MODEL`,
     default `Qwen/Qwen3-32B` in BF16 on 96 GB G4!), and grades ALL targets identically with
     deterministic Python rubric + `must_pass` gate enforcement!
  4. Runs `eval_realworld_coding.py compare`, writes `SUMMARY.md` & `summary.json`, and uploads
     all `*.graded.jsonl` + reports to `hdbenni/qwen4-exl3-lab-assets:realworld_coding_v3/`.
"""
from __future__ import annotations

import argparse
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
VLLM_VENV = "/content/vllm-venv"
VLLM_PORT = 8000
MTP_SPEC = '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
VALID_TARGETS = ("orig", "v1", "v2", "v3", "v3_work")
ADAPTER_REPO = "hdbenni/swift-qwen4-v3-adapters-private"
WORK_LORA_SUBDIR = "realworld_coding_lora"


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


def build_qwen4_vllm_cmd(model_path: str, *, use_spec: bool = True, max_len: int = 16384) -> list[str]:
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
        "32",
        "--gpu-memory-utilization",
        "0.92",
        "--language-model-only",
        "--reasoning-parser",
        "qwen4",
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]
    if use_spec:
        cmd += ["--speculative-config", MTP_SPEC]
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
        "base",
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


def build_work_lora_train_cmd(
    repo: str,
    base_model_dir: str,
    data_jsonl: str,
    out_dir: str,
    *,
    max_steps: int = 350,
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
        "100",
        "--seed",
        "2026",
    ]


def _resolve_target_model(target: str, hf_token: str) -> tuple[str, bool]:
    """Return (local_model_dir, cleanup_after_use)."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # type: ignore

    if target == "v3":
        d = "/tmp/merged_v3_bf16"
        if os.path.isfile(os.path.join(d, "model.safetensors.index.json")):
            return d, False
        raise RuntimeError(f"Expected {d} to exist (run merge first)")
    if target == "v3_work":
        base_v3 = "/tmp/merged_v3_bf16"
        if not os.path.isfile(os.path.join(base_v3, "model.safetensors.index.json")):
            raise RuntimeError(f"Expected {base_v3} to exist before training v3_work LoRA")
        lora_dir = "/content/v3_realworld_coding_lora"
        if not os.path.isfile(os.path.join(lora_dir, "adapter_model.safetensors")):
            try:
                snap = snapshot_download(ADAPTER_REPO, allow_patterns=[f"{WORK_LORA_SUBDIR}/*"], token=hf_token)
                src = os.path.join(snap, WORK_LORA_SUBDIR)
                if os.path.isfile(os.path.join(src, "adapter_model.safetensors")):
                    os.makedirs(lora_dir, exist_ok=True)
                    shutil.copytree(src, lora_dir, dirs_exist_ok=True)
                    log(f"restored {WORK_LORA_SUBDIR} from HF -> {lora_dir}")
            except Exception:
                pass
        if not os.path.isfile(os.path.join(lora_dir, "adapter_model.safetensors")):
            sft_fp = hf_hub_download(ASSETS_REPO, "v3_datasets/realworld_sft_v3_mix.jsonl", repo_type="dataset", token=hf_token)
            steps = int(os.environ.get("RW_LORA_STEPS", "350"))
            lr = float(os.environ.get("RW_LORA_LR", "2e-5"))
            log(f"Training modular Work-Coding LoRA on {base_v3} ({steps} steps, lr={lr}, 0x GDN, r=32) ...")
            run_cmd(build_work_lora_train_cmd(REPO, base_v3, sft_fp, lora_dir, max_steps=steps, lr=lr))
            # Sanitize PEFT README.md before HF upload
            rm = os.path.join(lora_dir, "README.md")
            if os.path.isfile(rm):
                txt = open(rm, encoding="utf-8", errors="replace").read().replace(base_v3, "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
                open(rm, "w", encoding="utf-8").write(txt)
            api = HfApi(token=hf_token)
            api.create_repo(ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
            api.upload_folder(folder_path=lora_dir, path_in_repo=WORK_LORA_SUBDIR, repo_id=ADAPTER_REPO, repo_type="model")
            log(f"uploaded modular Work-Coding LoRA -> {ADAPTER_REPO}/{WORK_LORA_SUBDIR}")
        merged_work = "/tmp/merged_v3_work_bf16"
        if not os.path.isfile(os.path.join(merged_work, "model.safetensors.index.json")):
            run_cmd([
                sys.executable, "-u", os.path.join(REPO, "training", "merge_lora_to_bf16.py"),
                "--base-dir", base_v3, "--lora-dir", lora_dir, "--out-dir", merged_work,
            ])
        return merged_work, True
    if target == "v2":
        d = "/tmp/merged_v2_bf16"
        if not os.path.isfile(os.path.join(d, "model.safetensors.index.json")):
            run_cmd(
                [sys.executable, "-u", os.path.join(REPO, "scripts", "colab_run_c5_merge_mtp.py")],
                env_extra={
                    "C5_ADAPTER_REPO": "hdbenni/swift-qwen4-tier2-opsdc-private",
                    "C5_ADAPTER_SUBDIR": "c3v2_c2_gdn0x_r64",
                    "C5_MERGED_DIR": d,
                    "C5_RUN_MTP_CHECK": "0",
                },
            )
        return d, True
    if target == "v1":
        p = snapshot_download("OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic", token=hf_token, max_workers=16)
        return p, False
    if target == "orig":
        p = snapshot_download("Qwen/Qwen4-35B-A3B", token=hf_token, max_workers=16)
        return p, False
    raise ValueError(target)


def run_dry_run() -> int:
    targets = parse_targets("orig,v1,v2,v3,v3_work")
    assert targets == ["orig", "v1", "v2", "v3", "v3_work"]
    qcmd = build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", use_spec=True)
    jcmd = build_judge_vllm_cmd("/tmp/judge_qwen3_32b")
    gcmd = build_generate_cmd(REPO, BENCH_DIR, "v3", "/tmp/v3.pred.jsonl", workers=24)
    grcmd = build_grade_cmd(REPO, BENCH_DIR, "/tmp/v3.pred.jsonl", "/tmp/v3.graded.jsonl", workers=16)
    lcmd = build_work_lora_train_cmd(REPO, "/tmp/merged_v3_bf16", "/tmp/rw_sft.jsonl", "/tmp/out_lora", max_steps=350)
    assert "--reasoning-parser" in qcmd and '"method":"mtp"' in shlex.join(qcmd)
    assert "--language-model-only" not in jcmd and "--reasoning-parser" not in jcmd
    assert "--workers 24" in shlex.join(gcmd) and "--workers 16" in shlex.join(grcmd)
    assert "--gdn-lr-mult 0.0" in shlex.join(lcmd) and "--rank 32" in shlex.join(lcmd)
    print("COLAB-REALWORLD DRY-RUN PASS")
    print("  targets:", targets)
    print("  qwen4_cmd:", shlex.join(qcmd))
    print("  judge_cmd:", shlex.join(jcmd))
    print("  work_lora_cmd:", shlex.join(lcmd))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab G4 4-Way Real-World AI Coding Benchmark Runner & 32B Judge")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry_run()

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required")

    targets = parse_targets(os.environ.get("RW_TARGETS", "orig,v1,v2,v3,v3_work"))
    workers = int(os.environ.get("RW_WORKERS", "24"))
    judge_workers = int(os.environ.get("RW_JUDGE_WORKERS", "16"))
    judge_model = os.environ.get("RW_JUDGE_MODEL", "Qwen/Qwen3-32B")
    difficulty = os.environ.get("RW_DIFFICULTY", "").strip()
    limit = int(os.environ.get("RW_LIMIT", "0"))
    hf_prefix = os.environ.get("RW_HF_PREFIX", "realworld_coding_v3").strip("/")
    skip_hf = os.environ.get("RW_SKIP_EXISTING_HF", "1") == "1"

    work_dir = "/content/realworld_coding_v3"
    os.makedirs(work_dir, exist_ok=True)

    # Sync both repos
    if not os.path.isdir(REPO):
        run_cmd(["git", "clone", "--depth", "1", REPO_URL, REPO])
    else:
        run_cmd(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "main"], check=False)
        run_cmd(["git", "-C", REPO, "reset", "--hard", "origin/main"], check=False)

    if not os.path.isdir(BENCH_DIR):
        run_cmd(["git", "clone", "--depth", "1", BENCH_URL, BENCH_DIR])
    else:
        run_cmd(["git", "-C", BENCH_DIR, "pull", "--ff-only"], check=False)

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # type: ignore

    api = HfApi(token=hf_token)
    existing_hf = set()
    try:
        existing_hf = {f.rfilename for f in api.repo_info(ASSETS_REPO, repo_type="dataset").siblings}
    except Exception:
        pass

    # Stage 1: Generate blind predictions for each target
    pred_files: dict[str, str] = {}
    for target in targets:
        pred_fp = os.path.join(work_dir, f"{target}.pred.jsonl")
        meta_fp = pred_fp + ".meta.json"
        remote_pred = f"{hf_prefix}/{target}.pred.jsonl"
        remote_meta = f"{hf_prefix}/{target}.pred.jsonl.meta.json"
        if skip_hf and remote_pred in existing_hf and not os.path.isfile(pred_fp):
            log(f"reusing {remote_pred} from HF")
            p_dl = hf_hub_download(ASSETS_REPO, remote_pred, repo_type="dataset", token=hf_token)
            shutil.copyfile(p_dl, pred_fp)
            if remote_meta in existing_hf:
                m_dl = hf_hub_download(ASSETS_REPO, remote_meta, repo_type="dataset", token=hf_token)
                shutil.copyfile(m_dl, meta_fp)
            pred_files[target] = pred_fp
            continue

        model_dir, cleanup = _resolve_target_model(target, hf_token)
        env = dict(os.environ, VLLM_LOGGING_LEVEL="INFO", HF_HUB_OFFLINE="1")
        srv = _start_and_wait(build_qwen4_vllm_cmd(model_dir, use_spec=True), os.path.join(work_dir, f"vllm_{target}_spec.log"), env)
        if srv is None:
            srv = _start_and_wait(build_qwen4_vllm_cmd(model_dir, use_spec=False), os.path.join(work_dir, f"vllm_{target}_nospec.log"), env)
        if srv is None:
            raise RuntimeError(f"vLLM failed to start for target={target}")
        try:
            run_cmd(build_generate_cmd(REPO, BENCH_DIR, target, pred_fp, workers=workers, difficulty=difficulty, limit=limit))
        finally:
            _stop_server(srv)
            if cleanup:
                shutil.rmtree(model_dir, ignore_errors=True)

        api.upload_file(path_or_fileobj=pred_fp, path_in_repo=remote_pred, repo_id=ASSETS_REPO, repo_type="dataset")
        if os.path.isfile(meta_fp):
            api.upload_file(path_or_fileobj=meta_fp, path_in_repo=remote_meta, repo_id=ASSETS_REPO, repo_type="dataset")
        pred_files[target] = pred_fp
        log(f"uploaded predictions for target={target}")

    # Stage 2: Independent strong rubric judge on ALL targets
    log(f"downloading independent rubric judge: {judge_model}")
    judge_dir = snapshot_download(judge_model, token=hf_token, max_workers=16)
    env = dict(os.environ, VLLM_LOGGING_LEVEL="INFO", HF_HUB_OFFLINE="1")
    jsrv = _start_and_wait(build_judge_vllm_cmd(judge_dir), os.path.join(work_dir, "vllm_judge.log"), env)
    if jsrv is None:
        raise RuntimeError(f"Judge vLLM failed to start for {judge_model}")

    graded_files: list[str] = []
    try:
        for target in targets:
            gr_fp = os.path.join(work_dir, f"{target}.graded.jsonl")
            remote_gr = f"{hf_prefix}/{target}.graded.jsonl"
            run_cmd(build_grade_cmd(REPO, BENCH_DIR, pred_files[target], gr_fp, workers=judge_workers))
            api.upload_file(path_or_fileobj=gr_fp, path_in_repo=remote_gr, repo_id=ASSETS_REPO, repo_type="dataset")
            graded_files.append(gr_fp)
            log(f"uploaded graded results for target={target}")
    finally:
        _stop_server(jsrv)

    # Stage 3: Consolidated compare & upload
    md_fp = os.path.join(work_dir, "SUMMARY.md")
    js_fp = os.path.join(work_dir, "summary.json")
    run_cmd([
        sys.executable, "-u", os.path.join(REPO, "scripts", "eval_realworld_coding.py"),
        "compare", "--runs", *graded_files, "--markdown-out", md_fp, "--json-out", js_fp,
    ])
    api.upload_file(path_or_fileobj=md_fp, path_in_repo=f"{hf_prefix}/SUMMARY.md", repo_id=ASSETS_REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=js_fp, path_in_repo=f"{hf_prefix}/summary.json", repo_id=ASSETS_REPO, repo_type="dataset")
    log("ALL 4-WAY REAL-WORLD CODING BENCHMARKS & RUBRIC GRADING COMPLETE!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

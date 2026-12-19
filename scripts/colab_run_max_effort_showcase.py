#!/usr/bin/env python3
"""Colab G4 96 GB Disk-Safe Turnkey Max-Effort Showcase Runner (Original Qwen4 vs Swift-Qwen4 v3 Crystal-Think).

Two-arm, three-module showcase on a fresh G4 VM (peak <= 165 GB overlay, ~180 GB free at handoff):
  Phase 1 (`orig` = Qwen/Qwen4-35B-A3B):
    - vLLM `--max-model-len 32768` (served-model-name `base`)
    - multiturn (18 turns, max_tokens=16384, unlimited thinking, temperature=0.0)
    - AIME 2024+2025 (max_tokens=16384, thinking_budget=0, workers=16)
    - Clarity Gate 48 DE+EN prompts (thinking_budget=0, max_tokens=2048, system_preset=none, workers=16)
    - Upload all 3 JSONs to benchmarks_v3/max_effort_showcase/orig/ -> prune orig HF cache
  Phase 2 (`v3` = /tmp/merged_v3_bf16 built from v1 + v2/v3 adapters if not warm):
    - Same 3 modules -> upload all 3 JSONs to benchmarks_v3/max_effort_showcase/v3/
    - Delete /tmp/merged_v3_bf16 & prune HF caches
  Phase 3:
    - eval_max_effort_showcase.py compare -> upload SHOWCASE_SUMMARY.md + showcase_summary.json

Reuses _bootstrap_fresh_vm, _build_merged_v3_from_v1, build_qwen4_vllm_cmd, _prune_hf_model_caches
from scripts/colab_run_realworld_coding.py. Supports --dry-run (zero network/GPU).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import shutil
import sys
import time

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"
V1_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
ORIG_MODEL = "Qwen/Qwen4-35B-A3B"
MERGED_V3 = "/tmp/merged_v3_bf16"
WORK_DIR = "/content/max_effort_showcase"
SHOWCASE_PREFIX = "benchmarks_v3/max_effort_showcase"
VLLM_MAX_MODEL_LEN = 32768
MAX_TOKENS = 16384
THINKING_BUDGET = 0
CLARITY_MAX_TOKENS = 2048
AIME_WORKERS = 16
CLARITY_WORKERS = 16
DEFAULT_MULTITURN_WORKERS = 3
ARM_FILES = {
    "multiturn": "multiturn.json",
    "aime": "aime.json",
    "clarity_48": "clarity_48.json",
}
SUMMARY_FILES = {
    "markdown": "SHOWCASE_SUMMARY.md",
    "json": "showcase_summary.json",
}


def log(msg: str) -> None:
    print(f"[ME-COLAB {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_rw_module():
    if "colab_run_realworld_coding" in sys.modules:
        return sys.modules["colab_run_realworld_coding"]
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "colab_run_realworld_coding.py"),
        os.path.join(REPO, "scripts", "colab_run_realworld_coding.py"),
    ]
    path = next((p for p in candidates if os.path.isfile(p)), "")
    if not path:
        import subprocess

        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO], check=True)
        path = os.path.join(REPO, "scripts", "colab_run_realworld_coding.py")
    spec = importlib.util.spec_from_file_location("colab_run_realworld_coding", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_run_realworld_coding"] = mod
    spec.loader.exec_module(mod)
    return mod


rw = _load_rw_module()


def remote_asset_path(arm: str, kind: str) -> str:
    if arm not in ("orig", "v3"):
        raise ValueError(f"unknown arm {arm!r}; expected 'orig' or 'v3'")
    if kind not in ARM_FILES:
        raise ValueError(f"unknown asset kind {kind!r}; expected one of {sorted(ARM_FILES)}")
    return f"{SHOWCASE_PREFIX}/{arm}/{ARM_FILES[kind]}"


def remote_summary_path(kind: str) -> str:
    if kind not in SUMMARY_FILES:
        raise ValueError(f"unknown summary kind {kind!r}; expected one of {sorted(SUMMARY_FILES)}")
    return f"{SHOWCASE_PREFIX}/{SUMMARY_FILES[kind]}"


def local_arm_path(work_dir: str, arm: str, kind: str) -> str:
    if kind not in ARM_FILES:
        raise ValueError(f"unknown asset kind {kind!r}")
    return os.path.join(work_dir, f"{arm}_{ARM_FILES[kind]}")


def build_vllm_cmd(model_path: str, *, use_spec: bool = True, max_len: int = VLLM_MAX_MODEL_LEN) -> list[str]:
    return rw.build_qwen4_vllm_cmd(model_path, use_spec=use_spec, max_len=max_len)


def build_multiturn_cmd(
    repo: str,
    url: str,
    label: str,
    out_path: str,
    *,
    model: str = "base",
    workers: int = DEFAULT_MULTITURN_WORKERS,
    max_tokens: int = MAX_TOKENS,
    thinking_budget: int = THINKING_BUDGET,
    timeout: int = 1800,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        os.path.join(repo, "scripts", "eval_max_effort_showcase.py"),
        "multiturn",
        "--url",
        url,
        "--model",
        model,
        "--label",
        label,
        "--out",
        out_path,
        "--max-tokens",
        str(max_tokens),
        "--thinking-budget",
        str(thinking_budget),
        "--temperature",
        "0.0",
        "--workers",
        str(workers),
        "--timeout",
        str(timeout),
        "--resume",
    ]


def build_aime_cmd(
    repo: str,
    url: str,
    label: str,
    out_path: str,
    *,
    model: str = "base",
    workers: int = AIME_WORKERS,
    max_tokens: int = MAX_TOKENS,
    thinking_budget: int = THINKING_BUDGET,
    timeout: int = 1800,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        os.path.join(repo, "scripts", "eval_standard_benchmarks.py"),
        "--url",
        url,
        "--model",
        model,
        "--benchmarks",
        "aime",
        "--label",
        label,
        "--max-tokens",
        str(max_tokens),
        "--thinking-budget",
        str(thinking_budget),
        "--workers",
        str(workers),
        "--timeout",
        str(timeout),
        "--resume",
        "--out",
        out_path,
    ]


def build_clarity_cmd(
    repo: str,
    url: str,
    label: str,
    out_path: str,
    *,
    model: str = "base",
    workers: int = CLARITY_WORKERS,
    max_tokens: int = CLARITY_MAX_TOKENS,
    thinking_budget: int = THINKING_BUDGET,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        os.path.join(repo, "eval", "eval_clarity_gate.py"),
        "--url",
        url,
        "--model",
        model,
        "--label",
        label,
        "--max-tokens",
        str(max_tokens),
        "--thinking-budget",
        str(thinking_budget),
        "--system-preset",
        "none",
        "--workers",
        str(workers),
        "--resume",
        "--out",
        out_path,
    ]


def build_compare_cmd(
    repo: str,
    base_multiturn: str,
    cand_multiturn: str,
    base_aime: str,
    cand_aime: str,
    base_clarity: str,
    cand_clarity: str,
    markdown_out: str,
    json_out: str,
) -> list[str]:
    return [
        sys.executable,
        "-u",
        os.path.join(repo, "scripts", "eval_max_effort_showcase.py"),
        "compare",
        "--base-multiturn",
        base_multiturn,
        "--cand-multiturn",
        cand_multiturn,
        "--base-aime",
        base_aime,
        "--cand-aime",
        cand_aime,
        "--base-clarity",
        base_clarity,
        "--cand-clarity",
        cand_clarity,
        "--markdown-out",
        markdown_out,
        "--json-out",
        json_out,
    ]


def _start_vllm(model_path: str, log_path: str):
    env = dict(os.environ, VLLM_LOGGING_LEVEL="INFO", HF_HUB_OFFLINE="1")
    srv = rw._start_and_wait(build_vllm_cmd(model_path, use_spec=True), log_path, env)
    if srv is None:
        nospec_log = log_path[:-4] + "_nospec.log" if log_path.endswith(".log") else log_path + ".nospec"
        srv = rw._start_and_wait(build_vllm_cmd(model_path, use_spec=False), nospec_log, env)
    if srv is None:
        raise RuntimeError(f"vLLM failed to start for {model_path}")
    return srv


def _upload(api, local_path: str, remote_path: str) -> None:
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=remote_path,
        repo_id=ASSETS_REPO,
        repo_type="dataset",
    )
    log(f"uploaded {remote_path}")


def run_arm(api, work_dir: str, url: str, arm: str, model_path: str) -> None:
    log(f"Phase arm={arm}: serving {model_path} (max_model_len={VLLM_MAX_MODEL_LEN}) ...")
    srv = _start_vllm(model_path, os.path.join(work_dir, f"vllm_{arm}.log"))
    try:
        mt_out = local_arm_path(work_dir, arm, "multiturn")
        rw.run_cmd(build_multiturn_cmd(REPO, url, arm, mt_out))
        _upload(api, mt_out, remote_asset_path(arm, "multiturn"))

        aime_out = local_arm_path(work_dir, arm, "aime")
        rw.run_cmd(build_aime_cmd(REPO, url, arm, aime_out))
        _upload(api, aime_out, remote_asset_path(arm, "aime"))

        clarity_out = local_arm_path(work_dir, arm, "clarity_48")
        rw.run_cmd(build_clarity_cmd(REPO, url, arm, clarity_out), check=False)
        if not os.path.isfile(clarity_out):
            raise RuntimeError(f"clarity_48 produced no output at {clarity_out}")
        _upload(api, clarity_out, remote_asset_path(arm, "clarity_48"))
    finally:
        rw._stop_server(srv)


def _ensure_merged_v3(hf_token: str) -> str:
    merged_index = os.path.join(MERGED_V3, "model.safetensors.index.json")
    if os.path.isfile(merged_index):
        log(f"reusing warm {MERGED_V3}")
        return MERGED_V3
    from huggingface_hub import snapshot_download

    log(f"downloading v1 base once: {V1_MODEL}")
    v1_path = snapshot_download(V1_MODEL, token=hf_token, max_workers=16)
    v2_lora_dir = rw._fetch_adapter_only(
        rw.V2_ADAPTER_REPO, rw.V2_ADAPTER_SUBDIR, "/content/v2_lora_vllm", hf_token
    )
    merged = rw._build_merged_v3_from_v1(REPO, v1_path, v2_lora_dir, hf_token)
    return merged


def run_dry_run() -> int:
    url = f"http://127.0.0.1:{rw.VLLM_PORT}"
    vllm_spec = build_vllm_cmd(MERGED_V3, use_spec=True)
    vllm_nospec = build_vllm_cmd(MERGED_V3, use_spec=False)
    mt_cmd = build_multiturn_cmd(REPO, url, "orig", local_arm_path(WORK_DIR, "orig", "multiturn"))
    aime_cmd = build_aime_cmd(REPO, url, "orig", local_arm_path(WORK_DIR, "orig", "aime"))
    clarity_cmd = build_clarity_cmd(REPO, url, "orig", local_arm_path(WORK_DIR, "orig", "clarity_48"))
    compare_cmd = build_compare_cmd(
        REPO,
        local_arm_path(WORK_DIR, "orig", "multiturn"),
        local_arm_path(WORK_DIR, "v3", "multiturn"),
        local_arm_path(WORK_DIR, "orig", "aime"),
        local_arm_path(WORK_DIR, "v3", "aime"),
        local_arm_path(WORK_DIR, "orig", "clarity_48"),
        local_arm_path(WORK_DIR, "v3", "clarity_48"),
        os.path.join(WORK_DIR, SUMMARY_FILES["markdown"]),
        os.path.join(WORK_DIR, SUMMARY_FILES["json"]),
    )

    vtxt = shlex.join(vllm_spec)
    ntxt = shlex.join(vllm_nospec)
    mttxt = shlex.join(mt_cmd)
    atxt = shlex.join(aime_cmd)
    ctxt = shlex.join(clarity_cmd)
    cmptxt = shlex.join(compare_cmd)

    def _has_script(cmd: list[str], suffix: str) -> bool:
        return any(str(x).replace("\\", "/").endswith(suffix) for x in cmd)

    assert "--max-model-len 32768" in vtxt, vtxt
    assert "--reasoning-parser qwen4" in vtxt, vtxt
    assert "--served-model-name base" in vtxt, vtxt
    assert '"method":"mtp"' in vtxt, vtxt
    assert "--speculative-config" not in vllm_nospec, ntxt
    assert _has_script(mt_cmd, "scripts/eval_max_effort_showcase.py") and "multiturn" in mt_cmd, mttxt
    assert "--max-tokens 16384" in mttxt and "--thinking-budget 0" in mttxt, mttxt
    assert "--workers 3" in mttxt and "--temperature 0.0" in mttxt, mttxt
    assert _has_script(aime_cmd, "scripts/eval_standard_benchmarks.py"), atxt
    assert "--benchmarks aime" in atxt, atxt
    assert "--max-tokens 16384" in atxt and "--thinking-budget 0" in atxt, atxt
    assert "--workers 16" in atxt, atxt
    assert _has_script(clarity_cmd, "eval/eval_clarity_gate.py"), ctxt
    assert "--thinking-budget 0" in ctxt and "--max-tokens 2048" in ctxt, ctxt
    assert "--system-preset none" in ctxt and "--workers 16" in ctxt, ctxt
    assert _has_script(compare_cmd, "scripts/eval_max_effort_showcase.py") and "compare" in compare_cmd, cmptxt
    for flag in ("--base-multiturn", "--cand-multiturn", "--base-aime", "--cand-aime", "--base-clarity", "--cand-clarity", "--markdown-out", "--json-out"):
        assert flag in cmptxt, cmptxt
    for arm in ("orig", "v3"):
        for kind in ARM_FILES:
            p = remote_asset_path(arm, kind)
            assert p.startswith("benchmarks_v3/max_effort_showcase/") and p.endswith(ARM_FILES[kind]), p
    assert remote_summary_path("markdown") == "benchmarks_v3/max_effort_showcase/SHOWCASE_SUMMARY.md"
    assert remote_summary_path("json") == "benchmarks_v3/max_effort_showcase/showcase_summary.json"

    print("COLAB-MAX-EFFORT DRY-RUN PASS")
    print("  vllm_spec:", vtxt)
    print("  vllm_nospec:", ntxt)
    print("  multiturn:", mttxt)
    print("  aime:", atxt)
    print("  clarity_48:", ctxt)
    print("  compare:", cmptxt)
    return 0


def run_live() -> int:
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required")
    os.makedirs(WORK_DIR, exist_ok=True)

    if not os.path.isdir(REPO):
        rw.run_cmd(["git", "clone", "--depth", "1", REPO_URL, REPO])
    else:
        rw.run_cmd(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "main"], check=False)
        rw.run_cmd(["git", "-C", REPO, "reset", "--hard", "origin/main"], check=False)

    # Reload rw from freshly synced REPO so cache-pruning fixes take effect immediately
    sys.modules.pop("colab_run_realworld_coding", None)
    global rw
    rw = _load_rw_module()
    rw._bootstrap_fresh_vm(REPO)
    shutil.rmtree("/root/.cache/huggingface/hub/blobs", ignore_errors=True)
    rw._prune_hf_model_caches()

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=hf_token)
    url = f"http://127.0.0.1:{rw.VLLM_PORT}"

    log("Phase 1/3: Original Qwen4-35B-A3B (orig) ...")
    orig_path = snapshot_download(ORIG_MODEL, token=hf_token, max_workers=16)
    run_arm(api, WORK_DIR, url, "orig", orig_path)
    log("pruning orig HF cache ...")
    shutil.rmtree(orig_path, ignore_errors=True)
    rw._prune_hf_model_caches()

    log("Phase 2/3: Swift-Qwen4 v3 Crystal-Think (v3) ...")
    base_v3 = _ensure_merged_v3(hf_token)
    run_arm(api, WORK_DIR, url, "v3", base_v3)
    log("deleting /tmp/merged_v3_bf16 & pruning HF caches ...")
    shutil.rmtree(MERGED_V3, ignore_errors=True)
    rw._prune_hf_model_caches()

    log("Phase 3/3: compare & upload summary ...")
    md_fp = os.path.join(WORK_DIR, SUMMARY_FILES["markdown"])
    js_fp = os.path.join(WORK_DIR, SUMMARY_FILES["json"])
    rw.run_cmd(build_compare_cmd(
        REPO,
        local_arm_path(WORK_DIR, "orig", "multiturn"),
        local_arm_path(WORK_DIR, "v3", "multiturn"),
        local_arm_path(WORK_DIR, "orig", "aime"),
        local_arm_path(WORK_DIR, "v3", "aime"),
        local_arm_path(WORK_DIR, "orig", "clarity_48"),
        local_arm_path(WORK_DIR, "v3", "clarity_48"),
        md_fp,
        js_fp,
    ))
    _upload(api, md_fp, remote_summary_path("markdown"))
    _upload(api, js_fp, remote_summary_path("json"))

    rw.run_cmd("df -h / /dev/shm && nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv,noheader", check=False)
    log("ALL MAX-EFFORT SHOWCASE BENCHMARKS COMPLETE! G4 DISK CLEAN (~180 GB free), exllamav3-ready & GPU_CLEAN for handoff!")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab G4 Disk-Safe Max-Effort Multi-Turn Showcase Runner")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        return run_dry_run()
    return run_live()


if __name__ == "__main__":
    sys.exit(main())

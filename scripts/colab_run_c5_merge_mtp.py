#!/usr/bin/env python3
"""C5: BF16 LoRA merge + MTP drift gate + conditional Stage-1 Soft-MTP distillation.

Runs DETACHED via scripts/colab_job_driver.sh (plain stdout logging, no interactivity).
Env (forward with JOBENV_<NAME>=... to the driver):
  HF_TOKEN              required
  C5_ADAPTER_REPO       required, e.g. hdbenni/swift-qwen4-tier2-opsdc-private
  C5_ADAPTER_SUBDIR     optional adapter subfolder inside C5_ADAPTER_REPO
  C5_MERGED_DIR         default /tmp/merged_bf16_c5
  C5_RUN_MTP_CHECK      default 1 (run eval/check_mtp_drift_bf16.py on 200 traces)
  C5_FORCE_MTP_DISTILL  default 0 (1 = force distill_mtp_head.py --stage 1 --loss-mode soft_mtp)
  C5_UPLOAD_REPO        optional HF repo (or repo:subdir) to upload the merged BF16 dir
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
ASSETS = "hdbenni/qwen4-exl3-lab-assets"
BASE_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"


def log(msg: str) -> None:
    print(f"[C5] {msg}", flush=True)


def run(cmd: str, check: bool = True) -> int:
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def sync_repo(repo_dir: str = REPO, repo_url: str = REPO_URL) -> None:
    if not os.path.isdir(repo_dir):
        run(f"git clone --depth 1 {shlex.quote(repo_url)} {shlex.quote(repo_dir)}")
    else:
        run(
            f"git -C {shlex.quote(repo_dir)} fetch --depth 1 origin main && "
            f"git -C {shlex.quote(repo_dir)} reset --hard origin/main"
        )
    run(f"git -C {shlex.quote(repo_dir)} log --oneline -1")


def verify_merged_checkpoint(merged_dir: str) -> dict:
    """Verify model.safetensors.index.json exists, is valid JSON, and every shard exists."""
    idx_path = os.path.join(merged_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        raise FileNotFoundError(f"missing {idx_path}")
    with open(idx_path, encoding="utf-8") as f:
        idx = json.load(f)
    wm = idx.get("weight_map") or {}
    if not wm:
        raise RuntimeError(f"empty weight_map in {idx_path}")
    shards = sorted(set(wm.values()))
    missing = [s for s in shards if not os.path.exists(os.path.join(merged_dir, s))]
    if missing:
        raise FileNotFoundError(f"missing merged shards in {merged_dir}: {missing[:5]}")
    log(f"verified {idx_path}: {len(wm)} tensors across {len(shards)} shards")
    return idx


def _strip_model_prefix(key: str) -> str:
    for pref in ("model.language_model.", "model."):
        if key.startswith(pref):
            return key[len(pref):]
    return key


def apply_mtp_distill_to_merged(merged_dir: str, distill_file: str) -> int:
    """Patch distilled MTP weights into merged_dir shards (unlinking links so cache is untouched)."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    if not os.path.isfile(distill_file):
        raise FileNotFoundError(f"missing distilled MTP file: {distill_file}")
    distilled = load_file(distill_file)
    by_stripped = {_strip_model_prefix(k): v for k, v in distilled.items()}

    idx_path = os.path.join(merged_dir, "model.safetensors.index.json")
    with open(idx_path, encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    shard_hits: dict[str, dict[str, object]] = {}
    for k, shard in wm.items():
        if k in distilled:
            shard_hits.setdefault(shard, {})[k] = distilled[k]
        else:
            ks = _strip_model_prefix(k)
            if ks in by_stripped:
                shard_hits.setdefault(shard, {})[k] = by_stripped[ks]

    patched = 0
    for shard, replacements in sorted(shard_hits.items()):
        shard_path = os.path.join(merged_dir, shard)
        out_tensors = {}
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in replacements:
                    out_tensors[k] = replacements[k].to(dtype=t.dtype, device="cpu").contiguous()
                    patched += 1
                else:
                    out_tensors[k] = t
        # Unlink any hardlink/symlink before rewriting so the base HF cache is never mutated.
        if os.path.lexists(shard_path):
            os.unlink(shard_path)
        save_file(out_tensors, shard_path, metadata={"format": "pt"})
        log(f"patched {len(replacements)} distilled MTP tensors into {shard}")

    if patched == 0:
        raise RuntimeError(f"no MTP tensor keys from {distill_file} matched {idx_path}")
    return patched


def resolve_traces_jsonl(repo_dir: str, tok: str) -> str:
    local_traces = os.path.join(repo_dir, "training", "tier1_v2_safe_mix.jsonl")
    if os.path.isfile(local_traces):
        return local_traces
    from huggingface_hub import hf_hub_download

    log("tier1_v2_safe_mix.jsonl not found locally -> downloading from assets dataset")
    return hf_hub_download(ASSETS, "tier1_v2_safe_mix.jsonl", repo_type="dataset", token=tok)


def main() -> None:
    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or sys.exit("HF_TOKEN required")

    adapter_repo = os.environ.get("C5_ADAPTER_REPO", "").strip()
    if not adapter_repo:
        raise RuntimeError("C5_ADAPTER_REPO required (e.g. hdbenni/swift-qwen4-tier2-opsdc-private)")
    adapter_subdir = os.environ.get("C5_ADAPTER_SUBDIR", "").strip("/")
    merged_dir = os.environ.get("C5_MERGED_DIR", "/tmp/merged_bf16_c5").strip()
    run_mtp_check = os.environ.get("C5_RUN_MTP_CHECK", "1").strip() == "1"
    force_mtp_distill = os.environ.get("C5_FORCE_MTP_DISTILL", "0").strip() == "1"
    upload_spec = os.environ.get("C5_UPLOAD_REPO", "").strip()

    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -g && df -h / /tmp")
    log(
        f"adapter={adapter_repo}/{adapter_subdir or '<root>'} merged_dir={merged_dir} | "
        f"mtp_check={run_mtp_check} force_distill={force_mtp_distill} upload={upload_spec or '<none>'}"
    )
    run(
        "pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate "
        "huggingface_hub safetensors sentencepiece tiktoken"
    )
    sync_repo(REPO, REPO_URL)

    from huggingface_hub import HfApi, snapshot_download

    allow = [f"{adapter_subdir}/*"] if adapter_subdir else None
    ad_root = snapshot_download(repo_id=adapter_repo, allow_patterns=allow, token=tok)
    lora_dir = os.path.join(ad_root, adapter_subdir) if adapter_subdir else ad_root
    if not os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
        raise FileNotFoundError(
            f"missing adapter_config.json under {lora_dir} (repo={adapter_repo}, subdir={adapter_subdir})"
        )
    log(f"adapter -> {lora_dir}")

    base_dir = snapshot_download(repo_id=BASE_MODEL, token=tok, max_workers=16)
    log(f"base snapshot -> {base_dir}")

    merge_cmd = (
        f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'training', 'merge_lora_to_bf16.py'))} "
        f"--base-dir {shlex.quote(base_dir)} --lora-dir {shlex.quote(lora_dir)} "
        f"--out-dir {shlex.quote(merged_dir)}"
    )
    run(merge_cmd)
    verify_merged_checkpoint(merged_dir)

    drift_failed = False
    traces_path = None
    if run_mtp_check:
        traces_path = resolve_traces_jsonl(REPO, tok)
        drift_report = os.path.join(merged_dir, "mtp_drift_report.json")
        base_cache = "/tmp/mtp_base_top1_c5.pt"
        drift_cmd = (
            f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'eval', 'check_mtp_drift_bf16.py'))} "
            f"--base-model {shlex.quote(base_dir)} --merged-model {shlex.quote(merged_dir)} "
            f"--traces-jsonl {shlex.quote(traces_path)} --num-traces 200 "
            f"--base-top1-cache {shlex.quote(base_cache)} --out {shlex.quote(drift_report)}"
        )
        rc = run(drift_cmd, check=False)
        if rc not in (0, 1) or not os.path.isfile(drift_report):
            raise RuntimeError(f"check_mtp_drift_bf16.py failed unexpectedly (rc={rc})")
        with open(drift_report, encoding="utf-8") as f:
            rep = json.load(f)
        print("C5_MTP_DRIFT " + json.dumps(rep), flush=True)
        drift_failed = bool(rep.get("triggered", rc != 0))

    if drift_failed or force_mtp_distill:
        if traces_path is None:
            traces_path = resolve_traces_jsonl(REPO, tok)
        distill_out = "/tmp/mtp_distilled_c5"
        cache_dir = "/tmp/mtp_teacher_cache_c5"
        log(f"running Stage-1 Soft-MTP distillation (drift_failed={drift_failed}, forced={force_mtp_distill})")
        distill_cmd = (
            f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'training', 'distill_mtp_head.py'))} "
            f"--stage 1 --loss-mode soft_mtp "
            f"--teacher-model {shlex.quote(merged_dir)} --student-model {shlex.quote(merged_dir)} "
            f"--traces-jsonl {shlex.quote(traces_path)} --num-traces 200 "
            f"--cache-dir {shlex.quote(cache_dir)} --out-dir {shlex.quote(distill_out)}"
        )
        run(distill_cmd)
        apply_mtp_distill_to_merged(merged_dir, os.path.join(distill_out, "mtp_distilled.safetensors"))
        verify_merged_checkpoint(merged_dir)

    if upload_spec:
        up_repo, _, up_sub = upload_spec.partition(":")
        up_repo = up_repo.strip()
        up_sub = up_sub.strip("/")
        api = HfApi(token=tok)
        api.create_repo(up_repo, exist_ok=True, private=True)
        api.upload_folder(
            folder_path=merged_dir,
            repo_id=up_repo,
            path_in_repo=up_sub or None,
            commit_message=f"C5 merged BF16 ({adapter_repo}/{adapter_subdir})",
        )
        loc = f"{up_repo}/tree/main/{up_sub}" if up_sub else up_repo
        log(f"uploaded -> https://huggingface.co/{loc}")

    log(f"C5_COMPLETE merged_dir={merged_dir} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

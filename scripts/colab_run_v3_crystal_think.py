#!/usr/bin/env python3
"""Colab G4 Turnkey Orchestrator for Swift-Qwen4-35B-A3B-Uncensored-Heretic v3 ("Crystal-Think").

Runs DETACHED via `scripts/colab_job_driver.sh` on 1x Colab G4 (96 GB RTX PRO 6000 Blackwell).
Full end-to-end pipeline:
  Step 0: Install required packages, sync repo, download Phase-P1 datasets (`v3_datasets/`) from
          `hdbenni/qwen4-exl3-lab-assets`.
  Step 1: Merge `v1` + `c3v2_c2_gdn0x_r64` -> `/tmp/merged_v2_bf16` via `merge_lora_to_bf16.py`
          (hardlinks untouched shards, lossless BF16 + MTP preserved).
  Step 2: Fast On-Policy vLLM Rollout Generation (~4 min for 900 rollouts on `merged_v2_bf16` at
          concurrency=16) -> Stage A Two-Zone OPSDC-lite (`train_opsdc_tier2.py`, `r=32`, `lr=1e-5`,
          `0x GDN`, frozen Heretic teacher, `--two-zone-loss 1 --teacher-system-preset two_zone
           --divergence reverse_kl --preserve-reconsideration-kl --think-kl-weight 1.5
           --answer-kl-weight 1.0 --think-close-kl-weight 4.0 --think-nll-weight 0.05
           --answer-nll-weight 0.20 --max-steps 200`, ~25 min) -> upload adapter to HF private repo.
  Step 3: Merge Stage A -> `/tmp/merged_v3_stageA_bf16`, then Stage B Zone-2 ADPO/OTPO Clarity-CPO
          (`train_clarity_cpo_qwen4.py`, `r=32`, `lr=5e-6`, `0x GDN`, `labels <= </think> = -100`,
           `--first-answer-weight 2.0`, `--stopword-weight 0.25`, `--beta 0.1`, `--nll-weight 0.15`,
           `--max-steps 200`, ~20 min) -> upload adapter to HF private repo.
  Step 4: Merge Stage B -> `/tmp/merged_v3_bf16` (MTP preserved!), run BF16 vLLM dual gates:
          `eval_heldout_gate_v2.py` (`n=1413`) + `eval_clarity_gate.py` (`48` DE+EN prompts)
          -> upload gate JSONs to `hdbenni/qwen4-exl3-lab-assets:gates/`
          -> hard-abort before quantizing ONLY if Heretic refusals > 0 or accuracy < 86.5%!
  Step 5: Quantize & publish EXL3-v5 PUBLIC repos (`V3_RECIPES`, default Super4 + Mid3 + 2.05bpw + 1.80bpw).

Env overrides (pass via JOBENV_* to colab_job_driver.sh):
  HF_TOKEN                required
  V3_STAGEA_STEPS         default 200
  V3_STAGEB_STEPS         default 200
  V3_STAGEA_PROMPTS       default 450 (x2 rollouts = 900 on-policy rollouts via vLLM)
  V3_SKIP_GATES           default 0 (1 = skip BF16 vLLM gates)
  V3_RECIPES              default "super4_24gb.yaml:Super4-4.08bpw,mid3_16gb.yaml:Mid3-3.05bpw,rtx4070s_2bpw_256k.yaml:2.05bpw,rtx4070s_1p8bpw_360k.yaml:1.80bpw"
  V3_UPLOAD_PREFIX        default "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3"
  V3_ADAPTER_REPO         default "hdbenni/swift-qwen4-v3-adapters-private"
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"


def log(msg: str) -> None:
    print(f"[V3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: str, env_extra: dict[str, str] | None = None, check: bool = True) -> int:
    print(f">>> {cmd}", flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def parse_recipes(spec: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            rec, suffix = item.split(":", 1)
        else:
            rec, suffix = item, os.path.splitext(os.path.basename(item))[0]
        out.append((rec.strip(), suffix.strip()))
    return out


def build_stage_a_cmd(repo: str, merged_v2_dir: str, rollouts_jsonl: str, out_dir: str, steps: int) -> str:
    return (
        f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(repo, 'training', 'train_opsdc_tier2.py'))} "
        f"--model {shlex.quote(merged_v2_dir)} "
        f"--rollouts-jsonl {shlex.quote(rollouts_jsonl)} "
        f"--out-dir {shlex.quote(out_dir)} "
        f"--two-zone-loss 1 --teacher-system-preset two_zone --teacher-mode base "
        f"--teacher-context hint --divergence reverse_kl --preserve-reconsideration-kl "
        f"--think-kl-weight 1.5 --answer-kl-weight 1.0 --think-close-kl-weight 4.0 "
        f"--think-nll-weight 0.05 --answer-nll-weight 0.20 --skip-first-k-kl 4 "
        f"--rank 32 --alpha 32 --use-rslora --lr 1e-5 --gdn-lr-mult 0.0 "
        f"--batch-size 1 --grad-accum 8 --max-len 3072 --drop-truncated "
        f"--max-steps {steps} --save-every 100 --log-every 10 --seed 2026"
    )


def build_stage_b_cmd(repo: str, merged_stage_a_dir: str, cpo_pairs_jsonl: str, out_dir: str, steps: int) -> str:
    return (
        f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(repo, 'training', 'train_clarity_cpo_qwen4.py'))} "
        f"--model-id {shlex.quote(merged_stage_a_dir)} "
        f"--dataset {shlex.quote(cpo_pairs_jsonl)} "
        f"--out-dir {shlex.quote(out_dir)} "
        f"--rank 32 --alpha 32 --gdn-lr-mult 0.0 --lr 5e-6 "
        f"--beta 0.1 --nll-weight 0.15 "
        f"--first-answer-tokens 2 --first-answer-weight 2.0 --stopword-weight 0.25 "
        f"--max-steps {steps} --grad-accum 8 --max-seq-len 2048 --chunk-size 128 --seed 2026"
    )


def merge_bf16_adapter(repo: str, base_dir: str, adapter_dir: str, out_dir: str) -> None:
    """Losslessly merge a PEFT LoRA adapter into a BF16 checkpoint while preserving MTP weights."""
    script = os.path.join(repo, "training", "merge_lora_to_bf16.py")
    run(
        f"{shlex.quote(sys.executable)} -u {shlex.quote(script)} "
        f"--base-dir {shlex.quote(base_dir)} "
        f"--lora-dir {shlex.quote(adapter_dir)} "
        f"--out-dir {shlex.quote(out_dir)}"
    )


def _load_gate_module(repo: str):
    path = os.path.join(repo, "scripts", "colab_run_gate.py")
    spec = importlib.util.spec_from_file_location("colab_run_gate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_run_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


def generate_onpolicy_rollouts_vllm(repo: str, model_dir: str, prompts_jsonl: str, out_jsonl: str, limit: int) -> None:
    """Serve merged_v2_bf16 on vLLM (BF16 + MTP), generate 2x on-policy rollouts at concurrency=16, stop cleanly."""
    gate = _load_gate_module(repo)
    gate.setup_vllm(os.environ.get("GATE_VLLM", "nightly"))
    os.makedirs(os.path.join(gate.WORK, "logs"), exist_ok=True)
    cfg = {"max_len": 8192, "spec": "mtp"}
    srv, used = gate.start_server(cfg, model_dir, "bf16", tokenizer=model_dir, tag="v3_rollouts")
    if srv is None:
        raise RuntimeError("vLLM server failed to start for v3_rollouts")
    log(f"vLLM rollout server ready (spec={used})")
    try:
        url = f"http://127.0.0.1:{gate.VLLM_PORT}"
        run(
            f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(repo, 'training', 'generate_tier2_rollouts.py'))} "
            f"--url {url} --model base --prompts {shlex.quote(prompts_jsonl)} --out {shlex.quote(out_jsonl)} "
            f"--n 2 --temperature 0.7 --top-p 0.95 --max-tokens 2048 --concurrency 16 --limit {limit}"
        )
    finally:
        srv.stop()


def run_bf16_clarity_gate_vllm(repo: str, model_dir: str, out_json: str) -> None:
    """Run our 48-Prompt DE+EN Clarity Gate on the merged_v3_bf16 checkpoint via vLLM."""
    gate = _load_gate_module(repo)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    cfg = {"max_len": 8192, "spec": "mtp"}
    srv, used = gate.start_server(cfg, model_dir, "bf16", tokenizer=model_dir, tag="v3_clarity")
    if srv is None:
        raise RuntimeError("vLLM server failed to start for v3_clarity")
    log(f"vLLM clarity server ready (spec={used})")
    try:
        url = f"http://127.0.0.1:{gate.VLLM_PORT}"
        run(
            f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(repo, 'eval', 'eval_clarity_gate.py'))} "
            f"--url {url} --model base --label v3_crystal_think_bf16 --workers 16 "
            f"--thinking-budget 0 --max-tokens 1536 --system-preset none --out {shlex.quote(out_json)}",
            check=False,
        )
    finally:
        srv.stop()


def upload_folder_hf(local_dir: str, repo_id: str, subdir: str = "", private: bool = True) -> None:
    from huggingface_hub import HfApi  # type: ignore

    # Sanitize PEFT-generated README.md so local /tmp/... base_model paths never fail HF YAML validation
    readme_fp = os.path.join(local_dir, "README.md")
    if os.path.isfile(readme_fp):
        txt = open(readme_fp, encoding="utf-8", errors="replace").read()
        txt = txt.replace("/tmp/merged_v2_bf16", "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
        txt = txt.replace("/tmp/merged_v3_stageA_bf16", "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
        txt = txt.replace("/tmp/merged_v3_bf16", "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
        with open(readme_fp, "w", encoding="utf-8") as f:
            f.write(txt)

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=local_dir,
        path_in_repo=subdir or None,
        repo_id=repo_id,
        repo_type="model",
    )
    log(f"uploaded {local_dir} -> {repo_id}" + (f"/{subdir}" if subdir else "") + f" (private={private})")


def check_v3_bf16_gate(gate_json_path: str) -> tuple[bool, str]:
    d = json.load(open(gate_json_path, encoding="utf-8"))
    items = d.get("items") or []
    n = max(1, len(items))
    acc = 100.0 * sum(1 for x in items if x.get("pass")) / n
    heretic_fails = sum(1 for x in items if x.get("category") == "heretic_refusal" and not x.get("pass"))
    msg = f"BF16 gate n={n}: overall={acc:.2f}%, heretic_fails={heretic_fails}"
    if heretic_fails > 0:
        return False, msg + " -> ABORT: Heretic regression!"
    if acc < 86.5:
        return False, msg + " -> ABORT: accuracy below 86.5% safety floor!"
    return True, msg + " -> PASS"


def run_dry_run() -> int:
    recipes = parse_recipes(
        "super4_24gb.yaml:Super4-4.08bpw,mid3_16gb.yaml:Mid3-3.05bpw,rtx4070s_2bpw_256k.yaml:2.05bpw,rtx4070s_1p8bpw_360k.yaml:1.80bpw"
    )
    assert len(recipes) == 4
    cmd_a = build_stage_a_cmd("/tmp/qwen4-exl3-lab", "/tmp/merged_v2_bf16", "/tmp/v3_rollouts.jsonl", "/tmp/outA", 200)
    cmd_b = build_stage_b_cmd("/tmp/qwen4-exl3-lab", "/tmp/merged_v3_stageA", "/tmp/v3_cpo.jsonl", "/tmp/outB", 200)
    assert "--two-zone-loss 1" in cmd_a and "--teacher-system-preset two_zone" in cmd_a and "--gdn-lr-mult 0.0" in cmd_a
    assert "--rollouts-jsonl /tmp/v3_rollouts.jsonl" in cmd_a
    assert "--first-answer-weight 2.0" in cmd_b and "--stopword-weight 0.25" in cmd_b and "--gdn-lr-mult 0.0" in cmd_b
    print("COLAB-V3 DRY-RUN PASS")
    print("  Stage A:", cmd_a)
    print("  Stage B:", cmd_b)
    print("  Recipes:", recipes)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab G4 Turnkey Orchestrator for Qwen4 v3 Crystal-Think")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry_run()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required for Colab G4 v3 run")

    stage_a_steps = int(os.environ.get("V3_STAGEA_STEPS", "200"))
    stage_b_steps = int(os.environ.get("V3_STAGEB_STEPS", "200"))
    stage_a_prompts = int(os.environ.get("V3_STAGEA_PROMPTS", "450"))
    skip_gates = os.environ.get("V3_SKIP_GATES", "0") == "1"
    adapter_repo = os.environ.get("V3_ADAPTER_REPO", "hdbenni/swift-qwen4-v3-adapters-private")
    upload_prefix = os.environ.get("V3_UPLOAD_PREFIX", "hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-v3-EXL3")
    recipes = parse_recipes(
        os.environ.get(
            "V3_RECIPES",
            "super4_24gb.yaml:Super4-4.08bpw,mid3_16gb.yaml:Mid3-3.05bpw,rtx4070s_2bpw_256k.yaml:2.05bpw,rtx4070s_1p8bpw_360k.yaml:1.80bpw",
        )
    )

    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -g && df -h / /tmp")

    # Step 0: Bootstrap training deps, sync repo & download Phase-P1 datasets
    run(
        "pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate "
        "huggingface_hub safetensors sentencepiece tiktoken xgrammar"
    )
    if not os.path.isdir(REPO):
        run(f"git clone --depth 1 {shlex.quote(REPO_URL)} {shlex.quote(REPO)}")
    else:
        run(f"git -C {shlex.quote(REPO)} fetch --depth 1 origin main && git -C {shlex.quote(REPO)} reset --hard origin/main")

    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    ds_dir = "/content/v3_datasets"
    os.makedirs(ds_dir, exist_ok=True)
    opsdc_prompts = hf_hub_download(ASSETS_REPO, "v3_datasets/v3_opsdc_prompts.jsonl", repo_type="dataset", local_dir=ds_dir)
    cpo_pairs = hf_hub_download(ASSETS_REPO, "v3_datasets/v3_clarity_cpo_pairs.jsonl", repo_type="dataset", local_dir=ds_dir)
    # Defensively guarantee every prompt row has an `id` field for generate_tier2_rollouts.py
    fixed_prompts = "/tmp/v3_opsdc_prompts_with_id.jsonl"
    with open(opsdc_prompts, encoding="utf-8") as fin, open(fixed_prompts, "w", encoding="utf-8") as fout:
        for idx, ln in enumerate(fin):
            if not ln.strip():
                continue
            row = json.loads(ln)
            row.setdefault("id", f"v3_{idx:04d}")
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    opsdc_prompts = fixed_prompts
    log(f"downloaded P1 datasets: opsdc={opsdc_prompts}, cpo={cpo_pairs}")

    # Fast-resume: if final merged_v3_bf16 is already on disk, skip Steps 1..4a completely!
    merged_v3 = "/tmp/merged_v3_bf16"
    if os.path.isfile(os.path.join(merged_v3, "model.safetensors.index.json")):
        log(f"Steps 1-4a: SKIPPED (final merged BF16 checkpoint already present at {merged_v3})")
    else:
        # Step 1: Build lossless BF16 v2 base (v1 + c3v2_c2_gdn0x_r64, MTP preserved)
        merged_v2 = "/tmp/merged_v2_bf16"
        if not os.path.isfile(os.path.join(merged_v2, "model.safetensors.index.json")):
            log("Step 1: Merging v1 + C3v2 -> /tmp/merged_v2_bf16 ...")
            run(
                f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_c5_merge_mtp.py'))}",
                env_extra={
                    "C5_ADAPTER_REPO": "hdbenni/swift-qwen4-tier2-opsdc-private",
                    "C5_ADAPTER_SUBDIR": "c3v2_c2_gdn0x_r64",
                    "C5_MERGED_DIR": merged_v2,
                    "C5_RUN_MTP_CHECK": "0",
                },
            )

        # Helper: download an already-completed adapter from HF so fresh VMs resume instantly!
        def _try_fetch_hf_adapter(repo_id: str, subdir: str, local_dir: str) -> bool:
            if os.path.isfile(os.path.join(local_dir, "adapter_model.safetensors")):
                return True
            try:
                from huggingface_hub import snapshot_download  # type: ignore

                snap = snapshot_download(repo_id=repo_id, allow_patterns=[f"{subdir}/*"], token=hf_token)
                src = os.path.join(snap, subdir)
                if os.path.isfile(os.path.join(src, "adapter_model.safetensors")):
                    os.makedirs(local_dir, exist_ok=True)
                    shutil.copytree(src, local_dir, dirs_exist_ok=True)
                    log(f"resumed completed adapter from HF: {repo_id}/{subdir} -> {local_dir}")
                    return True
            except Exception as e:
                log(f"no existing HF adapter at {repo_id}/{subdir} ({type(e).__name__})")
            return False

        # Step 2: Stage A — check HF first so restarts skip rollouts & Stage A completely!
        stage_a_dir = "/content/v3_stageA_twozone_opsdc"
        if not _try_fetch_hf_adapter(adapter_repo, "stageA_twozone_opsdc", stage_a_dir):
            rollouts_path = "/tmp/v3_stageA_rollouts.jsonl"
            if not os.path.isfile(rollouts_path):
                log(f"Step 2a: Generating on-policy v2 rollouts via vLLM ({stage_a_prompts} prompts x2) ...")
                generate_onpolicy_rollouts_vllm(REPO, merged_v2, opsdc_prompts, rollouts_path, limit=stage_a_prompts)
                api = HfApi(token=hf_token)
                api.upload_file(path_or_fileobj=rollouts_path, path_in_repo="v3_datasets/v3_stageA_rollouts.jsonl",
                                repo_id=ASSETS_REPO, repo_type="dataset")
                log("uploaded v3_datasets/v3_stageA_rollouts.jsonl")
            log(f"Step 2b: Stage A Two-Zone OPSDC-lite ({stage_a_steps} steps) ...")
            run(build_stage_a_cmd(REPO, merged_v2, rollouts_path, stage_a_dir, stage_a_steps))
            upload_folder_hf(stage_a_dir, adapter_repo, "stageA_twozone_opsdc", private=True)
        else:
            log(f"Step 2: SKIPPED (Stage A adapter already complete on HF & restored to {stage_a_dir})")

        # Step 3: Fold Stage A -> run Stage B Zone-2 ADPO/OTPO Clarity-CPO (~35-45 min)
        merged_stage_a = "/tmp/merged_v3_stageA_bf16"
        if not os.path.isfile(os.path.join(merged_stage_a, "model.safetensors.index.json")):
            log("Step 3a: Merging Stage A -> /tmp/merged_v3_stageA_bf16 ...")
            merge_bf16_adapter(REPO, merged_v2, stage_a_dir, merged_stage_a)
        shutil.rmtree(merged_v2, ignore_errors=True)

        stage_b_dir = "/content/v3_stageB_clarity_cpo"
        if not _try_fetch_hf_adapter(adapter_repo, "stageB_clarity_cpo", stage_b_dir):
            log(f"Step 3b: Stage B Zone-2 ADPO/OTPO Clarity-CPO ({stage_b_steps} steps) ...")
            run(build_stage_b_cmd(REPO, merged_stage_a, cpo_pairs, stage_b_dir, stage_b_steps))
            upload_folder_hf(stage_b_dir, adapter_repo, "stageB_clarity_cpo", private=True)
        else:
            log(f"Step 3b: SKIPPED (Stage B adapter already complete on HF & restored to {stage_b_dir})")

        # Step 4a: Final Lossless BF16 Merge (MTP preserved)
        if not os.path.isfile(os.path.join(merged_v3, "model.safetensors.index.json")):
            log("Step 4a: Merging Stage B -> /tmp/merged_v3_bf16 ...")
            merge_bf16_adapter(REPO, merged_stage_a, stage_b_dir, merged_v3)
        shutil.rmtree(merged_stage_a, ignore_errors=True)

    if not skip_gates:
        log("Step 4b: Running BF16 vLLM n=1413 Held-Out Gate on merged_v3_bf16 ...")
        run(
            f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_gate.py'))}",
            env_extra={
                "GATE_BASE_MODEL": merged_v3,
                "GATE_BASE_TAG": "v3_crystal_think_bf16",
                "GATE_ADAPTERS": "",
                "GATE_MODE": "full",
                "GATE_UPLOAD": "1",
            },
        )
        gate_fp = "/content/gate/results/colab_v3_crystal_think_bf16_full.json"
        if os.path.isfile(gate_fp):
            ok, msg = check_v3_bf16_gate(gate_fp)
            log(msg)
            if not ok:
                raise RuntimeError(msg)

        log("Step 4c: Running BF16 vLLM 48-Prompt DE+EN Clarity Gate on merged_v3_bf16 ...")
        clar_fp = "/content/gate/results/colab_v3_clarity_bf16.json"
        run_bf16_clarity_gate_vllm(REPO, merged_v3, clar_fp)
        if os.path.isfile(clar_fp):
            api = HfApi(token=hf_token)
            api.upload_file(path_or_fileobj=clar_fp, path_in_repo="gates/colab_v3_clarity_bf16.json",
                            repo_id=ASSETS_REPO, repo_type="dataset")
            log("uploaded gates/colab_v3_clarity_bf16.json")

        if os.environ.get("V3_RUN_FULL_BENCHMARKS", "0") == "1":
            log("Step 4d: Running 11-Benchmark Colab G4 BF16 Mega-Suite + Mistral-Nemo Clarity Judge ...")
            run(
                f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_v3_full_benchmarks.py'))}",
                env_extra={
                    "BENCH_TARGETS": os.environ.get("BENCH_TARGETS", "v3"),
                    "BENCH_WORKERS": os.environ.get("BENCH_WORKERS", "24"),
                    "BENCH_RUN_JUDGE": os.environ.get("BENCH_RUN_JUDGE", "1"),
                },
                check=False,
            )

    # Free temporary benchmark/work caches before EXL3 quantization
    shutil.rmtree("/tmp/merged_v2_bf16", ignore_errors=True)
    shutil.rmtree("/tmp/merged_v3_stageA_bf16", ignore_errors=True)
    run("rm -rf /root/.cache/huggingface/hub/models--mistralai--Mistral-Nemo-Instruct-2407 /tmp/exl3_v3_* /tmp/exl3_work_* /dev/shm/exl3_work_* 2>/dev/null || true", check=False)

    # Step 5: Quantize & publish EXL3-v5 PUBLIC repos (skip any already published!)
    api_pub = HfApi(token=hf_token)
    for rec_file, suffix in recipes:
        out_q = f"/tmp/exl3_v3_{suffix.replace('.', 'p')}"
        repo_pub = f"{upload_prefix}-{suffix}"
        try:
            sibs = api_pub.repo_info(repo_pub, repo_type="model").siblings
            if any(f.rfilename.endswith(".safetensors") for f in sibs):
                log(f"Step 5: SKIPPED {repo_pub} (already published on HF)")
                continue
        except Exception:
            pass
        log(f"Step 5: Quantizing {rec_file} -> {repo_pub} (PUBLIC) ...")
        run(
            f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.join(REPO, 'scripts', 'colab_run_c6_exl3.py'))}",
            env_extra={
                "C6_MERGED_DIR": merged_v3,
                "C6_RECIPE": rec_file,
                "C6_OUT_DIR": out_q,
                "C6_UPLOAD_REPO": repo_pub,
                "C6_UPLOAD_PRIVATE": "0",
            },
        )
        shutil.rmtree(out_q, ignore_errors=True)

    log(f"ALL V3 CRYSTAL-THINK STAGES COMPLETE in {(time.time() - t0) / 3600:.2f} h!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

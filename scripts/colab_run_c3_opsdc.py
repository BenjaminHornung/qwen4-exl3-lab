#!/usr/bin/env python3
"""C3: Tier-2 privileged-context OPSDC (reverse KL, teacher sees a hidden hint) on top of C2.

Runs DETACHED via scripts/colab_job_driver.sh (plain stdout logging, no interactivity).
Env (forward with JOBENV_<NAME>=... to the driver):
  HF_TOKEN            required
  C3_TIER1_SUBDIR     required, C2 adapter subfolder, e.g. c2_gdn0x_r32
  C3_TIER1_REPO       default hdbenni/swift-qwen4-tier1-lora-private
  C3_GENERATE         0 (default) = download rollouts from the assets dataset
                      1 = generate them HERE first: vLLM (own venv, via scripts/colab_run_gate.py
                          helpers) serves base + C2 LoRA (probed: the shared-expert half must
                          change the logits, else fallback to a merged BF16 checkpoint), runs
                          training/generate_tier2_rollouts.py, stops the server, uploads the
                          rollouts, then trains. NEVER use the local nefon engine for rollouts:
                          it drops the shared_expert LoRA tensors.
  C3_ROLLOUTS         rollouts filename in hdbenni/qwen4-exl3-lab-assets
                      (default tier2_rollouts_<C3_TIER1_SUBDIR>.jsonl)
  C3_PROMPTS          prompts filename in the assets dataset (default tier2_prompts.jsonl)
  C3_N                rollouts per prompt (default 2), C3_GEN_LIMIT prompts cap (0 = all)
  C3_GEN_ENGINE       auto | lora | merge (default auto)
  C3_TEACHER_MODE     same | frozen | base (default same)
  C3_TEACHER_CONTEXT  hint | none (default hint);  C3_CONCISE 1/0 (default 1)
  C3_MAX_LEN          default 4096 on >=90 GB GPUs (G4), 3072 below (H100 80 GB)
  C3_MAX_STEPS        default 0 (full epoch);  C3_EPOCHS default 1;  C3_LR default 5e-5
  C3_OUT_SUBDIR       default c3_<C3_TIER1_SUBDIR>
Uploads adapter + metrics to hdbenni/swift-qwen4-tier2-opsdc-private/<C3_OUT_SUBDIR>/.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

REPO = "/tmp/qwen4-exl3-lab"
ASSETS = "hdbenni/qwen4-exl3-lab-assets"
OUT_REPO = "hdbenni/swift-qwen4-tier2-opsdc-private"
BASE_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"


def log(msg):
    print(f"[C3] {msg}", flush=True)


def run(cmd):
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def gpu_mem_gb():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                      text=True)
        return float(out.strip().splitlines()[0]) / 1024.0
    except Exception:
        return 0.0


def load_gate():
    path = os.path.join(REPO, "scripts", "colab_run_gate.py")
    if not os.path.exists(path):
        raise RuntimeError("C3_GENERATE=1 needs scripts/colab_run_gate.py (vLLM helpers) on origin/main")
    spec = importlib.util.spec_from_file_location("colab_run_gate", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_run_gate"] = mod
    spec.loader.exec_module(mod)
    return mod


def generate_rollouts(tok, repo, subdir, prompts_path, out_path, n, limit, engine):
    """Serve base + C2 LoRA with vLLM (fallback: merged BF16), generate, stop the server."""
    gate = load_gate()
    cfg = {"max_len": 8192, "spec": "mtp"}
    vram = gpu_mem_gb()
    quant = "bf16" if vram >= 90 else "fp8"
    gate.setup_vllm(os.environ.get("GATE_VLLM", "nightly"))
    os.makedirs(os.path.join(gate.WORK, "logs"), exist_ok=True)
    base_path = gate.download_base(tok)
    ad = {"repo": repo, "subdir": subdir, "name": "c2"}
    ad_path = gate.download_adapter(ad, tok)
    info = gate.inspect_adapter(ad_path)
    log(f"C2 adapter: {json.dumps({k: v for k, v in info.items() if k != 'se_probe'})}")
    max_rank = next(r for r in gate.ALLOWED_RANKS if r >= info["r"])
    url = f"http://127.0.0.1:{gate.VLLM_PORT}"
    gen_cmd = (f"{sys.executable} -u {REPO}/training/generate_tier2_rollouts.py --url {url} --prompts {prompts_path} "
               f"--out {out_path} --n {n} --temperature 0.7 --top-p 0.95 --max-tokens 3072 --concurrency 16"
               + (f" --limit {limit}" if limit else ""))
    srv, mdir = None, None
    try:
        if engine in ("auto", "lora"):
            loras = {"c2": ad_path}
            se = []
            if info["se_probe"]:
                loras["c2__se_only"] = info["se_probe"]
                se = ["c2__se_only"]
            srv, used = gate.start_server(cfg, base_path, quant, loras, max_rank, tag="c3_lora")
            ok = srv is not None and gate.probe_lora(url, ["c2"], se)
            if ok:
                log(f"vLLM LoRA engine OK (spec={used}, {quant}) -> generating with model 'c2'")
                run(gen_cmd + " --model c2")
                return "lora"
            if srv:
                srv.stop()
                srv = None
            if engine == "lora":
                raise RuntimeError("vLLM LoRA engine failed or shared-expert LoRA not applied (C3_GEN_ENGINE=lora)")
            log("LoRA engine failed / shared-expert half not applied -> merged BF16 fallback")
        mdir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(base_path))), "c3_merged_c2")
        shutil.rmtree(mdir, ignore_errors=True)
        run(f"{sys.executable} -u {REPO}/training/merge_lora_to_bf16.py --base-dir {base_path} "
            f"--lora-dir {ad_path} --out-dir {mdir}")
        srv, used = gate.start_server(cfg, mdir, quant, tokenizer=base_path, tag="c3_merged")
        if srv is None:
            raise RuntimeError("merged C2 server failed to start")
        run(gen_cmd + " --model base")  # the merged server serves the candidate as "base"
        return "merge"
    finally:
        if srv:
            srv.stop()
        if mdir:
            shutil.rmtree(mdir, ignore_errors=True)
        run("nvidia-smi --query-gpu=memory.used --format=csv,noheader")


def main():
    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or sys.exit("HF_TOKEN required")
    sub = os.environ.get("C3_TIER1_SUBDIR", "").strip("/")
    if not sub:
        raise RuntimeError("C3_TIER1_SUBDIR required (e.g. c2_gdn0x_r32)")
    tier1_repo = os.environ.get("C3_TIER1_REPO", "hdbenni/swift-qwen4-tier1-lora-private")
    rollouts_name = os.environ.get("C3_ROLLOUTS", f"tier2_rollouts_{sub}.jsonl")
    prompts_name = os.environ.get("C3_PROMPTS", "tier2_prompts.jsonl")
    generate = os.environ.get("C3_GENERATE", "0") == "1"
    out_sub = os.environ.get("C3_OUT_SUBDIR", f"c3_{sub}")
    teacher_mode = os.environ.get("C3_TEACHER_MODE", "frozen")
    teacher_ctx = os.environ.get("C3_TEACHER_CONTEXT", "hint")
    divergence = os.environ.get("C3_DIVERGENCE", "jsd")
    anchor_nll = os.environ.get("C3_ANCHOR_NLL", "0.25")
    lr = os.environ.get("C3_LR", "1.5e-5")
    max_steps = os.environ.get("C3_MAX_STEPS", "250")
    skip_k = os.environ.get("C3_SKIP_FIRST_K_KL", "4")
    drop_trunc = os.environ.get("C3_DROP_TRUNCATED", "1") == "1"
    sanity_chk = os.environ.get("C3_SANITY_CHECK", "1") == "1"
    concise = os.environ.get("C3_CONCISE", "1") == "1"

    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -g && df -h / /tmp")
    vram = gpu_mem_gb()
    max_len = int(os.environ.get("C3_MAX_LEN") or (4096 if vram >= 90 else 3072))
    log(f"GPU {vram:.1f} GB -> max_len {max_len} | tier1={tier1_repo}/{sub} | teacher={teacher_mode}/{teacher_ctx} "
        f"div={divergence} nll={anchor_nll} lr={lr} steps={max_steps} skip_k={skip_k} "
        f"concise={concise} | generate={generate}")
    run("pip install -q --upgrade 'transformers>=5.26.0' peft bitsandbytes accelerate huggingface_hub "
        "safetensors sentencepiece tiktoken xgrammar requests")
    if not os.path.isdir(REPO):
        run(f"git clone --depth 1 https://github.com/BenjaminHornung/qwen4-exl3-lab.git {REPO}")
    else:
        run(f"git -C {REPO} fetch --depth 1 origin main && git -C {REPO} reset --hard origin/main")
    run(f"git -C {REPO} log --oneline -1")

    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=tok)
    if generate:
        prompts = hf_hub_download(ASSETS, prompts_name, repo_type="dataset", token=tok)
        rollouts = f"/content/{rollouts_name}"
        engine = generate_rollouts(tok, tier1_repo, sub, prompts, rollouts, int(os.environ.get("C3_N", "2")),
                                   int(os.environ.get("C3_GEN_LIMIT", "0")), os.environ.get("C3_GEN_ENGINE", "auto"))
        n_rows = sum(1 for _ in open(rollouts, encoding="utf-8"))
        log(f"generated {n_rows} rollouts with engine={engine}")
        api.upload_file(path_or_fileobj=rollouts, path_in_repo=rollouts_name, repo_id=ASSETS, repo_type="dataset",
                        commit_message=f"C3 rollouts from {tier1_repo}/{sub} ({engine})")
        print(f"C3_ROLLOUTS_UPLOADED {rollouts_name} rows={n_rows} engine={engine}", flush=True)
    else:
        rollouts = hf_hub_download(ASSETS, rollouts_name, repo_type="dataset", token=tok)
    log(f"rollouts -> {rollouts}")

    out_dir = f"/tmp/{out_sub}"
    teacher_sys = "" if concise else "--teacher-system ''"
    extra_flags = (" --drop-truncated" if drop_trunc else "") + (" --sanity-check" if sanity_chk else "")
    run(
        f"{sys.executable} -u {REPO}/training/train_opsdc_tier2.py --model {BASE_MODEL} "
        f"--tier1-adapter {tier1_repo}/{sub} --rollouts-jsonl {rollouts} --out-dir {out_dir} "
        f"--teacher-context {teacher_ctx} --teacher-mode {teacher_mode} {teacher_sys} "
        f"--divergence {divergence} --anchor-nll-weight {anchor_nll} --lr {lr} "
        f"--skip-first-k-kl {skip_k}{extra_flags} "
        f"--batch-size 1 --grad-accum 8 --epochs {os.environ.get('C3_EPOCHS', '1')} --max-len {max_len} "
        f"--max-hint-tokens 1024 --max-steps {max_steps} --save-every 0 --log-every 10 --seed 42"
    )
    with open(os.path.join(out_dir, "metrics.json"), encoding="utf-8") as f:
        summary = json.load(f)["summary"]
    print("C3_METRICS " + json.dumps(summary), flush=True)
    api.create_repo(OUT_REPO, exist_ok=True, private=True)
    api.upload_folder(folder_path=out_dir, repo_id=OUT_REPO, path_in_repo=out_sub,
                      commit_message=f"C3 OPSDC adapter {out_sub} (from {tier1_repo}/{sub})")
    print(f"[C3] uploaded -> https://huggingface.co/{OUT_REPO}/tree/main/{out_sub}", flush=True)
    print(f"[C3] C3_COMPLETE sub={sub} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

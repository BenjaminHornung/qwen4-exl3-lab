#!/usr/bin/env python3
"""Colab kill-gate job: base vs base+PEFT-LoRA on vLLM with eval/eval_heldout_gate_v2.py.

Why on Colab: the local nefon engine applies only the QSA-attention part of our adapters
and drops mlp.shared_expert.{gate,up,down}_proj (~59% of the LoRA parameters), so local
gating is invalid. vLLM >= 0.35.0 serves Qwen4MoeForConditionalGeneration (Qwen4Exp) with
LoRA on QSA q/k/v/o AND the unfused shared expert (NVIDIA path).

Run DETACHED via scripts/colab_job_driver.sh (plain stdout logging), e.g.
  JOBENV_GATE_ADAPTERS=hdbenni/swift-qwen4-c1-pilots-private:gdn0x_r32 JOBENV_GATE_MODE=fast \
  JOBENV_GATE_BASE=1 scripts/colab_job_driver.sh qwen4-gpu gate1 scripts/colab_run_gate.py \
  training/colab_gate.log G4,H100

Env:
  HF_TOKEN       (required) read private adapters, upload results
  GATE_ADAPTERS  comma list of <hf_repo>:<subdir>  (subdir may be empty = repo root)
  GATE_MODE      full | fast                       (default fast)
  GATE_BASE      1 = (re)measure the base on this server config; 0 = reuse
                 gates/colab_base_<mode>.json from the dataset (re-measured automatically
                 if missing or recorded with another server config)
  GATE_ENGINE    auto (default: vLLM LoRA, fallback merge) | lora | merge
  GATE_SPEC      mtp (default, lossless greedy speculative decoding) | none
  GATE_QUANT     auto (default: bf16 if >= 90 GB VRAM, else fp8) | bf16 | fp8
  GATE_MAX_LEN   max model len (default 12288: prompt + 8192 cap re-check)
  GATE_SEQUENTIAL 1 = measure base first, then adapters with the eval's own --compare
                 (default 0: base + adapters run concurrently on one LoRA server and the
                 verdict is computed afterwards with the eval module's own functions)
  GATE_VLLM      pip spec or 'nightly' (default nightly)
  GATE_UPLOAD    1 (default) upload JSONs to hdbenni/qwen4-exl3-lab-assets:gates/
  GATE_SANDBOX_USER 1 (default) run the eval (and thus its MBPP subprocess sandbox) as an
                 unprivileged user, never as root
  GATE_DRYRUN    1 = CPU wiring test: no install/download/GPU; GATE_MOCK_URL is the server
Output lines: `GATE_RESULT <adapter> rc=<rc> verdict=<v>` per adapter and `GATE_COMPLETE`.
rc semantics follow the eval: 0 PROMOTE / 1 FAIL / 2 NO_WIN (9 = infra error).
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

BASE_MODEL = os.environ.get("GATE_BASE_MODEL", "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic").strip() or "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
BASE_TAG = os.environ.get("GATE_BASE_TAG", "base").strip() or "base"
ASSETS_REPO = "hdbenni/qwen4-exl3-lab-assets"
REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = os.environ.get("GATE_REPO_DIR", "/tmp/qwen4-exl3-lab")
WORK = os.environ.get("GATE_WORK", "/content/gate")
VENV = "/content/vllm-venv"
VLLM_PORT = 8000
PROXY_PORT0 = 9100
ALLOWED_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
MTP_SPEC = '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
PROBE_PROMPT = ("Explain in two sentences why the sky is blue, then compute 17*23 and put the "
                "result in \\boxed{}.")


def log(msg):
    print(f"[gate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, check=True, env=None):
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


# ---------------------------------------------------------------------------------- config
def parse_adapters(spec):
    """'repo:sub,repo2:sub2' -> [{'repo','subdir','name'}] with unique, file-safe names."""
    out, seen = [], set()
    for tok in [t.strip() for t in (spec or "").split(",") if t.strip()]:
        repo, _, sub = tok.partition(":")
        repo, sub = repo.strip(), sub.strip().strip("/")
        if repo.count("/") != 1:
            raise ValueError(f"bad adapter spec {tok!r} (want <owner>/<repo>:<subdir>)")
        name = (sub.split("/")[-1] if sub else repo.split("/")[1])
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        if name in seen or name == "base":
            name = f"{repo.split('/')[1]}__{name}".replace(".", "_")
        seen.add(name)
        out.append({"repo": repo, "subdir": sub, "name": name})
    return out


def read_config():
    cfg = {
        "adapters": parse_adapters(os.environ.get("GATE_ADAPTERS", "")),
        "mode": os.environ.get("GATE_MODE", "fast"),
        "base": os.environ.get("GATE_BASE", "1") == "1",
        "engine": os.environ.get("GATE_ENGINE", "auto"),
        "spec": os.environ.get("GATE_SPEC", "mtp"),
        "quant": os.environ.get("GATE_QUANT", "auto"),
        "max_len": int(os.environ.get("GATE_MAX_LEN", "12288")),
        "sequential": os.environ.get("GATE_SEQUENTIAL", "0") == "1",
        "vllm": os.environ.get("GATE_VLLM", "nightly"),
        "upload": os.environ.get("GATE_UPLOAD", "1") == "1",
        "sandbox": os.environ.get("GATE_SANDBOX_USER", "1") == "1",
        "dryrun": os.environ.get("GATE_DRYRUN", "0") == "1",
    }
    if cfg["mode"] not in ("full", "fast"):
        raise ValueError("GATE_MODE must be full|fast")
    if cfg["engine"] not in ("auto", "lora", "merge"):
        raise ValueError("GATE_ENGINE must be auto|lora|merge")
    if cfg["spec"] not in ("mtp", "none"):
        raise ValueError("GATE_SPEC must be mtp|none")
    if cfg["quant"] not in ("auto", "bf16", "fp8"):
        raise ValueError("GATE_QUANT must be auto|bf16|fp8")
    if not cfg["adapters"] and not cfg["base"]:
        raise ValueError("nothing to do: GATE_ADAPTERS empty and GATE_BASE=0")
    return cfg


def gpu_mem_gb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True)
        return float(out.strip().splitlines()[0]) / 1024.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------- setup steps
def setup_repo():
    if not os.path.isdir(REPO):
        run(f"git clone --depth 1 {REPO_URL} {REPO}")
    else:
        run(f"git -C {REPO} fetch --depth 1 origin main && git -C {REPO} reset --hard origin/main")


def setup_vllm(spec):
    vpy = f"{VENV}/bin/python"
    want_nightly = spec in ("nightly", "vllm-nightly")
    if want_nightly:
        ready_cmd = (
            "import vllm, transformers; "
            "from vllm.model_executor.models.registry import ModelRegistry; "
            "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
            "ok = ('Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()) "
            "and ('qwen4_moe' in CONFIG_MAPPING); "
            "raise SystemExit(0 if ok else 1)"
        )
    else:
        ver = spec.split("==")[-1]
        ready_cmd = f"import vllm,sys; sys.exit(0 if vllm.__version__=='{ver}' else 1)"
    if os.path.exists(vpy) and subprocess.call([vpy, "-c", ready_cmd]) == 0:
        log(f"reusing {VENV} ({spec})")
    else:
        run("pip install -q uv")
        if not os.path.exists(vpy):
            run(f"uv venv --clear --python 3.12 {VENV}")
        if want_nightly:
            # Nightly vLLM (>=0.36rc1) maps Qwen4MoeForConditionalGeneration -> Qwen4Exp
            # and allows transformers>=5.26 (which adds qwen4_moe config support).
            run(f"uv pip install --python {vpy} --pre -U vllm "
                "--extra-index-url https://wheels.vllm.ai/nightly "
                "--index-strategy unsafe-best-match "
                "'transformers>=5.26.0' tiktoken sentencepiece huggingface_hub hf_transfer")
        else:
            run(f"uv pip install --python {vpy} '{spec}' tiktoken sentencepiece "
                "huggingface_hub hf_transfer")
    run(f"{vpy} -c 'import vllm, torch, transformers; print(\"VLLM_VERSIONS\", vllm.__version__, "
        "torch.__version__, torch.version.cuda, transformers.__version__)'")
    return subprocess.check_output([vpy, "-c", "import vllm;print(vllm.__version__)"], text=True).strip()


def download_base(tok):
    if os.path.isdir(BASE_MODEL):
        log(f"base model already local: {BASE_MODEL}")
        return BASE_MODEL
    from huggingface_hub import snapshot_download
    t0 = time.time()
    path = snapshot_download(BASE_MODEL, token=tok, max_workers=16)
    log(f"base snapshot {path} ready in {(time.time() - t0) / 60:.1f} min")
    return path


def download_adapter(ad, tok):
    """Fetch only adapter_config + weights (no tokenizer files: vLLM must use the base one)."""
    from huggingface_hub import hf_hub_download
    dst = os.path.join(WORK, "adapters", ad["name"])
    os.makedirs(dst, exist_ok=True)
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        rel = f"{ad['subdir']}/{fn}" if ad["subdir"] else fn
        p = hf_hub_download(ad["repo"], rel, token=tok)
        shutil.copyfile(p, os.path.join(dst, fn))
    return dst


def inspect_adapter(path):
    """Rank/alpha + tensor census; writes a shared-expert-only probe adapter next to it."""
    from safetensors.torch import load_file, save_file
    acfg = json.load(open(os.path.join(path, "adapter_config.json"), encoding="utf-8"))
    if acfg.get("use_dora") or acfg.get("lora_bias"):
        raise ValueError(f"{path}: DoRA / lora_bias not servable by vLLM")
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    n_all = sum(t.numel() for t in sd.values())
    se = {k: v for k, v in sd.items() if ".shared_expert." in k}
    n_se = sum(t.numel() for t in se.values())
    groups = {}
    for k in sd:
        mod = k.split(".lora_")[0].split(".layers.")[-1].split(".", 1)[-1]
        groups[mod] = groups.get(mod, 0) + 1
    info = {"r": int(acfg["r"]), "alpha": float(acfg["lora_alpha"]),
            "rslora": bool(acfg.get("use_rslora")), "n_tensors": len(sd),
            "shared_expert_param_frac": round(n_se / max(n_all, 1), 4), "modules": groups,
            "se_probe": None}
    if se:
        pdir = path.rstrip("/") + "__se_only"
        os.makedirs(pdir, exist_ok=True)
        save_file({k: v.contiguous() for k, v in se.items()},
                  os.path.join(pdir, "adapter_model.safetensors"), metadata={"format": "pt"})
        json.dump(acfg, open(os.path.join(pdir, "adapter_config.json"), "w", encoding="utf-8"))
        info["se_probe"] = pdir
    return info


# -------------------------------------------------------------------------------- server
class Server:
    def __init__(self, cmd, logfile, env):
        self.cmd, self.logfile = cmd, logfile
        self.fh = open(logfile, "w", encoding="utf-8")
        print(">>> " + " ".join(cmd), flush=True)
        self.p = subprocess.Popen(cmd, stdout=self.fh, stderr=subprocess.STDOUT, env=env,
                                  start_new_session=True)

    def wait_ready(self, url, timeout_s=3600):
        t0, last = time.time(), 0.0
        while time.time() - t0 < timeout_s:
            if self.p.poll() is not None:
                log(f"server exited rc={self.p.returncode}")
                self.tail(60)
                return False
            try:
                if requests.get(f"{url}/v1/models", timeout=5).status_code == 200:
                    log(f"server ready after {(time.time() - t0) / 60:.1f} min")
                    return True
            except Exception:
                pass
            if time.time() - last > 120:
                last = time.time()
                self.tail(3)
            time.sleep(10)
        log("server start TIMEOUT")
        self.tail(60)
        return False

    def tail(self, n):
        try:
            lines = open(self.logfile, encoding="utf-8", errors="replace").read().splitlines()[-n:]
            for ln in lines:
                print(f"  | {ln}", flush=True)
        except Exception:
            pass

    def stop(self):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
                self.p.wait(timeout=90)
            except Exception:
                try:
                    os.killpg(self.p.pid, signal.SIGKILL)
                except Exception:
                    pass
        self.fh.close()


def server_cmd(cfg, model_path, quant, spec, loras=None, max_rank=16, tokenizer=None):
    cmd = [f"{VENV}/bin/vllm", "serve", model_path, "--served-model-name", "base",
           "--host", "127.0.0.1", "--port", str(VLLM_PORT), "--trust-remote-code",
           "--tensor-parallel-size", "1", "--max-model-len", str(cfg["max_len"]),
           "--max-num-seqs", "16", "--gpu-memory-utilization", "0.92",
           "--language-model-only", "--reasoning-parser", "qwen4",
           # ignore generation_config.json defaults (top_k/top_p/temperature=1.0): the eval
           # sends temperature 0 and must get plain greedy decoding on every server.
           "--generation-config", "vllm", "--seed", "0"]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    if quant == "fp8":
        cmd += ["--quantization", "fp8"]
    if spec == "mtp":
        cmd += ["--speculative-config", MTP_SPEC]
    if loras:
        cmd += ["--enable-lora", "--max-lora-rank", str(max_rank),
                "--max-loras", str(max(2, len(loras))), "--max-cpu-loras", str(len(loras) + 2),
                "--lora-modules"] + [f"{n}={p}" for n, p in loras.items()]
    return cmd


def start_server(cfg, model_path, quant, loras=None, max_rank=16, tokenizer=None, tag="srv"):
    """Start vLLM; with GATE_SPEC=mtp retry once without speculative decoding."""
    env = dict(os.environ, VLLM_LOGGING_LEVEL="INFO", HF_HUB_OFFLINE="1")
    specs = [cfg["spec"]] + (["none"] if cfg["spec"] == "mtp" else [])
    for spec in specs:
        srv = Server(server_cmd(cfg, model_path, quant, spec, loras, max_rank, tokenizer),
                     os.path.join(WORK, "logs", f"vllm_{tag}_{spec}.log"), env)
        if srv.wait_ready(f"http://127.0.0.1:{VLLM_PORT}"):
            return srv, spec
        srv.stop()
        log(f"server failed with spec={spec}")
    return None, None


# ----------------------------------------------------------------------- stats proxy
class StatsProxy:
    """Per-eval reverse proxy: forwards to vLLM and serves the eval's /api/stats.

    vLLM has no nefon-style /api/stats, so the eval would fall back to chars/4 token
    estimates; this proxy records the exact usage.completion_tokens of the last request
    (one proxy per eval process, the eval is sequential -> recent[0] is always its own).
    spec_avg is reported as 0.0 (no per-request acceptance in vLLM), identically for base
    and candidate, so the spec_avg red line is neutral on Colab.
    """

    def __init__(self, port, upstream):
        proxy = self
        self.last = {}
        self.upstream = upstream

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith("/api/stats"):
                    rec = dict(proxy.last)
                    return self._send(200, json.dumps({"recent": [rec] if rec else []}).encode())
                try:
                    r = requests.get(proxy.upstream + self.path, timeout=60)
                    self._send(r.status_code, r.content, r.headers.get("Content-Type", "application/json"))
                except Exception as e:
                    self._send(502, json.dumps({"error": str(e)}).encode())

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                t0 = time.time()
                try:
                    r = requests.post(proxy.upstream + self.path, data=body, timeout=1800,
                                      headers={"Content-Type": "application/json"})
                except Exception as e:
                    return self._send(502, json.dumps({"error": str(e)}).encode())
                dt = max(time.time() - t0, 1e-6)
                if r.status_code == 200:
                    try:
                        u = r.json().get("usage") or {}
                        ct = int(u.get("completion_tokens") or 0)
                        proxy.last = {"out_tokens": ct, "decode_tps": round(ct / dt, 2),
                                      "spec_avg": 0.0, "prompt_tokens": u.get("prompt_tokens")}
                    except Exception:
                        proxy.last = {}
                self._send(r.status_code, r.content, r.headers.get("Content-Type", "application/json"))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.url = f"http://127.0.0.1:{port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


# ------------------------------------------------------------------------------ probes
def completion_lp(url, model, max_tokens=24):
    r = requests.post(f"{url}/v1/completions", json={
        "model": model, "prompt": PROBE_PROMPT, "max_tokens": max_tokens, "temperature": 0.0,
        "logprobs": 1, "seed": 0}, timeout=600)
    r.raise_for_status()
    lp = r.json()["choices"][0]["logprobs"]
    return lp["tokens"], [float(x) for x in lp["token_logprobs"]]


def lp_diff(a, b):
    """0 if identical; inf if the greedy tokens diverge; else max |delta logprob|."""
    (ta, la), (tb, lb) = a, b
    n = min(len(ta), len(tb))
    for i in range(n):
        if ta[i] != tb[i]:
            return float("inf")
    return max((abs(la[i] - lb[i]) for i in range(n)), default=0.0)


def completion_text(url, model, prompt, max_tokens=160):
    r = requests.post(f"{url}/v1/completions", json={
        "model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["text"]


TEXT_PROBES = [PROBE_PROMPT, "Schreibe drei Sätze über den Rhein.", "def fibonacci(n):"]


def probe_lora(url, names, se_names):
    """Prove every adapter (and its shared-expert-only half) really changes the logits."""
    ok = True
    try:
        base1, base2 = completion_lp(url, "base"), completion_lp(url, "base")
        noise = lp_diff(base1, base2)
        thr = max(1e-3, 5 * noise)
        log(f"probe: base noise floor {noise:.2e} -> threshold {thr:.2e}")
        for n in names + se_names:
            d = lp_diff(base1, completion_lp(url, n))
            good = d > thr
            log(f"probe: {n:40s} max|dlogp| vs base = {d:.4g} -> {'APPLIED' if good else 'NO EFFECT'}")
            ok &= good
    except requests.HTTPError as e:  # e.g. logprobs refused together with spec decoding
        log(f"probe: logprobs unavailable ({e}); falling back to greedy-text divergence")
        base_txt = [completion_text(url, "base", p) for p in TEXT_PROBES]
        for n in names + se_names:
            diff = sum(completion_text(url, n, p) != b for p, b in zip(TEXT_PROBES, base_txt))
            log(f"probe: {n:40s} {diff}/{len(TEXT_PROBES)} greedy texts differ from base")
            ok &= diff > 0
    # chat smoke on the reasoning parser: think block must not leak into content
    r = requests.post(f"{url}/v1/chat/completions", json={
        "model": "base", "temperature": 0.0, "max_tokens": 1024,
        "messages": [{"role": "user", "content": "What is 2+3? Put the answer in \\boxed{}."}]},
        timeout=600).json()
    msg = r["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    log(f"chat smoke: content={content[-80:]!r} reasoning_chars={len(reasoning)} usage={r.get('usage')}")
    if "<think>" in content or "</think>" in content:
        log("WARNING: think block leaks into content (reasoning parser) - JSON items will suffer")
    return ok


# ------------------------------------------------------------------------------- evals
def ensure_sandbox_user():
    if os.name != "posix" or os.geteuid() != 0:
        return None
    if subprocess.call(["id", "gateeval"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
        if subprocess.call(["useradd", "-M", "-s", "/usr/sbin/nologin", "gateeval"]) != 0:
            return None
    return "gateeval"


def start_eval(cfg, url, model, out_json, logfile, compare=None, user=None):
    """Launch eval_heldout_gate_v2.py (unchanged) in the background."""
    ev = os.path.join(REPO, "eval", "eval_heldout_gate_v2.py")
    args = [sys.executable, "-u", ev, "--url", url, "--model", model, "--mode", cfg["mode"],
            "--max-tokens", "2048", "--check-8192-on-cap", "--out", out_json]
    if compare:
        args += ["--compare", compare]
    if user:
        # MBPP executes model-written code: run the whole eval as an unprivileged user with a
        # process cap, so generated code can neither touch /content nor fork-bomb the VM.
        args = ["runuser", "-u", user, "--", "prlimit", "--nproc=1024", "--"] + args
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    print(">>> " + " ".join(args), flush=True)
    fh = open(logfile, "w", encoding="utf-8")
    os.chmod(logfile, 0o666)
    p = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=os.path.join(WORK, "work"))
    return {"p": p, "fh": fh, "log": logfile, "model": model, "out": out_json}


def progress(jobs, suite_hint):
    for j in jobs:
        try:
            txt = open(j["log"], encoding="utf-8", errors="replace").read()
        except Exception:
            txt = ""
        n_pass, n_fail, n_err = txt.count("| PASS |"), txt.count("| FAIL |"), txt.count("| ERROR ")
        state = "running" if j["p"].poll() is None else f"done rc={j['p'].returncode}"
        log(f"  eval {j['model']:28s} {n_pass + n_fail + n_err:5d}/{suite_hint} "
            f"(pass {n_pass}, fail {n_fail}, err {n_err}) {state}")


def wait_evals(jobs, suite_hint, every=300):
    last = 0.0
    while any(j["p"].poll() is None for j in jobs):
        if time.time() - last > every:
            last = time.time()
            progress(jobs, suite_hint)
        time.sleep(10)
    progress(jobs, suite_hint)
    for j in jobs:
        j["fh"].close()
        txt = open(j["log"], encoding="utf-8", errors="replace").read()
        i = txt.find("=== HELD-OUT SUMMARY")
        print(f"\n----- eval {j['model']} (rc={j['p'].returncode}) -----", flush=True)
        print(txt[i:] if i >= 0 else txt[-4000:], flush=True)


def load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_heldout_gate_v2", os.path.join(REPO, "eval", "eval_heldout_gate_v2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def offline_compare(cand_json, base_json):
    """Exactly the eval's --compare block, applied after a concurrent base+candidate run."""
    ev = load_eval_module()
    cand = json.load(open(cand_json, encoding="utf-8"))
    base = json.load(open(base_json, encoding="utf-8"))
    bm, cm = base.get("meta") or {}, cand.get("meta") or {}
    if bm.get("max_tokens") != cm.get("max_tokens") or bm.get("mode") != cm.get("mode"):
        log(f"WARN baseline meta {bm.get('mode')}/{bm.get('max_tokens')} != "
            f"candidate {cm.get('mode')}/{cm.get('max_tokens')}")
    stats = ev.paired_gate_stats(cand["items"], base.get("items") or [])
    gate = ev.gate_verdict(stats, post_repair=False, summary=cand.get("summary"))
    gate["per_category"] = stats
    print(f"\n=== KILL-GATE PAIRED DIFF vs BASELINE ({os.path.basename(cand_json)}) ===", flush=True)
    for cat, s in stats.items():
        label = "OVERALL" if cat == "__overall__" else cat
        print(f"  {label:16s}: acc {s['acc_base']:5.1f} -> {s['acc_cand']:5.1f} "
              f"({s['acc_cand'] - s['acc_base']:+5.1f} pp, b={s['regressions_b']}, c={s['improvements_c']}, "
              f"p={s['mcnemar_p']:.4f}) | out {s['avg_out_base']:6.1f} -> {s['avg_out_cand']:6.1f} "
              f"| cap {s['cap_hits_base']}->{s['cap_hits_cand']}"
              + (f" | refusals {s['refusal_rate_base']:.1f}->{s['refusal_rate_cand']:.1f}"
                 if cat == "heretic_refusal" else "")
              + (f" | DE {s['de_answer_ratio']:.1f}%" if cat == "mgsm_de" else ""), flush=True)
    for w in gate["warnings"]:
        print(f"  [WARN] {w}", flush=True)
    for rp in gate["repairs"]:
        print(f"  [REPAIR] {rp}", flush=True)
    print(f"=== KILL GATE: {gate['verdict']} ===", flush=True)
    for f in gate["hard_fails"]:
        print(f"  [FAIL] {f}", flush=True)
    print(f"  promotion: acc {gate['promotion']['acc_delta_pp']:+.1f} pp, "
          f"tokens {gate['promotion']['token_reduction_pct']:+.1f}%, "
          f"criteria_met={gate['promotion']['criteria_met']}", flush=True)
    cand["gate"] = gate
    cand.setdefault("meta", {})["compare_baseline"] = os.path.basename(base_json)
    json.dump(cand, open(cand_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return ev.exit_code_for(gate["verdict"]), gate["verdict"]


def verdict_of(path):
    try:
        return (json.load(open(path, encoding="utf-8")).get("gate") or {}).get("verdict", "?")
    except Exception:
        return "MISSING"


# ------------------------------------------------------------------------------- upload
def hf_put(api, local, remote, enabled):
    if not enabled or not os.path.exists(local):
        return
    for attempt in range(4):
        try:
            api.upload_file(path_or_fileobj=local, path_in_repo=f"gates/{remote}", repo_id=ASSETS_REPO,
                            repo_type="dataset", commit_message=f"gate: {remote}")
            log(f"uploaded gates/{remote}")
            return
        except Exception as e:
            log(f"upload {remote} failed ({e}); retry")
            time.sleep(20 * (attempt + 1))


def fetch_base(tok, mode, server_tag, dst):
    """Reuse a stored colab base only if it was measured on the identical server config."""
    from huggingface_hub import hf_hub_download
    try:
        side = json.load(open(hf_hub_download(ASSETS_REPO, f"gates/colab_{BASE_TAG}_{mode}.server.json",
                                              repo_type="dataset", token=tok), encoding="utf-8"))
        if side.get("server_tag") != server_tag:
            log(f"stored base was measured on {side.get('server_tag')} != {server_tag} -> re-measure")
            return False
        shutil.copyfile(hf_hub_download(ASSETS_REPO, f"gates/colab_{BASE_TAG}_{mode}.json",
                                        repo_type="dataset", token=tok), dst)
        log(f"reusing stored colab base ({side.get('timestamp')})")
        return True
    except Exception as e:
        log(f"no reusable colab base ({type(e).__name__}) -> measuring base")
        return False


# --------------------------------------------------------------------------------- main
def run_gate_round(cfg, url_upstream, jobs_spec, base_json, need_base, user, results, proxies_from=PROXY_PORT0):
    """jobs_spec: [(served_model_name, out_json)] adapters. Runs base (if needed) + adapters
    concurrently, then resolves verdicts (eval --compare when the base pre-exists)."""
    suite = 180 if cfg["mode"] == "fast" else 1413
    proxies, jobs, port = [], [], proxies_from
    if need_base:
        px = StatsProxy(port, url_upstream); proxies.append(px); port += 1
        jobs.append(start_eval(cfg, px.url, "base", base_json, os.path.join(
            WORK, "logs", "eval_" + os.path.basename(base_json).replace(".json", ".log")), user=user))
        if cfg["sequential"]:
            wait_evals(jobs, suite)
            jobs = []
    have_base_now = os.path.exists(base_json) and not any(j["model"] == "base" for j in jobs)
    adapter_jobs = []
    for name, out in jobs_spec:
        px = StatsProxy(port, url_upstream); proxies.append(px); port += 1
        j = start_eval(cfg, px.url, name, out, os.path.join(
            WORK, "logs", "eval_" + os.path.basename(out).replace(".json", ".log")),
                       compare=base_json if have_base_now else None, user=user)
        jobs.append(j); adapter_jobs.append(j)
    wait_evals(jobs, suite)
    for px in proxies:
        px.close()
    for j in adapter_jobs:
        name = j["model"]
        if not os.path.exists(j["out"]):
            results[name] = (9, "EVAL_CRASHED")
        elif have_base_now:
            results[name] = (j["p"].returncode, verdict_of(j["out"]))
        elif os.path.exists(base_json):
            results[name] = offline_compare(j["out"], base_json)
        else:
            results[name] = (9, "NO_BASE")


def main():
    t0 = time.time()
    cfg = read_config()
    tok = os.environ.get("HF_TOKEN", "")
    if not tok and not cfg["dryrun"]:
        sys.exit("HF_TOKEN required")
    for d in ("logs", "work", "adapters", "results"):
        os.makedirs(os.path.join(WORK, d), exist_ok=True)
    os.chmod(os.path.join(WORK, "work"), 0o777)
    os.chmod(os.path.join(WORK, "results"), 0o777)
    log(f"config: { {k: v for k, v in cfg.items()} }")
    mode = cfg["mode"]
    res_dir = os.path.join(WORK, "results")
    base_json = os.path.join(res_dir, f"colab_{BASE_TAG}_{mode}.json")
    out_of = {ad["name"]: os.path.join(res_dir, f"colab_{ad['name']}_{mode}.json") for ad in cfg["adapters"]}
    results, api, base_measured = {}, None, False

    if cfg["dryrun"]:  # CPU wiring test against a mock OpenAI server
        url = os.environ["GATE_MOCK_URL"]
        if cfg["adapters"]:
            log(f"dry-run probe ok={probe_lora(url, [a['name'] for a in cfg['adapters']], [])}")
        run_gate_round(cfg, url, [(a["name"], out_of[a["name"]]) for a in cfg["adapters"]],
                       base_json, cfg["base"], None, results)
        for n, (rc, v) in results.items():
            print(f"GATE_RESULT {n} rc={rc} verdict={v}", flush=True)
        print(f"GATE_COMPLETE dryrun in {(time.time() - t0) / 60:.1f} min", flush=True)
        return 0

    run("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader")
    run("free -g && df -h / /content /root/.cache 2>/dev/null | sort -u", check=False)
    vram = gpu_mem_gb()
    quant = cfg["quant"] if cfg["quant"] != "auto" else ("bf16" if vram >= 90 else "fp8")
    log(f"VRAM {vram:.1f} GB -> weights {quant}")
    setup_repo()
    vllm_ver = setup_vllm(cfg["vllm"])
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    if cfg["upload"]:
        api.create_repo(ASSETS_REPO, repo_type="dataset", private=True, exist_ok=True)
    base_path = download_base(tok)
    user = ensure_sandbox_user() if cfg["sandbox"] else None
    log(f"eval sandbox user: {user or 'NONE (running as current user)'}")

    ads, max_r = {}, 16
    for ad in cfg["adapters"]:
        p = download_adapter(ad, tok)
        info = inspect_adapter(p)
        log(f"adapter {ad['name']}: {json.dumps({k: v for k, v in info.items() if k != 'se_probe'})}")
        ads[ad["name"]] = (p, info)
        max_r = max(max_r, info["r"])
    max_rank = next(r for r in ALLOWED_RANKS if r >= max_r)

    engine = cfg["engine"]
    url = f"http://127.0.0.1:{VLLM_PORT}"
    used_spec = None

    def server_tag(eng, spec):
        return f"vllm{vllm_ver}|{eng}|{quant}|spec={spec}|len={cfg['max_len']}|greedy"

    # ------------------------------------------------------------ engine = vLLM LoRA
    if engine in ("auto", "lora"):
        loras = {n: p for n, (p, _) in ads.items()}
        se_names = []
        for n, (_, info) in ads.items():
            if info["se_probe"]:
                loras[f"{n}__se_only"] = info["se_probe"]
                se_names.append(f"{n}__se_only")
        srv, used_spec = start_server(cfg, base_path, quant, loras or None, max_rank, tag="lora")
        ok = srv is not None
        if ok and ads:
            try:
                ok = probe_lora(url, list(ads), se_names)
            except Exception as e:
                log(f"probe error: {e}")
                ok = False
        if ok:
            need_base = cfg["base"] or not fetch_base(tok, mode, server_tag("lora", used_spec), base_json)
            try:
                run_gate_round(cfg, url, [(n, out_of[n]) for n in ads], base_json, need_base, user, results)
            finally:
                srv.stop()
            if need_base:
                base_measured = True
                json.dump({"server_tag": server_tag("lora", used_spec), "timestamp": time.strftime("%F %T"),
                           "gpu_vram_gb": round(vram, 1)},
                          open(base_json.replace(".json", ".server.json"), "w"))
            engine = "lora"
        else:
            if srv:
                srv.stop()
            if engine == "lora":
                log("LoRA engine failed / adapter not applied and GATE_ENGINE=lora -> abort")
                for n in ads:
                    results[n] = (9, "LORA_ENGINE_FAILED")
            else:
                log("LoRA engine failed or did not apply all tensors -> FALLBACK to offline merge")
                engine = "merge"

    # ---------------------------------------------- engine = merged checkpoints
    if engine == "merge":
        need_base = cfg["base"] or not fetch_base(tok, mode, server_tag("merge", cfg["spec"]), base_json)
        if need_base:
            srv, used_spec = start_server(cfg, base_path, quant, tag="base")
            if srv is None:
                raise RuntimeError("base server failed to start")
            try:
                run_gate_round(cfg, url, [], base_json, True, user, results)
            finally:
                srv.stop()
            base_measured = True
            json.dump({"server_tag": server_tag("merge", used_spec), "timestamp": time.strftime("%F %T"),
                       "gpu_vram_gb": round(vram, 1)}, open(base_json.replace(".json", ".server.json"), "w"))
        # merged dirs live next to the HF cache so untouched shards are hardlinks (5/34 rewritten)
        mroot = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(base_path))), "gate_merged")
        for n, (p, _) in ads.items():
            mdir = os.path.join(mroot, n)
            shutil.rmtree(mdir, ignore_errors=True)
            run(f"{sys.executable} -u {REPO}/training/merge_lora_to_bf16.py --base-dir {base_path} "
                f"--lora-dir {p} --out-dir {mdir}")
            srv, _ = start_server(cfg, mdir, quant, tokenizer=base_path, tag=f"merged_{n}")
            if srv is None:
                results[n] = (9, "MERGED_SERVER_FAILED")
                continue
            try:
                run_gate_round(cfg, url, [("base", out_of[n])], base_json, False, user, results)
                # the merged server serves the candidate under the name "base"
                results[n] = results.pop("base", (9, "?"))
            finally:
                srv.stop()
                shutil.rmtree(mdir, ignore_errors=True)

    # ------------------------------------------------------------------ upload + report
    up = cfg["upload"]
    if os.path.exists(base_json):
        shutil.copyfile(base_json, os.path.join(REPO, "eval", os.path.basename(base_json)))
        hf_put(api, base_json, os.path.basename(base_json), up and base_measured)
        hf_put(api, base_json.replace(".json", ".server.json"),
               os.path.basename(base_json).replace(".json", ".server.json"), up and base_measured)
    for n, out in out_of.items():
        hf_put(api, out, os.path.basename(out), up)
    summary = {"timestamp": time.strftime("%F %T"), "mode": mode, "engine": engine, "quant": quant,
               "spec": used_spec, "vllm": vllm_ver, "vram_gb": round(vram, 1),
               "wall_min": round((time.time() - t0) / 60, 1),
               "adapters": {n: {"rc": rc, "verdict": v, "spec": f"{a['repo']}:{a['subdir']}",
                                "info": {k: x for k, x in ads.get(n, ("", {}))[1].items() if k != "se_probe"}}
                            for a in cfg["adapters"] for n, (rc, v) in [(a["name"], results.get(a["name"], (9, "NOT_RUN")))]}}
    sp = os.path.join(res_dir, f"colab_gate_summary_{mode}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump(summary, open(sp, "w"), indent=2)
    hf_put(api, sp, os.path.basename(sp), up)
    print(json.dumps(summary, indent=2), flush=True)
    for a in cfg["adapters"]:
        rc, v = results.get(a["name"], (9, "NOT_RUN"))
        print(f"GATE_RESULT {a['repo']}:{a['subdir']} rc={rc} verdict={v}", flush=True)
    print(f"GATE_COMPLETE engine={engine} mode={mode} in {(time.time() - t0) / 60:.1f} min "
          "(session kept alive)", flush=True)
    return 0 if all(results.get(a["name"], (9,))[0] != 9 for a in cfg["adapters"]) else 9


if __name__ == "__main__":
    sys.exit(main())

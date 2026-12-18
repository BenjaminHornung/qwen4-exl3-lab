#!/usr/bin/env python3
"""C6: EXL3-v5 quantization runner (GDN separate-scale audit + recipes + convert_model_v5).

Runs DETACHED via scripts/colab_job_driver.sh (plain stdout logging, no interactivity).
Env (forward with JOBENV_<NAME>=... to the driver):
  C6_MERGED_DIR           default /tmp/merged_bf16_c5
  C6_RECIPE               default super4_24gb.yaml (filename in exl3_v5/recipes/ or path)
  C6_MEASURE_SENSITIVITY  0 default for super4/mid3, 1 default for 2.05/1.80 recipes
  C6_OUT_DIR              default /tmp/exl3_<recipe_stem>
  C6_UPLOAD_REPO          optional HF repo (or repo:subdir) for quantized output
  HF_TOKEN                required only when C6_UPLOAD_REPO is set
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
REPO = "/tmp/qwen4-exl3-lab"
DEFAULT_BASE_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"

FUSED_GDN_PATTERNS = (
    r"\bin_proj_qkvz\b",
    r"\bfuse_qkvz\b",
    r"\bmerge_qkvz\b",
)


def log(msg: str) -> None:
    print(f"[C6] {msg}", flush=True)


def run(cmd: str) -> None:
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)


def sync_repo(repo_dir: str = REPO, repo_url: str = REPO_URL) -> None:
    if not os.path.isdir(repo_dir):
        run(f"git clone --depth 1 {shlex.quote(repo_url)} {shlex.quote(repo_dir)}")
    else:
        for attempt in range(1, 4):
            try:
                run(
                    f"git -C {shlex.quote(repo_dir)} fetch --depth 1 origin main && "
                    f"git -C {shlex.quote(repo_dir)} reset --hard origin/main"
                )
                break
            except subprocess.CalledProcessError:
                log(f"git fetch attempt {attempt}/3 failed; retrying..." if attempt < 3 else "git fetch failed; keeping existing local repo checkout")
                if attempt < 3:
                    time.sleep(5 * attempt)
    run(f"git -C {shlex.quote(repo_dir)} log --oneline -1")


def default_measure_sensitivity(recipe_name: str) -> bool:
    """Return False for super4/mid3 recipes, True for 2.05/1.80 bpw recipes."""
    low = os.path.basename(recipe_name).lower()
    return any(tok in low for tok in ("2bpw", "1p8bpw", "2.05", "1.80"))


def resolve_recipe_path(recipe_arg: str, recipes_dir: str) -> str:
    if os.path.isfile(recipe_arg):
        return os.path.abspath(recipe_arg)
    cand = os.path.join(recipes_dir, recipe_arg)
    if os.path.isfile(cand):
        return os.path.abspath(cand)
    raise FileNotFoundError(f"recipe not found: {recipe_arg!r} (checked {recipes_dir})")


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_gdn_separate_scales(
    patch_path: str | None = None,
    recipes_dir: str | None = None,
    extra_recipes: list[str] | None = None,
) -> dict:
    """Confirm exl3_v5 keeps GDN in_proj_qkv and in_proj_z as separate modules/scales."""
    patch_path = patch_path or os.path.join(REPO_ROOT, "exl3_v5", "exl3_v5_patch.py")
    recipes_dir = recipes_dir or os.path.join(REPO_ROOT, "exl3_v5", "recipes")

    with open(patch_path, encoding="utf-8") as f:
        patch_src = f.read()
    for pat in FUSED_GDN_PATTERNS:
        if re.search(pat, patch_src):
            raise RuntimeError(f"GDN audit failed: fused pattern {pat!r} found in {patch_path}")

    patch_mod = _load_module("exl3_v5_patch_audit", patch_path)
    if patch_mod._qep_role("model.layers.0.linear_attn.in_proj_qkv") is not None:
        raise RuntimeError("GDN audit failed: _qep_role must not pair linear_attn.in_proj_qkv")
    if patch_mod._qep_role("model.layers.0.linear_attn.in_proj_z") is not None:
        raise RuntimeError("GDN audit failed: _qep_role must not pair linear_attn.in_proj_z")
    if '"suh": suh, "svh": svh' not in patch_src:
        raise RuntimeError("GDN audit failed: quantize_exl3_v5 must emit independent suh/svh per module")

    ms_path = os.path.join(os.path.dirname(patch_path), "measure_sensitivity.py")
    ms_mod = _load_module("measure_sensitivity_audit", ms_path)

    recipe_files = []
    if recipes_dir and os.path.isdir(recipes_dir):
        recipe_files.extend(
            os.path.join(recipes_dir, f) for f in sorted(os.listdir(recipes_dir)) if f.endswith(".yaml")
        )
    for rp in extra_recipes or ():
        if rp and os.path.abspath(rp) not in {os.path.abspath(p) for p in recipe_files}:
            recipe_files.append(rp)
    if not recipe_files:
        raise RuntimeError(f"GDN audit failed: no recipe YAML files found in {recipes_dir}")

    checked_recipes = {}
    for rp in recipe_files:
        with open(rp, encoding="utf-8") as f:
            raw = f.read()
        for pat in FUSED_GDN_PATTERNS:
            if re.search(pat, raw):
                raise RuntimeError(f"GDN audit failed: fused pattern {pat!r} found in recipe {rp}")
        parsed = ms_mod.parse_recipe(rp)
        qkv_bits = ms_mod.resolve_bits(parsed, "model.layers.0.linear_attn.in_proj_qkv")
        z_bits = ms_mod.resolve_bits(parsed, "model.layers.0.linear_attn.in_proj_z")
        checked_recipes[os.path.basename(rp)] = {"in_proj_qkv_bits": qkv_bits, "in_proj_z_bits": z_bits}

    return {
        "patch": patch_path,
        "recipes": checked_recipes,
        "separate_gdn_scales": True,
    }


def audit_output_gdn_scales(out_dir: str, input_dir: str | None = None) -> dict:
    """Verify EXL3 output config/safetensors exist and GDN in_proj_qkv / in_proj_z have separate scales."""
    from safetensors import safe_open

    cfg_path = os.path.join(out_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"missing {cfg_path}")

    st_files = sorted(f for f in os.listdir(out_dir) if f.endswith(".safetensors"))
    if not st_files:
        raise FileNotFoundError(f"no .safetensors files in {out_dir}")

    all_keys: set[str] = set()
    for fname in st_files:
        with safe_open(os.path.join(out_dir, fname), framework="pt", device="cpu") as f:
            all_keys.update(f.keys())

    if any("in_proj_qkvz" in k for k in all_keys):
        raise RuntimeError(f"GDN audit failed: fused in_proj_qkvz tensor found in {out_dir}")

    qkv_suh = sorted(k for k in all_keys if "linear_attn.in_proj_qkv." in k and k.endswith(".suh"))
    z_suh = sorted(k for k in all_keys if "linear_attn.in_proj_z." in k and k.endswith(".suh"))

    if input_dir and os.path.isfile(os.path.join(input_dir, "model.safetensors.index.json")):
        with open(os.path.join(input_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
            in_keys = list((json.load(f).get("weight_map") or {}).keys())
        has_in_qkv = any("linear_attn.in_proj_qkv." in k for k in in_keys)
        has_in_z = any("linear_attn.in_proj_z." in k for k in in_keys)
        if has_in_qkv and not qkv_suh:
            raise RuntimeError(f"GDN audit failed: missing separate linear_attn.in_proj_qkv.suh in {out_dir}")
        if has_in_z and not z_suh:
            raise RuntimeError(f"GDN audit failed: missing separate linear_attn.in_proj_z.suh in {out_dir}")

    return {
        "safetensors_files": len(st_files),
        "total_tensors": len(all_keys),
        "qkv_suh_count": len(qkv_suh),
        "z_suh_count": len(z_suh),
    }


def _converter_option_strings() -> set[str]:
    try:
        from exllamav3.conversion import convert_model as cm
        return set(cm.parser._option_string_actions.keys())
    except Exception:
        return {"-i", "-o", "-w", "-rcp", "-mb", "-hq", "-vb", "-eb", "-cb", "--out_scales", "-mae", "-cd", "-cc", "-cr"}


def build_convert_cmd(
    python_exe: str,
    convert_script: str,
    merged_dir: str,
    out_dir: str,
    work_dir: str,
    recipe_path: str,
    cal_data: str | None = None,
    supported_options: set[str] | None = None,
) -> list[str]:
    opts = supported_options if supported_options is not None else _converter_option_strings()
    cmd = [python_exe, "-u", convert_script, "-i", merged_dir, "-o", out_dir]
    if "-w" in opts:
        cmd.extend(["-w", work_dir])
    if "-rcp" in opts:
        cmd.extend(["-rcp", recipe_path])
    elif "-c" in opts:
        cmd.extend(["-c", recipe_path])
    elif "--recipe" in opts:
        cmd.extend(["--recipe", recipe_path])
    else:
        cmd.extend(["-c", recipe_path])
    cmd.extend(["-mb", "4"])
    for flag, val in (
        ("-hq", "1"),
        ("-vb", "16"),
        ("-eb", "16"),
        ("-cb", "mul1"),
        ("--out_scales", "auto"),
        ("-mae", "0.01"),
    ):
        if flag in opts:
            cmd.extend([flag, val])
    if cal_data and os.path.isfile(cal_data) and "-cd" in opts:
        cmd.extend(["-cd", cal_data])
        if "-cc" in opts:
            cmd.extend(["-cc", "4096"])
        if "-cr" in opts:
            cmd.extend(["-cr", "128"])
    return cmd


def ensure_exllamav3() -> None:
    if importlib.util.find_spec("exllamav3") is not None:
        return
    spec = os.environ.get("C6_EXLLAMAV3_PIP", "exllamav3")
    try:
        run(f"pip install -q {shlex.quote(spec)}")
    except subprocess.CalledProcessError:
        log(f"pip install {spec!r} failed; falling back to source build from v1.7.4")
    if importlib.util.find_spec("exllamav3") is None:
        run("pip install -q ninja pyyaml")
        run(
            'TORCH_CUDA_ARCH_LIST="12.0;9.0;8.0" pip install -q --no-build-isolation '
            '"git+https://github.com/turboderp-org/exllamav3.git@v1.7.4"'
        )


def ensure_root_tokenizer_files(merged_dir: str, token: str = "", base_repo: str | None = None) -> list[str]:
    """Ensure tokenizer.json (and chat_template.jinja) exist at merged_dir root for ExLlamaV3."""
    populated: list[str] = []
    targets = ("tokenizer.json", "chat_template.jinja")
    compat_dir = os.path.join(merged_dir, "tokenizer-compat")

    for fname in targets:
        dst = os.path.join(merged_dir, fname)
        if os.path.isfile(dst):
            continue
        compat_src = os.path.join(compat_dir, fname)
        if os.path.isfile(compat_src):
            shutil.copy2(compat_src, dst)
            populated.append(fname)

    missing = [fn for fn in targets if not os.path.isfile(os.path.join(merged_dir, fn))]
    if missing:
        cfg_repo = ""
        cfg_path = os.path.join(merged_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding="utf-8") as f:
                cand = (json.load(f) or {}).get("_name_or_path")
            if isinstance(cand, str) and "/" in cand and not os.path.exists(cand):
                cfg_repo = cand.strip()
        repo = (base_repo or "").strip() or os.environ.get("C6_BASE_MODEL", "").strip() or cfg_repo or DEFAULT_BASE_MODEL
        from huggingface_hub import hf_hub_download

        for fname in missing:
            dst = os.path.join(merged_dir, fname)
            try:
                dl = hf_hub_download(repo_id=repo, filename=f"tokenizer-compat/{fname}", token=token or None)
                shutil.copy2(dl, dst)
                populated.append(fname)
            except Exception as exc:
                if fname == "chat_template.jinja":
                    log(f"WARNING: failed to fetch tokenizer-compat/{fname} from {repo}: {exc}")
                else:
                    raise

    tok_json = os.path.join(merged_dir, "tokenizer.json")
    if not os.path.isfile(tok_json):
        raise FileNotFoundError(f"missing {tok_json} required by exllamav3")
    return populated


def main() -> None:
    t0 = time.time()
    merged_dir = os.environ.get("C6_MERGED_DIR", "/tmp/merged_bf16_c5").strip()
    recipe_arg = os.environ.get("C6_RECIPE", "super4_24gb.yaml").strip()
    measure_env = os.environ.get("C6_MEASURE_SENSITIVITY", "").strip()
    measure_sens = (measure_env == "1") if measure_env else default_measure_sensitivity(recipe_arg)
    recipe_stem = os.path.splitext(os.path.basename(recipe_arg))[0]
    out_dir = os.environ.get("C6_OUT_DIR", f"/tmp/exl3_{recipe_stem}").strip()
    upload_spec = os.environ.get("C6_UPLOAD_REPO", "").strip()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if upload_spec and not tok:
        sys.exit("HF_TOKEN required when C6_UPLOAD_REPO is set")

    run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    run("free -g && df -h / /tmp")
    log(
        f"merged_dir={merged_dir} recipe={recipe_arg} measure_sensitivity={measure_sens} "
        f"out_dir={out_dir} upload={upload_spec or '<none>'}"
    )

    deps = "huggingface_hub safetensors pyyaml"
    if measure_sens:
        deps += " 'transformers>=5.26.0'"
    run(f"pip install -q --upgrade {deps}")
    ensure_exllamav3()
    sync_repo(REPO, REPO_URL)

    if not os.path.isfile(os.path.join(merged_dir, "config.json")):
        raise FileNotFoundError(f"missing merged BF16 model config.json in {merged_dir}")
    populated = ensure_root_tokenizer_files(merged_dir, token=tok)
    if populated:
        log(f"populated root tokenizer files from tokenizer-compat: {populated}")

    recipes_dir = os.path.join(REPO, "exl3_v5", "recipes")
    recipe_path = resolve_recipe_path(recipe_arg, recipes_dir)

    audit = audit_gdn_separate_scales(
        patch_path=os.path.join(REPO, "exl3_v5", "exl3_v5_patch.py"),
        recipes_dir=recipes_dir,
        extra_recipes=[recipe_path],
    )
    log(f"GDN separate-scale audit OK: {json.dumps(audit)}")

    ms_script = os.path.join(REPO, "exl3_v5", "measure_sensitivity.py")
    run(f"{shlex.quote(sys.executable)} -u {shlex.quote(ms_script)} --check-recipes")

    cal_data = os.path.join(REPO, "exl3_v5", "nariq_cal_qwen4.safetensors")
    if not os.path.isfile(cal_data) and tok:
        from huggingface_hub import hf_hub_download

        log("downloading nariq_cal_qwen4.safetensors from hdbenni/qwen4-exl3-lab-assets")
        cal_data = hf_hub_download(
            "hdbenni/qwen4-exl3-lab-assets",
            "nariq_cal_qwen4.safetensors",
            repo_type="dataset",
            token=tok,
        )
    if not os.path.isfile(cal_data):
        raise FileNotFoundError(f"missing calibration file: {cal_data}")

    if measure_sens:
        measured_dir = f"/tmp/exl3_measured_{recipe_stem}"
        run(
            f"{shlex.quote(sys.executable)} -u {shlex.quote(ms_script)} --measure --fixed-route "
            f"--model-dir {shlex.quote(merged_dir)} --cal-data {shlex.quote(cal_data)} "
            f"--out-dir {shlex.quote(measured_dir)}"
        )
        low = os.path.basename(recipe_path).lower()
        cand_name = "rtx4070s_1p8bpw_measured.yaml" if ("1p8" in low or "1.80" in low) else "rtx4070s_2bpw_measured.yaml"
        measured_recipe = os.path.join(measured_dir, cand_name)
        if os.path.isfile(measured_recipe):
            recipe_path = measured_recipe
            audit_gdn_separate_scales(
                patch_path=os.path.join(REPO, "exl3_v5", "exl3_v5_patch.py"),
                recipes_dir=recipes_dir,
                extra_recipes=[recipe_path],
            )
            log(f"using measured recipe -> {recipe_path}")

    # Prefer /dev/shm RAMDISK (87 GB free on Colab G4!) for 3x17 GB exl3 checkpoints -> avoids overlay ENOSPC & 10x faster saves!
    work_root = "/tmp"
    if os.path.isdir("/dev/shm"):
        try:
            shm_free_gb = shutil.disk_usage("/dev/shm").free / (1024 ** 3)
            if shm_free_gb >= 60.0:
                work_root = "/dev/shm"
        except OSError:
            pass
    for old_w in (f"/tmp/exl3_work_{recipe_stem}", f"/dev/shm/exl3_work_{recipe_stem}"):
        shutil.rmtree(old_w, ignore_errors=True)
    work_dir = os.path.join(work_root, f"exl3_work_{recipe_stem}")
    log(f"using work_dir={work_dir} (free={shutil.disk_usage(work_root).free / (1024**3):.1f} GiB)")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    convert_script = os.path.join(REPO, "exl3_v5", "convert_model_v5.py")
    cmd_parts = build_convert_cmd(
        python_exe=sys.executable,
        convert_script=convert_script,
        merged_dir=merged_dir,
        out_dir=out_dir,
        work_dir=work_dir,
        recipe_path=recipe_path,
        cal_data=cal_data,
    )
    run(" ".join(shlex.quote(p) for p in cmd_parts))

    out_audit = audit_output_gdn_scales(out_dir, merged_dir)
    log(f"output verified OK: {json.dumps(out_audit)}")

    if upload_spec:
        from huggingface_hub import HfApi

        up_repo, _, up_sub = upload_spec.partition(":")
        up_repo = up_repo.strip()
        up_sub = up_sub.strip("/")
        api = HfApi(token=tok)
        is_private = os.environ.get("C6_UPLOAD_PRIVATE", "0") == "1"
        api.create_repo(up_repo, exist_ok=True, private=is_private)
        api.upload_folder(
            folder_path=out_dir,
            repo_id=up_repo,
            path_in_repo=up_sub or None,
            commit_message=f"C6 EXL3-v5 quant ({os.path.basename(recipe_path)})",
        )
        loc = f"{up_repo}/tree/main/{up_sub}" if up_sub else up_repo
        log(f"uploaded -> https://huggingface.co/{loc}")

    shutil.rmtree(work_dir, ignore_errors=True)
    log(f"C6_COMPLETE recipe={os.path.basename(recipe_path)} out_dir={out_dir} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

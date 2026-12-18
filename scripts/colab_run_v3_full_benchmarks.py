#!/usr/bin/env python3
"""Colab G4 96 GB Full-Benchmark Mega-Suite Orchestrator for Qwen4 BF16 targets.

Runs 11 official benchmarks in parallel BF16 vLLM mode plus an independent
12B Blind Pairwise Clarity Judge (v2 base vs v3 candidate) and uploads every
result plus consolidated Markdown/JSON reports to HuggingFace assets.

Run detached via scripts/colab_job_driver.sh. Key env overrides:
  HF_TOKEN, BENCH_TARGETS, BENCH_WORKERS, BENCH_SUITES, BENCH_RUN_JUDGE,
  BENCH_JUDGE_MODEL, BENCH_ASSETS_REPO, BENCH_HF_PREFIX,
  BENCH_MMLU_PRO_PER_CAT, BENCH_MMMLU_DE_SIZE, BENCH_SKIP_EXISTING_HF.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Any

REPO = "/tmp/qwen4-exl3-lab"
REPO_URL = "https://github.com/BenjaminHornung/qwen4-exl3-lab.git"
ASSETS_REPO_DEFAULT = "hdbenni/qwen4-exl3-lab-assets"
HF_PREFIX_DEFAULT = "benchmarks_v3"
LOCAL_ROOT_DEFAULT = "/content/bench_v3"
DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_WORKERS = 24
VLLM_VENV = "/content/vllm-venv"
BFCL_VENV = "/content/venv-bfcl"
JUDGE_MODEL_DEFAULT = "mistralai/Mistral-Nemo-Instruct-2407"
V1_MODEL = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
ORIG_MODEL = "Qwen/Qwen4-35B-A3B"
V2_ADAPTER_REPO = "hdbenni/swift-qwen4-tier2-opsdc-private"
V2_ADAPTER_SUBDIR = "c3v2_c2_gdn0x_r64"
V3_ADAPTER_REPO = "hdbenni/swift-qwen4-v3-adapters-private"
STAGE_A_SUBDIR = "stageA_twozone_opsdc"
STAGE_B_SUBDIR = "stageB_clarity_cpo"
MERGED_V2 = "/tmp/merged_v2_bf16"
MERGED_V3_STAGE_A = "/tmp/merged_v3_stageA_bf16"
MERGED_V3 = "/tmp/merged_v3_bf16"
ALL_TARGETS = ("v3", "v2", "orig")
SUITES = (
    "heldout_n1413",
    "clarity_48",
    "humaneval_plus",
    "mbpp_plus",
    "ifeval",
    "aime",
    "bigcodebench_hard",
    "mmlu_pro",
    "mmmlu_de",
    "bfcl_v4_core",
    "hidden_bugs_9mod",
)
SUITE_DESCRIPTIONS = {
    "heldout_n1413": "Held-out Kill-Gate v2 n=1413",
    "clarity_48": "48-Prompt DE+EN Clarity Gate",
    "humaneval_plus": "Full HumanEval+ 164",
    "mbpp_plus": "Full MBPP+ 378",
    "ifeval": "Full Google IFEval 541",
    "aime": "AIME 2024+2025 (60)",
    "bigcodebench_hard": "BigCodeBench-Hard 148",
    "mmlu_pro": "Stratified MMLU-Pro",
    "mmmlu_de": "Stratified MMMLU DE",
    "bfcl_v4_core": "Official BFCL V4 Core",
    "hidden_bugs_9mod": "No-Hidden-Bugs 9-Module Deep Stress",
}
STANDARD_BENCH_MAX_TOKENS = {
    "humaneval_plus": 2048,
    "mbpp_plus": 2048,
    "ifeval": 2048,
    "aime": 4096,
    "mmlu_pro": 2048,
    "mmmlu_de": 2048,
}
BFCL_CATEGORIES = (
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "multi_turn_base",
    "memory",
)
BFCL_CATEGORIES_CSV = ",".join(BFCL_CATEGORIES)
BFCL_EXPANDED_CATEGORIES = (
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "multi_turn_base",
    "memory_kv",
    "memory_vector",
    "memory_rec_sum",
)
HIDDEN_BUGS_MODULES = "A1.1,A1.3,A1.4,A2,A3,A4,A5,A6,A7"
QWEN4_SPEC_CONFIG = '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
TOOL_CALL_PARSER_PREFERENCE = ("qwen3_coder", "qwen3_xml", "hermes")
HELDOUT_GATE_FILES = {
    "v3": "gates/colab_v3_crystal_think_bf16_full.json",
    "v2": "gates/colab_c3v2_c2_gdn0x_r64_full.json",
    "orig": "gates/colab_orig_qwen4_full.json",
}
CLARITY_GATE_FILES = {
    "v3": ("gates/colab_v3_clarity_bf16.json",),
    "v2": ("gates/colab_v2_clarity_bf16.json", "gates/colab_c3v2_c2_gdn0x_r64_clarity.json"),
    "orig": (),
}
_PAIRWISE_FILENAME = "clarity_pairwise_v2_vs_v3.json"
_BFCL_KNOWN = set(BFCL_EXPANDED_CATEGORIES) | {"memory", "simple_java", "simple_javascript"}
_BFCL_COLUMN_MAP = {
    "python simple ast": "simple_python",
    "multiple ast": "multiple",
    "parallel ast": "parallel",
    "parallel multiple ast": "parallel_multiple",
    "irrelevance detection": "irrelevance",
    "multi turn base": "multi_turn_base",
    "base": "multi_turn_base",
    "memory kv": "memory_kv",
    "memory vector": "memory_vector",
    "memory recursive summarization": "memory_rec_sum",
    "memory rec_sum": "memory_rec_sum",
}


def log(msg: str) -> None:
    print(f"[full-bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_targets(spec: str) -> list[str]:
    out: list[str] = []
    for raw in (spec or "").split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok not in ALL_TARGETS:
            raise ValueError(f"unknown target {tok!r}; expected subset of {','.join(ALL_TARGETS)}")
        if tok not in out:
            out.append(tok)
    return out


def parse_suites(spec: str) -> list[str]:
    tokens = [x.strip().lower() for x in (spec or "").split(",") if x.strip()]
    if not tokens:
        return []
    if "all" in tokens:
        return list(SUITES)
    out: list[str] = []
    for tok in tokens:
        if tok not in SUITES:
            raise ValueError(f"unknown suite {tok!r}; expected one of {','.join(SUITES)} or all")
        if tok not in out:
            out.append(tok)
    return out


def pick_tool_call_parser(help_text: str) -> str | None:
    text = help_text or ""
    if not text:
        return None
    segment = text
    m = re.search(r"--tool-call-parser[^\n]*(?:\n(?![ \t]*--)[^\n]*)*", text)
    if m:
        segment = m.group(0)
    for cand in TOOL_CALL_PARSER_PREFERENCE:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(cand)}(?![A-Za-z0-9_])", segment):
            return cand
    for cand in TOOL_CALL_PARSER_PREFERENCE:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(cand)}(?![A-Za-z0-9_])", text):
            return cand
    return None


def build_qwen4_vllm_cmd(
    model_path: str | None = None,
    tool_call_parser: str | None = "qwen3_coder",
    *,
    model_dir: str | None = None,
    parser: str | None = None,
    tool_parser: str | None = None,
    port: int = 8000,
    served_model_name: str = "base",
    max_model_len: int = 36864,
    max_num_seqs: int = 32,
    gpu_memory_utilization: float = 0.92,
    use_spec: bool = True,
    spec: bool | None = None,
    speculative: bool | None = None,
    vllm_bin: str = "vllm",
) -> list[str]:
    if model_path is None:
        model_path = model_dir
    if not model_path:
        raise ValueError("model_path is required")
    if parser is not None:
        tool_call_parser = parser
    if tool_parser is not None:
        tool_call_parser = tool_parser
    if isinstance(tool_call_parser, bool):
        use_spec = tool_call_parser
        tool_call_parser = "qwen3_coder"
    elif isinstance(tool_call_parser, int):
        port = tool_call_parser
        tool_call_parser = "qwen3_coder"
    if spec is not None:
        use_spec = bool(spec)
    if speculative is not None:
        use_spec = bool(speculative)
    cmd = [
        vllm_bin,
        "serve",
        str(model_path),
        "--served-model-name",
        served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--language-model-only",
        "--reasoning-parser",
        "qwen4",
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]
    if tool_call_parser:
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", str(tool_call_parser)]
    if use_spec:
        cmd += ["--speculative-config", QWEN4_SPEC_CONFIG]
    return cmd


def build_judge_vllm_cmd(
    model_path: str | None = None,
    port: int = 8000,
    *,
    model_dir: str | None = None,
    served_model_name: str = "judge",
    max_model_len: int = 8192,
    max_num_seqs: int = 32,
    gpu_memory_utilization: float = 0.88,
    vllm_bin: str = "vllm",
) -> list[str]:
    if model_path is None:
        model_path = model_dir
    if not model_path:
        raise ValueError("model_path is required")
    return [
        vllm_bin,
        "serve",
        str(model_path),
        "--served-model-name",
        served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]


def _py(python_bin: str | None) -> str:
    return python_bin or sys.executable


def build_heldout_cmd(
    url: str = DEFAULT_URL,
    out: str = "heldout_n1413.json",
    workers: int | None = None,
    *,
    model: str = "base",
    max_tokens: int = 2048,
    mode: str = "full",
    check_8192_on_cap: bool = True,
    python_bin: str | None = None,
) -> list[str]:
    cmd = [
        _py(python_bin),
        "-u",
        "eval/eval_heldout_gate_v2.py",
        "--url",
        str(url),
        "--model",
        str(model),
        "--mode",
        str(mode),
        "--max-tokens",
        str(max_tokens),
        "--out",
        str(out),
    ]
    if check_8192_on_cap:
        cmd.append("--check-8192-on-cap")
    if workers is not None:
        cmd += ["--workers", str(workers)]
    return cmd


def build_clarity_cmd(
    url: str = DEFAULT_URL,
    out: str = "clarity_48.json",
    workers: int = DEFAULT_WORKERS,
    *,
    model: str = "base",
    thinking_budget: int = 0,
    max_tokens: int = 1536,
    system_preset: str = "none",
    label: str = "",
    python_bin: str | None = None,
) -> list[str]:
    cmd = [
        _py(python_bin),
        "-u",
        "eval/eval_clarity_gate.py",
        "--url",
        str(url),
        "--model",
        str(model),
        "--workers",
        str(workers),
        "--thinking-budget",
        str(thinking_budget),
        "--max-tokens",
        str(max_tokens),
        "--system-preset",
        str(system_preset),
        "--out",
        str(out),
    ]
    if label:
        cmd += ["--label", str(label)]
    return cmd


def build_standard_benchmarks_cmd(
    benchmark: str,
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    *,
    model: str = "base",
    max_tokens: int | None = None,
    label: str = "",
    mmlu_pro_per_cat: int = 100,
    mmmlu_de_size: int = 500,
    python_bin: str | None = None,
) -> list[str]:
    if benchmark not in STANDARD_BENCH_MAX_TOKENS:
        raise ValueError(f"unknown standard benchmark {benchmark!r}")
    mt = STANDARD_BENCH_MAX_TOKENS[benchmark] if max_tokens is None else int(max_tokens)
    out_path = out or f"{benchmark}.json"
    cmd = [
        _py(python_bin),
        "-u",
        "scripts/eval_standard_benchmarks.py",
        "--url",
        str(url),
        "--model",
        str(model),
        "--benchmarks",
        str(benchmark),
        "--out",
        str(out_path),
        "--workers",
        str(workers),
        "--max-tokens",
        str(mt),
    ]
    if label:
        cmd += ["--label", str(label)]
    if benchmark == "mmlu_pro":
        cmd += ["--mmlu-pro-per-cat", str(mmlu_pro_per_cat)]
    elif benchmark == "mmmlu_de":
        cmd += ["--mmmlu-de-size", str(mmmlu_de_size)]
    return cmd


build_standard_cmd = build_standard_benchmarks_cmd


def build_humaneval_plus_cmd(
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    **kwargs: Any,
) -> list[str]:
    return build_standard_benchmarks_cmd("humaneval_plus", url, out, workers, **kwargs)


def build_mbpp_plus_cmd(
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    **kwargs: Any,
) -> list[str]:
    return build_standard_benchmarks_cmd("mbpp_plus", url, out, workers, **kwargs)


def build_ifeval_cmd(
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    **kwargs: Any,
) -> list[str]:
    return build_standard_benchmarks_cmd("ifeval", url, out, workers, **kwargs)


def build_aime_cmd(
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    **kwargs: Any,
) -> list[str]:
    return build_standard_benchmarks_cmd("aime", url, out, workers, **kwargs)


def build_mmlu_pro_cmd(
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    mmlu_pro_per_cat: int = 100,
    *,
    per_cat: int | None = None,
    **kwargs: Any,
) -> list[str]:
    if per_cat is not None:
        mmlu_pro_per_cat = per_cat
    return build_standard_benchmarks_cmd(
        "mmlu_pro", url, out, workers, mmlu_pro_per_cat=mmlu_pro_per_cat, **kwargs
    )


def build_mmmlu_de_cmd(
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    mmmlu_de_size: int = 500,
    *,
    size: int | None = None,
    **kwargs: Any,
) -> list[str]:
    if size is not None:
        mmmlu_de_size = size
    return build_standard_benchmarks_cmd(
        "mmmlu_de", url, out, workers, mmmlu_de_size=mmmlu_de_size, **kwargs
    )


def build_bigcodebench_hard_cmd(
    url: str = DEFAULT_URL,
    out: str = "bigcodebench_hard.json",
    workers: int = DEFAULT_WORKERS,
    *,
    model: str = "base",
    split: str = "v0.1.4",
    prompt_mode: str = "instruct",
    thinking_budget: int = 0,
    max_tokens: int = 2048,
    label: str = "",
    python_bin: str | None = None,
) -> list[str]:
    cmd = [
        _py(python_bin),
        "-u",
        "scripts/eval_hard_frontier_suite.py",
        "--url",
        str(url),
        "--model",
        str(model),
        "--split",
        str(split),
        "--prompt-mode",
        str(prompt_mode),
        "--thinking-budget",
        str(thinking_budget),
        "--max-tokens",
        str(max_tokens),
        "--workers",
        str(workers),
        "--out",
        str(out),
    ]
    if label:
        cmd += ["--label", str(label)]
    return cmd


def _categories_csv(categories: Any) -> str:
    if categories is None:
        return BFCL_CATEGORIES_CSV
    if isinstance(categories, str):
        return categories
    return ",".join(str(x) for x in categories)


def build_bfcl_generate_cmd(
    bfcl_bin: str = f"{BFCL_VENV}/bin/bfcl",
    *,
    model: str = "base",
    categories: Any = None,
    workers: int = DEFAULT_WORKERS,
    work_dir: str | None = None,
    result_dir: str | None = None,
) -> list[str]:
    cmd = [
        str(bfcl_bin),
        "generate",
        "--model",
        str(model),
        "--test-category",
        _categories_csv(categories),
        "--num-threads",
        str(workers),
        "--skip-server-setup",
    ]
    if result_dir:
        cmd += ["--result-dir", str(result_dir)]
    return cmd


def build_bfcl_evaluate_cmd(
    bfcl_bin: str = f"{BFCL_VENV}/bin/bfcl",
    *,
    model: str = "base",
    categories: Any = None,
    work_dir: str | None = None,
    result_dir: str | None = None,
    score_dir: str | None = None,
) -> list[str]:
    cmd = [
        str(bfcl_bin),
        "evaluate",
        "--model",
        str(model),
        "--test-category",
        _categories_csv(categories),
    ]
    if result_dir:
        cmd += ["--result-dir", str(result_dir)]
    if score_dir:
        cmd += ["--score-dir", str(score_dir)]
    return cmd


def build_bfcl_v4_core_cmd(
    bfcl_bin: str = f"{BFCL_VENV}/bin/bfcl",
    *,
    model: str = "base",
    categories: Any = None,
    workers: int = DEFAULT_WORKERS,
    work_dir: str | None = None,
    result_dir: str | None = None,
    score_dir: str | None = None,
) -> list[list[str]]:
    return [
        build_bfcl_generate_cmd(
            bfcl_bin,
            model=model,
            categories=categories,
            workers=workers,
            work_dir=work_dir,
            result_dir=result_dir,
        ),
        build_bfcl_evaluate_cmd(
            bfcl_bin,
            model=model,
            categories=categories,
            work_dir=work_dir,
            result_dir=result_dir,
            score_dir=score_dir,
        ),
    ]


build_bfcl_cmd = build_bfcl_v4_core_cmd


def build_hidden_bugs_cmd(
    url: str = DEFAULT_URL,
    out: str = "hidden_bugs_9mod.json",
    *,
    model: str = "base",
    mode: str = "tierA-full",
    max_tokens: int = 2048,
    thinking_budget: int = 0,
    modules: str | None = None,
    label: str = "",
    python_bin: str | None = None,
) -> list[str]:
    cmd = [
        _py(python_bin),
        "-u",
        "scripts/eval_hidden_bugs_suite.py",
        "--url",
        str(url),
        "--model",
        str(model),
        "--mode",
        str(mode),
    ]
    if modules:
        cmd += ["--modules", str(modules)]
    cmd += [
        "--max-tokens",
        str(max_tokens),
        "--thinking-budget",
        str(thinking_budget),
        "--out",
        str(out),
    ]
    if label:
        cmd += ["--arm-label", str(label)]
    return cmd


build_hidden_bugs_9mod_cmd = build_hidden_bugs_cmd


def build_pairwise_judge_cmd(
    base: str,
    cand: str,
    out: str = _PAIRWISE_FILENAME,
    workers: int = DEFAULT_WORKERS,
    *,
    judge_url: str = DEFAULT_URL,
    judge_model: str = "judge",
    strip_markdown_mode: str = "always",
    api_key: str = "",
    limit: int = 0,
    python_bin: str | None = None,
) -> list[str]:
    cmd = [
        _py(python_bin),
        "-u",
        "eval/eval_clarity_pairwise_judge.py",
        "--base",
        str(base),
        "--cand",
        str(cand),
        "--judge-url",
        str(judge_url),
        "--judge-model",
        str(judge_model),
        "--strip-markdown-mode",
        str(strip_markdown_mode),
        "--workers",
        str(workers),
        "--out",
        str(out),
    ]
    if api_key:
        cmd += ["--api-key", str(api_key)]
    if limit:
        cmd += ["--limit", str(limit)]
    return cmd


def build_suite_cmd(
    suite: str,
    *,
    url: str = DEFAULT_URL,
    out: str | None = None,
    workers: int = DEFAULT_WORKERS,
    model: str = "base",
    label: str = "",
    mmlu_pro_per_cat: int = 100,
    mmmlu_de_size: int = 500,
    bfcl_bin: str = f"{BFCL_VENV}/bin/bfcl",
    bfcl_model: str = "base",
    work_dir: str | None = None,
    python_bin: str | None = None,
) -> list[Any]:
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}")
    out_path = out or f"{suite}.json"
    if suite == "heldout_n1413":
        return build_heldout_cmd(url, out_path, model=model, python_bin=python_bin)
    if suite == "clarity_48":
        return build_clarity_cmd(
            url, out_path, workers, model=model, label=label, python_bin=python_bin
        )
    if suite in STANDARD_BENCH_MAX_TOKENS:
        return build_standard_benchmarks_cmd(
            suite,
            url,
            out_path,
            workers,
            model=model,
            label=label,
            mmlu_pro_per_cat=mmlu_pro_per_cat,
            mmmlu_de_size=mmmlu_de_size,
            python_bin=python_bin,
        )
    if suite == "bigcodebench_hard":
        return build_bigcodebench_hard_cmd(
            url, out_path, workers, model=model, label=label, python_bin=python_bin
        )
    if suite == "bfcl_v4_core":
        return build_bfcl_v4_core_cmd(
            bfcl_bin, model=bfcl_model, workers=workers, work_dir=work_dir
        )
    return build_hidden_bugs_cmd(
        url, out_path, model=model, label=label, python_bin=python_bin
    )


def build_all_suite_commands(
    *,
    url: str = DEFAULT_URL,
    out_dir: str = ".",
    workers: int = DEFAULT_WORKERS,
    model: str = "base",
    mmlu_pro_per_cat: int = 100,
    mmmlu_de_size: int = 500,
    bfcl_bin: str = f"{BFCL_VENV}/bin/bfcl",
    python_bin: str | None = None,
) -> dict[str, Any]:
    return {
        s: build_suite_cmd(
            s,
            url=url,
            out=os.path.join(out_dir, f"{s}.json"),
            workers=workers,
            model=model,
            label=f"label_{s}",
            mmlu_pro_per_cat=mmlu_pro_per_cat,
            mmmlu_de_size=mmmlu_de_size,
            bfcl_bin=bfcl_bin,
            python_bin=python_bin,
        )
        for s in SUITES
    }


def _parse_pct(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if v != v:
            return None
        if 0.0 <= v <= 1.0:
            return round(v * 100.0, 4)
        return round(v, 4)
    s = str(value).strip()
    if not s or s.upper() in {"N/A", "NA", "NONE", "-", "—"}:
        return None
    has_pct = s.endswith("%")
    s2 = s.rstrip("%").strip()
    try:
        v = float(s2)
    except ValueError:
        return None
    if has_pct:
        return round(v, 4)
    if 0.0 <= v <= 1.0:
        return round(v * 100.0, 4)
    return round(v, 4)


def _parse_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None


def _bfcl_category_from_filename(name: str) -> str | None:
    base = os.path.basename(name)
    m = re.match(r"BFCL_v\d+_(.+)_score\.json$", base)
    if m:
        return m.group(1)
    m = re.match(r"(.+)_score\.json$", base)
    if m:
        return m.group(1)
    return None


def _bfcl_empty() -> dict[str, Any]:
    return {
        "overall": None,
        "categories": {},
        "counts": {},
        "n": None,
        "raw_columns": {},
        "sources": [],
    }


def _bfcl_merge(dst: dict[str, Any], src: dict[str, Any], *, prefer_overall: bool = True) -> None:
    if src.get("overall") is not None and (prefer_overall or dst.get("overall") is None):
        dst["overall"] = src["overall"]
    if dst.get("n") is None and src.get("n") is not None:
        dst["n"] = src["n"]
    for k, v in (src.get("categories") or {}).items():
        if v is not None and dst["categories"].get(k) is None:
            dst["categories"][k] = v
    for k, v in (src.get("counts") or {}).items():
        if v is not None and dst["counts"].get(k) is None:
            dst["counts"][k] = v
    dst["raw_columns"].update(src.get("raw_columns") or {})
    dst["sources"].extend(src.get("sources") or [])


def _bfcl_parse_csv_text(text: str, *, model_name: str | None = None, source: str = "") -> dict[str, Any]:
    out = _bfcl_empty()
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not rows:
        return out
    if len(rows[0]) == 2 and rows[0][0].strip() in _BFCL_KNOWN:
        cats = {}
        overall = None
        for r in rows:
            if len(r) < 2:
                continue
            cat = r[0].strip()
            val = _parse_pct(r[1])
            if val is None:
                continue
            if cat.lower() in {"overall", "total", "average", "combined"}:
                overall = val
            else:
                cats[cat] = val
        out["categories"] = cats
        out["overall"] = overall if overall is not None else (round(sum(cats.values()) / len(cats), 4) if cats else None)
        out["raw_columns"] = dict(cats)
        out["sources"] = [source] if source else []
        return out
    header = [h.strip() for h in rows[0]]
    data_rows = rows[1:] if len(rows) > 1 else []
    if not data_rows:
        return out
    selected = data_rows[0]
    if model_name:
        want = str(model_name).lower()
        for r in data_rows:
            cells = [c.strip().lower() for c in r]
            if any(c == want or c.endswith("/" + want) for c in cells):
                selected = r
                break
    low = [h.lower() for h in header]
    if len(header) == 2 and any(k in low[0] for k in ("category", "benchmark", "test")) and any(
        k in low[1] for k in ("acc", "score", "value", "result")
    ):
        cats = {}
        overall = None
        for r in data_rows:
            if len(r) < 2:
                continue
            cat = r[0].strip()
            val = _parse_pct(r[1])
            if val is None:
                continue
            if cat.lower() in {"overall", "total", "average", "combined"}:
                overall = val
            else:
                cats[cat] = val
        out["categories"] = cats
        out["overall"] = overall if overall is not None else (round(sum(cats.values()) / len(cats), 4) if cats else None)
        out["raw_columns"] = dict(cats)
        out["sources"] = [source] if source else []
        return out
    cols: dict[str, float] = {}
    cats = {}
    overall = None
    for i, h in enumerate(header):
        if i >= len(selected):
            break
        val = _parse_pct(selected[i])
        if val is None:
            continue
        cols[h] = val
        lh = h.lower().strip()
        if lh in {"overall acc", "overall accuracy", "overall", "combined acc"}:
            overall = val
        elif lh in _BFCL_COLUMN_MAP:
            cat = _BFCL_COLUMN_MAP[lh]
            if cat not in cats:
                cats[cat] = val
    out["overall"] = overall
    out["categories"] = cats
    out["raw_columns"] = cols
    out["sources"] = [source] if source else []
    return out


def _bfcl_collect_json(obj: Any, *, category_hint: str | None = None, source: str = "") -> dict[str, Any]:
    out = _bfcl_empty()
    if source:
        out["sources"] = [source]
    if isinstance(obj, list):
        if obj and isinstance(obj[0], dict) and any(
            k in obj[0] for k in ("accuracy", "correct_count", "total_count")
        ):
            hdr = obj[0]
            acc = _parse_pct(hdr.get("accuracy"))
            counts = {}
            n = _parse_int(hdr.get("total_count"))
            if n is None:
                n = _parse_int(hdr.get("correct_count"))
            if category_hint:
                if acc is not None:
                    out["categories"][category_hint] = acc
                total = _parse_int(hdr.get("total_count"))
                if total is not None:
                    counts[category_hint] = total
                out["counts"] = counts
            else:
                out["overall"] = acc
                out["n"] = n
            out["raw_columns"] = {k: hdr.get(k) for k in ("accuracy", "correct_count", "total_count") if k in hdr}
            return out
        scored = [x for x in obj if isinstance(x, dict) and "valid" in x]
        if scored:
            passed = sum(1 for x in scored if bool(x.get("valid")))
            acc = round(100.0 * passed / len(scored), 4)
            if category_hint:
                out["categories"][category_hint] = acc
                out["counts"][category_hint] = len(scored)
            else:
                out["overall"] = acc
                out["n"] = len(scored)
            return out
        return out
    if not isinstance(obj, dict):
        return out
    if isinstance(obj.get("summary"), dict) and "bfcl_v4_core" in obj["summary"]:
        inner = obj["summary"]["bfcl_v4_core"]
        if isinstance(inner, dict):
            obj2 = dict(inner)
            obj2.setdefault("n", obj.get("n") or (obj.get("meta") or {}).get("n"))
            obj = obj2
    if isinstance(obj.get("summary"), dict) and "acc" not in obj and "overall" not in obj:
        inner = obj["summary"]
        if isinstance(inner.get("bfcl_v4_core"), dict):
            obj = dict(inner["bfcl_v4_core"])
        elif len(inner) == 1 and isinstance(next(iter(inner.values())), dict):
            obj = dict(next(iter(inner.values())))
    if any(k in obj for k in ("overall", "overall_acc", "overall_pct", "acc")):
        val = obj.get("overall", obj.get("overall_acc", obj.get("overall_pct", obj.get("acc"))))
        if isinstance(val, dict):
            val = val.get("acc", val.get("accuracy", val.get("score")))
        out["overall"] = _parse_pct(val)
        out["n"] = _parse_int(obj.get("n", obj.get("total_count")))
    if isinstance(obj.get("categories"), dict):
        for k, v in obj["categories"].items():
            if isinstance(v, dict):
                if "total_count" in v:
                    out["counts"][k] = _parse_int(v.get("total_count"))
                v = v.get("acc", v.get("accuracy", v.get("score")))
            pv = _parse_pct(v)
            if pv is not None:
                out["categories"][k] = pv
    for k in ("counts", "category_counts"):
        if isinstance(obj.get(k), dict):
            for ck, cv in obj[k].items():
                iv = _parse_int(cv)
                if iv is not None and ck not in out["counts"]:
                    out["counts"][ck] = iv
    for k, v in obj.items():
        if k in {"meta", "summary", "categories", "counts", "category_counts", "items", "raw", "sources", "steps"}:
            continue
        if k in _BFCL_KNOWN:
            if isinstance(v, dict):
                if "total_count" in v:
                    out["counts"][k] = _parse_int(v.get("total_count"))
                v = v.get("acc", v.get("accuracy", v.get("score")))
            pv = _parse_pct(v)
            if pv is not None and k not in out["categories"]:
                out["categories"][k] = pv
    if category_hint and not out["categories"] and "accuracy" in obj:
        acc = _parse_pct(obj.get("accuracy"))
        if acc is not None:
            out["categories"][category_hint] = acc
        if "total_count" in obj:
            out["counts"][category_hint] = _parse_int(obj.get("total_count"))
    if out["overall"] is None and "accuracy" in obj and isinstance(obj.get("accuracy"), (int, float, str)):
        if not out["categories"]:
            out["overall"] = _parse_pct(obj.get("accuracy"))
    if out["n"] is None and "total_count" in obj and not category_hint:
        out["n"] = _parse_int(obj.get("total_count"))
    if out["n"] is None and out["counts"]:
        vals = [v for v in out["counts"].values() if v is not None]
        if vals:
            out["n"] = sum(vals)
    return out


def _bfcl_finalize(parsed: dict[str, Any], requested: list[str] | None = None) -> dict[str, Any]:
    cats: dict[str, float] = dict(parsed.get("categories") or {})
    counts: dict[str, int] = dict(parsed.get("counts") or {})
    if requested and "memory" in requested and "memory" not in cats:
        mem = [c for c in ("memory_kv", "memory_vector", "memory_rec_sum") if cats.get(c) is not None]
        if mem:
            weights = [counts.get(c) for c in mem]
            if all(w for w in weights):
                total = sum(int(w) for w in weights if w)
                cats["memory"] = round(sum(cats[c] * int(counts[c]) for c in mem) / max(total, 1), 4)
            else:
                cats["memory"] = round(sum(cats[c] for c in mem) / len(mem), 4)
            if all(counts.get(c) is not None for c in mem):
                counts["memory"] = sum(int(counts[c]) for c in mem)
    overall = parsed.get("overall")
    if overall is None and cats:
        use = [c for c in (requested or cats) if cats.get(c) is not None]
        if not use:
            use = [c for c in cats if cats.get(c) is not None]
        if use:
            weights = [counts.get(c) for c in use]
            if all(w for w in weights):
                total = sum(int(w) for w in weights if w)
                overall = round(sum(cats[c] * int(counts[c]) for c in use) / max(total, 1), 2)
            else:
                overall = round(sum(cats[c] for c in use) / len(use), 2)
    n = parsed.get("n")
    if n is None and counts:
        vals = [counts[c] for c in (requested or counts) if counts.get(c) is not None and c in cats]
        if vals:
            n = sum(int(v) for v in vals)
    if n is None:
        n = None
    result: dict[str, Any] = {
        "overall": round(overall, 2) if isinstance(overall, (int, float)) else None,
        "overall_pct": round(overall, 2) if isinstance(overall, (int, float)) else None,
        "categories": {k: round(v, 2) for k, v in cats.items() if v is not None},
        "counts": counts,
        "n": n,
        "raw_columns": parsed.get("raw_columns") or {},
        "sources": parsed.get("sources") or [],
    }
    result["overall_acc"] = result["overall"]
    result["acc"] = result["overall"]
    result["scores"] = result["categories"]
    result["category_scores"] = result["categories"]
    for k, v in result["categories"].items():
        result[k] = v
    return result


def parse_bfcl_scores(
    source: Any,
    *,
    categories: Any = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    requested = None
    if categories is not None:
        requested = [x.strip() for x in _categories_csv(categories).split(",") if x.strip()]
    merged = _bfcl_empty()
    if isinstance(source, dict):
        _bfcl_merge(merged, _bfcl_collect_json(source))
        return _bfcl_finalize(merged, requested)
    if isinstance(source, (list, tuple)):
        _bfcl_merge(merged, _bfcl_collect_json(list(source)))
        return _bfcl_finalize(merged, requested)
    if isinstance(source, str) and not os.path.exists(source) and (
        "\n" in source or source.lstrip().startswith("{") or source.lstrip().startswith("[")
    ):
        stripped = source.lstrip()
        try:
            obj = json.loads(source)
            _bfcl_merge(merged, _bfcl_collect_json(obj))
            return _bfcl_finalize(merged, requested)
        except Exception:
            return _bfcl_finalize(_bfcl_parse_csv_text(source, model_name=model_name), requested)
    path = os.fspath(source)
    if os.path.isdir(path):
        score_dir = path
        if os.path.isdir(os.path.join(path, "score")):
            score_dir = os.path.join(path, "score")
        for fname in ("data_overall.csv", "data_non_live.csv", "data_live.csv", "data_multi_turn.csv", "data_agentic.csv"):
            fp = os.path.join(score_dir, fname)
            if os.path.isfile(fp):
                try:
                    with open(fp, encoding="utf-8") as f:
                        parsed = _bfcl_parse_csv_text(f.read(), model_name=model_name, source=fp)
                    _bfcl_merge(merged, parsed, prefer_overall=(fname == "data_overall.csv"))
                except Exception:
                    pass
        for root, _dirs, files in os.walk(score_dir):
            for fn in sorted(files):
                if not fn.endswith("_score.json"):
                    continue
                fp = os.path.join(root, fn)
                cat = _bfcl_category_from_filename(fn)
                try:
                    with open(fp, encoding="utf-8") as f:
                        obj = json.load(f)
                    parsed = _bfcl_collect_json(obj, category_hint=cat, source=fp)
                    _bfcl_merge(merged, parsed, prefer_overall=False)
                except Exception:
                    continue
        return _bfcl_finalize(merged, requested)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if path.lower().endswith(".csv"):
            return _bfcl_finalize(_bfcl_parse_csv_text(text, model_name=model_name, source=path), requested)
        try:
            obj = json.loads(text)
        except Exception:
            return _bfcl_finalize(_bfcl_parse_csv_text(text, model_name=model_name, source=path), requested)
        cat = _bfcl_category_from_filename(path) if path.lower().endswith("_score.json") else None
        return _bfcl_finalize(_bfcl_collect_json(obj, category_hint=cat, source=path), requested)
    raise FileNotFoundError(f"BFCL score source not found: {source!r}")


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if v == v else None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _avg_rows(rows: list[dict[str, Any]], key: str, nd: int = 2) -> float | None:
    vals = [float(x[key]) for x in rows if isinstance(x, dict) and _num(x.get(key)) is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), nd)


def _extract_heldout(data: dict[str, Any]) -> dict[str, Any]:
    items = data.get("items")
    summary = data.get("summary")
    categories: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    n: int | None = None
    acc: float | None = None
    if isinstance(items, list) and items:
        good = [x for x in items if isinstance(x, dict)]
        n = len(good) if good else len(items)
        if good and any("pass" in x for x in good):
            passed = sum(1 for x in good if x.get("pass"))
            acc = round(100.0 * passed / max(n, 1), 2)
            metrics["passed"] = passed
            metrics["acc"] = acc
            by: dict[str, list[dict[str, Any]]] = {}
            for x in good:
                cat = x.get("cat") or x.get("category")
                if cat is not None:
                    by.setdefault(str(cat), []).append(x)
            for cat, rows in by.items():
                p = sum(1 for x in rows if x.get("pass"))
                categories[cat] = {
                    "n": len(rows),
                    "passed": p,
                    "acc": round(100.0 * p / max(len(rows), 1), 2),
                }
        for key, name, nd in (
            ("out_tokens", "avg_out", 1),
            ("reasoning_tokens", "avg_think", 1),
            ("decode_tps", "decode_tps", 1),
            ("spec_avg", "spec_avg", 2),
        ):
            v = _avg_rows(good, key, nd)
            if v is not None:
                metrics[name] = v
        if good and any("cap_hit" in x for x in good):
            metrics["cap_hits"] = sum(1 for x in good if x.get("cap_hit"))
    elif isinstance(summary, dict) and summary:
        total_n = 0
        total_pass = 0.0
        have = False
        for cat, s in summary.items():
            if not isinstance(s, dict):
                continue
            cn = _parse_int(s.get("n"))
            cp = _parse_int(s.get("passed", s.get("n_pass")))
            ca = _num(s.get("acc"))
            if cn is not None and cp is not None:
                total_n += cn
                total_pass += cp
                have = True
            elif cn is not None and ca is not None:
                total_n += cn
                total_pass += ca * cn / 100.0
                have = True
            rec = {k: s.get(k) for k in ("n", "passed", "acc", "avg_out", "cap_hits") if s.get(k) is not None}
            if rec:
                categories[str(cat)] = rec
        if have and total_n > 0:
            n = total_n
            acc = round(100.0 * total_pass / total_n, 2)
            metrics["acc"] = acc
            metrics["passed"] = int(round(total_pass))
    if acc is None:
        acc = _num(data.get("acc"))
        if acc is not None:
            metrics["acc"] = acc
    if n is None:
        n = _parse_int(data.get("n"))
    if n is not None:
        metrics["n"] = n
    primary = acc
    headline = None
    if acc is not None:
        headline = f"{acc:.2f}%" + (f" (n={n})" if n is not None else "")
        if metrics.get("avg_out") is not None:
            headline += f", {metrics['avg_out']:.0f}t"
    record: dict[str, Any] = {
        "suite": "heldout_n1413",
        "present": True,
        "primary": primary,
        "headline": headline,
        "n": n,
        "metrics": metrics,
    }
    if categories:
        record["categories"] = categories
    return record


def _extract_clarity(data: dict[str, Any]) -> dict[str, Any]:
    raw_summary = data.get("summary")
    summary: dict[str, Any] = raw_summary if isinstance(raw_summary, dict) else {}
    raw_overall = summary.get("overall")
    ov: Any = raw_overall if isinstance(raw_overall, dict) else data.get("overall")
    if not isinstance(ov, dict):
        ov = {}
    items = data.get("items")
    n = _parse_int(ov.get("n"))
    clarity = _num(ov.get("clarity_score"))
    metrics: dict[str, Any] = {}
    for k, v in ov.items():
        nv = _num(v)
        if k == "n":
            if n is not None:
                metrics["n"] = n
        elif nv is not None and k not in ("n",):
            metrics[k] = nv
    if n is None and isinstance(items, list):
        n = len(items)
        if n:
            metrics["n"] = n
    if clarity is None and isinstance(items, list) and items:
        vals = [float(x["clarity_score"]) for x in items if isinstance(x, dict) and _num(x.get("clarity_score")) is not None]
        if vals:
            clarity = round(sum(vals) / len(vals), 2)
            metrics["clarity_score"] = clarity
    verdict = None
    gate = data.get("gate")
    if isinstance(gate, dict):
        verdict = gate.get("verdict")
    if verdict:
        metrics["verdict"] = verdict
    headline = None
    if clarity is not None:
        headline = f"clarity {clarity:.2f}/100" + (f" (n={n})" if n is not None else "")
        if verdict:
            headline += f" [{verdict}]"
    elif verdict:
        headline = str(verdict)
    record: dict[str, Any] = {
        "suite": "clarity_48",
        "present": True,
        "primary": clarity,
        "headline": headline,
        "n": n,
        "metrics": metrics,
    }
    if verdict:
        record["verdict"] = verdict
    if isinstance(summary.get("by_lang"), dict):
        record["by_lang"] = summary["by_lang"]
    return record


def _extract_standard(suite: str, data: dict[str, Any]) -> dict[str, Any]:
    raw_summary = data.get("summary")
    summary: dict[str, Any] = raw_summary if isinstance(raw_summary, dict) else {}
    entry: dict[str, Any] | None = None
    if suite in summary and isinstance(summary[suite], dict):
        entry = summary[suite]
    elif summary:
        dict_vals = [v for v in summary.values() if isinstance(v, dict)]
        if len(dict_vals) == 1:
            entry = dict_vals[0]
        elif suite in summary:
            entry = summary[suite]
    items = data.get("items")
    if entry is None and isinstance(items, list) and items:
        rows = [x for x in items if isinstance(x, dict)]
        if rows:
            n_items = len(rows)
            entry = {"n": n_items}
            if any("pass" in x for x in rows):
                entry["acc"] = round(100.0 * sum(1 for x in rows if x.get("pass")) / max(n_items, 1), 2)
            for key, name, nd in (
                ("out_tokens", "avg_out", 1),
                ("reasoning_tokens", "avg_think", 1),
                ("decode_tps", "decode_tps", 1),
                ("spec_avg", "spec_avg", 2),
            ):
                v = _avg_rows(rows, key, nd)
                if v is not None:
                    entry[name] = v
            if any("cap_hit" in x for x in rows):
                entry["cap_pct"] = round(100.0 * sum(1 for x in rows if x.get("cap_hit")) / max(n_items, 1), 2)
    if entry is None:
        entry = {}
    metrics: dict[str, Any] = {}
    for k, v in entry.items():
        nv = _num(v)
        if nv is not None and not isinstance(v, bool):
            metrics[k] = int(nv) if k in ("n", "errors") and nv == int(nv) else nv
        elif v is not None and k in ("verdict", "label", "sub"):
            metrics[k] = v
    n = _parse_int(entry.get("n"))
    if n is None and isinstance(items, list):
        n = len(items)
    acc = _num(entry.get("acc"))
    if acc is None:
        acc = _num(entry.get("prompt_strict"))
    if acc is None:
        acc = _num(entry.get("plus_pass1"))
    if acc is not None:
        metrics["acc"] = acc
    if n is not None:
        metrics["n"] = n
    verdict = entry.get("verdict")
    headline = None
    if suite == "ifeval":
        strict = _num(entry.get("prompt_strict", acc))
        loose = _num(entry.get("prompt_loose"))
        if strict is not None:
            headline = f"{strict:.2f}% strict"
            if loose is not None:
                headline += f" / {loose:.2f}% loose"
            if n is not None:
                headline += f" (n={n})"
            acc = strict
    elif suite in ("humaneval_plus", "mbpp_plus"):
        plus = _num(entry.get("plus_pass1", acc))
        base = _num(entry.get("base_pass1"))
        if plus is not None:
            headline = f"{plus:.2f}% plus"
            if base is not None:
                headline += f" / {base:.2f}% base"
            if n is not None:
                headline += f" (n={n})"
            acc = plus
    elif suite == "aime":
        if acc is not None:
            headline = f"{acc:.2f}%"
            if n is not None:
                headline += f" (n={n})"
            a24 = _num(entry.get("aime2024"))
            a25 = _num(entry.get("aime2025"))
            if a24 is not None or a25 is not None:
                parts = []
                if a24 is not None:
                    parts.append(f"2024:{a24:.1f}%")
                if a25 is not None:
                    parts.append(f"2025:{a25:.1f}%")
                headline += " [" + ", ".join(parts) + "]"
    else:
        if acc is not None:
            headline = f"{acc:.2f}%"
            if n is not None:
                headline += f" (n={n})"
            if _num(entry.get("decode_tps")) is not None:
                headline += f", {float(entry['decode_tps']):.0f} t/s"
    record: dict[str, Any] = {
        "suite": suite,
        "present": True,
        "primary": acc,
        "headline": headline,
        "n": n,
        "metrics": metrics,
    }
    if verdict:
        record["verdict"] = verdict
    return record


def _extract_bfcl(data: dict[str, Any]) -> dict[str, Any]:
    record_base = _extract_standard("bfcl_v4_core", data)
    if record_base.get("primary") is not None:
        return record_base
    parsed = parse_bfcl_scores(data, categories=BFCL_CATEGORIES)
    acc = parsed.get("overall")
    n = parsed.get("n")
    metrics = {k: v for k, v in parsed.items() if k in ("overall", "n") and v is not None}
    if acc is not None:
        metrics["acc"] = acc
    headline = None
    if acc is not None:
        headline = f"{acc:.2f}%" + (f" (n={n})" if n is not None else "")
    record: dict[str, Any] = {
        "suite": "bfcl_v4_core",
        "present": True,
        "primary": acc,
        "headline": headline,
        "n": n,
        "metrics": metrics,
        "categories": parsed.get("categories") or {},
    }
    return record


def _extract_hidden_bugs(data: dict[str, Any]) -> dict[str, Any]:
    modules = data.get("modules") if isinstance(data.get("modules"), dict) else {}
    verdict = data.get("overall_verdict") or data.get("verdict")
    metrics: dict[str, Any] = {}
    total = len(modules) if modules else None
    passed = None
    if modules:
        passed = sum(
            1
            for m in modules.values()
            if isinstance(m, dict) and str(m.get("verdict", "")).upper() == "PASS"
        )
        metrics["pass_modules"] = passed
        metrics["total_modules"] = total
    if verdict is None and total:
        verdict = "PASS" if passed == total else "FAIL"
    hard = data.get("overall_hard_fails")
    if isinstance(hard, list):
        metrics["hard_fails"] = len(hard)
    raw_meta = data.get("meta")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    if _parse_int(meta.get("n_calls")) is not None:
        metrics["n_calls"] = _parse_int(meta.get("n_calls"))
    headline = None
    if verdict is not None:
        headline = str(verdict)
        if total is not None and passed is not None:
            headline += f" ({passed}/{total} modules)"
    record: dict[str, Any] = {
        "suite": "hidden_bugs_9mod",
        "present": True,
        "primary": verdict,
        "headline": headline,
        "n": total,
        "metrics": metrics,
    }
    if verdict is not None:
        record["verdict"] = verdict
    if modules:
        record["module_verdicts"] = {
            str(k): (v.get("verdict") if isinstance(v, dict) else None) for k, v in modules.items()
        }
    return record


def _extract_pairwise(data: dict[str, Any]) -> dict[str, Any]:
    raw_summary = data.get("summary")
    summary: dict[str, Any] = raw_summary if isinstance(raw_summary, dict) else data
    verdict = summary.get("verdict")
    metrics: dict[str, Any] = {}
    for k, v in summary.items():
        nv = _num(v)
        if nv is not None and not isinstance(v, bool):
            metrics[k] = int(nv) if k in ("n", "wins_base_A", "wins_cand_B", "ties", "position_inconsistent") else nv
    n = _parse_int(summary.get("n"))
    wb = _parse_int(summary.get("wins_cand_B"))
    wa = _parse_int(summary.get("wins_base_A"))
    ties = _parse_int(summary.get("ties"))
    headline = None
    if verdict is not None:
        headline = str(verdict)
        if wb is not None and wa is not None:
            headline += f" (B={wb} vs A={wa}"
            if ties is not None:
                headline += f", ties={ties}"
            headline += ")"
        p = _num(summary.get("binomial_p_two_sided"))
        if p is not None:
            headline += f", p={p:.4f}"
    record: dict[str, Any] = {
        "suite": "clarity_pairwise_v2_vs_v3",
        "present": True,
        "primary": verdict,
        "headline": headline,
        "n": n,
        "metrics": metrics,
    }
    if verdict is not None:
        record["verdict"] = verdict
    return record


def _extract_suite_record(suite: str, data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict) or not data:
        return None
    if suite == "heldout_n1413":
        return _extract_heldout(data)
    if suite == "clarity_48":
        return _extract_clarity(data)
    if suite == "bfcl_v4_core":
        return _extract_bfcl(data)
    if suite == "hidden_bugs_9mod":
        return _extract_hidden_bugs(data)
    if suite in SUITES:
        return _extract_standard(suite, data)
    return None


def _load_json_file(path: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _record_from_value(suite: str, value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        path = os.fspath(value)
        if not os.path.isfile(path):
            return None
        value = _load_json_file(path)
        if value is None:
            return None
    if isinstance(value, dict):
        if value.get("present") is True and "headline" in value and "metrics" in value and suite in value.get("suite", ""):
            rec = dict(value)
            rec["suite"] = suite
            return rec
        return _extract_suite_record(suite, value)
    return None


def _record_from_pairwise(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        path = os.fspath(value)
        if not os.path.isfile(path):
            return None
        value = _load_json_file(path)
        if value is None:
            return None
    if isinstance(value, dict):
        if value.get("present") is True and "headline" in value and "metrics" in value:
            return dict(value)
        return _extract_pairwise(value)
    return None


def _ordered_targets(names: list[str]) -> list[str]:
    known = [t for t in ALL_TARGETS if t in names]
    extra = []
    for n in names:
        if n not in ALL_TARGETS and n not in extra:
            extra.append(n)
    return known + extra


def summarize_all_benchmarks(
    root_or_data: Any = LOCAL_ROOT_DEFAULT,
    targets: list[str] | None = None,
    suites: list[str] | None = None,
    pairwise_path: str | None = None,
) -> dict[str, Any]:
    suite_list = list(suites) if suites is not None else list(SUITES)
    results: dict[str, dict[str, dict[str, Any] | None]] = {}
    judge: dict[str, Any] | None = None
    if isinstance(root_or_data, dict):
        data_map = root_or_data
        if isinstance(data_map.get("results"), dict):
            data_map = data_map["results"]
        slash_keys = [str(k) for k in data_map if "/" in str(k)]
        if slash_keys and not any(k in ALL_TARGETS for k in data_map):
            grouped: dict[str, dict[str, Any]] = {}
            for k, v in data_map.items():
                parts = str(k).split("/", 1)
                if len(parts) == 2:
                    grouped.setdefault(parts[0], {})[parts[1]] = v
            data_map = grouped
        known = [str(k) for k in data_map if str(k) in ALL_TARGETS]
        if known:
            inferred = _ordered_targets(known + [str(k) for k in data_map if str(k) not in ALL_TARGETS and str(k) not in {"pairwise_judge", "clarity_pairwise_v2_vs_v3"}])
            target_list = list(targets) if targets is not None else inferred
            for t in target_list:
                tval = data_map.get(t)
                results[t] = {}
                for s in suite_list:
                    val = None
                    if isinstance(tval, dict):
                        val = tval.get(s, tval.get(f"{s}.json"))
                    results[t][s] = _record_from_value(s, val)
        else:
            target_list = list(targets) if targets is not None else ["v3"]
            t = target_list[0]
            results[t] = {}
            for s in suite_list:
                val = data_map.get(s, data_map.get(f"{s}.json"))
                results[t][s] = _record_from_value(s, val)
        judge_val = data_map.get("pairwise_judge")
        if judge_val is None:
            judge_val = data_map.get("clarity_pairwise_v2_vs_v3", data_map.get(_PAIRWISE_FILENAME))
        judge = _record_from_pairwise(judge_val)
    else:
        root = os.fspath(root_or_data) if root_or_data is not None else LOCAL_ROOT_DEFAULT
        discovered: list[str] = []
        if os.path.isdir(root):
            for name in sorted(os.listdir(root)):
                if os.path.isdir(os.path.join(root, name)):
                    discovered.append(name)
        if targets is not None:
            target_list = _ordered_targets([str(t) for t in targets])
        else:
            target_list = _ordered_targets(discovered)
        for t in target_list:
            results[t] = {}
            for s in suite_list:
                fp = os.path.join(root, t, f"{s}.json")
                rec = None
                if os.path.isfile(fp):
                    rec = _record_from_value(s, fp)
                    if rec is not None:
                        rec["source"] = f"{t}/{s}.json"
                results[t][s] = rec
        jp = pairwise_path or os.path.join(root, _PAIRWISE_FILENAME)
        if os.path.isfile(jp):
            judge = _record_from_pairwise(jp)
            if judge is not None:
                judge["source"] = os.path.basename(jp)
    present = 0
    missing = 0
    for t in results:
        for s in suite_list:
            if results[t].get(s) is None:
                missing += 1
            else:
                present += 1
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "targets": target_list,
        "suites": suite_list,
        "results": results,
        "pairwise_judge": judge,
        "present_count": present,
        "missing_count": missing,
    }


def _md_cell(value: Any) -> str:
    if value is None:
        return "—"
    s = str(value).replace("|", "\\|").replace("\n", " ").strip()
    return s if s else "—"


def _fmt_metric(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if abs(v) >= 1000:
            return f"{v:.1f}"
        if v != 0 and abs(v) < 0.001:
            return f"{v:.6f}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def render_markdown_report(
    summary_or_data: Any,
    targets: list[str] | None = None,
    suites: list[str] | None = None,
) -> str:
    if isinstance(summary_or_data, dict) and {"results", "targets", "suites"} <= set(summary_or_data):
        summary = summary_or_data
    else:
        summary = summarize_all_benchmarks(summary_or_data, targets=targets, suites=suites)
    target_list = list(summary.get("targets") or [])
    suite_list = list(summary.get("suites") or list(SUITES))
    lines = [
        "# Qwen4 EXL3 Lab — Full Benchmark Summary",
        "",
        f"Generated: {summary.get('generated_at') or '—'}",
        "",
    ]
    if target_list:
        lines.append("| Benchmark | " + " | ".join(target_list) + " |")
        lines.append("|---|" + "|".join("---" for _ in target_list) + "|")
        for s in suite_list:
            cells = []
            for t in target_list:
                rec = ((summary.get("results") or {}).get(t) or {}).get(s)
                cells.append(_md_cell(rec.get("headline") if rec else None))
            lines.append(f"| `{s}` | " + " | ".join(cells) + " |")
    else:
        lines.append("_No benchmark results found._")
    lines += ["", "## Blind Pairwise Clarity Judge (`v2` base vs `v3` candidate)", ""]
    judge = summary.get("pairwise_judge")
    if judge:
        lines.append(_md_cell(judge.get("headline")))
        metrics = judge.get("metrics") or {}
        if metrics:
            lines += ["", "| Metric | Value |", "|---|---:|"]
            for k in sorted(metrics):
                lines.append(f"| `{k}` | {_md_cell(_fmt_metric(metrics[k]))} |")
    else:
        lines.append("—")
    lines += ["", "## Details", ""]
    if target_list:
        for t in target_list:
            lines.append(f"### `{t}`")
            lines.append("")
            any_row = False
            for s in suite_list:
                rec = ((summary.get("results") or {}).get(t) or {}).get(s)
                if not rec:
                    lines.append(f"- `{s}`: —")
                    continue
                any_row = True
                text = f"- `{s}`: {_md_cell(rec.get('headline'))}"
                metrics = rec.get("metrics") or {}
                extra = [
                    f"{k}={_fmt_metric(v)}"
                    for k, v in metrics.items()
                    if k not in {"acc", "n", "verdict"} and isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if extra:
                    text += " — " + ", ".join(extra)
                lines.append(text)
                cats = rec.get("categories")
                if isinstance(cats, dict) and cats:
                    cat_parts = []
                    for ck in sorted(cats):
                        cv = cats[ck]
                        if isinstance(cv, dict):
                            cv = cv.get("acc")
                        if cv is not None:
                            cat_parts.append(f"{ck}={float(cv):.2f}")
                    if cat_parts:
                        lines.append("  - categories: " + ", ".join(cat_parts))
            if not any_row:
                lines.append("- —")
            lines.append("")
    else:
        lines.append("—")
    return "\n".join(lines).rstrip() + "\n"


def run_dry_run() -> int:
    targets = parse_targets("v3,v2,orig")
    assert targets == ["v3", "v2", "orig"]
    suites = parse_suites("all")
    assert len(suites) == 11
    assert parse_suites("clarity_48,hidden_bugs_9mod") == ["clarity_48", "hidden_bugs_9mod"]
    help_all = "--tool-call-parser {aider,hermes,qwen3_xml,qwen3_coder,qwen3_coder_legacy}"
    assert pick_tool_call_parser(help_all) == "qwen3_coder"
    assert pick_tool_call_parser("{hermes,qwen3_xml}") == "qwen3_xml"
    assert pick_tool_call_parser("{aider,hermes}") == "hermes"
    assert pick_tool_call_parser("{aider,mistral}") is None
    picked = pick_tool_call_parser(help_all)
    qcmd = build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", picked, vllm_bin="/content/vllm-venv/bin/vllm")
    qtxt = " ".join(qcmd)
    for flag in (
        "--served-model-name base",
        "--host 127.0.0.1",
        "--port 8000",
        "--trust-remote-code",
        "--tensor-parallel-size 1",
        "--max-model-len 36864",
        "--max-num-seqs 32",
        "--gpu-memory-utilization 0.92",
        "--language-model-only",
        "--reasoning-parser qwen4",
        "--generation-config vllm",
        "--seed 0",
        "--enable-auto-tool-choice",
        "--tool-call-parser qwen3_coder",
        '--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
    ):
        assert flag in qtxt, flag
    qcmd_nospec = build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", picked, use_spec=False)
    assert "--speculative-config" not in qcmd_nospec
    jcmd = build_judge_vllm_cmd("/tmp/judge_nemo")
    jtxt = " ".join(jcmd)
    for flag in (
        "--served-model-name judge",
        "--max-model-len 8192",
        "--max-num-seqs 32",
        "--gpu-memory-utilization 0.88",
        "--generation-config vllm",
        "--seed 0",
    ):
        assert flag in jtxt, flag
    assert "--language-model-only" not in jcmd
    assert "--reasoning-parser" not in jcmd
    assert "qwen4" not in jtxt
    url = DEFAULT_URL
    out_dir = "/tmp/dryrun_local"
    cmds = build_all_suite_commands(url=url, out_dir=out_dir, workers=24, mmlu_pro_per_cat=100, mmmlu_de_size=500)
    assert set(cmds) == set(SUITES)
    htxt = " ".join(cmds["heldout_n1413"])
    assert "eval/eval_heldout_gate_v2.py" in htxt and "--mode full" in htxt
    ctxt = " ".join(cmds["clarity_48"])
    for flag in ("--workers 24", "--thinking-budget 0", "--max-tokens 1536", "--system-preset none", "--model base"):
        assert flag in ctxt, flag
    for bench, mt, worker_flag in (
        ("humaneval_plus", 2048, "--workers 24"),
        ("mbpp_plus", 2048, "--workers 24"),
        ("ifeval", 2048, "--workers 24"),
        ("aime", 4096, "--workers 24"),
        ("mmlu_pro", 2048, "--workers 24"),
        ("mmmlu_de", 2048, "--workers 24"),
    ):
        txt = " ".join(cmds[bench])
        assert f"--benchmarks {bench}" in txt
        assert f"--max-tokens {mt}" in txt
        assert worker_flag in txt
        assert "scripts/eval_standard_benchmarks.py" in txt
    assert "--mmlu-pro-per-cat 100" in " ".join(cmds["mmlu_pro"])
    assert "--mmmlu-de-size 500" in " ".join(cmds["mmmlu_de"])
    btxt = " ".join(cmds["bigcodebench_hard"])
    for flag in (
        "--split v0.1.4",
        "--prompt-mode instruct",
        "--thinking-budget 0",
        "--max-tokens 2048",
        "--workers 24",
    ):
        assert flag in btxt, flag
    bfcl_cmds = cmds["bfcl_v4_core"]
    assert isinstance(bfcl_cmds, list) and len(bfcl_cmds) == 2
    assert bfcl_cmds[0][1] == "generate" and bfcl_cmds[1][1] == "evaluate"
    bf_txt = " ".join(" ".join(c) for c in bfcl_cmds)
    assert "--num-threads 24" in bf_txt
    assert BFCL_CATEGORIES_CSV in bf_txt
    assert "--skip-server-setup" in bf_txt
    hb_txt = " ".join(cmds["hidden_bugs_9mod"])
    for flag in ("--mode tierA-full", "--max-tokens 2048", "--thinking-budget 0", "--model base"):
        assert flag in hb_txt, flag
    pj_txt = " ".join(
        build_pairwise_judge_cmd(
            "/tmp/bench/v2/clarity_48.json",
            "/tmp/bench/v3/clarity_48.json",
            out="/tmp/bench/clarity_pairwise_v2_vs_v3.json",
            workers=24,
            judge_url=url,
            judge_model="judge",
            strip_markdown_mode="always",
        )
    )
    for flag in (
        "--judge-url http://127.0.0.1:8000",
        "--judge-model judge",
        "--strip-markdown-mode always",
        "--workers 24",
        "--out /tmp/bench/clarity_pairwise_v2_vs_v3.json",
    ):
        assert flag in pj_txt, flag
    csv_fixture = "Rank,Overall Acc,Model,Python Simple AST,Multiple AST\n1,75.00%,base,80.00%,70.00%\n"
    bf_csv = parse_bfcl_scores(csv_fixture)
    assert bf_csv["overall"] == 75.0
    assert bf_csv["categories"]["simple_python"] == 80.0
    assert bf_csv["categories"]["multiple"] == 70.0
    bf_json = parse_bfcl_scores(
        {"summary": {"bfcl_v4_core": {"acc": 66.67, "n": 150, "categories": {"simple_python": 70.0}}}},
        categories=BFCL_CATEGORIES,
    )
    assert bf_json["overall"] == 66.67
    synthetic = {
        "v3": {
            "heldout_n1413": {
                "items": [
                    {"cat": "math500", "pass": True, "out_tokens": 100, "cap_hit": False},
                    {"cat": "math500", "pass": False, "out_tokens": 200, "cap_hit": True},
                ]
            },
            "clarity_48": {"summary": {"overall": {"n": 48, "clarity_score": 78.5}}, "gate": {"verdict": "PASS"}},
            "aime": {"summary": {"aime": {"n": 60, "acc": 36.67, "avg_out": 500.0, "decode_tps": 200.0}}},
            "bfcl_v4_core": {"summary": {"bfcl_v4_core": {"acc": 55.5, "n": 120}}},
            "hidden_bugs_9mod": {
                "overall_verdict": "PASS",
                "modules": {"A1.1": {"verdict": "PASS"}, "A1.3": {"verdict": "PASS"}},
                "meta": {"n_calls": 10},
            },
        },
        "v2": {"clarity_48": {"summary": {"overall": {"n": 48, "clarity_score": 75.0}}}},
    }
    summary = summarize_all_benchmarks(synthetic, targets=["v3", "v2"], suites=suites)
    assert summary["results"]["v3"]["heldout_n1413"]["primary"] == 50.0
    assert summary["results"]["v3"]["clarity_48"]["primary"] == 78.5
    assert summary["results"]["v3"]["aime"]["primary"] == 36.67
    assert summary["results"]["v3"]["humaneval_plus"] is None
    assert summary["results"]["v2"]["heldout_n1413"] is None
    rendered = render_markdown_report(summary)
    assert "—" in rendered
    assert "50.00%" in rendered
    assert "78.50/100" in rendered
    assert "| `aime` | 36.67% (n=60)" in rendered
    assert "| `humaneval_plus` | —" in rendered
    summary["pairwise_judge"] = _extract_pairwise(
        {"summary": {"n": 48, "wins_base_A": 10, "wins_cand_B": 30, "ties": 8, "binomial_p_two_sided": 0.001, "verdict": "PASS"}}
    )
    rendered = render_markdown_report(summary)
    assert "B=30 vs A=10" in rendered
    print("COLAB FULL-BENCHMARKS DRY-RUN PASS")
    print(f"  targets={targets} suites={len(suites)} workers=24")
    print(f"  qwen4_cmd={' '.join(qcmd)}")
    print(f"  judge_cmd={' '.join(jcmd)}")
    return 0


def run_cmd(
    cmd: list[str] | str,
    *,
    cwd: str | None = None,
    env_extra: dict[str, str] | None = None,
    check: bool = True,
) -> int:
    is_shell = isinstance(cmd, str)
    shown = cmd if is_shell else shlex.join(cmd)
    log(f">>> {shown}")
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(
        cmd,
        shell=is_shell,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def ensure_repo(repo: str) -> None:
    if not os.path.isdir(repo):
        run_cmd(["git", "clone", "--depth", "1", REPO_URL, repo], check=True)
        return
    if os.path.isdir(os.path.join(repo, ".git")):
        run_cmd(["git", "-C", repo, "fetch", "--depth", "1", "origin", "main"], check=False)
        run_cmd(["git", "-C", repo, "reset", "--hard", "origin/main"], check=False)


def ensure_base_deps() -> None:
    probe = [
        sys.executable,
        "-c",
        "import transformers, huggingface_hub, safetensors; from importlib.metadata import version; "
        "v=version('transformers').split('.'); raise SystemExit(0 if (int(v[0])>5 or (int(v[0])==5 and int(v[1])>=26)) else 1)",
    ]
    if subprocess.call(probe, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        return
    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "transformers>=5.26.0",
            "peft",
            "bitsandbytes",
            "accelerate",
            "huggingface_hub",
            "safetensors",
            "sentencepiece",
            "tiktoken",
            "xgrammar",
        ]
    )


def setup_vllm_venv(venv: str, spec: str = "nightly") -> tuple[str, str]:
    if not os.path.isabs(venv):
        venv = "/content/vllm-venv"
    vpy = os.path.join(venv, "bin", "python")
    vbin = os.path.join(venv, "bin", "vllm")
    want_nightly = spec in ("nightly", "vllm-nightly")
    if want_nightly:
        ready = (
            "import vllm, transformers; "
            "from vllm.model_executor.models.registry import ModelRegistry; "
            "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; "
            "ok=('Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()) "
            "and ('qwen4_moe' in CONFIG_MAPPING); raise SystemExit(0 if ok else 1)"
        )
    else:
        ver = spec.split("==")[-1]
        ready = f"import vllm, sys; sys.exit(0 if vllm.__version__=='{ver}' else 1)"
    if os.path.isfile(vpy) and os.path.isfile(vbin):
        probe = subprocess.run([vpy, "-c", ready], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if probe.returncode == 0:
            log(f"reusing {venv} ({spec})")
            return vbin, vpy
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if not os.path.isfile(vpy):
        run_cmd(["uv", "venv", "--clear", "--python", "3.12", venv])
    if want_nightly:
        run_cmd(
            [
                "uv",
                "pip",
                "install",
                "--python",
                vpy,
                "--pre",
                "-U",
                "vllm",
                "--extra-index-url",
                "https://wheels.vllm.ai/nightly",
                "--index-strategy",
                "unsafe-best-match",
                "transformers>=5.26.0",
                "tiktoken",
                "sentencepiece",
                "huggingface_hub",
                "hf_transfer",
            ]
        )
    else:
        run_cmd(
            [
                "uv",
                "pip",
                "install",
                "--python",
                vpy,
                spec,
                "tiktoken",
                "sentencepiece",
                "huggingface_hub",
                "hf_transfer",
            ]
        )
    return vbin, vpy


def probe_vllm_tool_parser(vllm_bin: str) -> str | None:
    try:
        p = subprocess.run(
            [vllm_bin, "serve", "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        text = p.stdout or ""
        picked = pick_tool_call_parser(text)
        log(f"vLLM tool-call parser probe -> {picked!r}")
        return picked
    except Exception as e:
        log(f"vLLM tool-call parser probe failed: {type(e).__name__}: {e}")
        return None


def _wait_port_free(port: int, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return True
        time.sleep(1.0)
    return False


def _ensure_port_free(port: int) -> None:
    if _wait_port_free(port, timeout_s=1.0):
        return
    log(f"port {port} busy -> clearing stale vllm server")
    for cmd in (["fuser", "-k", f"{port}/tcp"], ["bash", "-c", "pkill -f 'vllm serve' || true"]):
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        except Exception:
            pass
    if not _wait_port_free(port, timeout_s=60.0):
        raise RuntimeError(f"port {port} is still in use")


class VllmServer:
    def __init__(self, proc: subprocess.Popen[str], log_fh: Any, log_path: str, url: str):
        self.p = proc
        self.fh = log_fh
        self.log_path = log_path
        self.url = url

    def wait_ready(self, timeout_s: float = 3600.0) -> bool:
        t0 = time.time()
        last = 0.0
        while time.time() - t0 < timeout_s:
            if self.p.poll() is not None:
                log(f"vLLM exited early rc={self.p.returncode}")
                self.tail(40)
                return False
            try:
                with urllib.request.urlopen(f"{self.url}/v1/models", timeout=5) as resp:
                    if resp.status == 200:
                        log(f"vLLM ready after {(time.time() - t0) / 60:.1f} min")
                        return True
            except Exception:
                pass
            if time.time() - last > 120:
                last = time.time()
                self.tail(3)
            time.sleep(8)
        log("vLLM readiness timeout")
        self.tail(40)
        return False

    def tail(self, n: int = 20) -> None:
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()[-n:]
            for ln in lines:
                print(f"  | {ln}", flush=True)
        except Exception:
            pass

    def stop(self) -> None:
        if self.p.poll() is None:
            killpg = getattr(os, "killpg", None)
            sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
            try:
                if killpg is not None:
                    killpg(self.p.pid, signal.SIGTERM)
                else:
                    self.p.terminate()
                self.p.wait(timeout=90)
            except Exception:
                try:
                    if killpg is not None:
                        killpg(self.p.pid, sigkill)
                    else:
                        self.p.kill()
                except Exception:
                    pass
        try:
            self.fh.close()
        except Exception:
            pass

    def __enter__(self) -> "VllmServer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def start_vllm_process(cmd: list[str], log_path: str, url: str, port: int, timeout_s: float = 3600.0) -> VllmServer:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    _ensure_port_free(port)
    log(">>> " + shlex.join(cmd))
    fh = open(log_path, "w", encoding="utf-8")
    env = dict(os.environ)
    env.setdefault("VLLM_LOGGING_LEVEL", "INFO")
    proc = subprocess.Popen(
        cmd,
        stdout=fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
        text=True,
    )
    srv = VllmServer(proc, fh, log_path, url)
    if not srv.wait_ready(timeout_s=timeout_s):
        srv.stop()
        raise RuntimeError(f"vLLM failed to become ready ({log_path})")
    return srv


def start_qwen4_server(
    model_dir: str,
    *,
    vllm_bin: str,
    tool_parser: str | None,
    logs_dir: str,
    port: int = 8000,
    tag: str = "qwen4",
) -> VllmServer:
    url = f"http://127.0.0.1:{port}"
    last_err: Exception | None = None
    for use_spec in (True, False):
        cmd = build_qwen4_vllm_cmd(
            model_dir,
            tool_parser,
            port=port,
            use_spec=use_spec,
            vllm_bin=vllm_bin,
        )
        log_path = os.path.join(logs_dir, f"vllm_{tag}_{'spec' if use_spec else 'nospec'}.log")
        try:
            return start_vllm_process(cmd, log_path, url, port, timeout_s=3600.0)
        except Exception as e:
            last_err = e
            log(f"Qwen4 server failed with use_spec={use_spec}: {e}")
            _wait_port_free(port, timeout_s=30.0)
    raise RuntimeError(f"Qwen4 vLLM server failed with and without MTP spec: {last_err}")


def start_judge_server(
    judge_dir: str,
    *,
    vllm_bin: str,
    logs_dir: str,
    port: int = 8000,
) -> VllmServer:
    cmd = build_judge_vllm_cmd(judge_dir, port=port, vllm_bin=vllm_bin)
    url = f"http://127.0.0.1:{port}"
    log_path = os.path.join(logs_dir, "vllm_judge.log")
    return start_vllm_process(cmd, log_path, url, port, timeout_s=2400.0)


def _snapshot_download(repo_id: str, tok: str, allow_patterns: list[str] | None = None) -> str:
    from huggingface_hub import snapshot_download

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            kwargs: dict[str, Any] = {"repo_id": repo_id, "token": tok, "max_workers": 16}
            if allow_patterns:
                kwargs["allow_patterns"] = allow_patterns
            return snapshot_download(**kwargs)
        except Exception as e:
            last_err = e
            log(f"snapshot_download {repo_id} failed ({type(e).__name__}: {e}); retry {attempt + 1}/3")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"snapshot_download failed for {repo_id}: {last_err}")


def _fetch_adapter_dir(repo_id: str, subdir: str, local_dir: str, tok: str) -> str:
    cfg = os.path.join(local_dir, "adapter_config.json")
    weights = os.path.join(local_dir, "adapter_model.safetensors")
    if os.path.isfile(cfg) and os.path.isfile(weights):
        return local_dir
    patterns = [f"{subdir}/*"] if subdir else None
    snap = _snapshot_download(repo_id, tok, allow_patterns=patterns)
    src = os.path.join(snap, subdir) if subdir else snap
    if not os.path.isfile(os.path.join(src, "adapter_config.json")):
        raise FileNotFoundError(f"adapter_config.json missing under {src} ({repo_id}:{subdir})")
    os.makedirs(local_dir, exist_ok=True)
    shutil.copytree(src, local_dir, dirs_exist_ok=True)
    return local_dir


def _has_merged_index(model_dir: str) -> bool:
    return os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json"))


def _merge_lora_bf16(repo: str, base_dir: str, lora_dir: str, out_dir: str) -> None:
    if _has_merged_index(out_dir):
        log(f"reusing merged BF16 {out_dir}")
        return
    log(f"merging BF16 {base_dir} + {lora_dir} -> {out_dir}")
    run_cmd(
        [
            sys.executable,
            "-u",
            os.path.join(repo, "training", "merge_lora_to_bf16.py"),
            "--base-dir",
            base_dir,
            "--lora-dir",
            lora_dir,
            "--out-dir",
            out_dir,
        ],
        cwd=repo,
        env_extra={"PYTHONPATH": repo},
    )
    if not _has_merged_index(out_dir):
        raise RuntimeError(f"merge did not produce model.safetensors.index.json in {out_dir}")


def ensure_v2_model(repo: str, tok: str) -> str:
    if _has_merged_index(MERGED_V2):
        log(f"reusing existing {MERGED_V2} (0s)")
        return MERGED_V2
    log(f"building {MERGED_V2} via colab_run_c5_merge_mtp.py")
    env = dict(os.environ)
    env.update(
        {
            "C5_ADAPTER_REPO": V2_ADAPTER_REPO,
            "C5_ADAPTER_SUBDIR": V2_ADAPTER_SUBDIR,
            "C5_MERGED_DIR": MERGED_V2,
            "C5_RUN_MTP_CHECK": "0",
        }
    )
    p = subprocess.Popen(
        [sys.executable, "-u", os.path.join(repo, "scripts", "colab_run_c5_merge_mtp.py")],
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0 or not _has_merged_index(MERGED_V2):
        raise RuntimeError(f"v2 merge failed rc={rc}")
    return MERGED_V2


def ensure_v3_model(repo: str, tok: str) -> str:
    if _has_merged_index(MERGED_V3):
        log(f"reusing existing {MERGED_V3} (0s)")
        return MERGED_V3
    if not _has_merged_index(MERGED_V2):
        v1_dir = _snapshot_download(V1_MODEL, tok)
        adapter_v2_local = "/content/c3v2_c2_gdn0x_r64"
        adapter_v2 = _fetch_adapter_dir(V2_ADAPTER_REPO, V2_ADAPTER_SUBDIR, adapter_v2_local, tok)
        _merge_lora_bf16(repo, v1_dir, adapter_v2, MERGED_V2)
    else:
        log(f"reusing {MERGED_V2} as v3 base")
    stage_a_local = "/content/v3_stageA_twozone_opsdc"
    stage_a = _fetch_adapter_dir(V3_ADAPTER_REPO, STAGE_A_SUBDIR, stage_a_local, tok)
    if not _has_merged_index(MERGED_V3_STAGE_A):
        _merge_lora_bf16(repo, MERGED_V2, stage_a, MERGED_V3_STAGE_A)
    else:
        log(f"reusing {MERGED_V3_STAGE_A}")
    stage_b_local = "/content/v3_stageB_clarity_cpo"
    stage_b = _fetch_adapter_dir(V3_ADAPTER_REPO, STAGE_B_SUBDIR, stage_b_local, tok)
    _merge_lora_bf16(repo, MERGED_V3_STAGE_A, stage_b, MERGED_V3)
    shutil.rmtree(MERGED_V3_STAGE_A, ignore_errors=True)
    return MERGED_V3


def ensure_orig_model(tok: str) -> str:
    return _snapshot_download(ORIG_MODEL, tok)


def prepare_target_model(target: str, repo: str, tok: str) -> str:
    if target == "v3":
        return ensure_v3_model(repo, tok)
    if target == "v2":
        return ensure_v2_model(repo, tok)
    if target == "orig":
        return ensure_orig_model(tok)
    raise ValueError(f"unknown target {target!r}")


def _valid_json_file(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def _try_download_file(repo_id: str, remote: str, dst: str, tok: str) -> bool:
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=repo_id, filename=remote, repo_type="dataset", token=tok)
        if not _valid_json_file(cached):
            return False
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        shutil.copyfile(cached, dst)
        return _valid_json_file(dst)
    except Exception:
        return False


def gate_assets_for(suite: str, target: str) -> list[str]:
    if suite == "heldout_n1413":
        path = HELDOUT_GATE_FILES.get(target)
        return [path] if path else []
    if suite == "clarity_48":
        return list(CLARITY_GATE_FILES.get(target, ()))
    return []


def _legacy_local_for_gate(remote: str) -> str:
    return os.path.join("/content/gate/results", os.path.basename(remote))


def _upload_file(api: Any, assets_repo: str, local_path: str, remote_path: str, desc: str) -> None:
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=remote_path,
                repo_id=assets_repo,
                repo_type="dataset",
                commit_message=f"benchmarks_v3: {desc}",
            )
            log(f"uploaded {local_path} -> {assets_repo}:{remote_path}")
            return
        except Exception as e:
            last_err = e
            log(f"upload {remote_path} failed ({type(e).__name__}: {e}); retry {attempt + 1}/4")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"upload failed for {remote_path}: {last_err}")


def _ensure_bfcl_venv(venv: str = BFCL_VENV) -> tuple[str, str]:
    bfcl_bin = os.path.join(venv, "bin", "bfcl")
    if os.path.isfile(bfcl_bin):
        return bfcl_bin, os.path.join(venv, "bin", "python")
    log(f"creating isolated BFCL venv at {venv}")
    run_cmd([sys.executable, "-m", "venv", venv])
    vpy = os.path.join(venv, "bin", "python")
    run_cmd([vpy, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    run_cmd([vpy, "-m", "pip", "install", "-q", "bfcl-eval", "soundfile"])
    if not os.path.isfile(bfcl_bin):
        raise RuntimeError(f"bfcl CLI missing after install at {bfcl_bin}")
    return bfcl_bin, vpy


def _write_bfcl_runtime(work_dir: str, model_dir: str, port: int) -> str:
    shim_dir = os.path.join(work_dir, "py_shim")
    os.makedirs(shim_dir, exist_ok=True)
    env_lines = [
        "LOCAL_SERVER_ENDPOINT=127.0.0.1",
        f"LOCAL_SERVER_PORT={port}",
        f"OPENAI_BASE_URL=http://127.0.0.1:{port}/v1",
        "OPENAI_API_KEY=sk-local",
        f"REMOTE_OPENAI_BASE_URL=http://127.0.0.1:{port}/v1",
        "REMOTE_OPENAI_API_KEY=sk-local",
        f"REMOTE_OPENAI_TOKENIZER_PATH={model_dir}",
    ]
    with open(os.path.join(work_dir, ".env"), "w", encoding="utf-8") as f:
        f.write("\n".join(env_lines) + "\n")
    # Register 'base' with BFCL's pure OpenAI-compatible FC handler so vLLM/nefon
    # apply Qwen4's real native chat template & --enable-auto-tool-choice parser.
    sitecustomize = (
        "try:\n"
        "    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig\n"
        "    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler\n"
        "    if 'base' not in MODEL_CONFIG_MAPPING:\n"
        "        MODEL_CONFIG_MAPPING['base'] = ModelConfig(\n"
        "            model_name='base', display_name='Qwen4 BF16 (base FC)', url='local',\n"
        "            org='local', license='local', model_handler=OpenAICompletionsHandler,\n"
        "            is_fc_model=True, underscore_to_dot=True)\n"
        "except Exception:\n"
        "    pass\n"
    )
    with open(os.path.join(shim_dir, "sitecustomize.py"), "w", encoding="utf-8") as f:
        f.write(sitecustomize)
    return shim_dir


def run_bfcl_v4_core(
    target: str,
    out_path: str,
    *,
    repo: str,
    url: str,
    workers: int,
    model_dir: str,
    bfcl_bin: str | None = None,
    bfcl_model: str = "base",
) -> None:
    bfcl_bin = bfcl_bin or os.path.join(BFCL_VENV, "bin", "bfcl")
    work_dir = os.path.join(os.path.dirname(os.path.abspath(out_path)), "bfcl_v4_core_work")
    os.makedirs(work_dir, exist_ok=True)
    port_match = re.search(r":(\d+)", url)
    port = int(port_match.group(1)) if port_match else 8000
    shim_dir = _write_bfcl_runtime(work_dir, model_dir, port)
    env = dict(os.environ)
    env["BFCL_PROJECT_ROOT"] = work_dir
    env["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    env["OPENAI_API_KEY"] = "sk-local"
    base_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = shim_dir + (os.pathsep + base_pp if base_pp else "")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    cmds = build_bfcl_v4_core_cmd(
        bfcl_bin,
        model=bfcl_model,
        categories=BFCL_CATEGORIES,
        workers=workers,
        work_dir=work_dir,
        result_dir="result",
        score_dir="score",
    )
    for cmd in cmds:
        cenv = dict(env)
        cenv["PYTHONPATH"] = shim_dir + os.pathsep + repo + (
            os.pathsep + base_pp if base_pp else ""
        )
        rc = run_cmd(cmd, cwd=work_dir, env_extra=cenv, check=False)
        if rc != 0:
            raise RuntimeError(f"bfcl command failed rc={rc}: {shlex.join(cmd)}")
    score_dir = os.path.join(work_dir, "score")
    parsed = parse_bfcl_scores(score_dir, categories=BFCL_CATEGORIES, model_name=bfcl_model)
    if parsed.get("overall") is None and not any(v is not None for v in (parsed.get("categories") or {}).values()):
        raise RuntimeError(f"BFCL evaluation produced no parseable scores in {score_dir}")
    summary_entry = {
        "acc": parsed.get("overall"),
        "n": parsed.get("n"),
        "categories": parsed.get("categories") or {},
        "counts": parsed.get("counts") or {},
    }
    out_obj = {
        "meta": {
            "benchmark": "bfcl_v4_core",
            "target": target,
            "url": url,
            "model": bfcl_model,
            "categories": list(BFCL_CATEGORIES),
            "workers": workers,
            "score_dir": score_dir,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sources": parsed.get("sources") or [],
        },
        "summary": {"bfcl_v4_core": summary_entry},
        "items": [
            {"category": k, "acc": v, "n": (parsed.get("counts") or {}).get(k)}
            for k, v in sorted((parsed.get("categories") or {}).items())
        ],
        "raw_columns": parsed.get("raw_columns") or {},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    log(f"BFCL V4 Core saved -> {out_path} ({summary_entry['acc']}%)")


def execute_suite(
    suite: str,
    target: str,
    *,
    repo: str,
    local_root: str,
    url: str,
    workers: int,
    mmlu_pro_per_cat: int,
    mmmlu_de_size: int,
    model_dir: str,
) -> str:
    out_path = os.path.join(local_root, target, f"{suite}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if suite == "bfcl_v4_core":
        bfcl_bin, _ = _ensure_bfcl_venv()
        run_bfcl_v4_core(
            target,
            out_path,
            repo=repo,
            url=url,
            workers=workers,
            model_dir=model_dir,
            bfcl_bin=bfcl_bin,
        )
        return out_path
    cmd = build_suite_cmd(
        suite,
        url=url,
        out=out_path,
        workers=workers,
        model="base",
        label=f"{target}_{suite}",
        mmlu_pro_per_cat=mmlu_pro_per_cat,
        mmmlu_de_size=mmmlu_de_size,
        python_bin=sys.executable,
    )
    assert isinstance(cmd, list) and all(isinstance(x, str) for x in cmd)
    env = dict(os.environ)
    base_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo + (os.pathsep + base_pp if base_pp else "")
    rc = run_cmd(cmd, cwd=repo, env_extra=env, check=False)
    if not _valid_json_file(out_path):
        raise RuntimeError(f"suite {suite} produced no valid JSON at {out_path} (rc={rc})")
    if rc != 0:
        log(f"suite {suite} exited rc={rc} but produced valid JSON -> keeping output")
    return out_path


def _existing_gate_into_local(suite: str, target: str, out_path: str, tok: str, assets_repo: str = ASSETS_REPO_DEFAULT) -> bool:
    for remote in gate_assets_for(suite, target):
        legacy = _legacy_local_for_gate(remote)
        if os.path.isfile(legacy) and _valid_json_file(legacy):
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            shutil.copyfile(legacy, out_path)
            log(f"reused local legacy gate {legacy} -> {out_path}")
            return True
        if _try_download_file(assets_repo, remote, out_path, tok):
            log(f"reused HF gate {remote} -> {out_path}")
            return True
    return False


def _download_remote_result(assets_repo: str, prefix: str, target: str, suite: str, out_path: str, tok: str) -> bool:
    remote = f"{prefix}/{target}/{suite}.json"
    if _try_download_file(assets_repo, remote, out_path, tok):
        log(f"reused HF benchmark {remote} -> {out_path}")
        return True
    return False


def _ensure_clarity_available(
    target: str,
    *,
    repo: str,
    local_root: str,
    assets_repo: str,
    prefix: str,
    tok: str,
    workers: int,
    vllm_bin: str,
    tool_parser: str | None,
    logs_dir: str,
    api: Any = None,
) -> str:
    out_path = os.path.join(local_root, target, "clarity_48.json")
    if _valid_json_file(out_path):
        return out_path
    if _download_remote_result(assets_repo, prefix, target, "clarity_48", out_path, tok):
        return out_path
    if _existing_gate_into_local("clarity_48", target, out_path, tok, assets_repo):
        if api is not None:
            _upload_file(api, assets_repo, out_path, f"{prefix}/{target}/clarity_48.json", f"{target}/clarity_48")
        return out_path
    model_dir = prepare_target_model(target, repo, tok)
    with start_qwen4_server(
        model_dir,
        vllm_bin=vllm_bin,
        tool_parser=tool_parser,
        logs_dir=logs_dir,
        tag=f"{target}_clarity",
    ):
        execute_suite(
            "clarity_48",
            target,
            repo=repo,
            local_root=local_root,
            url=DEFAULT_URL,
            workers=workers,
            mmlu_pro_per_cat=100,
            mmmlu_de_size=500,
            model_dir=model_dir,
        )
    if api is not None:
        _upload_file(api, assets_repo, out_path, f"{prefix}/{target}/clarity_48.json", f"{target}/clarity_48")
    return out_path


def run_pairwise_judge_flow(
    *,
    repo: str,
    local_root: str,
    assets_repo: str,
    prefix: str,
    tok: str,
    workers: int,
    vllm_bin: str,
    tool_parser: str | None,
    logs_dir: str,
    judge_model: str,
    api: Any,
) -> str:
    v2_clar = _ensure_clarity_available(
        "v2",
        repo=repo,
        local_root=local_root,
        assets_repo=assets_repo,
        prefix=prefix,
        tok=tok,
        workers=workers,
        vllm_bin=vllm_bin,
        tool_parser=tool_parser,
        logs_dir=logs_dir,
        api=api,
    )
    v3_clar = _ensure_clarity_available(
        "v3",
        repo=repo,
        local_root=local_root,
        assets_repo=assets_repo,
        prefix=prefix,
        tok=tok,
        workers=workers,
        vllm_bin=vllm_bin,
        tool_parser=tool_parser,
        logs_dir=logs_dir,
        api=api,
    )
    judge_dir = _snapshot_download(judge_model, tok)
    out_path = os.path.join(local_root, _PAIRWISE_FILENAME)
    with start_judge_server(judge_dir, vllm_bin=vllm_bin, logs_dir=logs_dir):
        cmd = build_pairwise_judge_cmd(
            v2_clar,
            v3_clar,
            out=out_path,
            workers=workers,
            judge_url=DEFAULT_URL,
            judge_model="judge",
            strip_markdown_mode="always",
            python_bin=sys.executable,
        )
        env = dict(os.environ)
        base_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = repo + (os.pathsep + base_pp if base_pp else "")
        rc = run_cmd(cmd, cwd=repo, env_extra=env, check=False)
        if not _valid_json_file(out_path):
            raise RuntimeError(f"pairwise judge produced no JSON at {out_path} (rc={rc})")
        if rc not in (0, 2):
            log(f"pairwise judge rc={rc} (output kept)")
    _upload_file(
        api,
        assets_repo,
        out_path,
        f"{prefix}/{_PAIRWISE_FILENAME}",
        _PAIRWISE_FILENAME,
    )
    return out_path


def write_and_upload_summary(
    *,
    local_root: str,
    targets: list[str],
    assets_repo: str,
    prefix: str,
    api: Any,
) -> tuple[dict[str, Any], str]:
    summary = summarize_all_benchmarks(local_root, targets=targets, suites=list(SUITES))
    os.makedirs(local_root, exist_ok=True)
    summary_path = os.path.join(local_root, "summary.json")
    md_path = os.path.join(local_root, "SUMMARY.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    md = render_markdown_report(summary)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    _upload_file(api, assets_repo, summary_path, f"{prefix}/summary.json", "summary.json")
    _upload_file(api, assets_repo, md_path, f"{prefix}/SUMMARY.md", "SUMMARY.md")
    return summary, md_path


def run_live() -> int:
    t0 = time.time()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN is required for live full-benchmark run")
    targets = parse_targets(os.environ.get("BENCH_TARGETS", "v3"))
    if not targets:
        raise RuntimeError("BENCH_TARGETS resolved to no targets")
    suites = parse_suites(os.environ.get("BENCH_SUITES", "all"))
    if not suites:
        raise RuntimeError("BENCH_SUITES resolved to no suites")
    workers = int(os.environ.get("BENCH_WORKERS", str(DEFAULT_WORKERS)))
    run_judge = os.environ.get("BENCH_RUN_JUDGE", "1").strip() == "1"
    judge_model = os.environ.get("BENCH_JUDGE_MODEL", JUDGE_MODEL_DEFAULT).strip()
    assets_repo = os.environ.get("BENCH_ASSETS_REPO", ASSETS_REPO_DEFAULT).strip()
    prefix = os.environ.get("BENCH_HF_PREFIX", HF_PREFIX_DEFAULT).strip().strip("/")
    mmlu_pro_per_cat = int(os.environ.get("BENCH_MMLU_PRO_PER_CAT", "100"))
    mmmlu_de_size = int(os.environ.get("BENCH_MMMLU_DE_SIZE", "500"))
    skip_existing = os.environ.get("BENCH_SKIP_EXISTING_HF", "1").strip() == "1"
    local_root = os.environ.get("BENCH_LOCAL_ROOT", LOCAL_ROOT_DEFAULT).strip()
    repo = os.environ.get("BENCH_REPO_DIR", REPO).strip()
    vllm_venv = os.environ.get("BENCH_VLLM_VENV", VLLM_VENV).strip()
    vllm_spec = os.environ.get("BENCH_VLLM", "nightly").strip()
    logs_dir = os.path.join(local_root, "_logs")
    os.makedirs(logs_dir, exist_ok=True)
    log(
        f"config targets={targets} suites={suites} workers={workers} judge={run_judge} "
        f"assets={assets_repo}:{prefix} mmlu_per_cat={mmlu_pro_per_cat} mmmlu_de={mmmlu_de_size} "
        f"skip_existing={skip_existing} local_root={local_root}"
    )
    run_cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)
    run_cmd("free -g && df -h / /tmp /content", check=False)
    ensure_repo(repo)
    ensure_base_deps()
    vllm_bin, _ = setup_vllm_venv(vllm_venv, vllm_spec)
    tool_parser = probe_vllm_tool_parser(vllm_bin)
    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    api.create_repo(repo_id=assets_repo, repo_type="dataset", private=True, exist_ok=True)
    failures: list[str] = []
    for target in targets:
        model_dir: str | None = None
        pending: list[str] = []
        uploaded_suites: set[str] = set()
        for suite in suites:
            out_path = os.path.join(local_root, target, f"{suite}.json")
            reused = False
            if skip_existing:
                if _valid_json_file(out_path):
                    log(f"reused local {out_path}")
                    reused = True
                elif _download_remote_result(assets_repo, prefix, target, suite, out_path, tok):
                    reused = True
                elif _existing_gate_into_local(suite, target, out_path, tok, assets_repo):
                    reused = True
                    try:
                        _upload_file(
                            api,
                            assets_repo,
                            out_path,
                            f"{prefix}/{target}/{suite}.json",
                            f"{target}/{suite}",
                        )
                        uploaded_suites.add(suite)
                    except Exception as e:
                        log(f"upload of reused gate failed: {e}")
            if not reused:
                pending.append(suite)
        if pending:
            model_dir = model_dir or prepare_target_model(target, repo, tok)
            with start_qwen4_server(
                model_dir,
                vllm_bin=vllm_bin,
                tool_parser=tool_parser,
                logs_dir=logs_dir,
                tag=target,
            ):
                for suite in pending:
                    try:
                        out_path = execute_suite(
                            suite,
                            target,
                            repo=repo,
                            local_root=local_root,
                            url=DEFAULT_URL,
                            workers=workers,
                            mmlu_pro_per_cat=mmlu_pro_per_cat,
                            mmmlu_de_size=mmmlu_de_size,
                            model_dir=model_dir,
                        )
                        _upload_file(
                            api,
                            assets_repo,
                            out_path,
                            f"{prefix}/{target}/{suite}.json",
                            f"{target}/{suite}",
                        )
                        uploaded_suites.add(suite)
                    except Exception as e:
                        msg = f"{target}/{suite}: {type(e).__name__}: {e}"
                        log(f"SUITE FAILED {msg}")
                        failures.append(msg)
        else:
            log(f"target {target}: all requested suites already complete")
        if target == "v3" and run_judge:
            try:
                run_pairwise_judge_flow(
                    repo=repo,
                    local_root=local_root,
                    assets_repo=assets_repo,
                    prefix=prefix,
                    tok=tok,
                    workers=workers,
                    vllm_bin=vllm_bin,
                    tool_parser=tool_parser,
                    logs_dir=logs_dir,
                    judge_model=judge_model,
                    api=api,
                )
            except Exception as e:
                msg = f"pairwise_judge: {type(e).__name__}: {e}"
                log(f"JUDGE FAILED {msg}")
                failures.append(msg)
        try:
            write_and_upload_summary(
                local_root=local_root,
                targets=list(dict.fromkeys(targets + ["v3", "v2"] if run_judge else targets)),
                assets_repo=assets_repo,
                prefix=prefix,
                api=api,
            )
        except Exception as e:
            msg = f"summary: {type(e).__name__}: {e}"
            log(f"SUMMARY FAILED {msg}")
            failures.append(msg)
    try:
        write_and_upload_summary(
            local_root=local_root,
            targets=list(dict.fromkeys(targets + (["v3", "v2"] if run_judge else []))),
            assets_repo=assets_repo,
            prefix=prefix,
            api=api,
        )
    except Exception as e:
        msg = f"summary-final: {type(e).__name__}: {e}"
        log(f"SUMMARY FAILED {msg}")
        failures.append(msg)
    log(f"ALL TARGETS COMPLETE in {(time.time() - t0) / 60:.1f} min; failures={len(failures)}")
    for f in failures:
        log(f"  FAILURE {f}")
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab G4 Full-Benchmark Mega-Suite Orchestrator")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list-suites", action="store_true")
    args = ap.parse_args(argv)
    if args.list_suites:
        print(f"Suites ({len(SUITES)}):")
        for s in SUITES:
            print(f"  {s:20s} {SUITE_DESCRIPTIONS.get(s, '')}")
        print(f"Targets: {','.join(ALL_TARGETS)}")
        return 0
    if args.dry_run:
        return run_dry_run()
    return run_live()


if __name__ == "__main__":
    sys.exit(main())

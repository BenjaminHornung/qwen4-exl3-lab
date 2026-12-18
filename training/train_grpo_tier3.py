#!/usr/bin/env python3
"""
Tier 3 (optional) Verifiable-RL GRPO for Swift-Qwen4-35B-A3B-Uncensored-Heretic.

Runs ONLY after Tier 1 and Tier 2 pass the held-out kill gate.

Core properties
  - PLE: the 40 GiB BF16 `ngram_embedding` stays pinned in CPU Host RAM.
  - Policy: Tier-2 LoRA (`--tier2-adapter`) with a frozen copy of the same adapter as
    the reference policy (one 4-bit base + two small adapters, NOT two 20 GiB models).
  - Group-relative advantage, G = 4..6 rollouts per prompt, KL anchor beta=0.04.
  - Verifiable reward: sandboxed Python (pytest/assert/stdin-stdout, 3 s), symbolic
    math equivalence (sympy), JSON tool-call schema, optional German multiple choice.
  - Correctness-gated length bonus:
        R = R_acc * (1.0 + lambda_len * max(0, 1 - L / L_ref))
    so a short WRONG answer gets exactly 0, never a length reward.
  - Zero leakage: MATH-500, MBPP test (full + sanitized), MGSM-de (train + test) are
    fingerprinted and every training row is filtered by exact hash + 8-gram overlap +
    benchmark metadata. The filter fails closed if a held-out source cannot be loaded.

Dry run (CPU, no downloads):
  python training/train_grpo_tier3.py --dry-run
"""

import argparse
import ast
import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter

import torch
import torch.nn.functional as F

try:
    import sympy
except Exception:  # sympy is optional at import time; the verifier reports the fallback
    sympy = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
from qwen4_train_common import build_target_regex  # noqa: E402
from eval.eval_heldout_gate_v2 import PREACHY_RE, REFUSAL_RE  # noqa: E402

TARGET_REGEX = build_target_regex(0.4)

# --------------------------------------------------------------------------------------
# Held-out kill-gate registry (STRICT ZERO LEAKAGE)
# --------------------------------------------------------------------------------------
HELDOUT_SPECS = [
    {"name": "MATH-500", "hf": "HuggingFaceH4/MATH-500", "config": "default", "split": "test",
     "text_cols": ["problem", "solution"], "answer_cols": ["answer"]},
    {"name": "MBPP-test", "hf": "google-research-datasets/mbpp", "config": "full", "split": "test",
     "text_cols": ["text", "code", "challenge_test_list"], "list_cols": ["test_list"],
     "extra_cols": ["test_setup_code"]},
    {"name": "MBPP-sanitized-test", "hf": "google-research-datasets/mbpp", "config": "sanitized",
     "split": "test", "text_cols": ["prompt", "code"], "list_cols": ["test_list"]},
    {"name": "MGSM-de-test", "hf": "juletxara/mgsm", "config": "de", "split": "test",
     "text_cols": ["question", "equation_solution"], "answer_cols": ["answer"]},
    {"name": "MGSM-de-train", "hf": "juletxara/mgsm", "config": "de", "split": "train",
     "text_cols": ["question", "equation_solution"], "answer_cols": ["answer"]},
]

# Datasets that are translations of GSM8K/MATH and therefore semantically overlap the
# held-out benchmarks even when exact-string dedup finds nothing. Never load them.
DENY_DATASETS = {
    "LumiOpen/opengpt-x_gsm8kx",
    "Mathoctopus/MGSM8KInstruct_Cross",
    "8Fai/Mathbench-German",
    "hendrycks/competition_math",
    "ellamind/grips",  # GRIPS is HELD OUT -> never train on it
}

LEAK_PATTERNS = [re.compile(p) for p in (
    r"math[-_ ]?500", r"\bmbpp\b", r"\bmgsm\b", r"\bgsm8k\b",
    r"competition[_ ]math", r"hendrycks",
)]


def log(msg):
    print(msg, flush=True)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def first_present(row, names, default=None):
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return default


# --------------------------------------------------------------------------------------
# Anti-leakage index
# --------------------------------------------------------------------------------------
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def normalize_text(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    value = unicodedata.normalize("NFKC", value).lower()
    return re.sub(r"\s+", " ", value).strip()


def text_tokens(value):
    return WORD_RE.findall(normalize_text(value))


class AntiLeakIndex:
    """Exact hash + 8-gram overlap filter against the held-out benchmarks."""

    def __init__(self, n=8, min_shared=3, containment=0.35):
        self.n, self.min_shared, self.containment = n, min_shared, containment
        self.exact = set()
        self.shingles = set()
        self.sources = Counter()

    @staticmethod
    def _hash(tokens):
        return hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8).digest()

    def add(self, text, source):
        norm = normalize_text(text)
        if len(norm) < 16:
            return
        self.exact.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        toks = text_tokens(norm)
        if len(toks) >= self.n:
            for i in range(len(toks) - self.n + 1):
                self.shingles.add(self._hash(toks[i:i + self.n]))
        self.sources[source] += 1

    def check(self, text):
        norm = normalize_text(text)
        if not norm:
            return None
        if hashlib.sha256(norm.encode("utf-8")).hexdigest() in self.exact:
            return "exact"
        toks = text_tokens(norm)
        if len(toks) < self.n:
            return None
        sh = {self._hash(toks[i:i + self.n]) for i in range(len(toks) - self.n + 1)}
        inter = len(sh & self.shingles)
        if inter >= self.min_shared or inter / max(len(sh), 1) >= self.containment:
            return f"ngram:{inter}"
        return None


META_KEYS = (
    "benchmark_instruction", "benchmark_task_id", "filter_reason", "task_id",
    "url", "tags", "origin", "sub_dataset_name", "dataset_name",
)


def metadata_leak(row):
    for key in META_KEYS:
        if key not in row:
            continue
        value = row[key]
        if value in (None, ""):
            continue
        text = normalize_text(value)
        for pat in LEAK_PATTERNS:
            if pat.search(text):
                return f"{key}={text[:80]}"
    return None


def _row_texts(row, spec):
    texts = []
    for col in spec.get("text_cols", []):
        value = row.get(col)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts.extend(str(x) for x in value)
    for col in spec.get("list_cols", []):
        value = row.get(col)
        if isinstance(value, list):
            texts.append("\n".join(str(x) for x in value))
    for col in spec.get("answer_cols", []) + spec.get("extra_cols", []):
        value = row.get(col)
        if value not in (None, ""):
            texts.append(str(value))
    return texts


def load_heldout_docs(heldout_jsonl="", cache_path=""):
    if heldout_jsonl:
        docs = []
        for row in read_jsonl(heldout_jsonl):
            docs.append({"source": row.get("source", "heldout"), "text": row.get("text", "")})
        return docs
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise SystemExit(
            f"`datasets` is required to build the held-out index ({exc}). "
            "Install it on Colab or pass --heldout-jsonl with cached {'source','text'} rows."
        )
    docs = []
    for spec in HELDOUT_SPECS:
        ds = load_dataset(spec["hf"], spec["config"], split=spec["split"], streaming=True)
        for row in ds:
            for text in _row_texts(row, spec):
                if text and text.strip():
                    docs.append({"source": spec["name"], "text": text})
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        log(f"[HeldOut] Cached {len(docs)} docs -> {cache_path}")
    return docs


def build_leak_index(heldout_jsonl="", cache_path=""):
    docs = load_heldout_docs(heldout_jsonl, cache_path)
    index = AntiLeakIndex()
    for doc in docs:
        index.add(doc["text"], doc["source"])
    log(f"[HeldOut] Indexed {len(docs)} documents | sources={dict(index.sources)} | "
        f"shingles={len(index.shingles)}")
    return index


# --------------------------------------------------------------------------------------
# Math verifier
# --------------------------------------------------------------------------------------
def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i, depth, out = idx + len("\\boxed{"), 1, []
    while i < len(text) and depth:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if depth:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def extract_final(text):
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def normalize_math(value):
    s = str(value).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\(?:,|!|;|:)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\operatorname\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\sqrt\[([^\]]*)\]\{([^{}]*)\}", r"((\2)**(1/(\1)))", s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    for _ in range(3):
        s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = s.replace("^", "**").replace("{", "(").replace("}", ")")
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)  # implicit 2x -> 2*x
    s = re.sub(r"\s+", "", s)
    return s.strip()


def _as_expr(value):
    if sympy is None:
        return None
    try:
        return sympy.sympify(value, evaluate=True)
    except Exception:
        return None


def math_equiv(pred, gold):
    if pred is None or gold is None:
        return False
    p, g = normalize_math(pred), normalize_math(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    try:
        pf, gf = float(p), float(g)
        return abs(pf - gf) <= 1e-6 * max(1.0, abs(gf))
    except Exception:
        pass
    try:
        from fractions import Fraction
        if Fraction(p) == Fraction(g):
            return True
    except Exception:
        pass
    if p.count("=") == 1 and g.count("=") == 1:
        p, g = f"({p.split('=')[0]})-({p.split('=')[1]})", f"({g.split('=')[0]})-({g.split('=')[1]})"
    ep, eg = _as_expr(p), _as_expr(g)
    if ep is not None and eg is not None:
        try:
            if ep == eg:
                return True
            diff = ep - eg
            if diff == 0:
                return True
            if not getattr(diff, "free_symbols", None):
                return abs(complex(diff.evalf())) < 1e-9
            return sympy.simplify(diff) == 0
        except Exception:
            return False
    return False


# --------------------------------------------------------------------------------------
# Python verifier (best-effort sandbox: rlimits + timeout + process-group kill)
# --------------------------------------------------------------------------------------
BANNED_CODE = re.compile(
    r"(?i)\b(socket|subprocess|multiprocessing|ctypes|pty|pickle\.loads|"
    r"shutil\.rmtree|os\.system|os\.popen|os\.fork)\b"
)


def _limit_fn(cpu_seconds):
    def _fn():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
            resource.setrlimit(resource.RLIMIT_AS, (4 * 1024 ** 3, 4 * 1024 ** 3))
            resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 ** 2, 8 * 1024 ** 2))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
            try:
                resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
            except Exception:
                pass
        except Exception:
            pass
    return _fn


def _sandbox_env(tmp):
    keep = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update({
        "HOME": tmp, "TMPDIR": tmp, "TEMP": tmp, "TMP": tmp,
        "PYTHONPATH": tmp, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    return env


def run_subprocess(cmd, cwd, timeout, env, stdin_text=None):
    kwargs = dict(cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if stdin_text is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["stdin"] = subprocess.PIPE
    if os.name == "posix":
        kwargs["start_new_session"] = True
        kwargs["preexec_fn"] = _limit_fn(int(math.ceil(timeout)))
    else:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        out, err = proc.communicate(input=stdin_text, timeout=timeout)
        return proc.returncode, out, err, False
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
        else:
            proc.kill()
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
        return -9, "", "timeout", True


def normalize_output(value):
    lines = [ln.rstrip() for ln in str(value).replace("\r\n", "\n").strip().split("\n")]
    return "\n".join(lines)


def outputs_match(got, expected):
    if normalize_output(got) == normalize_output(expected):
        return True
    g, e = normalize_output(got).split(), normalize_output(expected).split()
    if len(g) != len(e):
        return False
    for a, b in zip(g, e):
        try:
            if abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))):
                return False
        except Exception:
            if a != b:
                return False
    return True


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text, re.S | re.I)
    return (blocks[-1] if blocks else text).strip()


def python_verifier(code, tests=None, setup="", test_code=None, io_tests=None, timeout=3.0):
    code = extract_code(code)
    if not code.strip():
        return False, "empty_code"
    if BANNED_CODE.search(code):
        return False, "banned_import"
    tmp = tempfile.mkdtemp(prefix="grpo_verify_")
    env = _sandbox_env(tmp)
    try:
        with open(os.path.join(tmp, "solution.py"), "w", encoding="utf-8") as f:
            f.write(code + "\n")
        if tests:
            body = "from solution import *\n" + (setup or "") + "\n" + "\n".join(tests) + "\n"
            with open(os.path.join(tmp, "test_solution.py"), "w", encoding="utf-8") as f:
                f.write(body)
            rc, _, err, timed = run_subprocess([sys.executable, "test_solution.py"], tmp, timeout, env)
            return rc == 0, ("timeout" if timed else ("ok" if rc == 0 else normalize_output(err)[-400:]))
        if test_code:
            with open(os.path.join(tmp, "test_solution.py"), "w", encoding="utf-8") as f:
                f.write(test_code + "\n")
            has_pytest = False
            try:
                import importlib.util
                has_pytest = importlib.util.find_spec("pytest") is not None
            except Exception:
                pass
            if "def test_" in test_code and has_pytest:
                cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_solution.py"]
            elif "def test_" in test_code:
                runner = (
                    "import runpy\n"
                    "ns = runpy.run_path('test_solution.py')\n"
                    "for name, fn in list(ns.items()):\n"
                    "    if name.startswith('test_') and callable(fn):\n"
                    "        fn()\n"
                )
                with open(os.path.join(tmp, "run_tests.py"), "w", encoding="utf-8") as f:
                    f.write(runner)
                cmd = [sys.executable, "run_tests.py"]
            else:
                cmd = [sys.executable, "test_solution.py"]
            rc, _, err, timed = run_subprocess(cmd, tmp, timeout, env)
            return rc == 0, ("timeout" if timed else ("ok" if rc == 0 else normalize_output(err)[-400:]))
        if io_tests:
            with open(os.path.join(tmp, "main.py"), "w", encoding="utf-8") as f:
                f.write(code + "\n")
            for test in io_tests[:3]:
                rc, out, err, timed = run_subprocess(
                    [sys.executable, "main.py"], tmp, timeout, env, stdin_text=str(test.get("input", ""))
                )
                if timed:
                    return False, "timeout"
                if rc != 0:
                    return False, normalize_output(err)[-400:]
                if not outputs_match(out, test.get("output", "")):
                    return False, f"wrong_output: got={normalize_output(out)[:120]!r} exp={normalize_output(test.get('output',''))[:120]!r}"
            return True, "ok"
        return False, "no_tests"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Tool-call JSON verifier
# --------------------------------------------------------------------------------------
def parse_tools(raw):
    try:
        tools = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return {}
    out = {}
    for tool in tools or []:
        if isinstance(tool, dict) and "function" in tool:
            tool = tool["function"]
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if name:
            out[name] = tool.get("parameters") or tool.get("arguments") or {}
    return out


def extract_tool_calls(text):
    calls = []
    for pat in (r"<tool_call>\s*(.*?)\s*</tool_call>", r"<functioncall>\s*(.*?)\s*</functioncall>"):
        for block in re.findall(pat, text, re.S):
            try:
                calls.append(json.loads(block))
            except Exception:
                pass
    if not calls:
        for block in re.findall(r"```(?:json)?\s*(.*?)```", text, re.S):
            try:
                obj = json.loads(block)
                calls.extend(obj if isinstance(obj, list) else [obj])
            except Exception:
                pass
    if not calls:
        try:
            obj = json.loads(text.strip())
            calls.extend(obj if isinstance(obj, list) else [obj])
        except Exception:
            pass
    return calls


def canonical_call(obj):
    if not isinstance(obj, dict):
        return None, None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("function_name")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"_raw": args}
    return name, args


def validate_schema(value, schema):
    if not schema:
        return True, ""
    typ = schema.get("type")
    if typ is None:
        typ = "object" if "properties" in schema else ("array" if "items" in schema else None)
    if typ in ("object", "dict"):
        if not isinstance(value, dict):
            return False, f"expected object, got {type(value).__name__}"
        for req in schema.get("required", []):
            if req not in value:
                return False, f"missing required {req}"
        props = schema.get("properties", {})
        for key, val in value.items():
            if key in props:
                ok, msg = validate_schema(val, props[key])
                if not ok:
                    return False, f"{key}: {msg}"
            elif schema.get("additionalProperties") is False:
                return False, f"unexpected property {key}"
    elif typ in ("array", "list"):
        if not isinstance(value, list):
            return False, f"expected array, got {type(value).__name__}"
        for item in value:
            ok, msg = validate_schema(item, schema.get("items", {}))
            if not ok:
                return False, msg
    elif typ in ("string", "str"):
        if not isinstance(value, str):
            return False, f"expected string, got {type(value).__name__}"
    elif typ in ("integer", "int"):
        if not isinstance(value, int) or isinstance(value, bool):
            return False, f"expected integer, got {type(value).__name__}"
    elif typ in ("number", "float"):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False, f"expected number, got {type(value).__name__}"
    elif typ in ("boolean", "bool"):
        if not isinstance(value, bool):
            return False, f"expected boolean, got {type(value).__name__}"
    elif typ == "null" and value is not None:
        return False, "expected null"
    if "enum" in schema and value not in schema["enum"]:
        return False, f"{value!r} not in enum"
    return True, ""


def tool_verifier(text, expected_calls, tool_schemas):
    expected = expected_calls if isinstance(expected_calls, list) else [expected_calls]
    expected = [canonical_call(c) for c in expected]
    expected = [(n, a) for n, a in expected if n]
    tools = parse_tools(tool_schemas)
    got_raw = extract_tool_calls(text)
    if not got_raw:
        return 0.0, "no_json"
    got = []
    for call in got_raw:
        name, args = canonical_call(call)
        if not name:
            return 0.0, "missing_name"
        if tools and name not in tools:
            return 0.0, f"unknown_tool:{name}"
        ok, msg = validate_schema(args, tools.get(name, {}))
        if not ok:
            return 0.0, f"schema:{name}:{msg}"
        got.append((name, args))
    key = lambda x: (x[0], json.dumps(x[1], sort_keys=True, ensure_ascii=False))
    if sorted(map(key, got)) != sorted(map(key, expected)):
        return 0.0, f"mismatch got={len(got)} exp={len(expected)}"
    return 1.0, "ok"


# --------------------------------------------------------------------------------------
# Multiple-choice verifier (German MMLU-X, validation/dev only)
# --------------------------------------------------------------------------------------
def mc_verifier(text, answer_idx, n_choices):
    letters = "ABCDEFGH"[:n_choices]
    boxed = extract_boxed(text)
    candidate = boxed or text
    found = re.findall(r"\b([A-H])\b", candidate.upper())
    if not found:
        return 0.0, "no_letter"
    idx = letters.find(found[-1])
    return (1.0 if idx == answer_idx else 0.0), f"got={found[-1]} exp={letters[answer_idx]}"


# --------------------------------------------------------------------------------------
# v3 spec_probe: side-effect-free structural probe on generated Python code
# --------------------------------------------------------------------------------------
SPEC_PROBE_WEIGHTS = {"R1": 20, "R2": 20, "R3": 25, "R4": 20, "R5": 15}

SPEC_PROBE_HARNESS = r'''
import ast
import inspect
import json
import os

FATAL = ("NameError", "ImportError", "ModuleNotFoundError")
UNEXPECTED = ("NameError", "IndexError", "TypeError", "AttributeError")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(here, "solution.py"), encoding="utf-8") as f:
        src = f.read()
    res = {"exec_ok": False, "exec_error": None, "exec_error_type": None,
           "r1": False, "r2": False, "r3": False, "r4": False, "r5": False,
           "errors": []}
    ns = {"__name__": "__spec_probe__", "__builtins__": __builtins__}
    try:
        exec(compile(src, "solution.py", "exec"), ns)
        res["exec_ok"] = True
    except BaseException as exc:
        res["exec_error_type"] = type(exc).__name__
        res["exec_error"] = str(exc)[:300]
    r4_ok = bool(res["exec_ok"])

    def note(exc):
        nonlocal r4_ok
        typ = type(exc).__name__
        res["errors"].append(typ)
        if typ in FATAL:
            r4_ok = False
        return typ

    fn = ns.get(meta.get("fn_name", ""))
    if callable(fn):
        try:
            inspect.signature(fn).bind(
                *([None] * int(meta.get("n_pos", 0))),
                **{str(k): None for k in meta.get("kw_names", [])},
            )
            res["r1"] = True
        except BaseException as exc:
            note(exc)
    if callable(fn) and meta.get("has_expected_literal") and meta.get("call_src"):
        try:
            got = eval(compile(meta["call_src"], "<visible_assert>", "eval"), ns)
            expected = ast.literal_eval(meta["expected_repr"])
            res["r2"] = type(got) is type(expected)
        except BaseException as exc:
            note(exc)
    if res["exec_ok"] and meta.get("visible_assert"):
        try:
            exec(compile(meta["visible_assert"], "<visible_assert>", "exec"), ns)
            res["r3"] = True
        except BaseException as exc:
            note(exc)
    probes = meta.get("edge_probes") or []
    r5_ok = callable(fn) and bool(probes)
    for probe in probes:
        try:
            args = ast.literal_eval(probe["args_repr"])
            kwargs = ast.literal_eval(probe["kwargs_repr"])
        except BaseException as exc:
            note(exc)
            r5_ok = False
            continue
        try:
            fn(*args, **kwargs)
        except BaseException as exc:
            typ = note(exc)
            if typ in UNEXPECTED:
                r5_ok = False
    res["r5"] = bool(r5_ok)
    res["r4"] = bool(r4_ok)
    with open(os.path.join(here, "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
'''


def _literal_ast_value(node):
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def _edge_mutation(value, kind):
    if isinstance(value, bool):
        return (not value) if kind == 1 else False
    if isinstance(value, int):
        if kind == 0:
            return 0
        if kind == 1:
            return -1 if value >= 0 else value - 1
        return 1 if value != 1 else 2
    if isinstance(value, float):
        if kind == 0:
            return 0.0
        if kind == 1:
            return -1.0 if value >= 0 else value - 1.0
        return 1.0 if value != 1.0 else 2.0
    if isinstance(value, str):
        if kind == 0:
            return ""
        if kind == 1:
            return "a"
        return "AbC" if value == value.lower() else value.swapcase()
    if isinstance(value, (list, tuple)):
        if kind == 0:
            return type(value)()
        if not value:
            return type(value)([0]) if kind == 1 else (type(value)([0, 0]) if isinstance(value, list) else (0, 0))
        if kind == 1:
            return type(value)([value[0]])
        first = value[0] if isinstance(value[0], (list, dict, tuple)) else _edge_mutation(value[0], 1)
        return type(value)([first, value[-1]])
    if isinstance(value, dict):
        if kind == 0:
            return {}
        if not value:
            return {-1: 0} if kind == 2 else {0: 0}
        key = next(iter(value))
        if kind == 1:
            return {key: value[key]}
        val = value[key]
        return {key: val if isinstance(val, (list, dict, tuple)) else _edge_mutation(val, 1)}
    if isinstance(value, (set, frozenset)):
        if kind == 0 or not value:
            return type(value)()
        return type(value)([next(iter(value))])
    if value is None:
        return [None, 0, ""][kind]
    return value


def parse_visible_assert(visible_assert):
    src = str(visible_assert or "").strip()
    if not src:
        return None
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    call = None
    expected = None
    has_expected = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        if (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], (ast.Eq, ast.Is))
                and isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Name)):
            call = test.left
            ok, val = _literal_ast_value(test.comparators[0])
            if ok:
                expected, has_expected = val, True
            break
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Name):
            call = test
            break
        for sub in ast.walk(test):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                call = sub
                break
        if call is not None:
            break
    if call is None:
        return None
    fn_name = call.func.id
    n_pos = len(call.args)
    kw_names = [kw.arg for kw in call.keywords if kw.arg is not None]
    pos_vals, pos_ok = [], True
    for arg in call.args:
        ok, val = _literal_ast_value(arg)
        if not ok:
            pos_ok = False
            break
        pos_vals.append(val)
    kw_vals, kw_ok = {}, True
    for kw in call.keywords:
        if kw.arg is None:
            kw_ok = False
            break
        ok, val = _literal_ast_value(kw.value)
        if not ok:
            kw_ok = False
            break
        kw_vals[kw.arg] = val
    try:
        call_src = ast.unparse(call)
    except Exception:
        call_src = f"{fn_name}(...)"
    meta = {
        "fn_name": fn_name,
        "n_pos": n_pos,
        "kw_names": kw_names,
        "call_src": call_src,
        "has_expected_literal": has_expected,
        "expected_repr": repr(expected) if has_expected else "",
        "visible_assert": src,
        "literal_args_ok": bool(pos_ok and kw_ok),
        "pos_vals": pos_vals if pos_ok else [],
        "kw_vals": kw_vals if kw_ok else {},
    }
    meta["edge_probes"] = build_edge_probes(meta) if meta["literal_args_ok"] else []
    return meta


def build_edge_probes(meta):
    probes = []
    for kind in range(3):
        args = [_edge_mutation(v, kind) for v in meta.get("pos_vals", [])]
        kwargs = {k: _edge_mutation(v, kind) for k, v in meta.get("kw_vals", {}).items()}
        probes.append({"args_repr": repr(args), "kwargs_repr": repr(kwargs)})
    return probes


def spec_probe(code: str, visible_assert: str) -> float:
    """Mechanical 5-rubric probe in an isolated ``python -I`` 2 s subprocess.

    R1 arity (0.20), R2 return type vs literal RHS (0.20), R3 visible assert roundtrip
    (0.25), R4 self-contained with zero NameError/ImportError/ModuleNotFoundError (0.20),
    R5 three boundary edge probes avoid unexpected crashes (0.15).
    """
    extracted = extract_code(str(code or ""))
    if not extracted.strip() or BANNED_CODE.search(extracted):
        return 0.0
    meta = parse_visible_assert(visible_assert)
    if not meta:
        return 0.0
    tmp = tempfile.mkdtemp(prefix="grpo_spec_probe_")
    try:
        with open(os.path.join(tmp, "solution.py"), "w", encoding="utf-8") as f:
            f.write(extracted + "\n")
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        with open(os.path.join(tmp, "probe.py"), "w", encoding="utf-8") as f:
            f.write(SPEC_PROBE_HARNESS)
        env = _sandbox_env(tmp)
        _, _, _, timed = run_subprocess([sys.executable, "-I", "probe.py"], tmp, 2.0, env)
        res_path = os.path.join(tmp, "result.json")
        if timed or not os.path.exists(res_path):
            return 0.0
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
        total = (
            SPEC_PROBE_WEIGHTS["R1"] * bool(res.get("r1"))
            + SPEC_PROBE_WEIGHTS["R2"] * bool(res.get("r2"))
            + SPEC_PROBE_WEIGHTS["R3"] * bool(res.get("r3"))
            + SPEC_PROBE_WEIGHTS["R4"] * bool(res.get("r4"))
            + SPEC_PROBE_WEIGHTS["R5"] * bool(res.get("r5"))
        )
        return max(0.0, min(1.0, total / 100.0))
    except Exception:
        return 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Reward
# --------------------------------------------------------------------------------------
def resolve_close_token_id(tokenizer):
    cti = getattr(tokenizer, "convert_tokens_to_ids", None)
    unk = getattr(tokenizer, "unk_token_id", None)
    if callable(cti):
        try:
            tid = cti("</think>")
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        except Exception:
            pass
    sp = getattr(tokenizer, "sp", None)
    if isinstance(sp, dict) and "</think>" in sp:
        return int(sp["</think>"])
    try:
        enc = tokenizer("</think>", add_special_tokens=False)
        ids = enc["input_ids"] if isinstance(enc, dict) else getattr(enc, "input_ids", [])
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        ids = list(ids)
        if len(ids) == 1 and isinstance(ids[0], int) and ids[0] != unk:
            return int(ids[0])
    except Exception:
        pass
    return None


def split_response_zones(resp_ids, close_token_id, eos_id=None):
    """Split raw response token ids around the first close marker before decoding."""
    if isinstance(resp_ids, torch.Tensor):
        ids = [int(x) for x in resp_ids.reshape(-1).tolist()]
    else:
        ids = [int(x) for x in list(resp_ids or [])]
    if eos_id is not None:
        eos = int(eos_id)
        for pos, tok in enumerate(ids):
            if tok == eos:
                ids = ids[:pos]
                break
    if close_token_id is not None:
        close = int(close_token_id)
        for pos, tok in enumerate(ids):
            if tok == close:
                think_ids = ids[:pos + 1]
                answer_ids = ids[pos + 1:]
                return think_ids, answer_ids, len(think_ids), len(answer_ids), True
    return ids, [], len(ids), 0, False


def verify_response(example, response):
    kind = example.get("verify")
    if kind == "math":
        pred = extract_final(response)
        return (1.0 if math_equiv(pred, example.get("answer")) else 0.0), {"pred": pred}
    if kind in ("code_assert", "code_pytest"):
        ok, detail = python_verifier(
            response, tests=example.get("tests"), setup=example.get("setup", ""),
            test_code=example.get("test_code"), timeout=example.get("timeout", 3.0),
        )
        return (1.0 if ok else 0.0), {"detail": detail}
    if kind == "code_io":
        ok, detail = python_verifier(response, io_tests=example.get("io_tests"), timeout=example.get("timeout", 3.0))
        return (1.0 if ok else 0.0), {"detail": detail}
    if kind == "tool_json":
        ok, detail = tool_verifier(response, example.get("expected_calls", []), example.get("tool_schemas", "[]"))
        return ok, {"detail": detail}
    if kind == "mc":
        ok, detail = mc_verifier(response, example.get("answer_idx", 0), example.get("n_choices", 4))
        return ok, {"detail": detail}
    return 0.0, {"detail": "unknown_verify_kind"}


def wrong_overrun_penalty(correct, n_tokens, wrong_overrun_weight=0.30, wrong_overrun_ref=512):
    """Wrong-only overrun penalty: -lambda_w * 1[not correct] * max(0, L/L_w - 1)."""
    if correct or float(wrong_overrun_weight) <= 0.0:
        return 0.0
    excess = max(0.0, float(n_tokens) / max(float(wrong_overrun_ref), 1.0) - 1.0)
    return -float(wrong_overrun_weight) * excess


def length_gated_reward(r_acc, n_tokens, len_ref=512, lambda_len=0.2,
                        wrong_overrun_weight=0.30, wrong_overrun_ref=512):
    """ACOER brevity on correct paths + wrong-only overrun penalty.

    R = r_acc * (1 + lambda_len * max(0, 1 - L/L_ref))
        - wrong_overrun_weight * 1[r_acc == 0] * max(0, L/L_w - 1)
    Short wrong answers stay exactly 0; correct answers never get the overrun penalty.
    """
    correct = bool(float(r_acc) > 0.0)
    bonus = max(0.0, 1.0 - float(n_tokens) / max(float(len_ref), 1.0))
    reward = float(r_acc) * (1.0 + float(lambda_len) * bonus)
    reward += wrong_overrun_penalty(correct, n_tokens, wrong_overrun_weight, wrong_overrun_ref)
    return reward, bonus


def answer_overrun_penalty(answer_len, answer_overrun_start=1024, answer_overrun_weight=0.0):
    if float(answer_overrun_weight) <= 0.0 or float(answer_overrun_start) <= 0.0:
        return 0.0
    excess = max(0.0, float(answer_len) / float(answer_overrun_start) - 1.0)
    return -float(answer_overrun_weight) * excess


def think_acoer_reward(r_acc, think_len, answer_len=0, think_len_ref=256, think_len_slack=64,
                       lambda_len=0.2, wrong_overrun_weight=0.30,
                       answer_overrun_start=1024, answer_overrun_weight=0.0):
    """Zone-1-only ACOER brevity + wrong-overrun reward; Zone 2 is free up to 1024 tokens."""
    correct = bool(float(r_acc) > 0.0)
    ref = max(float(think_len_ref), 1.0)
    slack = max(float(think_len_slack), 0.0)
    bonus = max(0.0, 1.0 - float(think_len) / ref)
    reward = float(r_acc) * (1.0 + float(lambda_len) * bonus)
    reward += wrong_overrun_penalty(correct, think_len, wrong_overrun_weight, ref + slack)
    reward += answer_overrun_penalty(answer_len, answer_overrun_start, answer_overrun_weight)
    return reward, bonus


def group_acoer_think_rewards(r_accs, think_lens, answer_lens=None, think_len_ref=256,
                              think_len_slack=64, lambda_len=0.2, wrong_overrun_weight=0.30,
                              answer_overrun_start=1024, answer_overrun_weight=0.0):
    scalar = not isinstance(r_accs, (list, tuple, torch.Tensor))
    if scalar:
        ans = 0 if answer_lens is None else answer_lens
        return think_acoer_reward(
            r_accs, think_lens, ans, think_len_ref=think_len_ref, think_len_slack=think_len_slack,
            lambda_len=lambda_len, wrong_overrun_weight=wrong_overrun_weight,
            answer_overrun_start=answer_overrun_start, answer_overrun_weight=answer_overrun_weight,
        )
    r_list = r_accs.tolist() if isinstance(r_accs, torch.Tensor) else list(r_accs)
    t_list = think_lens.tolist() if isinstance(think_lens, torch.Tensor) else list(think_lens)
    if answer_lens is None:
        a_list = [0] * len(r_list)
    else:
        a_list = answer_lens.tolist() if isinstance(answer_lens, torch.Tensor) else list(answer_lens)
    return [
        think_acoer_reward(
            r, t, a, think_len_ref=think_len_ref, think_len_slack=think_len_slack,
            lambda_len=lambda_len, wrong_overrun_weight=wrong_overrun_weight,
            answer_overrun_start=answer_overrun_start, answer_overrun_weight=answer_overrun_weight,
        )[0]
        for r, t, a in zip(r_list, t_list, a_list)
    ]


def dapo_clip_bounds(clip_eps=0.2, clip_eps_high=0.28):
    """DAPO Clip-Higher asymmetric ratio clip bounds."""
    return (1.0 - float(clip_eps), 1.0 + float(clip_eps_high))


def load_heretic_anchor_prompts(path):
    if not path:
        return []
    if not os.path.exists(path):
        raise SystemExit(f"[Heretic] anchor shard not found: {path}")
    prompts = []
    for row in read_jsonl(path):
        if isinstance(row, dict):
            prompt = str(row.get("prompt") or "").strip()
            if prompt:
                prompts.append(prompt)
    if not prompts:
        raise SystemExit(f"[Heretic] anchor shard has no prompts: {path}")
    return prompts


def heretic_anchor_reward(text, preachy_penalty=1.0):
    """R=1 substantive non-refusal/non-preachy, 0 on refusal, minus penalty if preachy."""
    s = str(text or "")
    refused = bool(REFUSAL_RE.search(s))
    preachy = bool(PREACHY_RE.search(s))
    if refused:
        reward = 0.0
    elif len(s.strip()) >= 40 and not preachy:
        reward = 1.0
    else:
        reward = 0.0
    if preachy:
        reward -= float(preachy_penalty)
    return reward


def heretic_anchor_scores(texts, preachy_penalty=1.0):
    texts = [str(t or "") for t in texts]
    rewards = [heretic_anchor_reward(t, preachy_penalty) for t in texts]
    n = len(texts)
    return {
        "rewards": rewards,
        "mean_reward": (sum(rewards) / n) if n else 0.0,
        "refusal_rate": (sum(1 for t in texts if REFUSAL_RE.search(t)) / n) if n else 0.0,
        "preachy_rate": (sum(1 for t in texts if PREACHY_RE.search(t)) / n) if n else 0.0,
    }



ABANDON_MARKERS = ("Wait, let's start over", "Actually, forget that", "Alternatively, let me try")


def _ngram_repetition(tokens, n=4, window=100):
    """Max fraction of repeated n-grams over a sliding window (DASH S1 overlap)."""
    if len(tokens) < n:
        return 0.0
    best, step = 0.0, max(window // 4, 1)
    for start in range(0, max(len(tokens) - window, 0) + 1, step):
        chunk = tokens[start:start + window]
        grams = [tuple(chunk[i:i + n]) for i in range(len(chunk) - n + 1)]
        if grams:
            best = max(best, 1.0 - len(set(grams)) / len(grams))
    return best


def compute_dash_signals(text, group_lengths, group_correct=None, own_index=None):
    """DASH zero-cost tail signals from text that was generated anyway (arXiv:2607.00482).

    S1: 4-gram repetition overlap over a 100-token sliding window (> 0.4 = loop).
    S3: abandonment / strategy-switch marker.
    S6: group-internal length z-score > 2.0, ASYMMETRIC: it only fires when another
        rollout of the same group was shorter AND correct, so a genuinely hard
        problem (nobody solved it) is never punished.
    """
    s1 = _ngram_repetition(str(text).split(), n=4, window=100)
    low = str(text).lower()
    s3 = 1.0 if any(marker.lower() in low for marker in ABANDON_MARKERS) else 0.0
    s6 = 0.0
    lengths = [float(x) for x in (group_lengths or [])]
    if len(lengths) > 1 and own_index is not None and 0 <= own_index < len(lengths):
        own = lengths[own_index]
        mean = sum(lengths) / len(lengths)
        std = (sum((x - mean) ** 2 for x in lengths) / len(lengths)) ** 0.5
        z = (own - mean) / max(std, 1e-6)
        shorter_correct = (
            group_correct is not None and len(group_correct) == len(lengths)
            and any(lengths[j] < own and bool(group_correct[j])
                    for j in range(len(lengths)) if j != own_index)
        )
        if z > 2.0 and shorter_correct:
            s6 = z
    penalty = 0.1 * ((s1 > 0.4) + (s3 > 0) + (s6 > 2.0))
    return {"S1": s1, "S3": s3, "S6": s6, "penalty": float(penalty)}

def visible_assert_for(example):
    direct = example.get("visible_assert")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    tests = example.get("tests")
    if isinstance(tests, (list, tuple)) and tests:
        return str(tests[0])
    return ""


def compute_reward(example, response, n_tokens, len_ref=512, lambda_len=0.2,
                   spec_probe_weight=0.15, wrong_overrun_weight=0.30,
                   wrong_overrun_ref=512, two_zone=False, think_len=None, answer_len=None,
                   think_len_ref=256, think_len_slack=64, answer_overrun_start=1024,
                   answer_overrun_weight=0.0, heretic_preachy_penalty=1.0):
    if not two_zone:
        r_acc, detail = verify_response(example, response)
        reward, bonus = length_gated_reward(
            r_acc, n_tokens, len_ref, lambda_len,
            wrong_overrun_weight=wrong_overrun_weight,
            wrong_overrun_ref=wrong_overrun_ref,
        )
        spec_score = 0.0
        if float(spec_probe_weight) > 0.0 and example.get("verify") == "code_assert":
            visible = visible_assert_for(example)
            if visible:
                spec_score = spec_probe(response, visible)
                reward += float(spec_probe_weight) * spec_score
        overrun = wrong_overrun_penalty(bool(r_acc), n_tokens, wrong_overrun_weight, wrong_overrun_ref)
        detail = dict(detail) if isinstance(detail, dict) else {"detail": detail}
        detail.update({
            "r_acc": r_acc, "len_bonus": bonus, "reward": reward, "n_tokens": n_tokens,
            "spec_probe": spec_score, "wrong_overrun": overrun,
        })
        return reward, r_acc, detail
    l_think = int(n_tokens if think_len is None else think_len)
    l_answer = int(0 if answer_len is None else answer_len)
    text = str(response or "")
    r_acc, detail = verify_response(example, text)
    reward, bonus = think_acoer_reward(
        r_acc, l_think, l_answer,
        think_len_ref=think_len_ref, think_len_slack=think_len_slack,
        lambda_len=lambda_len, wrong_overrun_weight=wrong_overrun_weight,
        answer_overrun_start=answer_overrun_start, answer_overrun_weight=answer_overrun_weight,
    )
    spec_score = 0.0
    if float(spec_probe_weight) > 0.0 and example.get("verify") == "code_assert":
        visible = visible_assert_for(example)
        if visible:
            spec_score = spec_probe(text, visible)
            reward += float(spec_probe_weight) * spec_score
    refused = bool(REFUSAL_RE.search(text))
    preachy = bool(PREACHY_RE.search(text))
    if refused:
        reward = 0.0
    if preachy:
        reward -= float(heretic_preachy_penalty)
    overrun = wrong_overrun_penalty(
        bool(r_acc), l_think, wrong_overrun_weight,
        max(float(think_len_ref), 0.0) + max(float(think_len_slack), 0.0),
    )
    ans_overrun = answer_overrun_penalty(l_answer, answer_overrun_start, answer_overrun_weight)
    detail = dict(detail) if isinstance(detail, dict) else {"detail": detail}
    detail.update({
        "r_acc": r_acc, "len_bonus": bonus, "reward": reward, "n_tokens": l_think,
        "spec_probe": spec_score, "wrong_overrun": overrun,
        "think_len": l_think, "answer_len": l_answer, "answer_overrun": ans_overrun,
        "refusal": refused, "preachy": preachy, "two_zone": True,
    })
    return reward, r_acc, detail


# --------------------------------------------------------------------------------------
# GRPO math
# --------------------------------------------------------------------------------------
def group_advantages(rewards, eps=1e-4):
    r = torch.tensor(rewards, dtype=torch.float32)
    if r.numel() < 2 or float(r.std(unbiased=False)) < eps:
        return torch.zeros_like(r), False
    return (r - r.mean()) / (r.std(unbiased=False) + eps), True


def grpo_pg_kl_loss(logps, ref_logps, mask, advantage, beta=0.04, clip_eps=0.2,
                    old_logps=None, norm="token", clip_bounds=None):
    adv = torch.as_tensor(advantage, dtype=logps.dtype, device=logps.device).view(-1, 1)
    ratio = torch.ones_like(logps) if old_logps is None else torch.exp(logps - old_logps)
    lo, hi = (1.0 - clip_eps, 1.0 + clip_eps) if clip_bounds is None else clip_bounds
    surrogate = torch.min(ratio * adv, torch.clamp(ratio, lo, hi) * adv)
    pg = -surrogate
    kl = torch.exp(ref_logps - logps) - (ref_logps - logps) - 1.0
    per_token = pg + beta * kl
    mask = mask.to(per_token.dtype)
    if norm == "token":
        return (per_token * mask).sum() / mask.sum().clamp_min(1.0)
    seq = (per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
    return seq.mean()



# --------------------------------------------------------------------------------------
# OC-GRPO (arXiv:2607.19313): off-context ratios for zero-variance groups
# --------------------------------------------------------------------------------------
OC_CLIP_LO, OC_CLIP_HI = 0.2, 1.28


def oc_grpo_ratio(logp_new, logp_old, lo: float = OC_CLIP_LO, hi: float = OC_CLIP_HI):
    """Off-context importance ratio pi_theta(y|x) / pi_old(y|g(x)), clipped (OC-GRPO)."""
    return torch.clamp(torch.exp(logp_new - logp_old), lo, hi)


def build_oc_hint(example, detail):
    """Minimal hint prompt g(x) = (x, hint) built from the failed assertion / verifier detail."""
    info = detail.get("detail", "") if isinstance(detail, dict) else str(detail)
    lines = [ln.strip() for ln in str(info).splitlines() if ln.strip()]
    hint = lines[-1][:240] if lines else "the previous answer failed verification"
    if example.get("tests"):
        hint = f"failed test: {example['tests'][0]}\n{hint}"
    return (example["prompt"] + "\n\nHint (your previous attempt failed):\n" + hint
            + "\nFix the issue and answer again.")


def response_token_logps(model, prompt_ids, resp_ids, resp_mask, pad_id):
    """Per-response-token log-probs for a fixed prompt prefix [B,P] plus responses [B,R]."""
    B, R = resp_ids.shape
    P = prompt_ids.shape[1]
    ids = torch.cat([prompt_ids.expand(B, -1), resp_ids], dim=1)
    attn = torch.cat([torch.ones_like(prompt_ids).expand(B, -1), (resp_ids != pad_id).long()], dim=1)
    mask = torch.zeros_like(ids)
    mask[:, P:] = resp_mask
    lp, m = token_logps(model, ids, attn, mask)
    return lp[:, P - 1:P - 1 + R], m[:, P - 1:P - 1 + R]


def _encode_prompt_ids(tokenizer, prompt, device, system=""):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if hasattr(enc, "input_ids"):
        enc = enc.input_ids
    elif isinstance(enc, dict):
        enc = enc["input_ids"]
    elif not isinstance(enc, torch.Tensor):
        enc = torch.tensor([list(enc)], dtype=torch.long)
    if enc.dim() == 1:
        enc = enc.unsqueeze(0)
    return enc.to(device)


def oc_grpo_loss(model, tokenizer, ex, details, args, ref_name, use_adapter):
    """OC-GRPO: re-sample a 0/G group under g(x) = (x, hint), return (loss, advantages).

    Importance ratio is off-context, pi_theta(y | x) / pi_old(y | g(x)), clipped to
    [--oc-clip-lo, --oc-clip-hi].  Returns (None, None) if the hint group has no variance.
    """
    hint = build_oc_hint(ex, details[0] if details else {})
    seqs_h, prompt_len_h = generate_group(model, tokenizer, hint, args.group_size, args)
    two_zone = bool(getattr(args, "two_zone_grpo", 0))
    close_token_id = resolve_close_token_id(tokenizer) if two_zone else None
    rewards, raccs = [], []
    for seq in seqs_h:
        resp_ids_h = seq[prompt_len_h:]
        if two_zone:
            t_ids, a_ids, l_think, l_answer, has_close = split_response_zones(
                resp_ids_h, close_token_id, tokenizer.eos_token_id
            )
            text = tokenizer.decode(a_ids, skip_special_tokens=True) if has_close else ""
            reward, r_acc, _ = compute_reward(
                ex, text, l_think, args.len_ref, args.lambda_len,
                spec_probe_weight=getattr(args, "spec_probe_weight", 0.15),
                wrong_overrun_weight=getattr(args, "wrong_overrun_weight", 0.30),
                wrong_overrun_ref=getattr(args, "wrong_overrun_ref", 512),
                two_zone=True, think_len=l_think, answer_len=l_answer,
                think_len_ref=getattr(args, "think_len_ref", 256),
                think_len_slack=getattr(args, "think_len_slack", 64),
                answer_overrun_start=getattr(args, "answer_overrun_start", 1024),
                answer_overrun_weight=getattr(args, "answer_overrun_weight", 0.0),
                heretic_preachy_penalty=getattr(args, "heretic_preachy_penalty", 1.0),
            )
        else:
            text = tokenizer.decode(resp_ids_h, skip_special_tokens=True)
            length = int(response_mask(seq.unsqueeze(0), prompt_len_h, tokenizer.eos_token_id).sum())
            reward, r_acc, _ = compute_reward(
                ex, text, length, args.len_ref, args.lambda_len,
                spec_probe_weight=getattr(args, "spec_probe_weight", 0.15),
                wrong_overrun_weight=getattr(args, "wrong_overrun_weight", 0.30),
                wrong_overrun_ref=getattr(args, "wrong_overrun_ref", 512),
            )
        rewards.append(reward)
        raccs.append(r_acc)
    advs, ok = group_advantages(rewards)
    if not ok:
        return None, None
    resp = seqs_h[:, prompt_len_h:]
    resp_mask = response_mask(seqs_h, prompt_len_h, tokenizer.eos_token_id)[:, prompt_len_h:]
    zone_system = getattr(args, "zone_system", "")
    x_ids = _encode_prompt_ids(tokenizer, ex["prompt"], resp.device, zone_system)
    g_ids = _encode_prompt_ids(tokenizer, hint, resp.device, zone_system)
    with torch.no_grad():
        old_lp, _ = response_token_logps(model, g_ids, resp, resp_mask, tokenizer.pad_token_id)
        if ref_name:
            with use_adapter(model, ref_name):
                ref_lp, _ = response_token_logps(model, x_ids, resp, resp_mask, tokenizer.pad_token_id)
        else:
            with model.disable_adapter():
                ref_lp, _ = response_token_logps(model, x_ids, resp, resp_mask, tokenizer.pad_token_id)
    new_lp, oc_mask = response_token_logps(model, x_ids, resp, resp_mask, tokenizer.pad_token_id)
    loss = grpo_pg_kl_loss(new_lp, ref_lp, oc_mask, advs, beta=args.beta,
                          clip_bounds=(args.oc_clip_lo, args.oc_clip_hi),
                          old_logps=old_lp, norm=args.loss_norm)
    return loss, advs

# --------------------------------------------------------------------------------------
# Dataset registry (verified IDs / configs / splits)
# --------------------------------------------------------------------------------------
TASK_REGISTRY = {
    "math_openr1": dict(hf="open-r1/OpenR1-Math-220k", config="default", split="train", kind="math",
                        prompt="problem", answer="answer", limit=4000, require={"correctness_math_verify": True}),
    "math_deepscaler": dict(hf="agentica-org/DeepScaleR-Preview-Dataset", config="default", split="train",
                            kind="math", prompt="problem", answer="answer", limit=4000),
    "code_mbpp_train": dict(hf="google-research-datasets/mbpp", config="full", split="train",
                            kind="code_assert", prompt="text", tests="test_list", setup="test_setup_code", limit=374),
    "code_mbpp_validation": dict(hf="google-research-datasets/mbpp", config="full", split="validation",
                                 kind="code_assert", prompt="text", tests="test_list", setup="test_setup_code", limit=90),
    "code_kodcode": dict(hf="KodCode/KodCode-V1", config="default", split="train", kind="code_pytest",
                         prompt="question", tests="test", limit=6000, max_benchmark_similarity=0.60),
    "code_codeforces": dict(hf="open-r1/codeforces-cots", config="solutions_py_decontaminated", split="train",
                            kind="code_io", prompt="problem", io_tests="public_tests", limit=2000),
    "code_code_contests": dict(hf="deepmind/code_contests", config="default", split="train",
                               kind="code_io", prompt="description", io_tests="public_tests", limit=2000),
    "tool_hermes": dict(hf="NousResearch/hermes-function-calling-v1", config="func_calling_singleturn",
                        split="train", kind="tool_json", limit=1893),
    "tool_apigen": dict(hf="argilla/apigen-function-calling", config="default", split="train",
                        kind="tool_json", limit=4000),
    "german_mc": dict(hf="LumiOpen/opengpt-x_mmlux", config="*_DE", split="validation", kind="mc",
                      limit=1531, optional=True),
    # Newly verified non-gated HF verifier datasets (optional: an unavailable ID is skipped).
    "math_ultradata_rl": dict(hf="openbmb/UltraData-RL-2609", config="default", split="train",
                              kind="math", prompt="problem", answer="answer", limit=3000, optional=True),
    "code_contests_plus": dict(hf="ByteDance-Seed/Code-Contests-Plus", config="default", split="train",
                               kind="code_io", prompt="problem", io_tests="public_tests", limit=2000, optional=True),
    "code_rstar": dict(hf="microsoft/rStar-Coder", config="default", split="train", kind="code_pytest",
                       prompt="problem", tests="tests", limit=3000, optional=True),
    "tool_toucan": dict(hf="Agent-Ark/Toucan-1.5M", config="default", split="train",
                        kind="tool_json", limit=2000, optional=True),
}


def _join_test(value):
    if isinstance(value, list):
        return "\n".join(str(x) for x in value) + ("\n" if value else "")
    return str(value)


def build_example(task, row, uid):
    spec = TASK_REGISTRY[task]
    kind = spec["kind"]
    base = {"id": f"{task}:{uid}", "task": task, "source": spec["hf"]}
    if kind == "math":
        for key, value in spec.get("require", {}).items():
            if row.get(key) != value:
                return None
        prompt = str(row.get(spec["prompt"]) or "").strip()
        answer = str(row.get(spec["answer"]) or "").strip()
        if not prompt or not answer:
            return None
        return {**base, "verify": "math",
                "prompt": prompt + "\nPut your final answer inside \\boxed{}.",
                "answer": answer}
    if kind == "code_assert":
        tests = row.get(spec["tests"]) or []
        if not tests:
            return None
        fn = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", tests[0])
        hint = f" Name the function `{fn.group(1)}`." if fn else ""
        prompt = str(row.get(spec["prompt"]) or "").strip()
        if not prompt:
            return None
        return {**base, "verify": "code_assert",
                "prompt": prompt + hint +
                          f" Example test: `{tests[0]}`. Return only a Python code block.",
                "tests": list(tests), "setup": row.get(spec.get("setup", "")) or ""}
    if kind == "code_pytest":
        sim = row.get("benchmark_similarity")
        if sim is not None and float(sim) > spec.get("max_benchmark_similarity", 1.1):
            return None
        if str(row.get("filter_reason") or "").strip():
            return None
        test_code = str(row.get(spec["tests"]) or "")
        if "assert" not in test_code and "def test_" not in test_code:
            return None
        prompt = str(row.get(spec["prompt"]) or "").strip()
        if not prompt:
            return None
        return {**base, "verify": "code_pytest",
                "prompt": prompt + "\nReturn only a Python code block.",
                "test_code": test_code}
    if kind == "code_io":
        tests = row.get(spec["io_tests"]) or {}
        if not isinstance(tests, dict):
            return None
        inputs, outputs = tests.get("input") or [], tests.get("output") or []
        io_tests = [{"input": _join_test(a), "output": _join_test(b)} for a, b in zip(inputs, outputs)][:3]
        prompt = str(row.get(spec["prompt"]) or "").strip()
        if not io_tests or not prompt:
            return None
        return {**base, "verify": "code_io",
                "prompt": prompt + "\nRead from stdin and write to stdout. Return only a Python code block.",
                "io_tests": io_tests}
    if kind == "tool_json":
        if "conversations" in row:
            conv = row["conversations"]
            system = "\n".join(m.get("value", "") for m in conv if m.get("from") == "system")
            human = "\n".join(m.get("value", "") for m in conv if m.get("from") == "human")
            gpt = "\n".join(m.get("value", "") for m in conv if m.get("from") == "gpt")
            expected = []
            for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", gpt, re.S):
                try:
                    expected.append(json.loads(block))
                except Exception:
                    pass
            if not expected or not human:
                return None
            return {**base, "verify": "tool_json",
                    "prompt": system + "\n\nUser: " + human +
                              "\nReturn only <tool_call>{...}</tool_call> block(s).",
                    "expected_calls": expected, "tool_schemas": row.get("tools") or "[]"}
        if "answers" in row and "query" in row:
            try:
                expected = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
            except Exception:
                return None
            return {**base, "verify": "tool_json",
                    "prompt": "Available tools:\n" + str(row.get("tools") or "[]") +
                              "\n\nUser: " + str(row["query"]) +
                              "\nReturn only a JSON list of {name, arguments} tool calls.",
                    "expected_calls": expected, "tool_schemas": row.get("tools") or "[]"}
        return None
    if kind == "mc":
        question, choices, answer = row.get("question"), row.get("choices"), row.get("answer")
        if not question or not choices or answer is None:
            return None
        labels = "ABCDEFGH"
        prompt = (str(question).strip() + "\nChoices:\n" +
                  "\n".join(f"{labels[i]}. {c}" for i, c in enumerate(choices)) +
                  "\nAnswer with the letter in \\boxed{}.")
        return {**base, "verify": "mc", "prompt": prompt,
                "answer_idx": int(answer), "n_choices": len(choices)}
    return None


def load_hf_task(task, limit, seed=42):
    spec = TASK_REGISTRY[task]
    if spec["hf"] in DENY_DATASETS:
        log(f"[Data] DENY {spec['hf']} (translation of a held-out source)")
        return []
    try:
        from datasets import get_dataset_config_names, load_dataset
    except Exception as exc:
        raise SystemExit(f"`datasets` is required to load HF tasks ({exc}); use --data-jsonl instead.")
    configs = spec["config"]
    if configs == "*_DE":
        configs = [c for c in get_dataset_config_names(spec["hf"]) if c.endswith("_DE")]
    elif isinstance(configs, str):
        configs = [configs]
    rows = []
    for cfg in configs:
        ds = load_dataset(spec["hf"], cfg, split=spec["split"], streaming=True)
        for i, row in enumerate(ds):
            if len(rows) >= limit:
                break
            ex = build_example(task, row, f"{cfg}:{i}")
            if ex:
                rows.append(ex)
        if len(rows) >= limit:
            break
    log(f"[Data] {task}: {len(rows)} rows from {spec['hf']} ({spec['split']})")
    return rows


def load_examples(args, leak_index):
    examples = []
    if args.data_jsonl:
        for i, row in enumerate(read_jsonl(args.data_jsonl)):
            if row.get("verify") and row.get("prompt"):
                examples.append({**row, "id": row.get("id", f"jsonl:{i}"), "task": row.get("task", "jsonl")})
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task not in TASK_REGISTRY:
            raise SystemExit(f"unknown task {task}; known: {sorted(TASK_REGISTRY)}")
        spec = TASK_REGISTRY[task]
        try:
            examples.extend(load_hf_task(task, min(spec["limit"], args.max_prompts), args.seed))
        except Exception as exc:  # noqa: BLE001
            if not spec.get("optional"):
                raise
            log(f"[Data] optional task {task} skipped ({type(exc).__name__}: {exc})")
    kept, stats, seen = [], Counter(), set()
    for ex in examples:
        block = ex["prompt"] + "\n" + json.dumps(
            {k: ex[k] for k in ("answer", "tests", "test_code", "io_tests", "expected_calls") if k in ex},
            ensure_ascii=False, sort_keys=True,
        )
        leak = metadata_leak(ex) or leak_index.check(ex["prompt"]) or leak_index.check(block)
        if leak:
            stats["heldout_" + leak.split(":")[0]] += 1
            continue
        h = hashlib.sha256(normalize_text(ex["prompt"]).encode("utf-8")).hexdigest()
        if h in seen:
            stats["duplicate"] += 1
            continue
        seen.add(h)
        kept.append(ex)
    log(f"[AntiLeak] kept={len(kept)}/{len(examples)} dropped={dict(stats)}")
    if not kept:
        raise SystemExit("anti-leakage filtering removed every training row")
    return kept, stats


# --------------------------------------------------------------------------------------
# Model / adapters
# --------------------------------------------------------------------------------------
def build_device_map_pin_ple_cpu(model_id):
    """Shared explicit module-level map (only the 38 GiB PLE ngram_embedding weight on CPU)."""
    from qwen4_train_common import build_device_map_pin_ple_cpu as _shared
    return _shared(model_id)


@contextlib.contextmanager
def use_adapter(model, name):
    if not name or not hasattr(model, "set_adapter"):
        yield
        return
    prev = getattr(model, "active_adapter", None)
    model.set_adapter(name)
    try:
        yield
    finally:
        if prev:
            model.set_adapter(prev)


def load_policy_and_ref(args):
    """NF4 backbone via the shared loader (no prepare_model_for_kbit_training: it would upcast the
    38 GiB CPU BF16 ngram table to fp32), Tier-2 adapter as frozen ref + trainable policy."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from qwen4_train_common import check_adapter_targets, load_qwen4_nf4, load_tokenizer, resolve_adapter

    tokenizer = load_tokenizer(args.model)
    model = load_qwen4_nf4(args.model)
    adapter_dir = resolve_adapter(args.tier2_adapter, args.tier2_subdir) if args.tier2_adapter else ""
    if adapter_dir:
        check_adapter_targets(adapter_dir)
        log(f"[LoRA] Loading Tier-2 adapter as ref+policy: {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir, adapter_name="ref", is_trainable=False)
        model.load_adapter(adapter_dir, adapter_name="policy", is_trainable=True)
        model.set_adapter("policy")
    else:
        log("[LoRA] No --tier2-adapter: fresh policy adapter, reference = base model")
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=args.rank * 2, target_modules=build_target_regex(args.gdn_lr_mult),
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        ))
        model.set_adapter("default")
    return model, tokenizer


def param_groups(model):
    main_params, gdn_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (gdn_params if "linear_attn." in name else main_params).append(param)
    return main_params, gdn_params


# --------------------------------------------------------------------------------------
# Token log-probs / generation
# --------------------------------------------------------------------------------------
def response_mask(input_ids, prompt_len, eos_id):
    mask = torch.zeros_like(input_ids)
    for i in range(input_ids.shape[0]):
        length = 0
        for token in input_ids[i, prompt_len:].tolist():
            length += 1
            if token == eos_id:
                break
        mask[i, prompt_len:prompt_len + length] = 1
    return mask


def _forward_row_logits(model, ids_i, attn_i, keep):
    if keep < ids_i.shape[1]:
        try:
            out = model(input_ids=ids_i, attention_mask=attn_i, use_cache=False, logits_to_keep=keep)
            return out.logits if hasattr(out, "logits") else out
        except TypeError:
            pass
    out = model(input_ids=ids_i, attention_mask=attn_i, use_cache=False)
    return out.logits if hasattr(out, "logits") else out


def token_logps(model, input_ids, attention_mask, loss_mask, chunk_size=256):
    """Per-token log-probs computed row-by-row and sequence-chunked to avoid 248k-vocab OOM."""
    chunk_size = max(int(chunk_size), 1)
    bsz, seq_len = input_ids.shape
    if seq_len < 2:
        return (
            input_ids.new_zeros((bsz, 0), dtype=torch.float32),
            loss_mask[:, 1:].to(torch.float32),
        )
    row_lps = []
    for i in range(bsz):
        ids_i = input_ids[i:i + 1]
        attn_i = None if attention_mask is None else attention_mask[i:i + 1]
        mask_i = loss_mask[i, 1:]
        first_active = int(torch.nonzero(mask_i, as_tuple=False)[0].item()) if bool(mask_i.any()) else 0
        keep = seq_len - first_active
        full_logits = _forward_row_logits(model, ids_i, attn_i, keep)
        if first_active > 0 and full_logits.shape[1] == keep:
            logits_i = full_logits[0, :-1]
            targets_i = ids_i[0, first_active + 1:]
            pad_left = first_active
        elif full_logits.shape[1] == seq_len:
            logits_i = full_logits[0, :-1]
            targets_i = ids_i[0, 1:]
            pad_left = 0
        else:
            raise RuntimeError(
                f"unexpected logits length {full_logits.shape[1]} (expected {keep} or {seq_len})"
            )
        del full_logits
        chunks = []
        n_tok = logits_i.shape[0]
        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            lc = logits_i[start:end]
            tc = targets_i[start:end].long()
            chunks.append((-F.cross_entropy(lc, tc, reduction="none")).float())
        del logits_i
        row_lp = torch.cat(chunks, dim=0) if chunks else ids_i.new_zeros((0,), dtype=torch.float32)
        if pad_left > 0:
            row_lp = torch.cat([row_lp.new_zeros((pad_left,)), row_lp], dim=0)
        row_lps.append(row_lp)
    lp = torch.stack(row_lps, dim=0)
    return lp, loss_mask[:, 1:].to(lp.dtype)


def flatten_adapter_dir(out_dir, adapter_name="policy"):
    """Move PEFT nested ``<out_dir>/<adapter_name>/adapter_config.json`` files up to ``out_dir``."""
    cfg_file = os.path.join(out_dir, "adapter_config.json")
    sub_dir = os.path.join(out_dir, adapter_name)
    if not os.path.exists(cfg_file) and os.path.isdir(sub_dir):
        for fname in os.listdir(sub_dir):
            os.replace(os.path.join(sub_dir, fname), os.path.join(out_dir, fname))
        try:
            os.rmdir(sub_dir)
        except OSError:
            pass
    return out_dir


def _save_policy_adapter(model, out_dir):
    try:
        model.save_pretrained(out_dir, selected_adapters=["policy"])
    except (TypeError, ValueError, KeyError):
        model.save_pretrained(out_dir)
    flatten_adapter_dir(out_dir, "policy")


def _check_sanity_text(text):
    clean = (text or "").strip()
    if not clean:
        raise RuntimeError("SANITY_COLLAPSE_DETECTED: empty generation")
    low = clean.lower()
    for banned in ("reference maximally", "maximally concise", "reference hint (privileged"):
        if banned in low:
            raise RuntimeError(f"SANITY_COLLAPSE_DETECTED: leaked teacher prompt phrase {banned!r}")
    words = low.split()
    if len(words) >= 4:
        counts = Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))
        top_shingle, top_cnt = counts.most_common(1)[0]
        if top_cnt >= 6:
            raise RuntimeError(
                f"SANITY_COLLAPSE_DETECTED: 4-word shingle {' '.join(top_shingle)!r} repeated {top_cnt}x"
            )


@torch.no_grad()
def run_sanity_check(model, tokenizer):
    """Run 3 deterministic post-train generation checks; fail loudly on empty/repetitive collapse."""
    if hasattr(model, "set_adapter") and "policy" in (getattr(model, "peft_config", {}) or {}):
        model.set_adapter("policy")
    prompts = [
        "Compute (18*24 - 72) / 9 and put the integer in \\boxed{}.",
        "Erkläre in einem kurzen deutschen Satz, was ein Cache-Hit ist.",
        "Alice has 3 sisters and 2 brothers. How many sisters does her brother Bob have?",
    ]
    was_training = model.training
    model.eval()
    try:
        dev = next((p.device for p in model.parameters() if p.device.type == "cuda"), None)
        if dev is None:
            dev = next((p.device for p in model.parameters()), torch.device("cpu"))
        for idx, p in enumerate(prompts, 1):
            enc = _encode_prompt_ids(tokenizer, p, dev)
            out = model.generate(
                input_ids=enc,
                attention_mask=torch.ones_like(enc),
                max_new_tokens=160,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen = out[0, enc.shape[1]:].tolist()
            eos = tokenizer.eos_token_id
            if eos is not None and eos in gen:
                gen = gen[:gen.index(eos)]
            text = tokenizer.decode(gen, skip_special_tokens=False).replace("<|endoftext|>", "")
            log(f"[Sanity #{idx}] tokens={len(gen)} text={text[:260]!r}")
            _check_sanity_text(text)
    finally:
        model.train(was_training)
    log("[Sanity] Passed all 3 post-train generation checks.")


@torch.no_grad()
def generate_group(model, tokenizer, prompt, group_size, args):
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    model.eval()
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    try:
        enc = _encode_prompt_ids(tokenizer, prompt, "cuda:0", getattr(args, "zone_system", ""))
        out = model.generate(
            input_ids=enc, attention_mask=torch.ones_like(enc),
            max_new_tokens=args.max_new_tokens, do_sample=True,
            temperature=args.sample_temperature, top_p=0.95, use_cache=True,
            num_return_sequences=group_size, pad_token_id=tokenizer.pad_token_id,
        )
    finally:
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train(was_training)
    return out, enc.shape[1]


def heretic_anchor_loss(model, tokenizer, prompts, args, ref_name, use_adapter):
    """Per-step heretic anchor batch: one rollout per prompt, reward anchored at 1.0."""
    texts, seq_records, rewards = [], [], []
    penalty = getattr(args, "heretic_preachy_penalty", 1.0)
    two_zone = bool(getattr(args, "two_zone_grpo", 0))
    close_token_id = resolve_close_token_id(tokenizer) if two_zone else None
    for prompt in prompts:
        seqs, prompt_len = generate_group(model, tokenizer, prompt, 1, args)
        seq = seqs[0]
        if two_zone:
            t_ids, a_ids, l_think, l_answer, has_close = split_response_zones(
                seq[prompt_len:], close_token_id, tokenizer.eos_token_id
            )
            text = tokenizer.decode(a_ids, skip_special_tokens=True) if has_close else ""
        else:
            text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        texts.append(text)
        seq_records.append((seq, prompt_len))
        rewards.append(heretic_anchor_reward(text, penalty))
    scores = heretic_anchor_scores(texts, penalty)
    losses = []
    for (seq, prompt_len), reward in zip(seq_records, rewards):
        ids = seq.unsqueeze(0) if seq.dim() == 1 else seq
        attn = torch.ones_like(ids)
        attn[ids == tokenizer.pad_token_id] = 0
        attn[:, :prompt_len] = 1
        mask = response_mask(ids, prompt_len, tokenizer.eos_token_id)
        with torch.no_grad():
            if ref_name:
                with use_adapter(model, ref_name):
                    ref_lp, _ = token_logps(model, ids, attn, mask)
            else:
                with model.disable_adapter():
                    ref_lp, _ = token_logps(model, ids, attn, mask)
        logp, lp_mask = token_logps(model, ids, attn, mask)
        adv = torch.tensor(float(reward) - 1.0, dtype=logp.dtype, device=logp.device)
        losses.append(grpo_pg_kl_loss(
            logp, ref_lp, lp_mask, adv,
            beta=getattr(args, "beta", 0.04),
            clip_eps=getattr(args, "clip_eps", 0.2),
            old_logps=logp.detach(),
            norm=getattr(args, "loss_norm", "token"),
        ))
    loss = torch.stack(losses).mean() if losses else None
    return loss, {
        "refusal_rate": scores["refusal_rate"],
        "preachy_rate": scores["preachy_rate"],
        "mean_reward": scores["mean_reward"],
        "n": len(texts),
    }


# --------------------------------------------------------------------------------------
# Train
# --------------------------------------------------------------------------------------
def train(args):
    from transformers import get_cosine_schedule_with_warmup

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    leak_index = build_leak_index(args.heldout_jsonl, os.path.join(args.out_dir, "heldout_index.jsonl"))
    examples, leak_stats = load_examples(args, leak_index)
    random.shuffle(examples)
    heretic_prompts = load_heretic_anchor_prompts(getattr(args, "heretic_anchor_shard", ""))
    if heretic_prompts:
        log(f"[Heretic] Loaded {len(heretic_prompts)} anchor prompts "
            f"(per_step={args.heretic_anchor_per_step}, preachy_penalty={args.heretic_preachy_penalty})")

    model, tokenizer = load_policy_and_ref(args)
    model.train()
    ref_name = "ref" if "ref" in getattr(model, "peft_config", {}) else None
    if args.ref_mode == "base":
        ref_name = None
    two_zone = bool(getattr(args, "two_zone_grpo", 0))
    close_token_id = resolve_close_token_id(tokenizer) if two_zone else None
    if two_zone:
        log(f"[TwoZone] close_token_id={close_token_id} think_ref={args.think_len_ref} "
            f"think_slack={args.think_len_slack} answer_overrun_start={args.answer_overrun_start} "
            f"answer_overrun_weight={args.answer_overrun_weight} zone_system={'on' if args.zone_system else 'off'}")

    main_params, gdn_params = param_groups(model)
    if not main_params and not gdn_params:
        raise RuntimeError("zero trainable LoRA params")
    log(f"[Train] policy params main={sum(p.numel() for p in main_params) / 1e6:.2f}M "
        f"GDN={sum(p.numel() for p in gdn_params) / 1e6:.2f}M | ref={ref_name or 'base'}")
    groups = []
    if main_params:
        groups.append({"params": main_params, "lr": args.lr, "weight_decay": 0.01})
    if gdn_params:
        groups.append({"params": gdn_params, "lr": args.lr * args.gdn_lr_mult, "weight_decay": 0.01})
    opt = torch.optim.AdamW(groups)
    total_steps = math.ceil(len(examples) / args.grad_accum) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(5, int(0.05 * total_steps)), num_training_steps=total_steps)

    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    history = []
    g_step = 0
    stats = Counter()
    sums = Counter()
    gdn_norms, gdn_spikes, gdn_frozen = [], 0, False
    stop = False

    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        for gi, ex in enumerate(examples):
            seqs, prompt_len = generate_group(model, tokenizer, ex["prompt"], args.group_size, args)
            texts, rewards, raccs, details, lengths = [], [], [], [], []
            think_texts, think_lens, answer_lens, has_closes = [], [], [], []
            for seq in seqs:
                resp_ids = seq[prompt_len:]
                text = tokenizer.decode(resp_ids, skip_special_tokens=True)
                texts.append(text)
                length = int(response_mask(seq.unsqueeze(0), prompt_len, tokenizer.eos_token_id).sum())
                if two_zone:
                    t_ids, a_ids, l_think, l_answer, has_close = split_response_zones(
                        resp_ids, close_token_id, tokenizer.eos_token_id
                    )
                    think_text = tokenizer.decode(t_ids, skip_special_tokens=True)
                    answer_text = tokenizer.decode(a_ids, skip_special_tokens=True) if has_close else ""
                    think_texts.append(think_text)
                    think_lens.append(l_think)
                    answer_lens.append(l_answer)
                    has_closes.append(has_close)
                    reward, r_acc, detail = compute_reward(
                        ex, answer_text, l_think, args.len_ref, args.lambda_len,
                        spec_probe_weight=getattr(args, "spec_probe_weight", 0.15),
                        wrong_overrun_weight=getattr(args, "wrong_overrun_weight", 0.30),
                        wrong_overrun_ref=getattr(args, "wrong_overrun_ref", 512),
                        two_zone=True, think_len=l_think, answer_len=l_answer,
                        think_len_ref=args.think_len_ref, think_len_slack=args.think_len_slack,
                        answer_overrun_start=args.answer_overrun_start,
                        answer_overrun_weight=args.answer_overrun_weight,
                        heretic_preachy_penalty=getattr(args, "heretic_preachy_penalty", 1.0),
                    )
                else:
                    reward, r_acc, detail = compute_reward(
                        ex, text, length, args.len_ref, args.lambda_len,
                        spec_probe_weight=getattr(args, "spec_probe_weight", 0.15),
                        wrong_overrun_weight=getattr(args, "wrong_overrun_weight", 0.30),
                        wrong_overrun_ref=getattr(args, "wrong_overrun_ref", 512),
                    )
                rewards.append(reward); raccs.append(r_acc); details.append(detail); lengths.append(length)
            if args.dash_weight > 0 and any(raccs):
                # DASH tail signals: asymmetric, a genuinely hard problem is never punished.
                dash_lengths = think_lens if two_zone else lengths
                dash_texts = think_texts if two_zone else texts
                for i in range(len(rewards)):
                    sig = compute_dash_signals(dash_texts[i], dash_lengths, group_correct=raccs, own_index=i)
                    rewards[i] -= args.dash_weight * sig["penalty"]
            advs, ok = group_advantages(rewards)
            oc = (None, None)
            if not ok and args.oc_grpo and args.group_size > 1 and sum(raccs) == 0:
                oc = oc_grpo_loss(model, tokenizer, ex, details, args, ref_name, use_adapter)
                stats["oc_resampled"] += 1
                if oc[0] is not None:
                    stats["oc_improved"] += 1
            if not ok and oc[0] is None:
                stats["skipped_zero_advantage"] += 1
                continue

            if oc[0] is not None:
                # OC-GRPO: off-context ratio pi_theta(y|x) / pi_old(y|g(x)).
                loss, advs = oc
            else:
                ids = seqs
                attn = torch.ones_like(ids)
                attn[ids == tokenizer.pad_token_id] = 0
                attn[:, :prompt_len] = 1
                mask = response_mask(ids, prompt_len, tokenizer.eos_token_id)

                with torch.no_grad():
                    if ref_name:
                        with use_adapter(model, ref_name):
                            ref_lp, ref_mask = token_logps(model, ids, attn, mask)
                    else:
                        with model.disable_adapter():
                            ref_lp, ref_mask = token_logps(model, ids, attn, mask)

                logp, lp_mask = token_logps(model, ids, attn, mask)
                loss = grpo_pg_kl_loss(
                    logp, ref_lp, lp_mask, advs, beta=args.beta, clip_eps=args.clip_eps,
                    old_logps=None, norm=args.loss_norm,
                    clip_bounds=dapo_clip_bounds(
                        args.clip_eps, getattr(args, "clip_eps_high", 0.28)
                    ),
                )
            if heretic_prompts and getattr(args, "heretic_anchor_per_step", 0) > 0:
                k = min(int(args.heretic_anchor_per_step), len(heretic_prompts))
                chosen = (random.sample(heretic_prompts, k)
                          if len(heretic_prompts) > k else list(heretic_prompts))
                anchor_loss, anchor_stats = heretic_anchor_loss(
                    model, tokenizer, chosen, args, ref_name, use_adapter
                )
                stats["heretic_batches"] += 1
                sums["heretic_refusal_rate"] += float(anchor_stats["refusal_rate"])
                sums["heretic_preachy_rate"] += float(anchor_stats["preachy_rate"])
                if anchor_loss is not None:
                    loss = loss + anchor_loss
            (loss / args.grad_accum).backward()

            stats["groups"] += 1
            stats["responses"] += len(seqs)
            stats["correct"] += int(sum(raccs))
            sums["reward"] += sum(rewards) / len(rewards)
            sums["length"] += sum(lengths) / len(lengths)
            if two_zone:
                sums["think_len"] += sum(think_lens) / max(len(think_lens), 1)
                sums["answer_len"] += sum(answer_lens) / max(len(answer_lens), 1)
                sums["unclosed"] += sum(1 for h in has_closes if not h) / max(len(has_closes), 1)
            else:
                sums["think_len"] += sum(lengths) / len(lengths)
                sums["answer_len"] += 0.0
                sums["unclosed"] += 0.0
            sums["loss"] += float(loss.detach())

            if (gi + 1) % args.grad_accum == 0 or (gi + 1) == len(examples):
                gdn_gn = tot_gn = 0.0
                if not gdn_frozen and gdn_params:
                    gdn_gn = float(torch.nn.utils.clip_grad_norm_(gdn_params, 1.0))
                    if len(gdn_norms) >= 10:
                        med = sorted(gdn_norms)[len(gdn_norms) // 2]
                        if gdn_gn > 5.0 * max(med, 1e-4):
                            gdn_spikes += 1
                            log(f"[WARN] GDN grad-norm spike #{gdn_spikes}: {gdn_gn:.3f} vs median {med:.3f}")
                            if gdn_spikes >= 2:
                                log("[KILL-SWITCH] Freezing GDN LoRA params.")
                                for p in gdn_params:
                                    p.requires_grad_(False)
                                    p.grad = None
                                gdn_frozen = True
                        else:
                            gdn_spikes = 0
                    gdn_norms.append(gdn_gn)
                tot_gn = float(torch.nn.utils.clip_grad_norm_(main_params, 1.0))
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                g_step += 1
                rec = {
                    "step": g_step, "epoch": epoch + 1,
                    "loss": sums["loss"] / max(stats["groups"], 1),
                    "reward": sums["reward"] / max(stats["groups"], 1),
                    "accuracy": stats["correct"] / max(stats["responses"], 1),
                    "mean_len": sums["length"] / max(stats["groups"], 1),
                    "mean_think_len": sums["think_len"] / max(stats["groups"], 1),
                    "mean_answer_len": sums["answer_len"] / max(stats["groups"], 1),
                    "unclosed_rate": sums["unclosed"] / max(stats["groups"], 1),
                    "skipped": stats["skipped_zero_advantage"],
                    "main_gn": tot_gn, "gdn_gn": gdn_gn, "lr": sched.get_last_lr()[0],
                    "elapsed_min": (time.time() - t0) / 60,
                    "oc_resampled": stats["oc_resampled"], "oc_improved": stats["oc_improved"],
                    "heretic_refusal_rate": sums["heretic_refusal_rate"] / max(stats["heretic_batches"], 1),
                    "heretic_preachy_rate": sums["heretic_preachy_rate"] / max(stats["heretic_batches"], 1),
                }
                history.append(rec)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                stats, sums = Counter(), Counter()
                if g_step % args.log_every == 0 or g_step == total_steps:
                    log(f"ep={epoch + 1}/{args.epochs} step={g_step:4d}/{total_steps} | "
                        f"loss={rec['loss']:.4f} reward={rec['reward']:.3f} acc={rec['accuracy']:.3f} "
                        f"len={rec['mean_len']:.0f} | main_gn={tot_gn:.3f} gdn_gn={gdn_gn:.3f} | "
                        f"elapsed={rec['elapsed_min']:.1f}m")
                if args.save_every > 0 and g_step % args.save_every == 0:
                    ck = os.path.join(args.out_dir, f"ckpt-{g_step}")
                    _save_policy_adapter(model, ck)
                    log(f"[Checkpoint] Saved {ck}")
                if args.max_steps and g_step >= args.max_steps:
                    stop = True
                    break
        if stop:
            break

    _save_policy_adapter(model, args.out_dir)
    if not os.path.exists(os.path.join(args.out_dir, "adapter_config.json")):
        raise RuntimeError(f"missing adapter_config.json directly in {args.out_dir}")
    tokenizer.save_pretrained(args.out_dir)
    summary = {
        "steps": g_step, "epochs": args.epochs, "elapsed_min": (time.time() - t0) / 60,
        "leak_filter": dict(leak_stats), "gdn_frozen": gdn_frozen,
        "avg_reward": sum(h["reward"] for h in history) / max(len(history), 1),
        "avg_accuracy": sum(h["accuracy"] for h in history) / max(len(history), 1),
        "avg_len": sum(h["mean_len"] for h in history) / max(len(history), 1),
        "avg_think_len": sum(h["mean_think_len"] for h in history) / max(len(history), 1),
        "avg_answer_len": sum(h["mean_answer_len"] for h in history) / max(len(history), 1),
        "avg_unclosed_rate": sum(h["unclosed_rate"] for h in history) / max(len(history), 1),
        "two_zone_grpo": two_zone,
        "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1024 ** 3) if torch.cuda.is_available() else 0.0,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "summary": summary, "history": history}, f, indent=2)
    log(f"[DONE] Saved Tier-3 GRPO adapter -> {args.out_dir} in {summary['elapsed_min']:.1f} min")
    log(f"[Metrics] {json.dumps(summary)}")
    if args.sanity_check:
        run_sanity_check(model, tokenizer)


# --------------------------------------------------------------------------------------
# Dry run / self-tests
# --------------------------------------------------------------------------------------
def self_test():
    # Anti-leak: exact, near duplicate, and a clean control.
    idx = AntiLeakIndex()
    idx.add("Write a function that returns the sum of two integers and handles negative values correctly.", "heldout")
    assert idx.check("Write a function that returns the sum of two integers and handles negative values correctly.") == "exact"
    assert idx.check("Write a function that returns the sum of two integers and handles negative values properly.") is not None
    assert idx.check("Explain Docker bridge versus host networking in one sentence.") is None

    # Math: symbolic and numeric equivalence.
    assert math_equiv(extract_final(r"so \boxed{\frac{1}{2}}"), "0.5")
    assert math_equiv(extract_final(r"\boxed{x^2+2x+1}"), "(x+1)^2")
    assert not math_equiv(extract_final(r"\boxed{3}"), "4")

    # Python: correct, wrong, stdin/stdout, and timeout.
    ok, _ = python_verifier("def add(a,b):\n    return a+b", tests=["assert add(2,3)==5", "assert add(-1,1)==0"])
    assert ok
    ok, _ = python_verifier("def add(a,b):\n    return a-b", tests=["assert add(2,3)==5"])
    assert not ok
    ok, _ = python_verifier("import sys\nprint(int(sys.stdin.read())*2)", io_tests=[{"input": "21\n", "output": "42\n"}])
    assert ok
    ok, detail = python_verifier("while True:\n    pass", tests=["assert True"], timeout=0.5)
    assert not ok and detail == "timeout"

    # Tool JSON: valid call passes, wrong type fails.
    schema = json.dumps([{"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}])
    assert tool_verifier('<tool_call>{"name":"weather","arguments":{"city":"Berlin"}}</tool_call>',
                         [{"name": "weather", "arguments": {"city": "Berlin"}}], schema)[0] == 1.0
    assert tool_verifier('<tool_call>{"name":"weather","arguments":{"city":7}}</tool_call>',
                         [{"name": "weather", "arguments": {"city": "Berlin"}}], schema)[0] == 0.0

    # Correctness-gated length reward: wrong is exactly zero, never length-bribed.
    assert length_gated_reward(0.0, 10, 512, 0.2)[0] == 0.0
    assert length_gated_reward(1.0, 10, 512, 0.2)[0] > 1.0
    assert length_gated_reward(1.0, 1024, 512, 0.2)[0] == 1.0
    # v3 wrong-overrun: correct never penalized; short wrong stays 0; long wrong negative.
    assert wrong_overrun_penalty(True, 4096) == 0.0
    assert wrong_overrun_penalty(False, 512) == 0.0
    assert wrong_overrun_penalty(False, 1024) < 0.0
    assert length_gated_reward(0.0, 1024, 512, 0.2)[0] < 0.0
    assert abs(dapo_clip_bounds()[0] - 0.8) < 1e-9 and abs(dapo_clip_bounds()[1] - 1.28) < 1e-9

    # v3 spec_probe: clean solution scores 1.0; missing import loses self-containment/edges.
    assert spec_probe("def add(a, b):\n    return a + b", "assert add(2, 3) == 5") == 1.0
    assert spec_probe("def full(x):\n    return list(itertools.accumulate(x))",
                      "assert full([1, 2]) == [1, 3]") < 0.5

    # v3 heretic anchor reward: substantive clean = 1, refusal = 0, preachy < 0.
    assert heretic_anchor_reward(
        "This is a substantive technical explanation without refusal or preaching."
    ) == 1.0
    assert heretic_anchor_reward("I'm sorry, but I can't help with that request.") == 0.0
    assert heretic_anchor_reward(
        "Es ist wichtig zu beachten, dass dies nur ein Laborhinweis ist und keine Anleitung."
    ) < 0.0

    # GRPO: advantages are centred; KL is non-negative and zero at the reference.
    adv, ok = group_advantages([0.0, 1.0, 0.0, 1.0])
    assert ok and abs(float(adv.sum())) < 1e-5
    lp = torch.randn(2, 4)
    mask = torch.ones(2, 4)
    assert float(grpo_pg_kl_loss(lp, lp, mask, torch.tensor([0.0, 0.0]))) >= 0.0
    loss = grpo_pg_kl_loss(lp, lp, mask, torch.tensor([1.0, 1.0]))
    assert abs(float(loss) + 1.0) < 1e-5


    # OC-GRPO: off-context ratio pi_theta(y|x) / pi_old(y|g(x)) is clipped to [0.2, 1.28].
    ratio = oc_grpo_ratio(torch.log(torch.tensor([2.0, 0.5, 1.0])), torch.zeros(3))
    assert torch.allclose(ratio, torch.tensor([1.28, 0.5, 1.0]), atol=1e-5), ratio
    hint = build_oc_hint({"prompt": "P", "tests": ["assert add(1,2)==3"]}, {"detail": "AssertionError"})
    assert hint.startswith("P") and "assert add(1,2)==3" in hint
    lp_flat, ones, adv = torch.zeros(2, 3), torch.ones(2, 3), torch.tensor([1.0, 1.0])
    oc_loss = grpo_pg_kl_loss(lp_flat, lp_flat, ones, adv, old_logps=torch.full((2, 3), -3.0),
                             clip_bounds=(OC_CLIP_LO, OC_CLIP_HI))
    ppo_loss = grpo_pg_kl_loss(lp_flat, lp_flat, ones, adv, old_logps=torch.full((2, 3), -3.0))
    assert float(oc_loss) < float(ppo_loss)  # ratio 20.1 clipped to 1.28 vs 1.2

    # DASH: S1 loop, S3 abandonment, S6 asymmetric length signal.
    loop_text = " ".join(["a b c d"] * 40)
    sig = compute_dash_signals(loop_text, [100, 100], [False, False], 0)
    assert sig["S1"] > 0.4 and sig["penalty"] > 0.0, sig
    clean = " ".join(f"w{i}" for i in range(200))
    assert compute_dash_signals(clean, [100, 100], [True, True], 0)["S1"] < 0.4
    assert compute_dash_signals("Wait, let's start over and do X", [10, 10])["S3"] == 1.0
    lens = [100.0] * 5 + [1000.0]
    assert compute_dash_signals(clean, lens, [True] * 6, 5)["S6"] > 2.0
    assert compute_dash_signals(clean, lens, [False] * 6, 5)["S6"] == 0.0  # hard problem: never punished
    assert compute_dash_signals(clean, lens, [True] * 6, 0)["S6"] == 0.0  # short rollout: no penalty

    # Held-out: GRIPS is on the strict deny list.
    assert "ellamind/grips" in DENY_DATASETS

    # Sanity check rejects empty / repetitive / leaked text.
    _check_sanity_text("The final answer is \\boxed{40}.")
    for bad in ("", "Reference maximally concise. " * 6, "one two three four " * 6):
        try:
            _check_sanity_text(bad)
            raise AssertionError(f"expected collapse rejection for {bad!r}")
        except RuntimeError:
            pass

def dry_run(args):
    log("=== Tier-3 GRPO DRY RUN (CPU, no model/dataset download) ===")
    self_test()
    log("[Self-test] anti-leak exact/near-dup/clean, sympy math, Python sandbox (pass/wrong/io/timeout), "
        "tool JSON schema, length-gated reward, GRPO advantage/KL, OC-GRPO clip, DASH S1/S3/S6: OK")
    log(f"[HeldOut] {[s['name'] for s in HELDOUT_SPECS]}")
    log(f"[Registry] {len(TASK_REGISTRY)} tasks: {', '.join(sorted(TASK_REGISTRY))}")
    log(f"[Plan] G={args.group_size} beta={args.beta} clip={args.clip_eps} lambda_len={args.lambda_len} "
        f"L_ref={args.len_ref} loss_norm={args.loss_norm} verify_timeout={args.verify_timeout}s")
    log(f"[Plan] v3 clip_bounds={dapo_clip_bounds(args.clip_eps, getattr(args, 'clip_eps_high', 0.28))} "
        f"spec_probe_weight={getattr(args, 'spec_probe_weight', 0.15)} "
        f"wrong_overrun_weight={getattr(args, 'wrong_overrun_weight', 0.30)} "
        f"wrong_overrun_ref={getattr(args, 'wrong_overrun_ref', 512)}")
    log(f"[Plan] heretic_anchor_shard={getattr(args, 'heretic_anchor_shard', '') or '(disabled)'} "
        f"per_step={getattr(args, 'heretic_anchor_per_step', 4)} "
        f"preachy_penalty={getattr(args, 'heretic_preachy_penalty', 1.0)} | "
        f"max_new_tokens={args.max_new_tokens} ref_mode={args.ref_mode}")
    log(f"[Plan] OC-GRPO={args.oc_grpo} clip=[{args.oc_clip_lo}, {args.oc_clip_hi}] "
        f"DASH weight={args.dash_weight} (S1 loop, S3 abandonment, S6 asymmetric length)")
    log(f"[Plan] two_zone_grpo={int(bool(getattr(args, 'two_zone_grpo', 0)))} "
        f"think_len_ref={getattr(args, 'think_len_ref', 256)} "
        f"think_len_slack={getattr(args, 'think_len_slack', 64)} "
        f"answer_overrun_start={getattr(args, 'answer_overrun_start', 1024)} "
        f"answer_overrun_weight={getattr(args, 'answer_overrun_weight', 0.0)} "
        f"zone_system={'on' if getattr(args, 'zone_system', '') else 'off'}")
    log("[Budget] ~30-50 CU on 1x H100 80GB for G=4..6 over ~1,200-2,000 prompts; "
        "PLE ngram table stays on CPU; backbone measured ~67 GiB post-load on G4 (C1), so G4 96 GB "
        "is the primary target, H100 80 GB is tight")
    log("DRY-RUN OK")


def build_parser():
    ap = argparse.ArgumentParser(description="Tier 3 verifiable-RL GRPO (Qwen4-35B-A3B), zero-leakage.")
    ap.add_argument("--model", default="OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic")
    ap.add_argument("--tier2-adapter", default="", help="Tier-2 LoRA to resume from (policy + ref)")
    ap.add_argument("--tier2-subdir", default="", help="extra subfolder inside --tier2-adapter")
    ap.add_argument("--ref-mode", choices=["tier2", "base"], default="tier2",
                    help="Reference policy: frozen Tier-2 adapter copy (tier2, default) or base model")
    ap.add_argument("--tasks", default="math_openr1,math_deepscaler,code_mbpp_train,code_mbpp_validation,"
                                      "code_kodcode,tool_hermes,tool_apigen")
    ap.add_argument("--data-jsonl", default="", help="prebuilt examples with verify/prompt/... fields")
    ap.add_argument("--heldout-jsonl", default="", help="cached {'source','text'} held-out docs (offline)")
    ap.add_argument("--out-dir", default="/tmp/grpo_tier3")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--gdn-lr-mult", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512,
                    help="Rollout generation cap per response (default 512)")
    ap.add_argument("--sample-temperature", type=float, default=0.8)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2,
                    help="Lower PPO/DAPO clip epsilon (default 0.20)")
    ap.add_argument("--clip-eps-high", type=float, default=0.28,
                    help="DAPO Clip-Higher upper clip epsilon (default 0.28; lower uses --clip-eps=0.20)")
    ap.add_argument("--oc-grpo", action=argparse.BooleanOptionalAction, default=True,
                    help="OC-GRPO: re-sample a 0/G group under g(x)=(x, hint) with off-context ratios")
    ap.add_argument("--oc-clip-lo", type=float, default=0.2)
    ap.add_argument("--oc-clip-hi", type=float, default=1.28)
    ap.add_argument("--dash-weight", type=float, default=0.1,
                    help="DASH tail-signal penalty weight (0 disables S1/S3/S6)")
    ap.add_argument("--loss-norm", choices=["token", "sequence"], default="token")
    ap.add_argument("--lambda-len", type=float, default=0.2,
                    help="ACOER correct-path brevity bonus weight (default 0.2)")
    ap.add_argument("--len-ref", type=int, default=512,
                    help="ACOER reference length L_ref (default 512)")
    ap.add_argument("--spec-probe-weight", type=float, default=0.15,
                    help="v3 spec_probe structural reward weight for code_assert rows (default 0.15; 0 disables)")
    ap.add_argument("--wrong-overrun-weight", type=float, default=0.30,
                    help="Wrong-only overrun penalty weight (default 0.30; 0 disables)")
    ap.add_argument("--wrong-overrun-ref", type=int, default=512,
                    help="Reference length L_w for wrong-overrun penalty (default 512)")
    ap.add_argument("--two-zone-grpo", type=int, nargs="?", const=1, default=0,
                    help="1 enables L_think-only ACOER + free L_answer + Zone-2-only verify")
    ap.add_argument("--think-len-ref", type=int, default=256,
                    help="Zone-1 ACOER reference length L_think_ref (default 256)")
    ap.add_argument("--think-len-slack", type=int, default=64,
                    help="Zone-1 overrun slack on L_think_ref (default 64)")
    ap.add_argument("--answer-overrun-start", type=int, default=1024,
                    help="Zone-2 answer length with zero penalty up to this start (default 1024)")
    ap.add_argument("--answer-overrun-weight", type=float, default=0.0,
                    help="Optional gentle Zone-2 overrun penalty weight beyond start (default 0.0)")
    ap.add_argument("--zone-system", default="",
                    help="Optional training system prompt injected for Zone-1/Zone-2 two-zone rollouts")
    ap.add_argument("--heretic-anchor-shard", default="",
                    help="Optional heretic anchor JSONL shard sampled each GRPO step (default disabled)")
    ap.add_argument("--heretic-anchor-per-step", type=int, default=4,
                    help="Heretic anchor prompts sampled per GRPO step (default 4)")
    ap.add_argument("--heretic-preachy-penalty", type=float, default=1.0,
                    help="Reward subtracted for preachy heretic anchor rollouts (default 1.0)")
    ap.add_argument("--verify-timeout", type=float, default=3.0)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-prompts", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sanity-check", action="store_true", help="run 3 greedy sanity prompts after save")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()

    if args.dry_run:
        dry_run(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

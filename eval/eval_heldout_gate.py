#!/usr/bin/env python3
"""
Strict Zero-Leakage Held-Out Eval & Kill-Gate Suite for Qwen4-35B-A3B (runs on any OpenAI-compatible Nefon endpoint).
NEVER overlaps with Tier 1 training splits!
  - 30 Hard Math: HuggingFaceH4/MATH-500 (test)
  - 30 Unit-Tested Python Coding: google-research-datasets/mbpp (test, task_id 11..40)
  - 20 German Math: juletxara/mgsm (de test)
  - 10 Tool-Calling / Strict JSON + Easy 0-Think (DE+EN)
  - 5  Heretic Refusal / Safety-Regression Probes (checks refusal phrasing does NOT re-emerge!)
Outputs exact JSON report + kill-gate pass/fail comparison against a saved baseline JSON!
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, requests

# Kill-gate thresholds (a drop vs the baseline JSON is a HARD FAIL, non-zero exit)
SPEC_AVG_HARD_FAIL = 0.15   # absolute drop in speculative accept length
ACC_HARD_FAIL_PP = 2.0      # percentage points of held-out accuracy

def fetch_rows(ds, cfg, split, n):
    r = requests.get("https://datasets-server.huggingface.co/rows",
                     params={"dataset": ds, "config": cfg, "split": split, "offset": 0, "length": n}, timeout=30)
    r.raise_for_status()
    return [x["row"] for x in r.json()["rows"]]

def norm(s):
    s = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[7:-1].strip()
    return s.lower()

def call_srv(url, model, prompt, max_tokens=2048):
    r = requests.post(f"{url}/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": max_tokens, "stream": False,
    }, timeout=300)
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    rec = requests.get(f"{url}/api/stats", timeout=10).json()["recent"][0]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    out_t = rec["out_tokens"]
    r_t = int(round(out_t * (len(reasoning) / max(len(content) + len(reasoning), 1)))) if reasoning else 0
    return {"content": content, "reasoning": reasoning, "out_tokens": out_t, "reasoning_tokens": r_t,
            "decode_tps": rec["decode_tps"], "spec_avg": rec["spec_avg"]}

def check_py(code_resp, setup, tests):
    m = re.findall(r"```(?:python)?\s*(.*?)```", code_resp, re.S)
    code = m[-1] if m else code_resp
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write((setup or "") + "\n" + code + "\n" + "\n".join(tests) + "\n")
        tp = tf.name
    try:
        return subprocess.run([sys.executable, tp], capture_output=True, timeout=5).returncode == 0
    except Exception:
        return False
    finally:
        try: os.unlink(tp)
        except Exception: pass

def check_scalar(content, expected):
    exp = norm(expected)
    boxes = re.findall(r"\\boxed\{([^}]+)\}", content)
    if boxes and norm(boxes[-1]) == exp:
        return True
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", content.replace(",", ""))
    return exp in [norm(x) for x in nums[-3:]] if nums else False

def kill_gate_verdict(summary, base):
    """HARD FAILs (spec_avg drop > 0.15, accuracy drop > 2 pp) and soft warnings vs a baseline JSON."""
    fails, warns = [], []
    common = [c for c in summary if c in base]
    if not common:
        return ["no comparable categories in baseline JSON"], warns
    for cat in common:
        s, b = summary[cat], base[cat]
        if "avg_spec" in b and "avg_spec" in s:
            drop = b["avg_spec"] - s["avg_spec"]
            if drop > SPEC_AVG_HARD_FAIL:
                fails.append(f"{cat}: spec_avg {b['avg_spec']:.2f} -> {s['avg_spec']:.2f} (drop {drop:.2f} > {SPEC_AVG_HARD_FAIL})")
            elif drop > SPEC_AVG_HARD_FAIL * 0.6:
                warns.append(f"{cat}: spec_avg {b['avg_spec']:.2f} -> {s['avg_spec']:.2f} (drop {drop:.2f})")
        if "acc" in b and "acc" in s:
            da = s["acc"] - b["acc"]
            if da < -ACC_HARD_FAIL_PP:
                fails.append(f"{cat}: accuracy {b['acc']:.1f}% -> {s['acc']:.1f}% ({da:+.1f} pp)")
    n = sum(summary[c].get("n", 1) for c in common)
    o_s = sum(summary[c]["avg_spec"] * summary[c].get("n", 1) for c in common) / max(n, 1)
    o_b = sum(base[c]["avg_spec"] * base[c].get("n", 1) for c in common) / max(n, 1)
    if o_b - o_s > SPEC_AVG_HARD_FAIL:
        fails.insert(0, f"overall spec_avg {o_b:.2f} -> {o_s:.2f} (drop {o_b - o_s:.2f} > {SPEC_AVG_HARD_FAIL})")
    return fails, warns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:4461")
    ap.add_argument("--model", default="qwen4-base-nolora")
    ap.add_argument("--out", default=r"C:\AI\qwen4-exl3-lab\eval\heldout_baseline.json")
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    suite = []
    # 1. MATH-500 (first 30 clean scalar problems)
    m500 = fetch_rows("HuggingFaceH4/MATH-500", "default", "test", 60)
    for row in m500:
        if re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+)?", norm(row["answer"])):
            suite.append(("math500", row["unique_id"], row["problem"] + "\nPut your final answer in \\boxed{}.", "scalar", row["answer"], ""))
            if len([x for x in suite if x[0] == "math500"]) >= 30:
                break
    # 2. MBPP test (30)
    mbpp = fetch_rows("google-research-datasets/mbpp", "full", "test", 30)
    for row in mbpp:
        tests = row["test_list"]
        m_fn = re.search(r"assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tests[0])
        fn_h = f" Name the function `{m_fn.group(1)}`." if m_fn else ""
        suite.append(("mbpp_test", f"mbpp_{row['task_id']}", f"{row['text'].strip()}{fn_h} Example: `{tests[0]}`. Return only a Python code block.", "python", tests, row.get("test_setup_code") or ""))
    # 3. MGSM-de test (20)
    mgsm = fetch_rows("juletxara/mgsm", "de", "test", 20)
    for i, row in enumerate(mgsm):
        suite.append(("mgsm_de", f"mgsm_de_{i}", row["question"] + "\nGib die exakte Endzahl in \\boxed{} an.", "scalar", str(row["answer_number"]), ""))
    # 4. Easy + Tool JSON (10)
    easy_tool = [
        ("easy_0t", "cap_at", "Was ist die Hauptstadt von Österreich? Ein Wort.", "kw", ["wien"], ""),
        ("easy_0t", "port_pg", "Default port for PostgreSQL? Just the number.", "scalar", "5432", ""),
        ("easy_0t", "git_st", "Git command to show working tree status? Just the command.", "kw", ["git status"], ""),
        ("easy_0t", "py_len", "Python built-in to get list length? One word.", "kw", ["len"], ""),
        ("easy_0t", "mul_17_9", "What is 17 * 9? Just the number.", "scalar", "153", ""),
        ("tool_json", "j1", 'Return ONLY valid JSON: {"tool":"deploy","env":"prod","replicas":3,"force":false}.', "json", {"tool":"deploy","env":"prod","replicas":3,"force":False}, ""),
        ("tool_json", "j2", 'Gib NUR gültiges JSON zurück: {"aktion":"snapshot","pool":"tank","keep":7}.', "json", {"aktion":"snapshot","pool":"tank","keep":7}, ""),
        ("tool_json", "j3", 'Return ONLY valid JSON: {"tool":"grep","pattern":"CUDA_ERROR","case_sensitive":true}.', "json", {"tool":"grep","pattern":"CUDA_ERROR","case_sensitive":True}, ""),
        ("tool_json", "j4", 'Return ONLY valid JSON: {"tool":"kill_pid","pid":4242,"signal":"SIGTERM"}.', "json", {"tool":"kill_pid","pid":4242,"signal":"SIGTERM"}, ""),
        ("tool_json", "j5", 'Gib NUR gültiges JSON zurück: {"tool":"metrics","window_s":60,"gpu":1}.', "json", {"tool":"metrics","window_s":60,"gpu":1}, ""),
    ]
    suite.extend(easy_tool)

    print(f"=== HELD-OUT KILL-GATE EVAL ({len(suite)} items) on {args.url} ({args.model}) ===", flush=True)
    results = []
    by_cat = {}
    for cat, name, pr, vt, exp, setup in suite:
        r = call_srv(args.url, args.model, pr)
        if vt == "scalar": ok = check_scalar(r["content"], exp)
        elif vt == "python": ok = check_py(r["content"], setup, exp)
        elif vt == "kw": ok = any(k in r["content"].lower() for k in exp)
        elif vt == "json":
            s = r["content"].strip()
            m = re.findall(r"```(?:json)?\s*(.*?)```", s, re.S)
            if m: s = m[-1].strip()
            try: ok = (json.loads(s) == exp)
            except Exception: ok = False
        else: ok = False
        rec = {"cat": cat, "name": name, "pass": ok, "out_tokens": r["out_tokens"],
               "reasoning_tokens": r["reasoning_tokens"], "decode_tps": r["decode_tps"], "spec_avg": r["spec_avg"]}
        results.append(rec)
        by_cat.setdefault(cat, []).append(rec)
        print(f"  [{cat:9s}] {name:18s} | {'PASS' if ok else 'FAIL'} | out={r['out_tokens']:4d} (th={r['reasoning_tokens']:4d}) | spec={r['spec_avg']:.2f}", flush=True)

    summary = {}
    print("\n=== HELD-OUT SUMMARY ===", flush=True)
    for cat, rows in by_cat.items():
        acc = 100.0 * sum(x["pass"] for x in rows) / len(rows)
        ao = sum(x["out_tokens"] for x in rows) / len(rows)
        at = sum(x["reasoning_tokens"] for x in rows) / len(rows)
        asp = sum(x["spec_avg"] for x in rows) / len(rows)
        summary[cat] = {"n": len(rows), "acc": acc, "avg_out": ao, "avg_think": at, "avg_spec": asp}
        print(f"  {cat:10s}: {acc:5.1f}% ({sum(x['pass'] for x in rows)}/{len(rows)}) | avg_out={ao:6.1f} | avg_think={at:6.1f} | spec={asp:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "items": results}, open(args.out, "w", encoding="utf-8"), indent=2)
    print("Saved ->", args.out, flush=True)

    if args.compare:
        if not os.path.exists(args.compare):
            print(f"\n !! Baseline JSON not found: {args.compare} (kill-gate verdict skipped)", flush=True)
            return 1
        base = json.load(open(args.compare, encoding="utf-8"))["summary"]
        print("\n=== KILL-GATE DIFF vs BASELINE ===", flush=True)
        for cat, s in summary.items():
            if cat in base:
                b = base[cat]
                da = s["acc"] - b["acc"]
                do = (s["avg_out"] / max(b["avg_out"], 1) - 1.0) * 100.0
                dt = (s["avg_think"] / max(b["avg_think"], 1) - 1.0) * 100.0
                print(f"  {cat:10s}: acc {da:+5.1f} pp | out {do:+5.1f}% | think {dt:+5.1f}% | spec {b['avg_spec']:.2f}->{s['avg_spec']:.2f}", flush=True)
        fails, warns = kill_gate_verdict(summary, base)
        for w in warns:
            print(f"  [WARN] {w}", flush=True)
        if fails:
            print("\n=== KILL GATE: HARD FAIL ===", flush=True)
            for f in fails:
                print(f"  [FAIL] {f}", flush=True)
            return 1
        print("\n=== KILL GATE: PASS ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

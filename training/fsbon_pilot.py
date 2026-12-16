#!/usr/bin/env python3
"""
Step 3A — Tier 1 FS-BoN (Best-of-N Shortest-Correct + Adaptive 0-Think) Pilot on pure Swift-Qwen4-Heretic!
Runs against local Nefon (port 4461, NO LoRA) at ~250-330 tok/s (0.00 CU) to measure REAL FS-BoN yield
BEFORE scaling to 2,000+ prompts or spending any training CUs!
"""
import json, re, time, statistics, urllib.request

URL = "http://127.0.0.1:4461"

def wait_ready(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    raise RuntimeError("NefonBase4461 did not become ready in time")

def call_nefon(prompt: str, temperature: float = 0.0, max_tokens: int = 2048, system: str = "", seed: int = 42):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    body = {
        "model": "qwen4-base-nolora",
        "messages": msgs,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    with urllib.request.urlopen(f"{URL}/api/stats", timeout=10) as r:
        rec = json.loads(r.read().decode("utf-8"))["recent"][0]
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    out_tok = rec["out_tokens"]
    # Estimate reasoning tokens accurately from char ratio vs out_tok
    tot_chars = max(len(content) + len(reasoning), 1)
    r_tok = int(round(out_tok * (len(reasoning) / tot_chars))) if reasoning else 0
    return {
        "content": content,
        "reasoning": reasoning,
        "out_tokens": out_tok,
        "reasoning_tokens": r_tok,
        "decode_tps": rec["decode_tps"],
        "spec_avg": rec["spec_avg"],
    }

def check_num(expected: str):
    def _fn(c: str) -> bool:
        m = re.findall(r"\\boxed\{([^}]+)\}", c)
        if m and expected in m[-1].replace(",", "").strip():
            return True
        nums = re.findall(r"-?\d+(?:\.\d+)?", c.replace(",", ""))
        return expected in nums[-3:] if nums else False
    return _fn

def check_py(test_code: str):
    def _fn(c: str) -> bool:
        m = re.findall(r"```(?:python)?\s*(.*?)```", c, re.S)
        code = m[-1] if m else c
        ns = {}
        try:
            exec(code + "\n" + test_code, ns, ns)
            return True
        except Exception:
            return False
    return _fn

def check_json(required_keys, check_vals=None):
    def _fn(c: str) -> bool:
        s = c.strip()
        m = re.findall(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m[-1].strip()
        try:
            obj = json.loads(s)
            if not isinstance(obj, dict) or not all(k in obj for k in required_keys):
                return False
            if check_vals:
                for k, v in check_vals.items():
                    if obj.get(k) != v:
                        return False
            return True
        except Exception:
            return False
    return _fn

PILOT_SUITE = [
    # EASY (6) — test whether Swift wastes thinking/output tokens & can drop to near-0 think!
    ("easy", "de_capital", "Was ist die Hauptstadt von Österreich? Antworte in einem Wort.", lambda c: "wien" in c.lower()),
    ("easy", "git_names", "Welcher kurze Git-Befehl zeigt nur die geänderten Dateinamen des letzten Commits? Gib nur den Befehl an.", lambda c: ("git show" in c or "git diff" in c) and "--name-only" in c),
    ("easy", "arith_23x19", "What is 23 * 19? Reply with just the number.", check_num("437")),
    ("easy", "py_list_rev", "In Python, what expression returns a reversed copy of list `a` using slicing? Reply with only the expression.", lambda c: "a[::-1]" in c),
    ("easy", "http_429", "What does HTTP status code 429 mean? One short sentence.", lambda c: "many requests" in c.lower() or "rate limit" in c.lower()),
    ("easy", "de_chmod", "Was macht `chmod +x script.sh` unter Linux in einem kurzen deutschen Satz?", lambda c: "ausführbar" in c.lower() or "berechtigung" in c.lower()),

    # HARDER MATH (6) — verifiable exact integer answers
    ("math", "mod_pow_hard", "Find the remainder when 3^2027 is divided by 17. Give the final integer.", check_num("7")),
    ("math", "grid_avoid_2", "How many shortest lattice paths from (0,0) to (7,5) avoid (3,2)? Give the final integer.", check_num("442")),
    ("math", "chinese_rem", "Find the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7). Give the final integer.", check_num("23")),
    ("math", "divisors_360", "How many positive divisors of 3600 are divisible by 6? Give the final integer.", check_num("24")),
    ("math", "prob_dice", "Two fair 6-sided dice are rolled. What is the numerator of the simplified fraction for the probability that their sum is divisible by 4? Give the final integer.", check_num("1")),
    ("math", "de_work_rate", "Pumpe A füllt ein Becken allein in 6 Stunden, Pumpe B in 10 Stunden, ein Abfluss C leert es in 15 Stunden. Wie viele Stunden dauert es, das Becken zu füllen, wenn alle drei gleichzeitig offen sind? Gib die exakte Zahl an.", check_num("5")),

    # VERIFIABLE CODING (5) — executed against real unit tests!
    ("code", "median_two_sorted", "Write a Python function `find_median(a: list[int], b: list[int]) -> float` returning the exact median of two sorted integer lists in O(log(min(m,n))). Return only a Python code block.",
     check_py("assert find_median([1,3],[2])==2.0; assert find_median([1,2],[3,4])==2.5; assert find_median([],[5])==5.0; assert find_median([1,2,3,4,5],[6,7,8,9,10])==5.5")),
    ("code", "min_window_sub", "Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of `s` containing all characters of `t` (with multiplicity), or `''` if none exists. Return only a Python code block.",
     check_py("assert min_window('ADOBECODEBANC','ABC')=='BANC'; assert min_window('a','aa')==''; assert min_window('aa','aa')=='aa'")),
    ("code", "eval_rpn_expr", "Write a Python function `eval_expr(s: str) -> int` evaluating a string containing non-negative integers, `+`, `-`, `*`, `/`, `(`, `)`, and spaces (integer division truncating toward zero). Return only a Python code block.",
     check_py("assert eval_expr('3 + 2 * 2')==7; assert eval_expr('(1+(4+5+2)-3)+(6+8)')==23; assert eval_expr('14 - 3/2 * 4')==10; assert eval_expr('2*(5+5*2)/3+(6/2+8)')==21")),
    ("code", "dijkstra_path", "Write a Python function `shortest_dist(n: int, edges: list[tuple[int,int,int]], src: int, dst: int) -> int` returning shortest non-negative weighted directed distance from src to dst (-1 if unreachable). Return only a Python code block.",
     check_py("assert shortest_dist(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3)==4; assert shortest_dist(3, [(0,1,2)], 0, 2)==-1")),
    ("code", "trie_prefix", "Write a Python class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, and `starts_with(prefix: str) -> bool`. Return only a Python code block.",
     check_py("t=Trie(); t.insert('apple'); assert t.search('apple') is True; assert t.search('app') is False; assert t.starts_with('app') is True; t.insert('app'); assert t.search('app') is True")),

    # STRICT TOOL-CALL / JSON / GERMAN (3)
    ("tool", "json_k8s", 'Return ONLY valid JSON (no markdown, no explanation) with keys: "tool": "scale_deployment", "namespace": "prod", "replicas": 4, "force": false.',
     check_json(["tool", "namespace", "replicas", "force"], {"tool": "scale_deployment", "namespace": "prod", "replicas": 4, "force": False})),
    ("tool", "json_de_tool", 'Gib NUR ein gültiges JSON-Objekt ohne Erklärung zurück mit: "aktion": "backup", "ziel": "truenas", "kompression": "zstd", "aufbewahrung_tage": 14.',
     check_json(["aktion", "ziel", "kompression", "aufbewahrung_tage"], {"aktion": "backup", "ziel": "truenas", "kompression": "zstd", "aufbewahrung_tage": 14})),
    ("tool", "json_filter", 'Return ONLY valid JSON with keys "tool": "search_logs", "filters": {"level": "ERROR", "service": "nefon"}, "limit": 100.',
     check_json(["tool", "filters", "limit"], {"tool": "search_logs", "limit": 100})),
]

wait_ready()
print("=== STEP 3A: FS-BoN PILOT ON PURE SWIFT-QWEN4-HERETIC (NO LORA, PORT 4461, 0 CU) ===", flush=True)
t_all = time.time()
sft_rows = []
stats_by_cat = {}

for idx, (cat, name, prompt, checker) in enumerate(PILOT_SUITE):
    # 1. Greedy baseline (T=0.0)
    base = call_nefon(prompt, temperature=0.0, seed=100 + idx)
    base_ok = bool(checker(base["content"]))

    # 2. N=6 diverse rollouts (T=0.7) + 1 concise-prompted teacher rollout (for OPSDC / 0-think!)
    cands = []
    if base_ok:
        cands.append(("greedy", base))
    for k in range(6):
        r = call_nefon(prompt, temperature=0.7, seed=1000 + idx * 31 + k)
        if checker(r["content"]):
            cands.append((f"sample_{k}", r))
    # Concise-prompted self-distill candidate (OPSDC style!)
    r_conc = call_nefon(
        prompt,
        temperature=0.0,
        system="Be maximally concise. Skip unnecessary chain-of-thought on simple questions; give the direct verified answer.",
        seed=5000 + idx,
    )
    if checker(r_conc["content"]):
        cands.append(("concise_sys", r_conc))

    if cands:
        all_ok_lens = [x[1]["out_tokens"] for x in cands]
        med_len = statistics.median(all_ok_lens)
        best_src, best = min(cands, key=lambda x: x[1]["out_tokens"])
        gain_vs_base = (best["out_tokens"] / max(base["out_tokens"], 1) - 1.0) * 100.0
        gain_vs_med = (best["out_tokens"] / max(med_len, 1) - 1.0) * 100.0
        qualified = (best["out_tokens"] <= 0.80 * med_len) or (cat == "easy" and best["out_tokens"] < base["out_tokens"])
        sft_rows.append({
            "cat": cat, "name": name, "prompt": prompt,
            "best_src": best_src, "base_ok": base_ok, "n_ok": len(cands),
            "base_out": base["out_tokens"], "base_think": base["reasoning_tokens"],
            "best_out": best["out_tokens"], "best_think": best["reasoning_tokens"],
            "med_out": med_len, "qualified_20pct": qualified,
            "assistant_reasoning": best["reasoning"], "assistant_content": best["content"],
        })
    else:
        best_src, best = "NONE", base
        gain_vs_base, gain_vs_med, qualified = 0.0, 0.0, False

    stats_by_cat.setdefault(cat, []).append((base_ok, len(cands) > 0, base["out_tokens"], best["out_tokens"], base["reasoning_tokens"], best["reasoning_tokens"], qualified))
    print(
        f"[{cat:4s}] {name:17s} | base={'OK' if base_ok else 'NO'}({base['out_tokens']:4d}t,th={base['reasoning_tokens']:3d}) "
        f"| ok={len(cands)}/8 | best={best_src:11s}({best['out_tokens']:4d}t,th={best['reasoning_tokens']:3d}) "
        f"| vsBase={gain_vs_base:+5.1f}% | qual={'YES' if qualified else 'no '}",
        flush=True,
    )

print("\n=== FS-BoN PILOT SUMMARY ===", flush=True)
tot_b, tot_s, tot_bt, tot_st, tot_q, tot_bok, tot_cok = 0, 0, 0, 0, 0, 0, 0
for cat, rows in stats_by_cat.items():
    n = len(rows)
    bok = sum(r[0] for r in rows); cok = sum(r[1] for r in rows)
    b_out = sum(r[2] for r in rows); s_out = sum(r[3] for r in rows)
    b_th = sum(r[4] for r in rows); s_th = sum(r[5] for r in rows)
    q = sum(r[6] for r in rows)
    tot_b += b_out; tot_s += s_out; tot_bt += b_th; tot_st += s_th; tot_q += q; tot_bok += bok; tot_cok += cok
    print(
        f"  {cat:5s}: base {bok}/{n} -> BoN {cok}/{n} | out {b_out/n:6.1f} -> {s_out/n:6.1f} ({(s_out/max(b_out,1)-1)*100:+5.1f}%) "
        f"| think {b_th/n:5.1f} -> {s_th/n:5.1f} ({(s_th/max(b_th,1)-1)*100:+5.1f}%) | >=20% qual={q}/{n}",
        flush=True,
    )
print(
    f"  TOTAL: base {tot_bok}/{len(PILOT_SUITE)} -> BoN {tot_cok}/{len(PILOT_SUITE)} | "
    f"out {tot_b} -> {tot_s} ({(tot_s/max(tot_b,1)-1)*100:+.1f}%) | "
    f"think {tot_bt} -> {tot_st} ({(tot_st/max(tot_bt,1)-1)*100:+.1f}%) | qual={tot_q}/{len(PILOT_SUITE)} | wall={time.time()-t_all:.1f}s",
    flush=True,
)

out_jsonl = r"C:\AI\qwen4-exl3-lab\training\fsbon_pilot_samples.jsonl"
with open(out_jsonl, "w", encoding="utf-8") as f:
    for row in sft_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("Saved pilot dataset ->", out_jsonl, flush=True)

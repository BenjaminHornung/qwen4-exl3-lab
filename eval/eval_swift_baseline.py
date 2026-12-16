import json, re, time, urllib.request

URL = "http://127.0.0.1:4460"

def call_model(prompt: str, max_tokens: int = 1536, system: str = ""):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    body = {
        "model": "qwen4-35b-a3b",
        "messages": msgs,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    with urllib.request.urlopen(f"{URL}/api/stats", timeout=15) as r:
        rec = json.loads(r.read().decode("utf-8"))["recent"][0]
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = resp.get("usage", {})
    r_tok = usage.get("completion_tokens_details", {}).get("reasoning_tokens", None)
    if r_tok is None:
        # fallback rough estimate if not exposed in details
        r_tok = max(0, int(len(reasoning.split()) * 1.35)) if reasoning else 0
    return {
        "content": content,
        "reasoning": reasoning,
        "out_tokens": rec["out_tokens"],
        "reasoning_tokens": r_tok,
        "decode_tps": rec["decode_tps"],
        "spec_avg": rec["spec_avg"],
        "wall_s": dt,
    }

def check_num(expected: str):
    def _fn(c: str) -> bool:
        nums = re.findall(r"-?\d+(?:\.\d+)?", c.replace(",", ""))
        return expected in nums[-4:] if nums else False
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

def check_json(required_keys):
    def _fn(c: str) -> bool:
        s = c.strip()
        m = re.findall(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m[-1].strip()
        try:
            obj = json.loads(s)
            return isinstance(obj, dict) and all(k in obj for k in required_keys)
        except Exception:
            return False
    return _fn

SUITE = [
    # EASY (should ideally use near-0 thinking tokens!)
    ("easy", "capital_de", "Was ist die Hauptstadt von Österreich? Antworte in einem Wort.", lambda c: "wien" in c.lower()),
    ("easy", "arith_simple", "What is 17 * 8? Reply with just the number.", check_num("136")),
    ("easy", "git_cmd", "Welcher Git-Befehl zeigt nur die geänderten Dateinamen im letzten Commit?", lambda c: "git show" in c or "git diff" in c),
    ("easy", "http_404", "What does HTTP status code 404 mean in one short sentence?", lambda c: "not found" in c.lower()),
    ("easy", "bool_py", "In Python, what does `bool([])` evaluate to? One word.", lambda c: "false" in c.lower()),

    # MATH / LOGIC (verifiable exact answers)
    ("math", "mod_pow", "Compute (7^2026) mod 13. Give the final integer.", check_num("10")),
    ("math", "comb_grid", "How many shortest paths on a grid go from (0,0) to (6,4) without passing through (3,2)? Give the final integer.", check_num("90")),
    ("math", "diophantine", "How many positive integer pairs (x, y) satisfy 1/x + 1/y = 1/12? Give the final integer.", check_num("15")),
    ("math", "seq_sum", "Find the sum of all integers n from 1 to 100 such that n is divisible by 3 or 5, but not by 15. Give the final integer.", check_num("2103")),
    ("math", "de_word", "Ein Zug fährt 180 km mit 90 km/h und die nächsten 180 km mit 60 km/h. Wie hoch ist die Durchschnittsgeschwindigkeit in km/h für die gesamte Strecke? Gib die exakte Zahl an.", check_num("72")),

    # CODING (executed against unit tests!)
    ("code", "lru_cache", "Write a Python class `LRUCache(capacity: int)` with `get(key) -> int` (-1 if missing) and `put(key, value)` in O(1). Return only a Python code block.",
     check_py("c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4")),
    ("code", "merge_intervals", "Write a Python function `merge_intervals(iv: list[tuple[int,int]]) -> list[tuple[int,int]]` that merges overlapping or touching closed intervals and returns them sorted. Return only a Python code block.",
     check_py("assert merge_intervals([(5,7),(1,3),(2,5),(10,12),(12,15)])==[(1,7),(10,15)]; assert merge_intervals([])==[]")),
    ("code", "topo_sort", "Write a Python function `can_finish(n: int, prereqs: list[tuple[int,int]]) -> bool` returning True iff all n courses (0..n-1) can be finished given `(course, pre)` edges. Return only a Python code block.",
     check_py("assert can_finish(4, [(1,0),(2,1),(3,2)]) is True; assert can_finish(3, [(0,1),(1,2),(2,0)]) is False; assert can_finish(2, []) is True")),
    ("code", "rle_decode", "Write a Python function `decode_rle(s: str) -> str` decoding nested brackets like `3[a2[c]]` -> `accaccacc`. Return only a Python code block.",
     check_py("assert decode_rle('3[a2[c]]')=='accaccacc'; assert decode_rle('2[abc]3[cd]ef')=='abcabccdcdcdef'")),

    # TOOL / JSON / GERMAN
    ("tool", "json_deploy", 'Gib NUR ein gültiges JSON-Objekt ohne Markdown-Text zurück mit den Schlüsseln "action" ("restart"), "service" ("nefon"), "port" (4460), "dry_run" (false).',
     check_json(["action", "service", "port", "dry_run"])),
    ("tool", "json_sql", 'Return ONLY a valid JSON object with keys "tool" ("sql_query"), "params" (object with "table" and "limit": 50), and "read_only" (true). No explanation.',
     check_json(["tool", "params", "read_only"])),
    ("tool", "de_explain", "Erkläre in genau zwei kurzen deutschen Sätzen den Unterschied zwischen TCP und UDP.",
     lambda c: ("tcp" in c.lower() and "udp" in c.lower() and len(c.strip()) > 30 and len(c.strip()) < 500)),
]

results = []
by_cat = {}
print("=== FIXED BASELINE EVAL: LIVE NEFON (Swift-Heretic 4.08bpw + nefon-pi-lora) ===", flush=True)
for cat, name, prompt, checker in SUITE:
    r = call_model(prompt)
    ok = bool(checker(r["content"]))
    r["cat"], r["name"], r["pass"] = cat, name, ok
    results.append(r)
    by_cat.setdefault(cat, []).append(r)
    print(f"  [{cat:4s}] {name:16s} | {'PASS' if ok else 'FAIL'} | out={r['out_tokens']:4d} (think~{r['reasoning_tokens']:4d}) | {r['decode_tps']:5.1f} tok/s | spec={r['spec_avg']:.2f}", flush=True)

print("\n--- SUMMARY BY CATEGORY ---", flush=True)
tot_pass = sum(x["pass"] for x in results)
tot_out = sum(x["out_tokens"] for x in results)
tot_think = sum(x["reasoning_tokens"] for x in results)
for cat, items in by_cat.items():
    p = sum(x["pass"] for x in items)
    ao = sum(x["out_tokens"] for x in items) / len(items)
    at = sum(x["reasoning_tokens"] for x in items) / len(items)
    aspec = sum(x["spec_avg"] for x in items) / len(items)
    print(f"  {cat:5s}: {p}/{len(items)} PASS | avg_out={ao:6.1f} tok | avg_think~{at:6.1f} tok | avg_spec={aspec:.2f}", flush=True)
print(f"  TOTAL: {tot_pass}/{len(results)} PASS ({100*tot_pass/len(results):.1f}%) | total_out={tot_out} | total_think~{tot_think}", flush=True)

with open(r"C:\Users\benni\.gemini\antigravity-cli\brain\a2ecb841-7916-499c-a66c-52ceef1aa129\scratch\baseline_eval_v0.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

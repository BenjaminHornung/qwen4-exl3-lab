#!/usr/bin/env python3
"""
Step 3A — Production Tier 1 FS-BoN + OPSDC Self-Distillation Dataset Generator
Runs locally against NefonBase4461 (pure Swift-Qwen4-Heretic 4.08bpw, NO LoRA, 0.00 CU).

Pulls ZERO-LEAKAGE real train splits from Hugging Face datasets-server:
  - 350 Hard Math (agentica-org/DeepScaleR-Preview-Dataset, clean exact answers)
  - 200 Everyday Math (openai/gsm8k train)
  - 420 Unit-Tested Python Coding (google-research-datasets/mbpp train + validation)
  - 130 German + Strict Tool-Calling JSON + Easy 0-Think (DE + EN)
  - 100 Anti-Forgetting Replay (DE + EN open technical prompts)
Total: ~1,200 real verified prompts (test splits MATH-500, MBPP-test, MGSM-de strictly held out!).

Smart Adaptive Sampling:
  1. Run concise_sys (T=0.0) and base (T=0.0).
  2. If concise_sys passes and is <= base length -> keep immediately (2 calls!).
  3. Otherwise (hard math/code!) -> escalate to N=4 stochastic rollouts (T=0.7) and keep shortest verified-correct!
Auto-checkpoints every item to JSONL (100% resumable!).
"""
import json, os, re, sys, time, math, random, subprocess, tempfile, requests

URL = "http://127.0.0.1:4461"
OUT_JSONL = r"C:\AI\qwen4-exl3-lab\training\tier1_fsbon_dataset.jsonl"
PROMPT_CACHE = r"C:\AI\qwen4-exl3-lab\training\tier1_prompts_cache.json"

CONCISE_SYS = (
    "Be maximally concise and accurate. Skip unnecessary chain-of-thought on simple questions; "
    "for hard problems think briefly and cleanly, then give the exact verified final answer."
)

def fetch_hf_rows(dataset: str, config: str, split: str, n_rows: int, start_offset: int = 0):
    rows = []
    off = start_offset
    while len(rows) < n_rows:
        chunk = min(100, n_rows - len(rows))
        for attempt in range(4):
            try:
                r = requests.get(
                    "https://datasets-server.huggingface.co/rows",
                    params={"dataset": dataset, "config": config, "split": split, "offset": off, "length": chunk},
                    timeout=30,
                )
                if r.status_code == 200:
                    data = r.json().get("rows", [])
                    if not data:
                        return rows
                    rows.extend([x["row"] for x in data])
                    off += len(data)
                    break
            except Exception:
                pass
            time.sleep(2 * (attempt + 1))
        else:
            break
    return rows

def normalize_ans(s: str) -> str:
    s = str(s).strip()
    s = s.replace(",", "").replace("$", "").replace(" ", "")
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[7:-1].strip()
    return s.lower()

def is_clean_scalar_answer(ans: str) -> bool:
    a = normalize_ans(ans)
    return bool(re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+)?", a)) and len(a) <= 12

def build_prompt_pool():
    if os.path.exists(PROMPT_CACHE):
        with open(PROMPT_CACHE, "r", encoding="utf-8") as f:
            pool = json.load(f)
        print(f"Loaded {len(pool)} cached prompts from {PROMPT_CACHE}", flush=True)
        return pool

    print("Fetching zero-leakage train splits from Hugging Face datasets-server...", flush=True)
    pool = []

    # 1. Hard Math: DeepScaleR (scan up to 900 to pick 350 clean scalar answers)
    dsr = fetch_hf_rows("agentica-org/DeepScaleR-Preview-Dataset", "default", "train", 900, 0)
    added_dsr = 0
    for i, row in enumerate(dsr):
        ans = str(row.get("answer", "")).strip()
        prob = str(row.get("problem", "")).strip()
        if prob and is_clean_scalar_answer(ans) and len(prob) < 1200:
            pool.append({
                "id": f"dsr_{i}", "cat": "hard_math", "verify": "scalar",
                "prompt": prob + "\nPut your final answer inside \\boxed{}.",
                "expected": normalize_ans(ans),
            })
            added_dsr += 1
            if added_dsr >= 350:
                break
    print(f"  + {added_dsr} DeepScaleR hard math", flush=True)

    # 2. Everyday Math: GSM8K train (200)
    gsm = fetch_hf_rows("openai/gsm8k", "main", "train", 220, 0)
    added_gsm = 0
    for i, row in enumerate(gsm):
        ans_raw = str(row.get("answer", ""))
        m = re.search(r"####\s*([^\n]+)", ans_raw)
        if not m:
            continue
        ans = normalize_ans(m.group(1))
        if is_clean_scalar_answer(ans):
            pool.append({
                "id": f"gsm_{i}", "cat": "math", "verify": "scalar",
                "prompt": str(row["question"]).strip() + "\nGive the final numerical answer inside \\boxed{}.",
                "expected": ans,
            })
            added_gsm += 1
            if added_gsm >= 200:
                break
    print(f"  + {added_gsm} GSM8K train math", flush=True)

    # 3. Unit-Tested Python Coding: MBPP train (374) + validation (46) = 420 (test split strictly held out!)
    mbpp_tr = fetch_hf_rows("google-research-datasets/mbpp", "full", "train", 374, 0)
    mbpp_va = fetch_hf_rows("google-research-datasets/mbpp", "full", "validation", 46, 0)
    added_code = 0
    for split_tag, rows in [("tr", mbpp_tr), ("va", mbpp_va)]:
        for row in rows:
            tests = row.get("test_list") or []
            if not tests:
                continue
            # Extract expected function name from first test assertion for unambiguous prompt
            m_fn = re.search(r"assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", tests[0])
            fn_hint = f" Name the function `{m_fn.group(1)}`." if m_fn else ""
            pool.append({
                "id": f"mbpp_{split_tag}_{row['task_id']}", "cat": "code", "verify": "python",
                "prompt": f"{row['text'].strip()}{fn_hint} Example test: `{tests[0]}`. Return only a Python code block.",
                "setup": row.get("test_setup_code") or "",
                "tests": tests,
            })
            added_code += 1
    print(f"  + {added_code} MBPP unit-tested Python tasks", flush=True)

    # 4. German + Tool-Calling JSON + Easy 0-Think (130 diverse verifiable prompts)
    tools_specs = [
        ("restart_service", ["service", "host", "graceful"], {"service": "nefon", "host": "gpu-node-1", "graceful": True}),
        ("sql_query", ["table", "limit", "read_only"], {"table": "events", "limit": 50, "read_only": True}),
        ("deploy_container", ["image", "port", "replicas"], {"image": "nefon:v0.5", "port": 4460, "replicas": 2}),
        ("search_logs", ["service", "level", "minutes"], {"service": "devmemory", "level": "ERROR", "minutes": 30}),
        ("backup_dataset", ["pool", "compression", "retain_days"], {"pool": "tank/ai", "compression": "zstd", "retain_days": 14}),
        ("run_benchmark", ["model", "context_len", "batch_size"], {"model": "qwen4-35b", "context_len": 131072, "batch_size": 1}),
        ("git_branch", ["action", "name", "base"], {"action": "create", "name": "feat/multi-bpw", "base": "main"}),
        ("http_healthcheck", ["url", "timeout_ms", "expect_code"], {"url": "http://127.0.0.1:4460/health", "timeout_ms": 2000, "expect_code": 200}),
        ("file_patch", ["path", "dry_run", "encoding"], {"path": "nefon/engine.cu", "dry_run": False, "encoding": "utf-8"}),
        ("schedule_job", ["cron", "command", "enabled"], {"cron": "0 3 * * *", "command": "sync-models", "enabled": True}),
    ]
    for i in range(60):
        tname, keys, vals = tools_specs[i % len(tools_specs)]
        # Vary values deterministically
        v = dict(vals)
        for k, val in v.items():
            if isinstance(val, int) and not isinstance(val, bool):
                v[k] = val + (i // len(tools_specs)) * 5
        is_de = (i % 2 == 0)
        kv_desc = ", ".join(f'"{k}": {json.dumps(val)}' for k, val in v.items())
        if is_de:
            pr = f'Gib NUR ein gültiges JSON-Objekt ohne Markdown-Erklärung zurück mit "tool": "{tname}" und diesen Feldern: {kv_desc}.'
        else:
            pr = f'Return ONLY a valid JSON object (no markdown, no explanation) with "tool": "{tname}" and fields: {kv_desc}.'
        exp = {"tool": tname, **v}
        pool.append({"id": f"tool_{i}", "cat": "tool", "verify": "json", "prompt": pr, "expected": exp})

    # Easy 0-Think DE + EN (70 deterministic verifiable Q&A / CLI / Arithmetic)
    rng = random.Random(2026)
    for i in range(30):
        a, b = rng.randint(11, 49), rng.randint(6, 29)
        if i % 2 == 0:
            pool.append({"id": f"easy_mul_{i}", "cat": "easy", "verify": "scalar",
                         "prompt": f"Was ist {a} * {b}? Antworte nur mit der Zahl.", "expected": str(a * b)})
        else:
            pool.append({"id": f"easy_mul_{i}", "cat": "easy", "verify": "scalar",
                         "prompt": f"What is {a} * {b}? Reply with just the number.", "expected": str(a * b)})

    easy_facts = [
        ("Was ist die Hauptstadt von Deutschland? Ein Wort.", ["berlin"]),
        ("Was ist die Hauptstadt der Schweiz? Ein Wort.", ["bern"]),
        ("Was ist die Hauptstadt von Frankreich? Ein Wort.", ["paris"]),
        ("Welcher Port ist der Standard-Port für HTTPS? Nur die Zahl.", ["443"]),
        ("Welcher Port ist der Standard-Port für SSH? Nur die Zahl.", ["22"]),
        ("What is the default port for PostgreSQL? Just the number.", ["5432"]),
        ("What is the default port for Redis? Just the number.", ["6379"]),
        ("Welcher Linux-Befehl zeigt die aktuelle Festplattenbelegung lesbar an? Nur der Befehl.", ["df -h"]),
        ("Welcher Git-Befehl zeigt den aktuellen Branch und geänderte Dateien an? Nur der Befehl.", ["git status"]),
        ("In Python, what keyword defines an asynchronous function? One word.", ["async"]),
        ("In Python, what built-in function returns the length of a list? One word.", ["len"]),
        ("What HTTP status code means 'Unauthorized'? Just the number.", ["401"]),
        ("What HTTP status code means 'Internal Server Error'? Just the number.", ["500"]),
        ("Wie viele Bits hat ein Byte? Nur die Zahl.", ["8"]),
        ("Wie viele Bytes hat ein KiB (Kibibyte)? Nur die Zahl.", ["1024"]),
        ("Welcher Befehl listet laufende Docker-Container auf? Nur der Befehl.", ["docker ps"]),
        ("What SQL keyword removes duplicate rows from a SELECT result? One word.", ["distinct"]),
        ("In C++, what keyword prevents a method from modifying member variables? One word.", ["const"]),
        ("Was bedeutet das Kürzel 'VRAM' auf Deutsch/Englisch in einem kurzen Satz?", ["video", "grafik"]),
        ("Erkläre in einem kurzen deutschen Satz, wofür DNS zuständig ist.", ["ip", "domain", "namen"]),
        ("Explain in one short sentence what a mutex does.", ["lock", "thread", "exclusive", "mutual"]),
        ("In Bash, what symbol redirects stdout to overwrite a file? Just the symbol.", [">"]),
        ("In JSON, are single-quoted strings valid? Answer Yes or No.", ["no"]),
        ("Ist `None == False` in Python True oder False? Ein Wort.", ["false"]),
        ("What does `chmod 600 key.pem` grant? One short sentence.", ["owner", "read", "write"]),
        ("Welches Protokoll nutzt `ping`? Ein Wort.", ["icmp"]),
        ("What is the time complexity of binary search on n sorted elements?", ["log n", "log(n)"]),
        ("Wie heißt der Standard-Paketmanager von Ubuntu? Ein Wort.", ["apt"]),
        ("In CUDA/HIP, how many threads are in an NVIDIA warp? Just the number.", ["32"]),
        ("Wie viele Bytes belegt ein FP16-Wert? Nur die Zahl.", ["2"]),
        ("What is 2^10? Just the number.", ["1024"]),
        ("What is 2^16? Just the number.", ["65536"]),
        ("Welcher Befehl beendet einen Prozess per PID unter Linux? Ein Wort.", ["kill"]),
        ("In Python, what does `len({'a': 1, 'b': 2})` return? Just the number.", ["2"]),
        ("What does API stand for? Three words.", ["application programming interface"]),
        ("Wofür steht SSD? Drei Wörter.", ["solid state drive"]),
        ("What is the derivative of x^3 with respect to x?", ["3x^2", "3*x^2"]),
        ("Was ist die Quadratwurzel aus 144? Nur die Zahl.", ["12"]),
        ("In Git, which command downloads remote commits without merging? Two words.", ["git fetch"]),
        ("What command displays environment variables in Linux? One word.", ["env", "printenv"]),
    ]
    for i, (pr, kws) in enumerate(easy_facts):
        pool.append({"id": f"easy_fact_{i}", "cat": "easy", "verify": "keywords", "prompt": pr, "expected": kws})

    # 5. Anti-forgetting DE + EN technical replay (100 prompts — verified non-empty clean answers, keeps normal Swift voice!)
    replay_topics = [
        "Erkläre kompakt die Vor- und Nachteile von Gated DeltaNet gegenüber klassischer Softmax-Attention.",
        "Explain briefly why quantization error in MoE down_proj layers matters more than in gate_proj.",
        "Schreibe eine kurze Checkliste (5 Punkte) für ein sicheres PostgreSQL-Backup auf TrueNAS.",
        "Summarize in 4 bullet points how speculative decoding with an MTP head accelerates LLM decode.",
        "Erkläre den Unterschied zwischen `git rebase` und `git merge` für ein kleines Team in 4 Sätzen.",
        "Give 3 practical tips for debugging CUDA/HIP out-of-memory errors in inference servers.",
        "Was sind die wichtigsten Unterschiede zwischen TCP BBR und CUBIC? Kurz auf Deutsch.",
        "Explain how KV-cache quantization (K4V2) trades memory bandwidth for context length.",
        "Schreibe ein kurzes systemd-Unit-Beispiel für einen lokalen HTTP-Inference-Service.",
        "Explain why freezing the MoE router during LoRA fine-tuning improves training stability.",
    ]
    for i in range(60):
        base_t = replay_topics[i % len(replay_topics)]
        suffix = "" if i < len(replay_topics) else f" (Fokus: Praxisbeispiel #{i // len(replay_topics)})"
        pool.append({"id": f"replay_{i}", "cat": "replay", "verify": "nonempty", "prompt": base_t + suffix, "expected": None})

    rng.shuffle(pool)
    with open(PROMPT_CACHE, "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    print(f"Built & cached {len(pool)} total Tier 1 prompts -> {PROMPT_CACHE}", flush=True)
    return pool

def verify_answer(item: dict, content: str) -> bool:
    vtype = item["verify"]
    if not content or len(content.strip()) < 1:
        return False
    if vtype == "nonempty":
        return len(content.strip()) >= 40
    if vtype == "keywords":
        cl = content.lower()
        return any(kw in cl for kw in item["expected"])
    if vtype == "json":
        s = content.strip()
        m = re.findall(r"```(?:json)?\s*(.*?)```", s, re.S)
        if m:
            s = m[-1].strip()
        try:
            obj = json.loads(s)
            return obj == item["expected"]
        except Exception:
            return False
    if vtype == "scalar":
        exp = item["expected"]
        boxes = re.findall(r"\\boxed\{([^}]+)\}", content)
        if boxes:
            if normalize_ans(boxes[-1]) == exp:
                return True
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", content.replace(",", ""))
        return (exp in [normalize_ans(x) for x in nums[-3:]]) if nums else False
    if vtype == "python":
        m = re.findall(r"```(?:python)?\s*(.*?)```", content, re.S)
        code = m[-1] if m else content
        script = (item.get("setup") or "") + "\n" + code + "\n" + "\n".join(item["tests"]) + "\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tpath = tf.name
        try:
            res = subprocess.run([sys.executable, tpath], capture_output=True, timeout=5)
            return res.returncode == 0
        except Exception:
            return False
        finally:
            try:
                os.unlink(tpath)
            except Exception:
                pass
    return False

def call_nefon(prompt: str, temperature: float = 0.0, system: str = "", seed: int = 42, max_tokens: int = 2048):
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
    r = requests.post(f"{URL}/v1/chat/completions", json=body, timeout=300)
    r.raise_for_status()
    resp = r.json()
    rec = requests.get(f"{URL}/api/stats", timeout=10).json()["recent"][0]
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    out_tok = rec["out_tokens"]
    tot_chars = max(len(content) + len(reasoning), 1)
    r_tok = int(round(out_tok * (len(reasoning) / tot_chars))) if reasoning else 0
    return {
        "content": content, "reasoning": reasoning,
        "out_tokens": out_tok, "reasoning_tokens": r_tok,
        "decode_tps": rec["decode_tps"], "spec_avg": rec["spec_avg"],
    }

def main():
    pool = build_prompt_pool()
    done_ids = set()
    if os.path.exists(OUT_JSONL):
        with open(OUT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
    print(f"Resuming Tier 1 FS-BoN generation: {len(done_ids)}/{len(pool)} already done!", flush=True)

    t0 = time.time()
    n_new, n_kept = 0, 0
    tot_base_tok, tot_best_tok = 0, 0

    with open(OUT_JSONL, "a", encoding="utf-8") as out_f:
        for idx, item in enumerate(pool):
            if item["id"] in done_ids:
                continue
            pr = item["prompt"]
            cat = item["cat"]

            # Replay: keep normal clean Swift response (anti-forgetting anchor)
            if cat == "replay":
                try:
                    base = call_nefon(pr, temperature=0.0, seed=100 + idx, max_tokens=1024)
                    if verify_answer(item, base["content"]):
                        row = {
                            "id": item["id"], "cat": cat, "src": "base_replay",
                            "prompt": pr, "reasoning": base["reasoning"], "content": base["content"],
                            "base_out": base["out_tokens"], "best_out": base["out_tokens"],
                            "base_think": base["reasoning_tokens"], "best_think": base["reasoning_tokens"],
                        }
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                        n_kept += 1
                except Exception as e:
                    print(f"[WARN] {item['id']}: {e}", flush=True)
                n_new += 1
                continue

            try:
                # 1. Concise self-distill candidate + greedy baseline
                conc = call_nefon(pr, temperature=0.0, system=CONCISE_SYS, seed=5000 + idx, max_tokens=2048)
                conc_ok = verify_answer(item, conc["content"])
                base = call_nefon(pr, temperature=0.0, seed=100 + idx, max_tokens=2048)
                base_ok = verify_answer(item, base["content"])

                cands = []
                if conc_ok:
                    cands.append(("concise_sys", conc))
                if base_ok:
                    cands.append(("greedy", base))

                # Escalate to N=4 stochastic rollouts if concise_sys failed OR didn't beat base on hard tasks!
                need_more = (not conc_ok) or (cat in ("hard_math", "code") and (not base_ok or conc["out_tokens"] >= base["out_tokens"]))
                if need_more:
                    for k in range(4):
                        rk = call_nefon(pr, temperature=0.7, seed=10000 + idx * 17 + k, max_tokens=2048)
                        if verify_answer(item, rk["content"]):
                            cands.append((f"sample_{k}", rk))

                n_new += 1
                if cands:
                    best_src, best = min(cands, key=lambda x: x[1]["out_tokens"])
                    tot_base_tok += base["out_tokens"]
                    tot_best_tok += best["out_tokens"]
                    row = {
                        "id": item["id"], "cat": cat, "src": best_src,
                        "base_ok": base_ok, "n_ok": len(cands),
                        "prompt": pr, "reasoning": best["reasoning"], "content": best["content"],
                        "base_out": base["out_tokens"], "best_out": best["out_tokens"],
                        "base_think": base["reasoning_tokens"], "best_think": best["reasoning_tokens"],
                    }
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()
                    n_kept += 1
            except Exception as e:
                print(f"[WARN] {item['id']}: {e}", flush=True)
                n_new += 1

            if n_new % 10 == 0:
                elapsed = time.time() - t0
                rate = n_new / max(elapsed, 1e-3)
                rem_min = (len(pool) - len(done_ids) - n_new) / max(rate, 1e-6) / 60.0
                red = (tot_best_tok / max(tot_base_tok, 1) - 1.0) * 100.0
                print(
                    f"[Progress] {len(done_ids)+n_new:4d}/{len(pool)} | kept={n_kept}/{n_new} "
                    f"| tok_delta={red:+5.1f}% | {rate*60:.1f} prompts/min | ETA={rem_min:.1f} min",
                    flush=True,
                )

    print(f"=== TIER 1 DATASET GENERATION COMPLETE: kept={n_kept}/{n_new} new in {(time.time()-t0)/60:.1f} min ===", flush=True)

if __name__ == "__main__":
    main()

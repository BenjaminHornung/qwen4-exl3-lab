import json, time, urllib.request

URL = "http://127.0.0.1:4460"

def get_stats():
    with urllib.request.urlopen(f"{URL}/api/stats", timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))

def run_probe(label: str, repeat_blocks: int):
    # Realistic mixed code+prose context (non-identical numbered blocks so SAM doesn't artificially 100%-copy!)
    chunks = []
    for i in range(repeat_blocks):
        chunks.append(
            f"Section {i:04d}: Service module_{i % 37} processes telemetry event #{i * 17 + 3} "
            f"with latency_ms={(i * 13) % 97}.{(i * 7) % 10}, cache_slot={i % 256}, "
            f"retry_policy={'exponential' if i % 2 == 0 else 'linear'}, region={'eu-central' if i % 3 == 0 else 'us-west'}.\n"
        )
    needle = "CRITICAL_CONFIG_TOKEN: The secret deployment verification code for Cluster-Omega is OMEGA-7900-XTX-42.\n"
    if repeat_blocks > 10:
        chunks.insert(len(chunks) // 2, needle)
    else:
        chunks.append(needle)
    prompt = (
        "You are a concise systems engineer. Read the telemetry log below, then:\n"
        "1. State the exact secret deployment verification code for Cluster-Omega.\n"
        "2. Write a short Python function `parse_telemetry(line: str) -> dict` with docstring and 3 unit assertions.\n\n"
        + "".join(chunks)
    )
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 220,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    stats = get_stats()
    rec = stats["recent"][0]
    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
    needle_ok = "OMEGA-7900-XTX-42" in content
    print(
        f"[{label:6s}] in_tok={rec['in_tokens']:6d} | out_tok={rec['out_tokens']:3d} | "
        f"prefill={rec['prefill_tps']:7.1f} tok/s ({rec['prefill_ms']:7.0f}ms) | "
        f"decode={rec['decode_tps']:6.1f} tok/s | spec_avg={rec['spec_avg']:.2f} "
        f"({rec['spec_accepted']}/{rec['spec_steps']} steps) | needle={'PASS' if needle_ok else 'FAIL'} | wall={dt:.1f}s",
        flush=True,
    )

print("=== STEP 2: LIVE NEFON LONG-CONTEXT MTP ACCEPTANCE & NEEDLE DIAGNOSTIC (0 CU) ===", flush=True)
run_probe("SHORT", 5)
run_probe("40K", 850)
run_probe("128K", 2750)

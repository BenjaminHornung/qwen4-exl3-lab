#!/usr/bin/env python3
"""
0-CU Test-Time Scaling Wrapper for Nefon (exploiting ~265 tok/s + parallel batching):
  1. `short-m@k` (arXiv 2505.17813): launches k parallel completions, returns the first m finished
     (lowest wall-clock latency + avoids long rambling/wrong traces!).
  2. `code-verify@k`: launches k parallel coding candidates, runs a shell test/lint command on each
     in arrival order, and returns the FIRST passing candidate immediately!
"""
import argparse, concurrent.futures, json, re, subprocess, tempfile, time, requests

def one_call(url: str, model: str, prompt: str, temperature: float, max_tokens: int, seed: int):
    t0 = time.time()
    r = requests.post(
        f"{url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "top_p": 0.95 if temperature > 0 else 1.0,
            "max_tokens": max_tokens,
            "seed": seed,
            "stream": False,
        },
        timeout=300,
    )
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    usage = r.json().get("usage", {})
    return {
        "seed": seed,
        "wall_s": time.time() - t0,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "completion_tokens": usage.get("completion_tokens", 0),
    }

def short_m_at_k(url: str, model: str, prompt: str, k: int = 4, m: int = 1, temperature: float = 0.6, max_tokens: int = 2048):
    """Launch k parallel traces, return the first m that finish cleanly (fastest + shortest-of-N effect!)."""
    done = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futs = [ex.submit(one_call, url, model, prompt, temperature if i > 0 else 0.0, max_tokens, 100 + i) for i in range(k)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res["content"].strip():
                done.append(res)
                if len(done) >= m:
                    break
    return done

def code_verify_at_k(url: str, model: str, prompt: str, test_code: str, k: int = 4, temperature: float = 0.6, max_tokens: int = 2048):
    """Launch k parallel coding candidates, test each against `test_code`, return the FIRST green solution."""
    best_fallback = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futs = [ex.submit(one_call, url, model, prompt, temperature if i > 0 else 0.0, max_tokens, 200 + i) for i in range(k)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if best_fallback is None:
                best_fallback = res
            m = re.findall(r"```(?:python)?\s*(.*?)```", res["content"], re.S)
            code = m[-1] if m else res["content"]
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(code + "\n" + test_code + "\n")
                tp = tf.name
            try:
                p = subprocess.run(["python", tp], capture_output=True, timeout=5)
                if p.returncode == 0:
                    res["verified"] = True
                    return res
            except Exception:
                pass
    if best_fallback:
        best_fallback["verified"] = False
    return best_fallback

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:4460")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--mode", choices=["short", "code"], default="short")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--test-code", default="")
    args = ap.parse_args()
    if args.mode == "short":
        res = short_m_at_k(args.url, args.model, args.prompt, k=args.k, m=1)[0]
        print(f"[short-1@{args.k}] wall={res['wall_s']:.2f}s tok={res['completion_tokens']}\n{res['content']}")
    else:
        res = code_verify_at_k(args.url, args.model, args.prompt, args.test_code, k=args.k)
        print(f"[code-verify@{args.k}] verified={res['verified']} wall={res['wall_s']:.2f}s tok={res['completion_tokens']}\n{res['content']}")

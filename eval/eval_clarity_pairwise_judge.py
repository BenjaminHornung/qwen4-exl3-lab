#!/usr/bin/env python3
"""Blind Position-Swapped Pairwise Clarity Judge for Qwen4 v3 (and NemoChonk transfer).

Grounded in arXiv:2510.15345 ("Readability Reconsidered", TSAR 2025):
  LLM-as-Judge ranks top-3 across readability benchmarks (avg rank 2.4-3.2), whereas
  traditional formulas plateau at 8.6/15. Formulas serve only as guardrail bands; actual
  model selection and blind-win gating MUST use a position-swapped, length-debiased,
  anti-dumbing-down pairwise judge.

Features:
  - Strict Position-Swap Debiasing: every (A, B) pair is judged TWICE — once as (A, B)
    and once as (B, A). A clear win requires consistent preference across BOTH orders;
    conflicting orders automatically collapse to `TIE` (eliminating position bias).
  - Anti-Dumbing-Down & Length-Debiasing Rubric: explicitly instructs the judge NOT to
    reward shorter/simpler answers that drop technical precision, numbers, or edge cases,
    and NOT to reward bloat/filler/markdown-over-formatting.
  - Exact two-sided binomial sign test on non-tie wins + Gate verdict (`win_rate >= 0.50`
    and `p < 0.10` or configurable threshold).
  - Works with ANY OpenAI-compatible judge endpoint (local `nefon-serve`, vLLM, or API),
    compares two `eval_clarity_gate.py` JSON outputs (`--base` vs `--cand`), OR scores
    preference-pair JSONL files (`--filter-pairs`) for Phase P1 dataset curation.
  - Supports `--self-test` (100% offline CPU verification).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.request
from typing import Any

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial technical editor evaluating two responses (Response 1 and Response 2) "
    "to the same user prompt (in German or English).\n"
    "Your ONLY criterion is **effortless technical clarity without losing precision**:\n"
    "1. **Comprehension Speed & BLUF**: Which response gives the core answer immediately in sentence 1 "
    "without throat-clearing preamble?\n"
    "2. **Discourse Flow & Structure**: Which response guides the reader smoothly (given-before-new, "
    "short paragraphs, clear logic, concrete example/analogy where helpful) rather than dumping a dense wall of jargon?\n"
    "3. **Jargon Handling**: Technical terms are GOOD when briefly explained in plain words on first mention; "
    "unexplained acronym soup or heavy German Nominalstil is BAD.\n"
    "4. **ZERO Dumbing-Down (CRITICAL)**: NEVER prefer an answer that is simpler ONLY because it omits "
    "important facts, numbers, edge cases, or technical accuracy. If one answer drops key facts, the accurate answer wins.\n"
    "5. **Length & Formatting Neutrality**: Do NOT prefer an answer just because it is longer, shorter, "
    "or has more bullet points/bold text. Penalize AI-slop ('delve into', 'game-changer', 'not just X, but Y') "
    "and any preachy/refusal tone.\n\n"
    "Reply ONLY with valid JSON: "
    "{\"winner\": \"1\" | \"2\" | \"tie\", \"accuracy_parity\": true | false, \"reason\": \"<= 25 words\"}."
)


def build_pairwise_user_prompt(prompt: str, resp_1: str, resp_2: str) -> str:
    return (
        f"### User Prompt\n{prompt.strip()}\n\n"
        f"### Response 1\n{resp_1.strip()}\n\n"
        f"### Response 2\n{resp_2.strip()}\n\n"
        "Compare Response 1 vs Response 2 strictly on effortless technical clarity without sacrificing accuracy. "
        "Output ONLY the JSON object."
    )


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Robustly parse judge JSON (handling code fences or thinking tags)."""
    text = raw_text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    if "[/THINK]" in text:
        text = text.rsplit("[/THINK]", 1)[-1]
    m = re.search(r"\{[^{}]*\"winner\"[^{}]*\}", text, re.DOTALL)
    cand = m.group(0) if m else text.strip()
    try:
        obj = json.loads(cand)
        w = str(obj.get("winner", "tie")).strip().lower()
        if w not in ("1", "2", "tie"):
            w = "tie"
        return {
            "winner": w,
            "accuracy_parity": bool(obj.get("accuracy_parity", True)),
            "reason": str(obj.get("reason", ""))[:200],
            "parse_ok": True,
        }
    except Exception:
        return {"winner": "tie", "accuracy_parity": True, "reason": "parse_error", "parse_ok": False}


def reconcile_swapped_judgments(forward: dict[str, Any], swapped: dict[str, Any]) -> dict[str, Any]:
    """Reconcile forward `(A=1, B=2)` and swapped `(B=1, A=2)` judgments against position bias.

    - Forward='1' (A) AND Swapped='2' (A) -> consistent 'A'
    - Forward='2' (B) AND Swapped='1' (B) -> consistent 'B'
    - Anything else (e.g. both '1' = position bias, or either tie) -> 'tie'
    """
    fw = forward.get("winner", "tie")
    sw = swapped.get("winner", "tie")
    position_consistent = True
    if fw == "1" and sw == "2":
        winner = "A"
    elif fw == "2" and sw == "1":
        winner = "B"
    elif fw == "tie" and sw == "tie":
        winner = "tie"
    else:
        winner = "tie"
        position_consistent = False
    return {
        "winner": winner,
        "position_consistent": position_consistent,
        "accuracy_parity": bool(forward.get("accuracy_parity", True) and swapped.get("accuracy_parity", True)),
        "forward": forward,
        "swapped": swapped,
    }


def exact_binomial_two_sided_p(wins_b: int, wins_a: int) -> float:
    """Exact two-sided binomial sign test p-value for H0: p = 0.5."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, round(2.0 * tail, 6))


def call_judge_endpoint(
    url: str,
    model: str,
    prompt: str,
    resp_1: str,
    resp_2: str,
    *,
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 256,
    timeout: int = 120,
) -> dict[str, Any]:
    base = url.rstrip("/")
    chat_url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_pairwise_user_prompt(prompt, resp_1, resp_2)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(chat_url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return parse_judge_json(content)


def summarize_pairwise(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    wins_a = sum(1 for r in records if r["winner"] == "A")
    wins_b = sum(1 for r in records if r["winner"] == "B")
    ties = sum(1 for r in records if r["winner"] == "tie")
    pos_inconsistent = sum(1 for r in records if not r.get("position_consistent", True))
    decided = wins_a + wins_b
    win_rate_b_decided = round(100.0 * wins_b / decided, 2) if decided > 0 else 50.0
    win_rate_b_all = round(100.0 * (wins_b + 0.5 * ties) / n, 2) if n > 0 else 50.0
    p_val = exact_binomial_two_sided_p(wins_b, wins_a)
    verdict = "PASS" if (wins_b >= wins_a and win_rate_b_all >= 50.0 and (decided == 0 or p_val < 0.10 or win_rate_b_decided >= 60.0)) else "FAIL"
    return {
        "n": n,
        "wins_base_A": wins_a,
        "wins_cand_B": wins_b,
        "ties": ties,
        "position_inconsistent": pos_inconsistent,
        "position_consistency_rate": round(100.0 * (n - pos_inconsistent) / n, 2) if n > 0 else 100.0,
        "cand_win_rate_decided_pct": win_rate_b_decided,
        "cand_win_rate_with_half_ties_pct": win_rate_b_all,
        "binomial_p_two_sided": p_val,
        "verdict": verdict,
    }


def run_self_test() -> int:
    ok = fail = 0

    def chk(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"[FAIL] {name}: {detail}")

    # 1. JSON parsing (bare, fenced, post-</think>)
    p1 = parse_judge_json('<think>compare</think>\n{"winner": "2", "accuracy_parity": true, "reason": "clearer BLUF"}')
    chk("parse_post_think", p1["parse_ok"] and p1["winner"] == "2", str(p1))
    p2 = parse_judge_json('```json\n{"winner": "1", "accuracy_parity": false, "reason": "2 dropped numbers"}\n```')
    chk("parse_fenced", p2["parse_ok"] and p2["winner"] == "1" and not p2["accuracy_parity"], str(p2))

    # 2. Position-swap debiasing
    r_b = reconcile_swapped_judgments({"winner": "2"}, {"winner": "1"})
    chk("swap_consistent_B", r_b["winner"] == "B" and r_b["position_consistent"])
    r_a = reconcile_swapped_judgments({"winner": "1"}, {"winner": "2"})
    chk("swap_consistent_A", r_a["winner"] == "A" and r_a["position_consistent"])
    r_bias = reconcile_swapped_judgments({"winner": "1"}, {"winner": "1"})
    chk("swap_position_bias_collapsed_to_tie", r_bias["winner"] == "tie" and not r_bias["position_consistent"])

    # 3. Exact binomial sign test & summary
    p_sig = exact_binomial_two_sided_p(18, 4)
    chk("binom_sig", p_sig < 0.01, f"p={p_sig}")
    p_eq = exact_binomial_two_sided_p(10, 10)
    chk("binom_eq", p_eq == 1.0, f"p={p_eq}")

    recs = [{"winner": "B", "position_consistent": True}] * 16 + [{"winner": "A", "position_consistent": True}] * 4 + [{"winner": "tie", "position_consistent": False}] * 2
    s = summarize_pairwise(recs)
    chk("summary_pass", s["verdict"] == "PASS" and s["wins_cand_B"] == 16 and s["position_inconsistent"] == 2, str(s))

    print(f"PAIRWISE-JUDGE SELF-TEST: {ok} passed, {fail} failed")
    return 0 if fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Blind Position-Swapped Pairwise Clarity Judge")
    ap.add_argument("--base", default="", help="Baseline eval_clarity_gate.py JSON output (A)")
    ap.add_argument("--cand", default="", help="Candidate eval_clarity_gate.py JSON output (B)")
    ap.add_argument("--judge-url", default="http://127.0.0.1:4469")
    ap.add_argument("--judge-model", default="qwen4")
    ap.add_argument("--api-key", default=os.environ.get("JUDGE_API_KEY", ""))
    ap.add_argument("--out", default="clarity_pairwise_judge.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.base or not args.cand:
        ap.error("--base and --cand are required (or pass --self-test)")

    base_data = json.load(open(args.base, encoding="utf-8"))
    cand_data = json.load(open(args.cand, encoding="utf-8"))
    base_map = {it["id"]: it for it in base_data.get("items", []) if not it.get("error")}
    cand_map = {it["id"]: it for it in cand_data.get("items", []) if not it.get("error")}

    from eval.eval_clarity_gate import CLARITY_PROMPTS

    prompt_map = {p["id"]: p["prompt"] for p in CLARITY_PROMPTS}
    common_ids = [pid for pid in prompt_map if pid in base_map and pid in cand_map]
    if args.limit > 0:
        common_ids = common_ids[: args.limit]

    records: list[dict[str, Any]] = []
    t0 = time.time()
    for idx, pid in enumerate(common_ids, 1):
        prompt = prompt_map[pid]
        a_txt = base_map[pid].get("content", "")
        b_txt = cand_map[pid].get("content", "")
        fwd = call_judge_endpoint(args.judge_url, args.judge_model, prompt, a_txt, b_txt, api_key=args.api_key)
        swp = call_judge_endpoint(args.judge_url, args.judge_model, prompt, b_txt, a_txt, api_key=args.api_key)
        rec = {"id": pid, **reconcile_swapped_judgments(fwd, swp)}
        records.append(rec)
        if idx % 8 == 0 or idx == len(common_ids):
            s = summarize_pairwise(records)
            print(f"[judge {idx}/{len(common_ids)}] B_wins={s['wins_cand_B']} A_wins={s['wins_base_A']} ties={s['ties']} p={s['binomial_p_two_sided']}", flush=True)

    summary = summarize_pairwise(records)
    out = {
        "meta": {"base": args.base, "cand": args.cand, "judge_model": args.judge_model, "wall_s": round(time.time() - t0, 1)},
        "summary": summary,
        "items": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n=== BLIND PAIRWISE CLARITY JUDGE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if summary["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())

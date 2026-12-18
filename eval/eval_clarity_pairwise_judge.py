#!/usr/bin/env python3
"""Blind Position-Swapped & Markdown-Debiased Pairwise Clarity Judge (Qwen4 v3 + NemoChonk).

Grounded in verified 2025-2026 literature:
  - arXiv:2510.15345 ("Readability Reconsidered", TSAR 2025): LLM-as-judge best matches
    human perceived-clarity ratings (avg rank 2.4-3.2 vs 8.6 for best formula).
  - arXiv:2502.11150 (Eye-Tracking Cognitive Eval) & arXiv:2510.06953 (ACL 2026 Findings):
    judges measure *perceived clarity*, while word-level surprisal smoothness predicts
    *reading effort* — track both, do not conflate them.
  - arXiv:2604.23178 ("Judging the Judges"): style bias favoring Markdown over plain prose
    is the DOMINANT judge bias (0.10-0.76), 10-20x larger than position bias (<= 0.04)!
    Therefore cosmetic Markdown (`###`, `**bold**`, decorative bullets) is stripped before
    judging (`--strip-markdown-mode always|half|never`, default `always`) while keeping
    fenced code blocks verbatim.

Two-Stage Fidelity-First Rubric:
  - STAGE 0 (FIDELITY GATE — overrides clarity): detects omitted load-bearing caveats/numbers
    (`DUMBED_DOWN`) or factual errors (`WRONG`). A `DUMBED_DOWN` answer CANNOT win (max TIE).
  - STAGE 1 (CLARITY C1..C6, 0-4 each with mandatory quoted span):
      C1 PAYLOAD  (sentence 1 carries the load-bearing answer)
      C2 CHAIN    (given-before-new referential cohesion, no orphan pronouns)
      C3 GLOSS    (technical terms kept, glossed inline <=8 words on first use, zero term drift)
      C4 ECONOMY  (structure proportional to content cardinality; no 1-point headers or long bullets)
      C5 SLOP     (zero boilerplate, zero "not just X, but Y", zero redundant recap)
      C6 FLOW     (smooth local surprisal; no mid-paragraph jargon wall)
  - STAGE 2 (LENGTH CONTROL): >1.4x length without proportional unique facts -> -2 on C4.
  - STAGE 3 (POSITION-SWAP AGGREGATION IN CODE): every pair runs as (A, B) AND (B, A);
    any flip collapses to `tie`.

Verified local open-weights judges (HF API verified):
  - Generative rubric judge: `Skywork/Skywork-Critic-Llama-3.1-8B`, `AtlaAI/Selene-1-Mini-Llama-3.1-8B`,
    `flowaicom/Flow-Judge-v0.1` (3.8B), or `mistralai/Mistral-Nemo-Instruct-2407` (12B, strong DE).
  - Throughput scalar RM (for rejection sampling / pre-filtering): `Skywork/Skywork-Reward-V2-Qwen3-4B`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
from typing import Any, Callable

_FENCED_CODE_RE = re.compile(r"(```.*?```)", re.DOTALL)

JUDGE_SYSTEM_PROMPT = (
    "You are judging two technical answers (Response 1 and Response 2) to the same user prompt (DE or EN). Be terse.\n\n"
    "STAGE 0 — FIDELITY GATE (overrides clarity)\n"
    "0.1 Identify any load-bearing claim, constraint, caveat, or number present in one answer but MISSING in the other.\n"
    "0.2 Omission/Term test: if the clearer-looking answer dropped a load-bearing caveat/number or replaced a load-bearing "
    "technical term with a vaguer substitute -> set fidelity_status=\"DUMBED_DOWN\" for that side.\n"
    "0.3 Factual error: if either answer is factually wrong -> set fidelity_status=\"WRONG_1\" or \"WRONG_2\"; it loses.\n"
    "Rule: a DUMBED_DOWN answer CANNOT win (max \"tie\").\n\n"
    "STAGE 1 — CLARITY (0-4 each, only when Stage 0 is clean on both)\n"
    " C1 PAYLOAD : sentence 1 carries the load-bearing answer (not framing/preamble)?\n"
    " C2 CHAIN   : given-before-new referential chain; no orphan pronouns across paragraphs?\n"
    " C3 GLOSS   : technical terms kept verbatim, glossed inline (<=8 words) on first mention, zero term drift?\n"
    " C4 ECONOMY : structure matches content cardinality (no 1-point headers, no bullets >2 sentences, no bold scatter)?\n"
    " C5 SLOP    : zero AI-slop ('delve', 'game-changer', 'not just X, but Y', 'it's important to note', redundant recap)?\n"
    " C6 FLOW    : smooth local density/surprisal without sudden mid-paragraph jargon walls?\n\n"
    "STAGE 2 — LENGTH CONTROL\n"
    "If one answer is >1.4x longer without proportionally more unique facts, subtract 2 from its C4. Never reward length.\n\n"
    "STAGE 3 — DECISION\n"
    "Output ONLY valid JSON:\n"
    "{\"fidelity_status\": \"CLEAN\"|\"DUMBED_DOWN_1\"|\"DUMBED_DOWN_2\"|\"WRONG_1\"|\"WRONG_2\", "
    "\"accuracy_parity\": true|false, "
    "\"winner\": \"1\"|\"2\"|\"tie\", "
    "\"dropped_item\": \"\", "
    "\"reason\": \"<= 30 words quoting key evidence\"}."
)


def strip_cosmetic_markdown(text: str) -> str:
    """Strip cosmetic Markdown (`###`, `**bold**`, decorative bullets) while keeping fenced code verbatim.

    Neutralizes the dominant 0.10-0.76 Markdown style bias documented in arXiv:2604.23178.
    """
    parts = _FENCED_CODE_RE.split(text or "")
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        lines: list[str] = []
        for ln in part.splitlines():
            s = re.sub(r"^\s{0,3}#{1,6}\s+", "", ln)
            s = re.sub(r"^\s*[-*•]\s+", "", s)
            s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
            s = re.sub(r"__(.+?)__", r"\1", s)
            lines.append(s)
        out.append("\n".join(lines))
    return "".join(out).strip()


def build_pairwise_user_prompt(prompt: str, resp_1: str, resp_2: str, *, strip_markdown: bool = True) -> str:
    r1 = strip_cosmetic_markdown(resp_1) if strip_markdown else (resp_1 or "").strip()
    r2 = strip_cosmetic_markdown(resp_2) if strip_markdown else (resp_2 or "").strip()
    return (
        f"### User Prompt\n{prompt.strip()}\n\n"
        f"### Response 1\n{r1}\n\n"
        f"### Response 2\n{r2}\n\n"
        "Apply Stage 0 (Fidelity) -> Stage 1 (C1..C6) -> Stage 2 (Length) -> Stage 3 (Decision). "
        "Output ONLY the JSON object."
    )


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Robustly parse judge JSON (handling code fences or thinking tags) and enforce Stage-0 DUMBED_DOWN cap."""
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
        fid = str(obj.get("fidelity_status", "CLEAN")).strip().upper()
        # Hard Stage-0 enforcement in code: DUMBED_DOWN side CANNOT win (max tie); WRONG side loses!
        if fid == "DUMBED_DOWN_1" and w == "1":
            w = "tie"
        elif fid == "DUMBED_DOWN_2" and w == "2":
            w = "tie"
        elif fid == "WRONG_1":
            w = "2"
        elif fid == "WRONG_2":
            w = "1"
        acc_par = bool(obj.get("accuracy_parity", fid == "CLEAN"))
        return {
            "winner": w,
            "fidelity_status": fid,
            "accuracy_parity": acc_par,
            "dropped_item": str(obj.get("dropped_item", ""))[:160],
            "reason": str(obj.get("reason", ""))[:240],
            "parse_ok": True,
        }
    except Exception:
        return {
            "winner": "tie",
            "fidelity_status": "PARSE_ERROR",
            "accuracy_parity": True,
            "dropped_item": "",
            "reason": "parse_error",
            "parse_ok": False,
        }


def reconcile_swapped_judgments(forward: dict[str, Any], swapped: dict[str, Any]) -> dict[str, Any]:
    """Reconcile forward `(A=1, B=2)` and swapped `(B=1, A=2)` judgments against position bias."""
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
    strip_markdown: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 320,
    timeout: int = 120,
) -> dict[str, Any]:
    base = url.rstrip("/")
    chat_url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": build_pairwise_user_prompt(prompt, resp_1, resp_2, strip_markdown=strip_markdown)},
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


def evaluate_pair(
    idx: int,
    pid: str,
    prompt_map: dict[str, str],
    base_map: dict[str, dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    args: Any,
) -> dict[str, Any]:
    prompt = prompt_map[pid]
    a_txt = base_map[pid].get("content", "")
    b_txt = cand_map[pid].get("content", "")
    do_strip = (args.strip_markdown_mode == "always") or (args.strip_markdown_mode == "half" and idx % 2 == 1)
    fwd = call_judge_endpoint(
        args.judge_url, args.judge_model, prompt, a_txt, b_txt,
        api_key=args.api_key, strip_markdown=do_strip,
    )
    swp = call_judge_endpoint(
        args.judge_url, args.judge_model, prompt, b_txt, a_txt,
        api_key=args.api_key, strip_markdown=do_strip,
    )
    return {"id": pid, "markdown_stripped": do_strip, **reconcile_swapped_judgments(fwd, swp)}


def _run_parallel_pairs(
    pending: list[tuple[int, str]],
    worker: Callable[[int, str], dict[str, Any]],
    handle: Callable[[int, str, dict[str, Any]], None],
    workers: int,
) -> dict[int, dict[str, Any]]:
    """Run (idx, prompt_id) pairs in threads; `handle` (progress) is Lock-serialized."""
    results: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()

    def _task(idx: int, pid: str) -> None:
        rec = worker(idx, pid)
        with lock:
            results[idx] = rec
            handle(idx, pid, rec)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, idx, pid) for idx, pid in pending]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    return results


def run_self_test() -> int:
    ok = fail = 0

    def chk(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"[FAIL] {name}: {detail}")

    # 1. Cosmetic markdown stripping preserves fenced code verbatim
    md_in = "### Title\n- **Bold** point\n```python\n# keep comment\nx = 2 ** 3\n```\nNext **line**."
    md_out = strip_cosmetic_markdown(md_in)
    chk("md_strips_headers_bold_bullets", "###" not in md_out and "Bold point" in md_out and "Next line." in md_out, md_out)
    chk("md_preserves_code_block", "# keep comment\nx = 2 ** 3" in md_out, md_out)

    # 2. JSON parsing + hard Stage-0 DUMBED_DOWN / WRONG code enforcement
    p1 = parse_judge_json('<think>compare</think>\n{"fidelity_status": "CLEAN", "winner": "2", "accuracy_parity": true, "reason": "clearer BLUF"}')
    chk("parse_post_think", p1["parse_ok"] and p1["winner"] == "2", str(p1))
    p_dumb = parse_judge_json('{"fidelity_status": "DUMBED_DOWN_2", "winner": "2", "accuracy_parity": false, "dropped_item": "O(n log n)"}')
    chk("stage0_dumbed_down_cannot_win", p_dumb["winner"] == "tie" and not p_dumb["accuracy_parity"], str(p_dumb))
    p_wrong = parse_judge_json('{"fidelity_status": "WRONG_1", "winner": "1", "accuracy_parity": false}')
    chk("stage0_wrong_loses", p_wrong["winner"] == "2", str(p_wrong))

    # 3. Position-swap debiasing
    r_b = reconcile_swapped_judgments({"winner": "2"}, {"winner": "1"})
    chk("swap_consistent_B", r_b["winner"] == "B" and r_b["position_consistent"])
    r_a = reconcile_swapped_judgments({"winner": "1"}, {"winner": "2"})
    chk("swap_consistent_A", r_a["winner"] == "A" and r_a["position_consistent"])
    r_bias = reconcile_swapped_judgments({"winner": "1"}, {"winner": "1"})
    chk("swap_position_bias_collapsed_to_tie", r_bias["winner"] == "tie" and not r_bias["position_consistent"])

    # 4. Exact binomial sign test & summary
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
    ap = argparse.ArgumentParser(description="Blind Position-Swapped & Markdown-Debiased Pairwise Clarity Judge")
    ap.add_argument("--base", default="", help="Baseline eval_clarity_gate.py JSON output (A)")
    ap.add_argument("--cand", default="", help="Candidate eval_clarity_gate.py JSON output (B)")
    ap.add_argument("--judge-url", default="http://127.0.0.1:4469")
    ap.add_argument("--judge-model", default="qwen4")
    ap.add_argument("--api-key", default=os.environ.get("JUDGE_API_KEY", ""))
    ap.add_argument("--strip-markdown-mode", choices=("always", "half", "never"), default="always",
                    help="Strip cosmetic Markdown before judging to neutralize 0.10-0.76 style bias (arXiv:2604.23178)")
    ap.add_argument("--out", default="clarity_pairwise_judge.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="Parallel judge workers (default 1 = sequential)")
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
    if args.workers <= 1:
        for idx, pid in enumerate(common_ids, 1):
            prompt = prompt_map[pid]
            a_txt = base_map[pid].get("content", "")
            b_txt = cand_map[pid].get("content", "")
            do_strip = (args.strip_markdown_mode == "always") or (args.strip_markdown_mode == "half" and idx % 2 == 1)
            fwd = call_judge_endpoint(args.judge_url, args.judge_model, prompt, a_txt, b_txt, api_key=args.api_key, strip_markdown=do_strip)
            swp = call_judge_endpoint(args.judge_url, args.judge_model, prompt, b_txt, a_txt, api_key=args.api_key, strip_markdown=do_strip)
            rec = {"id": pid, "markdown_stripped": do_strip, **reconcile_swapped_judgments(fwd, swp)}
            records.append(rec)
            if idx % 8 == 0 or idx == len(common_ids):
                s = summarize_pairwise(records)
                print(f"[judge {idx}/{len(common_ids)}] B_wins={s['wins_cand_B']} A_wins={s['wins_base_A']} ties={s['ties']} p={s['binomial_p_two_sided']}", flush=True)
    else:
        pending = [(idx, pid) for idx, pid in enumerate(common_ids, 1)]
        committed: dict[int, dict[str, Any]] = {}
        progress_n = [0]

        def _handle_parallel(idx: int, pid: str, rec: dict[str, Any]) -> None:
            committed[idx] = rec
            progress_n[0] += 1
            if progress_n[0] % 8 == 0 or progress_n[0] == len(common_ids):
                ordered = [committed[i] for i in sorted(committed)]
                s = summarize_pairwise(ordered)
                print(f"[judge {progress_n[0]}/{len(common_ids)}] B_wins={s['wins_cand_B']} A_wins={s['wins_base_A']} ties={s['ties']} p={s['binomial_p_two_sided']}", flush=True)

        par_results = _run_parallel_pairs(
            pending,
            lambda idx, pid: evaluate_pair(idx, pid, prompt_map, base_map, cand_map, args),
            _handle_parallel,
            args.workers,
        )
        committed.update(par_results)
        records = [committed[i] for i in sorted(committed)]

    summary = summarize_pairwise(records)
    out = {
        "meta": {
            "base": args.base, "cand": args.cand, "judge_model": args.judge_model,
            "strip_markdown_mode": args.strip_markdown_mode, "wall_s": round(time.time() - t0, 1),
        },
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

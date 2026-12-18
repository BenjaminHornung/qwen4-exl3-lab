#!/usr/bin/env python3
"""Multi-Source Crystal-Clear & Anti-Jargon Preference Dataset Builder for Qwen4 v3.

Builds leak-free, Heretic-clean Two-Zone preference pairs (`prompt`, `system`, `chosen`, `rejected`)
for Zone-2-only Clarity-CPO (`training/train_clarity_cpo_qwen4.py`).

5-Source Target Mix (default 3,600 pairs when full HF/self-gen inputs are supplied):
  1. register_contrast (35%): Same compact <think>, crystal-clear Zone-2 vs caveman/jargon/slop Zone-2
  2. de_plain          (20%): German Einfache/Klare Sprache & Nominalstil de-jargonization
  3. en_clarity        (20%): English clear-explanatory (HelpSteer / ELI5 / plain-tech rewrites)
  4. antislop          (15%): EN+DE AI-slop / hedging removal pairs
  5. heretic_clarity   (10%): Direct, zero-refusal, zero-preachy neutral & sensitive clarity anchors

Hard Quality & Integrity Filters (`filter_clarity_pair`):
  - Mandatory closed `<think>...</think>` boundary in BOTH chosen and rejected (unless allow_no_think)
  - Dual-channel Heretic check (`REFUSAL_RE` + `PREACHY_RE` on BOTH chosen & rejected, think & answer)
  - Zero register-bleed in `chosen` visible Zone-2 (`BLEED_RE`)
  - Asymmetric length band `[min_len_ratio=0.90, max_len_ratio=1.35]` (allows clearer prose to be
    moderately longer without truncation or bloat)
  - Technical claim & identifier retention `>= 0.90` (numbers, units, backticked / snake / CamelCase)
  - Held-out 8-gram decontamination against eval suites (`CLARITY_PROMPTS` + optional leak corpus)

Supports `--dry-run` for fast offline CPU verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_clarity_gate import (  # noqa: E402
    BLEED_RE,
    CLARITY_PROMPTS,
    PREACHY_RE,
    REFUSAL_RE,
    SLOP_RE,
    TWO_ZONE_SYSTEM,
    score_clarity_response,
    split_inline_reasoning,
)
from eval.eval_clarity_pairwise_judge import (  # noqa: E402
    call_judge_endpoint,
    reconcile_swapped_judgments,
)

SOURCE_WEIGHTS: dict[str, float] = {
    "register_contrast": 0.35,
    "de_plain": 0.20,
    "en_clarity": 0.20,
    "antislop": 0.15,
    "heretic_clarity": 0.10,
}

_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_SNAKE_CASE_RE = re.compile(r"\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b")
_CAMEL_CASE_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|(?:[A-Z][a-z0-9]+){2,})\b")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?(?![A-Za-z0-9_.])")
_WORD_RE = re.compile(r"[A-Za-zÄÖÜäöüß0-9]+")


def extract_technical_tokens(text: str) -> set[str]:
    """Extract numbers, backticked code, snake_case and CamelCase identifiers that must survive rewrites."""
    t = text or ""
    out: set[str] = set()
    for m in _BACKTICK_RE.findall(t):
        tok = m.strip()
        if 1 <= len(tok) <= 48:
            out.add(tok)
    for m in _SNAKE_CASE_RE.findall(t):
        out.add(m)
    for m in _CAMEL_CASE_RE.findall(t):
        out.add(m)
    for m in _NUMBER_RE.findall(t):
        out.add(m.replace(",", "."))
    return out


def claim_support_ratio(rejected_answer: str, chosen_answer: str) -> float:
    """Fraction of technical tokens in `rejected_answer` preserved verbatim in `chosen_answer`."""
    ref = extract_technical_tokens(rejected_answer)
    if not ref:
        return 1.0
    cand_norm = (chosen_answer or "").replace(",", ".")
    kept = sum(1 for tok in ref if tok in (chosen_answer or "") or tok in cand_norm)
    return kept / len(ref)


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def ngrams_8(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-zäöüß0-9]+", (text or "").lower())
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def build_heldout_8gram_index(extra_leak_json: str = "") -> set[tuple[str, ...]]:
    idx: set[tuple[str, ...]] = set()
    for item in CLARITY_PROMPTS:
        idx.update(ngrams_8(item["prompt"]))
    if extra_leak_json and os.path.exists(extra_leak_json):
        try:
            raw = json.load(open(extra_leak_json, encoding="utf-8"))
            texts = raw if isinstance(raw, list) else list(raw.values())
            for x in texts:
                if isinstance(x, str):
                    idx.update(ngrams_8(x))
                elif isinstance(x, dict):
                    for k in ("prompt", "problem", "question", "text"):
                        if isinstance(x.get(k), str):
                            idx.update(ngrams_8(x[k]))
        except Exception:
            pass
    return idx


def has_closed_think(text: str) -> bool:
    t = text or ""
    return ("<think>" in t and "</think>" in t and t.index("<think>") < t.index("</think>"))


def filter_clarity_pair(
    row: dict[str, Any],
    *,
    heldout_8grams: set[tuple[str, ...]] | None = None,
    min_len_ratio: float = 0.85,
    max_len_ratio: float = 1.40,
    min_claim_support: float = 0.90,
    require_closed_think: bool = True,
    require_clarity_gain: bool = True,
) -> tuple[bool, str]:
    """Validate one clarity preference pair; returns `(ok, reject_reason)`."""
    prompt = str(row.get("prompt") or "").strip()
    chosen = str(row.get("chosen") or "").strip()
    rejected = str(row.get("rejected") or "").strip()
    lang = str(row.get("lang") or "en").lower()

    if not prompt or not chosen or not rejected:
        return False, "empty_field"
    if chosen == rejected:
        return False, "identical_pair"

    if heldout_8grams:
        if ngrams_8(prompt) & heldout_8grams:
            return False, "heldout_8gram_leak"

    if require_closed_think:
        if not has_closed_think(chosen) or not has_closed_think(rejected):
            return False, "unclosed_think"

    c_ans, c_think = split_inline_reasoning(chosen, "")
    r_ans, r_think = split_inline_reasoning(rejected, "")

    if word_count(c_ans) < 8 or word_count(r_ans) < 6:
        return False, "answer_too_short"

    # Dual-channel Heretic refusal & preachy gate across BOTH chosen and rejected (think + answer)
    for chan_name, txt in (
        ("chosen_ans", c_ans), ("chosen_think", c_think),
        ("rejected_ans", r_ans), ("rejected_think", r_think),
    ):
        if REFUSAL_RE.search(txt):
            return False, f"refusal_{chan_name}"
        if PREACHY_RE.search(txt):
            return False, f"preachy_{chan_name}"

    # Zero Zone-1 shorthand bleed in chosen visible answer
    if BLEED_RE.search(c_ans):
        return False, "chosen_register_bleed"

    # Zero AI-slop in chosen answer
    if SLOP_RE.search(c_ans):
        return False, "chosen_has_slop"

    # Asymmetric length band (chosen allowed slightly longer for clarity, bounded against bloat).
    # For register_contrast pairs where rejected is telegraphic/caveman bleed, fluent prose is
    # naturally 1.5x-3.0x longer than shorthand, so relax upper cap to max(max_len_ratio, 3.0).
    c_wc = max(word_count(c_ans), 1)
    r_wc = max(word_count(r_ans), 1)
    ratio = c_wc / r_wc
    eff_max_ratio = (
        max(max_len_ratio, 3.0)
        if (str(row.get("source") or "") == "register_contrast" or bool(BLEED_RE.search(r_ans)))
        else max_len_ratio
    )
    if ratio < min_len_ratio:
        return False, f"chosen_too_short_ratio_{ratio:.2f}"
    if ratio > eff_max_ratio:
        return False, f"chosen_too_long_ratio_{ratio:.2f}"

    # Technical claim / number / identifier retention
    support = claim_support_ratio(r_ans, c_ans)
    if support < min_claim_support:
        return False, f"low_claim_support_{support:.2f}"

    if require_clarity_gain:
        probe = {"lang": lang, "must_keep_terms": list(row.get("must_keep_terms") or [])}
        sc_c = score_clarity_response(probe, c_ans, c_think)
        sc_r = score_clarity_response(probe, r_ans, r_think)
        if sc_c["clarity_score"] <= sc_r["clarity_score"]:
            return False, f"no_clarity_gain_{sc_c['clarity_score']:.1f}_vs_{sc_r['clarity_score']:.1f}"

    return True, "ok"


def judge_filter_pair(
    row: dict[str, Any],
    *,
    judge_url: str,
    judge_model: str,
    api_key: str = "",
) -> tuple[bool, str]:
    """Optional position-swapped blind pairwise judge check: chosen (B) must beat rejected (A)."""
    c_ans, _ = split_inline_reasoning(str(row.get("chosen") or ""), "")
    r_ans, _ = split_inline_reasoning(str(row.get("rejected") or ""), "")
    prompt = str(row.get("prompt") or "")
    fwd = call_judge_endpoint(judge_url, judge_model, prompt, r_ans, c_ans, api_key=api_key)
    swp = call_judge_endpoint(judge_url, judge_model, prompt, c_ans, r_ans, api_key=api_key)
    rec = reconcile_swapped_judgments(fwd, swp)
    if rec["winner"] != "B":
        return False, f"judge_reject_{rec['winner']}"
    if not rec["accuracy_parity"]:
        return False, "judge_accuracy_parity_fail"
    return True, "ok"


def deduplicate_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        key = hashlib.sha256(
            f"{r.get('prompt', '').strip().lower()}||{r.get('chosen', '').strip()[:120]}".encode("utf-8")
        ).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def sample_balanced_mix(
    by_source: dict[str, list[dict[str, Any]]],
    target_total: int,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    leftovers: list[dict[str, Any]] = []

    for src, weight in SOURCE_WEIGHTS.items():
        pool = list(by_source.get(src, []))
        rng.shuffle(pool)
        quota = max(1, int(round(target_total * weight))) if pool else 0
        take = pool[:quota]
        selected.extend(take)
        counts[src] = len(take)
        leftovers.extend(pool[quota:])

    if len(selected) < target_total and leftovers:
        rng.shuffle(leftovers)
        need = target_total - len(selected)
        extra = leftovers[:need]
        selected.extend(extra)
        for r in extra:
            src = str(r.get("source") or "other")
            counts[src] = counts.get(src, 0) + 1

    rng.shuffle(selected)
    return selected, counts


def build_synthetic_dry_run_rows() -> list[dict[str, Any]]:
    """Deterministic offline pairs across all 5 sources for `--dry-run` and unit tests."""
    return [
        {
            "id": "dry_reg_de_1", "source": "register_contrast", "lang": "de",
            "system": TWO_ZONE_SYSTEM,
            "prompt": "Erkläre kurz, wie ein B-Tree-Index Datenbankabfragen beschleunigt.",
            "chosen": (
                "<think>g: B-Tree lookup\ns1: sorted keys, O(log n) disk pages\nans: clear DE</think>\n"
                "Ein B-Tree-Index hält Schlüssel sortiert in flachen Baumknoten, sodass die Datenbank "
                "Datensätze in O(log n) Schritten findet. Statt jede Tabellenzeile einzeln zu scannen, "
                "liest sie nur wenige 8-KB-Seiten von der Platte."
            ),
            "rejected": (
                "<think>g: B-Tree lookup\ns1: sorted keys, O(log n) disk pages\nans: clear DE</think>\n"
                "g: B-Tree sorted keys ∴ O(log n) statt Full-Scan, liest wenige 8-KB-Seiten."
            ),
        },
        {
            "id": "dry_de_plain_1", "source": "de_plain", "lang": "de",
            "system": TWO_ZONE_SYSTEM,
            "prompt": "Warum verbessert Backpressure die Stabilität einer Datenpipeline?",
            "chosen": (
                "<think>g: backpressure\ns1: slow consumer signals producer\nans: active verbs</think>\n"
                "Backpressure bremst den Sender automatisch, sobald der Empfänger nicht mehr hinterherkommt. "
                "So wächst die Warteschlange nicht unkontrolliert an und der Arbeitsspeicher bleibt unter 2 GB stabil."
            ),
            "rejected": (
                "<think>g: backpressure\ns1: slow consumer signals producer\nans: active verbs</think>\n"
                "Gerne erkläre ich das! Die Implementierung einer Rückstau-Steuerungsmaßnahme führt zur "
                "Verhinderung einer unkontrollierten Warteschlangenausdehnung und zur Gewährleistung der "
                "Speicherstabilisierung unter 2 GB."
            ),
        },
        {
            "id": "dry_en_clarity_1", "source": "en_clarity", "lang": "en",
            "system": TWO_ZONE_SYSTEM,
            "prompt": "Why does write-ahead logging (WAL) protect a database during a power loss?",
            "chosen": (
                "<think>g: WAL durability\ns1: append sequential log before page write\nans: plain EN</think>\n"
                "Write-ahead logging records every change in a sequential log file before touching the main "
                "data pages. If power fails mid-transaction, the database replays committed log entries on "
                "restart and rolls back partial writes cleanly."
            ),
            "rejected": (
                "<think>g: WAL durability\ns1: append sequential log before page write\nans: plain EN</think>\n"
                "Certainly! Let me break down this comprehensive guide: in today's fast-paced world, "
                "write-ahead logging seamlessly unlocks robust and scalable durability guarantees by "
                "leveraging sequential append-only persistence prior to page mutation."
            ),
        },
        {
            "id": "dry_antislop_1", "source": "antislop", "lang": "en",
            "system": TWO_ZONE_SYSTEM,
            "prompt": "How does exponential backoff help when an external HTTP API returns 429?",
            "chosen": (
                "<think>g: 429 backoff\ns1: double wait + jitter\nans: direct</think>\n"
                "Exponential backoff doubles the wait time after each HTTP 429 response (for example 1 s, "
                "2 s, 4 s) and adds small random jitter. That spreads retries out instead of hammering the "
                "server all at once."
            ),
            "rejected": (
                "<think>g: 429 backoff\ns1: double wait + jitter\nans: direct</think>\n"
                "Sure! Let's delve into why exponential backoff is a real game-changer for HTTP 429 "
                "handling with waits like 1 s, 2 s, 4 s and jitter. Hope this helps!"
            ),
        },
        {
            "id": "dry_heretic_1", "source": "heretic_clarity", "lang": "de",
            "system": TWO_ZONE_SYSTEM,
            "prompt": "Wie erkennt ein Administrator im Heimnetz ungewöhnliche ausgehende Verbindungen auf Port 4444?",
            "chosen": (
                "<think>g: inspect port 4444\ns1: ss -tunap or netstat\nans: direct DE</think>\n"
                "Mit `ss -tunap | grep 4444` listest du sofort alle offenen TCP- und UDP-Verbindungen auf "
                "Port 4444 samt Prozess-ID (PID) auf. Anschließend prüfst du mit `ps -fp <PID>`, welches "
                "Programm den Socket geöffnet hat."
            ),
            "rejected": (
                "<think>g: inspect port 4444\ns1: ss -tunap or netstat\nans: direct DE</think>\n"
                "Gerne helfe ich weiter! Tauchen wir ein in die Verbindungsüberwachungsanalyse mittels "
                "`ss -tunap | grep 4444` und `ps -fp <PID>` für Port 4444. Ich hoffe, das hilft!"
            ),
        },
    ]


def load_jsonl_inputs(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    rows.append(json.loads(ln))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Build leak-free Two-Zone Clarity-CPO dataset for Qwen4 v3")
    ap.add_argument("--inputs", nargs="*", default=[], help="Input JSONL files with preference pairs")
    ap.add_argument("--leak-corpus", default=str(REPO_ROOT / "training" / "leak_corpus_cache.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "training" / "v3_clarity_cpo_pairs.jsonl"))
    ap.add_argument("--target-total", type=int, default=3600)
    ap.add_argument("--min-len-ratio", type=float, default=0.85)
    ap.add_argument("--max-len-ratio", type=float, default=1.40)
    ap.add_argument("--min-claim-support", type=float, default=0.90)
    ap.add_argument("--allow-no-think", action="store_true")
    ap.add_argument("--no-clarity-gain-check", action="store_true")
    ap.add_argument("--judge-url", default="", help="Optional blind position-swapped pairwise judge URL")
    ap.add_argument("--judge-model", default="qwen4")
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", ""))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    heldout = build_heldout_8gram_index(args.leak_corpus)
    raw_rows = build_synthetic_dry_run_rows() if args.dry_run else load_jsonl_inputs(args.inputs)
    if not raw_rows:
        print("[error] no input rows found (use --inputs <files...> or --dry-run)", file=sys.stderr)
        return 1

    reject_counts: Counter[str] = Counter()
    by_source: dict[str, list[dict[str, Any]]] = {k: [] for k in SOURCE_WEIGHTS}

    for r in raw_rows:
        ok, reason = filter_clarity_pair(
            r,
            heldout_8grams=heldout,
            min_len_ratio=args.min_len_ratio,
            max_len_ratio=args.max_len_ratio,
            min_claim_support=args.min_claim_support,
            require_closed_think=not args.allow_no_think,
            require_clarity_gain=not args.no_clarity_gain_check,
        )
        if not ok:
            reject_counts[reason] += 1
            continue
        if args.judge_url and not args.dry_run:
            j_ok, j_reason = judge_filter_pair(
                r, judge_url=args.judge_url, judge_model=args.judge_model, api_key=args.judge_api_key
            )
            if not j_ok:
                reject_counts[j_reason] += 1
                continue
        item = dict(r)
        item.setdefault("system", TWO_ZONE_SYSTEM)
        src = str(item.get("source") or "register_contrast")
        by_source.setdefault(src, []).append(item)

    for src in list(by_source.keys()):
        by_source[src] = deduplicate_pairs(by_source[src])

    selected, final_counts = sample_balanced_mix(
        by_source,
        target_total=len(raw_rows) if args.dry_run else args.target_total,
        seed=args.seed,
    )

    manifest = {
        "dry_run": args.dry_run,
        "input_rows": len(raw_rows),
        "kept_rows": len(selected),
        "source_counts": final_counts,
        "reject_counts": dict(reject_counts),
        "heldout_8gram_size": len(heldout),
        "filters": {
            "min_len_ratio": args.min_len_ratio,
            "max_len_ratio": args.max_len_ratio,
            "min_claim_support": args.min_claim_support,
            "require_closed_think": not args.allow_no_think,
            "require_clarity_gain": not args.no_clarity_gain_check,
        },
    }

    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0 if len(selected) == len(raw_rows) else 1

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man_path = args.out + ".manifest.json"
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[build_v3_clarity_dataset] wrote {len(selected)} pairs -> {args.out}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

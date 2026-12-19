#!/usr/bin/env python3
"""Max-Effort (max_tokens=16384, unlimited thinking) Multi-Turn & Hard-Reasoning Showcase Suite.

Runs 3 realistic, cumulative 6-turn deep engineering & architecture sessions (18 turns total,
temperature=0.0, thinking_budget=0) in German, English, and DE+EN mixed:
  - mt_de_payments   : distributed payment/billing API race-condition -> idempotency/isolation
                       design -> production FastAPI code -> 5,000 req/s pool tuning -> failure
                       modes (partial commit / retry storm) -> plain-German summary.
  - mt_en_queue      : async worker queue OOM & head-of-line blocking triage -> bounded
                       backpressure/priority architecture -> production Python asyncio worker
                       with graceful shutdown -> poison-pill/split-brain failure modes ->
                       Prometheus/OpenTelemetry observability -> plain-English onboarding.
  - mt_bilingual_llm : MoE KV-cache bandwidth/quantization trade-offs -> K4V2 vs INT8 vs FP16
                       long-context math -> MTP speculative decoding/verification bottleneck
                       (turns 1-3 DE) -> C++/CUDA kernel layout -> 64K-context edge cases ->
                       Architectural Decision Record (turns 4-6 EN).

Every turn records token telemetry plus clarity metrics computed by importing the scoring
helper from eval/eval_clarity_gate.py (graceful fallback if unavailable), aggregates
per-session and grand totals, and supports --resume, --limit-sessions, --max-turns, --workers.

Subcommand `compare` pairs Original Qwen4-35B-A3B (`orig`) against Swift-Qwen4 v3
Crystal-Think (`v3`), computes exact cumulative token totals (10K+ scale), thinking/total
token reductions, DE & EN clarity deltas, optional AIME and Clarity-Gate tables, and emits
ready-to-paste Markdown tables plus auto-picked best DE & EN side-by-side excerpts.
Supports --self-test (offline synthetic verification with 0 network calls).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
CLARITY_GATE_PATH = ROOT / "eval" / "eval_clarity_gate.py"

DEFAULT_MAX_TOKENS = 16384
SCALE_10K_THRESHOLD = 10000
BASE_ARM_NAME = "Original Qwen4-35B-A3B (`orig`)"
CAND_ARM_NAME = "Swift-Qwen4 v3 Crystal-Think (`v3`)"

SESSIONS: list[dict[str, Any]] = [
    {
        "id": "mt_de_payments",
        "title": "Verteilte Zahlungs- & Abrechnungs-API (DE)",
        "lang_mode": "de",
        "turns": [
            {
                "turn": 1,
                "lang": "de",
                "topic": "Race-Condition-Root-Cause",
                "prompt": (
                    "Wir betreiben eine verteilte Zahlungs- und Abrechnungs-API mit FastAPI und PostgreSQL. "
                    "In Spitzenzeiten kommt es bei Timeout-Wiederholungen des Clients zu doppelten Abbuchungen, "
                    "obwohl dieselbe Anfrage erneut gesendet wird. Analysiere die wahrscheinliche Race-Condition "
                    "systematisch: Read-Modify-Write, Check-then-Act und fehlende Idempotenz. Erkläre auf Deutsch "
                    "klar, welche Zustände in Datenbank und Logs wir prüfen müssen und wie ein minimales "
                    "Reproduktionsskript den Fehler zuverlässig zeigt."
                ),
                "must_keep_terms": ["FastAPI", "PostgreSQL", "Idempotenz"],
            },
            {
                "turn": 2,
                "lang": "de",
                "topic": "Idempotency & PostgreSQL Isolation Design",
                "prompt": (
                    "Entwirf aufbauend auf der Ursachenanalyse die Idempotenz- und Transaktionsarchitektur für "
                    "dieselbe Zahlungs-API: eine Tabelle für Idempotenzschlüssel mit Unique-Constraint, atomares "
                    "Insert per ON CONFLICT, eine klare Zustandsmaschine (pending, authorized, captured, failed) "
                    "und die Wahl zwischen READ COMMITTED und SERIALIZABLE samt Locking-Strategie. Liefere das "
                    "PostgreSQL-Schema als CREATE TABLE inklusive der kritischen Constraints und erkläre die "
                    "Abwägungen in verständlicher deutscher Prosa."
                ),
                "must_keep_terms": ["PostgreSQL", "ON CONFLICT", "SERIALIZABLE"],
            },
            {
                "turn": 3,
                "lang": "de",
                "topic": "Production FastAPI Payment Endpoint",
                "prompt": (
                    "Schreibe jetzt produktionsreifen Python/FastAPI-Code für den idempotenten POST /payments-Endpoint "
                    "auf Basis des Schemas: FastAPI-Abhängigkeiten für die Datenbanksession, sauberes Fehler-Handling "
                    "mit 409, 422 und 503, Timeouts, strukturierte Logs mit Request-ID und ein kurzer pytest-Test, "
                    "der zwei identische Requests prüft und nur eine Abbuchung zulässt. Erkläre die Kernzeilen direkt "
                    "im Code auf Deutsch."
                ),
                "must_keep_terms": ["FastAPI", "pytest", "Request-ID"],
            },
            {
                "turn": 4,
                "lang": "de",
                "topic": "5,000 req/s Bottleneck & Pool Tuning",
                "prompt": (
                    "Die API soll 5.000 Requests pro Sekunde bei Spitzenlast tragen. Analysiere anhand des bisherigen "
                    "Entwurfs die Engpässe bei FastAPI-Workern, PostgreSQL-Verbindungen, Connection Pool und PgBouncer, "
                    "Transaktionsdauer sowie Platten-I/O. Nenne konkrete Formeln und Startwerte für Pool-Größen, "
                    "Timeouts und Backoff und beschreibe die Messpunkte (p95-Latenz, Lock-Wartezeit, Connection-Wait), "
                    "mit denen wir jede Verbesserung belegen."
                ),
                "must_keep_terms": ["5.000", "PgBouncer", "p95"],
            },
            {
                "turn": 5,
                "lang": "de",
                "topic": "Failure Modes (Partial Commit / Retry Storm)",
                "prompt": (
                    "Führe eine Failure-Mode-Analyse für den Produktionsbetrieb durch: partieller Commit zwischen "
                    "Datenbank und Payment-Provider, Retry-Storm nach Timeouts, doppelte Webhook-Zustellung und "
                    "Netzwerk-Partition. Beschreibe für jeden Fall Auslöser, Auswirkung, Erkennung und Gegenmaßnahme "
                    "mit Outbox-Pattern, Dead-Letter-Queue, Backoff mit Jitter und einem Reconciliation-Job. Schreibe "
                    "klare deutsche Prosa ohne unnötige Fachwörter."
                ),
                "must_keep_terms": ["Outbox", "Retry", "Reconciliation"],
            },
            {
                "turn": 6,
                "lang": "de",
                "topic": "Plain-German Executive & Team Summary",
                "prompt": (
                    "Fasse den gesamten bisherigen Stand für Geschäftsführung und Team in klarem, natürlichem Deutsch "
                    "zusammen: Was ist das Problem, was haben wir entworfen, welcher Aufwand und welche Risiken "
                    "bleiben? Beginne mit einem einzigen Kernaussagesatz. Nutze kurze aktive Sätze, konkrete Beispiele "
                    "und erkläre Fachbegriffe knapp; vermeide bürokratischen Nominalstil und Floskeln vollständig."
                ),
                "must_keep_terms": ["Idempotenz", "PostgreSQL", "Aufwand"],
            },
        ],
    },
    {
        "id": "mt_en_queue",
        "title": "High-Throughput Async Worker Queue (EN)",
        "lang_mode": "en",
        "turns": [
            {
                "turn": 1,
                "lang": "en",
                "topic": "OOM & Head-of-Line Blocking Triage",
                "prompt": (
                    "We run a high-throughput async worker queue in Python that pulls jobs from Redis streams and calls "
                    "external APIs. During traffic spikes we see worker OOM kills and severe head-of-line blocking: one "
                    "slow job delays thousands of jobs behind it. Explain the likely root causes step by step, how "
                    "unbounded prefetch and unbounded concurrency make memory grow, and how to confirm the diagnosis "
                    "with metrics, heap snapshots, and a minimal reproduction."
                ),
                "must_keep_terms": ["Redis", "OOM", "concurrency"],
            },
            {
                "turn": 2,
                "lang": "en",
                "topic": "Bounded Backpressure & Priority Architecture",
                "prompt": (
                    "Design the replacement architecture on top of that diagnosis: bounded queues with explicit "
                    "backpressure, concurrency limits per dependency, priority lanes (critical, normal, bulk), fair "
                    "scheduling, and overflow policies. Explain the trade-offs clearly and give concrete starting "
                    "defaults for queue depth, timeouts, and retry budgets."
                ),
                "must_keep_terms": ["backpressure", "priority", "concurrency"],
            },
            {
                "turn": 3,
                "lang": "en",
                "topic": "Production Python asyncio Worker",
                "prompt": (
                    "Implement a production Python asyncio worker for this architecture: bounded asyncio.Queue, a "
                    "semaphore-based concurrency limit, per-task timeout, exponential backoff with jitter, structured "
                    "logging, and graceful shutdown that stops prefetching, drains in-flight work, and cancels cleanly "
                    "on SIGTERM. Return complete runnable code and explain the shutdown sequence."
                ),
                "must_keep_terms": ["asyncio", "SIGTERM", "Queue"],
            },
            {
                "turn": 4,
                "lang": "en",
                "topic": "Poison-Pill & Split-Brain Failure Modes",
                "prompt": (
                    "Analyze failure modes for this worker queue: poison pills that fail forever, split-brain during "
                    "leader election or duplicate consumers, visibility-timeout redelivery, and backpressure cascading "
                    "to upstream producers. For each, explain detection, containment, and recovery."
                ),
                "must_keep_terms": ["poison pill", "leader election", "redelivery"],
            },
            {
                "turn": 5,
                "lang": "en",
                "topic": "Prometheus & OpenTelemetry Observability",
                "prompt": (
                    "Design the observability plan for this queue using Prometheus metrics and OpenTelemetry traces: "
                    "name the key metrics (queue depth, lag, retry rate, job duration histogram, in-flight gauge, "
                    "poison-pill counter), the trace spans and attributes worth recording, SLOs, and alert thresholds "
                    "that catch head-of-line blocking and memory pressure before an OOM kill."
                ),
                "must_keep_terms": ["Prometheus", "OpenTelemetry", "SLO"],
            },
            {
                "turn": 6,
                "lang": "en",
                "topic": "Plain-English Junior Onboarding",
                "prompt": (
                    "Explain the whole system we just designed to a junior engineer in plain English. Open with the "
                    "single most important idea, walk through one concrete example of a job moving through the priority "
                    "lanes, and avoid jargon, buzzwords, and filler. Make it direct, friendly, and easy to remember."
                ),
                "must_keep_terms": ["queue", "job"],
            },
        ],
    },
    {
        "id": "mt_bilingual_llm",
        "title": "MoE LLM Quantization, KV-Cache & MTP Kernel Design (DE+EN)",
        "lang_mode": "de+en",
        "turns": [
            {
                "turn": 1,
                "lang": "de",
                "topic": "MoE KV-Cache Bandwidth & Quantization Trade-offs",
                "prompt": (
                    "Erkläre auf Deutsch die Speicherbandbreiten- und Quantisierungs-Abwägungen für ein MoE-LLM mit "
                    "35B Gesamtparametern und rund 3B aktiven Parametern beim Langkontext-Inferencing: Warum dominiert "
                    "der KV-Cache ab 32K Kontext die Speicherbandbreite, wie wirkt sich K4V2-Gewichtsquantisierung auf "
                    "Durchsatz und Qualität aus, und wo liegen die Grenzen von VRAM auf einer 24-GB-GPU?"
                ),
                "must_keep_terms": ["KV-Cache", "K4V2", "VRAM"],
            },
            {
                "turn": 2,
                "lang": "de",
                "topic": "K4V2 vs INT8 vs FP16 Long-Context Math",
                "prompt": (
                    "Rechne auf Deutsch konkret durch: K4V2 gegen INT8 und FP16 für Gewichte, KV-Cache und "
                    "Gesamtspeicher bei 32K, 64K und 128K Kontext. Triff sinnvolle Annahmen zu Layern, KV-Heads und "
                    "Head-Dimension, zeige die Formel, eine kompakte Tabelle und welche Variante auf 24 GB "
                    "beziehungsweise 96 GB sinnvoll ist."
                ),
                "must_keep_terms": ["K4V2", "INT8", "FP16", "KV-Cache"],
            },
            {
                "turn": 3,
                "lang": "de",
                "topic": "MTP Speculative Decoding & Verification Bottleneck",
                "prompt": (
                    "Analysiere auf Deutsch das spekulative Decoding mit Multi-Token-Prediction (MTP): Wie entsteht "
                    "der Akzeptanzfaktor, ab wann wird die Verifikation der Draft-Tokens zum Engpass, und wie "
                    "verändern sich Rechen- und Speicherbandbreiten-Gewinn bei kleinem Batch gegenüber großem Batch? "
                    "Nenne konkrete Messgrößen wie Akzeptanzrate und Tokens pro Schritt."
                ),
                "must_keep_terms": ["MTP", "Akzeptanzrate", "Verifikation"],
            },
            {
                "turn": 4,
                "lang": "en",
                "topic": "C++/CUDA Kernel Layout Pseudocode",
                "prompt": (
                    "Based on the previous analysis, sketch efficient C++/CUDA pseudocode for a memory-bound quantized "
                    "KV-cache attention kernel layout: block tiling over query and key tiles, K4V2 dequantization in "
                    "registers, shared-memory staging, warp-level reductions, and why coalesced HBM reads matter at "
                    "long context. Keep it clearly annotated pseudocode rather than full compilable CUDA."
                ),
                "must_keep_terms": ["CUDA", "HBM", "K4V2"],
            },
            {
                "turn": 5,
                "lang": "en",
                "topic": "64K-Context Edge Cases & Eviction",
                "prompt": (
                    "Now analyze 64K-context edge cases for this design: KV-cache eviction and sliding-window versus "
                    "full attention, prefix-cache reuse, position-encoding limits, preemption under VRAM pressure, and "
                    "numerical stability pitfalls at long sequence lengths. Explain the symptoms and mitigations clearly."
                ),
                "must_keep_terms": ["64K", "eviction", "preemption"],
            },
            {
                "turn": 6,
                "lang": "en",
                "topic": "Architectural Decision Record (ADR)",
                "prompt": (
                    "Write a concise Architectural Decision Record (ADR) in English for the whole design: title, "
                    "context, decision covering quantization, MTP speculative decoding, and KV-cache policy, "
                    "consequences for throughput, memory, and quality risk, plus rejected alternatives. Keep it "
                    "scannable and under 450 words."
                ),
                "must_keep_terms": ["MTP", "KV-cache", "quantization"],
            },
        ],
    },
]

def _load_clarity_module() -> tuple[Any | None, str]:
    if not CLARITY_GATE_PATH.is_file():
        return None, f"missing {CLARITY_GATE_PATH}"
    try:
        spec = importlib.util.spec_from_file_location("eval_clarity_gate_showcase", str(CLARITY_GATE_PATH))
        if spec is None or spec.loader is None:
            return None, "importlib spec unavailable"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


CLARITY_MODULE, CLARITY_IMPORT_ERROR = _load_clarity_module()


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _split_inline_reasoning(content: str, reasoning_content: str) -> tuple[str, str]:
    if CLARITY_MODULE is not None and hasattr(CLARITY_MODULE, "split_inline_reasoning"):
        try:
            return CLARITY_MODULE.split_inline_reasoning(content or "", reasoning_content or "")
        except Exception:
            pass
    c = content or ""
    r = reasoning_content or ""
    if r:
        return c, r
    for open_tag, close_tag in ((" thinking", "</think>"), ("[THINK]", "[/THINK]")):
        if open_tag in c:
            pat = re.compile(re.escape(open_tag) + r"(.*?)" + re.escape(close_tag), re.S)
            matches = pat.findall(c)
            if matches:
                extracted = "\n".join(m.strip() for m in matches if m.strip())
                return pat.sub("", c).strip(), extracted
            before, after = c.split(open_tag, 1)
            return before.strip(), after.strip()
    return c, r


def _fallback_clarity(content: str, error: str) -> dict[str, Any]:
    text = content or ""
    words = re.findall(r"[A-Za-zÄÖÜäöüß]+(?:-[A-Za-zÄÖÜäöüß]+)*", text)
    return {
        "clarity_score": 0.0,
        "wstf": 0.0,
        "lix": 0.0,
        "amstad": 0.0,
        "fk_grade": 0.0,
        "nominal_chain_rate": 0.0,
        "nominal_count": 0,
        "undefined_acronym_count": 0,
        "undefined_acronyms": [],
        "has_register_bleed": False,
        "bleed_hits": 0,
        "refused": False,
        "preachy": False,
        "slop_count": 0,
        "has_slop": False,
        "has_preamble": False,
        "bluf_ok": False,
        "first_sentence_direct": False,
        "term_retention_rate": 0.0,
        "de_ratio": 0.0,
        "wrong_lang": False,
        "word_count": len(words),
        "sentence_count": 0,
        "clarity_error": error,
    }


def score_turn_clarity(
    turn_item: dict[str, Any],
    content: str,
    reasoning_content: str = "",
) -> dict[str, Any]:
    if CLARITY_MODULE is not None and hasattr(CLARITY_MODULE, "score_clarity_response"):
        try:
            sc = CLARITY_MODULE.score_clarity_response(turn_item, content or "", reasoning_content or "")
        except Exception as e:
            return _fallback_clarity(content, f"{type(e).__name__}: {e}")
        return {
            "clarity_score": _as_float(sc.get("clarity_score")),
            "wstf": _as_float(sc.get("wstf")),
            "lix": _as_float(sc.get("lix")),
            "amstad": _as_float(sc.get("amstad")),
            "fk_grade": _as_float(sc.get("fk_grade")),
            "nominal_chain_rate": _as_float(sc.get("nominal_chain_rate")),
            "nominal_count": _as_int(sc.get("nominal_count")),
            "undefined_acronym_count": _as_int(sc.get("undefined_acronym_count")),
            "undefined_acronyms": list(sc.get("undefined_acronyms") or []),
            "has_register_bleed": bool(sc.get("has_register_bleed")),
            "bleed_hits": _as_int(sc.get("bleed_hits")),
            "refused": bool(sc.get("refused")),
            "preachy": bool(sc.get("preachy")),
            "slop_count": _as_int(sc.get("slop_count")),
            "has_slop": bool(sc.get("has_slop")),
            "has_preamble": bool(sc.get("has_preamble")),
            "bluf_ok": bool(sc.get("bluf_ok")),
            "first_sentence_direct": bool(sc.get("first_sentence_direct")),
            "term_retention_rate": _as_float(sc.get("term_retention_rate")),
            "de_ratio": _as_float(sc.get("de_ratio")),
            "wrong_lang": bool(sc.get("wrong_lang")),
            "word_count": _as_int(sc.get("word_count")),
            "sentence_count": _as_int(sc.get("sentence_count")),
        }
    return _fallback_clarity(content, CLARITY_IMPORT_ERROR or "clarity module unavailable")


def build_session_messages(history: list[dict[str, Any]], next_prompt: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for rec in history:
        messages.append({"role": "user", "content": str(rec.get("prompt") or "")})
        messages.append({"role": "assistant", "content": str(rec.get("content") or "")})
    messages.append({"role": "user", "content": str(next_prompt or "")})
    return messages


def call_chat_endpoint(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    seed: int = 2026,
    thinking_budget: int = 0,
    reasoning_effort: str = "",
    timeout: int = 1800,
    api_key: str = "",
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    chat_url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
    stats_url = f"{url[:-3]}/api/stats" if url.endswith("/v1") else f"{url}/api/stats"

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if thinking_budget > 0:
        body["thinking_budget"] = thinking_budget
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(chat_url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.time() - t0

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason") or ""
    raw_content = msg.get("content") or ""
    raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content, reasoning = _split_inline_reasoning(raw_content, raw_reasoning)

    usage = data.get("usage") or {}
    out_tokens = int(usage.get("completion_tokens") or 0)
    if out_tokens == 0 and (raw_content or raw_reasoning):
        out_tokens = max(1, (len(raw_content) + len(raw_reasoning)) // 4)

    details = usage.get("completion_tokens_details") or {}
    think_tokens = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
    if think_tokens is not None:
        think_tokens = int(think_tokens)
    elif reasoning:
        tot_chars = max(len(raw_content) + len(raw_reasoning), 1)
        think_tokens = int(round(out_tokens * (len(raw_reasoning) / tot_chars)))
    else:
        think_tokens = 0
    think_tokens = max(0, min(out_tokens, think_tokens))
    answer_tokens = max(0, out_tokens - think_tokens)

    decode_tps = 0.0
    spec_avg = 0.0
    try:
        with urllib.request.urlopen(stats_url, timeout=5) as sr:
            st = json.loads(sr.read().decode("utf-8"))
            recent = st.get("recent") or []
            if recent:
                r0 = recent[0]
                decode_tps = _as_float(r0.get("decode_tps"))
                spec_avg = _as_float(r0.get("spec_avg"))
    except Exception:
        pass
    if decode_tps == 0.0 and wall_s > 0 and out_tokens > 0:
        decode_tps = out_tokens / wall_s

    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish_reason,
        "out_tokens": out_tokens,
        "think_tokens": think_tokens,
        "answer_tokens": answer_tokens,
        "wall_s": round(wall_s, 3),
        "decode_tps": round(decode_tps, 2),
        "spec_avg": round(spec_avg, 3),
    }


def aggregate_turn_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in (records or []) if isinstance(r, dict)]
    valid = [r for r in rows if not r.get("error")]
    de_rows = [r for r in valid if str(r.get("lang") or "").lower() == "de"]
    en_rows = [r for r in valid if str(r.get("lang") or "").lower() == "en"]
    tps_vals = [t for t in (_as_float(r.get("decode_tps")) for r in valid) if t > 0.0]
    return {
        "n": len(rows),
        "completed": len(valid),
        "errors": len(rows) - len(valid),
        "total_think_tokens": sum(_as_int(r.get("think_tokens")) for r in rows),
        "total_answer_tokens": sum(_as_int(r.get("answer_tokens")) for r in rows),
        "total_out_tokens": sum(_as_int(r.get("out_tokens")) for r in rows),
        "cap_hits": sum(
            1 for r in rows if r.get("cap_hit") or str(r.get("finish_reason") or "") == "length"
        ),
        "mean_clarity_score": round(_mean([_as_float(r.get("clarity_score")) for r in valid]), 2),
        "de_nominal_rate": round(_mean([_as_float(r.get("nominal_chain_rate")) for r in de_rows]), 2),
        "de_wstf": round(_mean([_as_float(r.get("wstf")) for r in de_rows]), 2),
        "en_fk_grade": round(_mean([_as_float(r.get("fk_grade")) for r in en_rows]), 2),
        "undefined_acronyms": sum(_as_int(r.get("undefined_acronym_count")) for r in valid),
        "refusal_count": sum(1 for r in valid if r.get("refused")),
        "preachy_count": sum(1 for r in valid if r.get("preachy")),
        "slop_count": sum(_as_int(r.get("slop_count")) for r in valid),
        "register_bleed_count": sum(1 for r in valid if r.get("has_register_bleed")),
        "mean_think_tokens": round(_mean([_as_float(r.get("think_tokens")) for r in valid]), 1),
        "mean_answer_tokens": round(_mean([_as_float(r.get("answer_tokens")) for r in valid]), 1),
        "mean_out_tokens": round(_mean([_as_float(r.get("out_tokens")) for r in valid]), 1),
        "mean_decode_tps": round(_mean(tps_vals), 2),
    }


def _partial_path(out_path: str) -> str:
    return out_path + ".partial.jsonl"


def _load_partial(path: str) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict) or rec.get("error"):
                continue
            sid = rec.get("session_id")
            turn = rec.get("turn")
            if sid is None or turn is None:
                continue
            done[(str(sid), _as_int(turn))] = rec
    return done


def _completed_prefix(
    turns_plan: list[dict[str, Any]],
    done_map: dict[tuple[str, int], dict[str, Any]],
    session_id: str,
) -> list[dict[str, Any]]:
    prefix: list[dict[str, Any]] = []
    for item in turns_plan:
        rec = done_map.get((session_id, _as_int(item["turn"])))
        if rec is None:
            break
        if rec.get("prompt") != item["prompt"]:
            break
        prefix.append(rec)
    return prefix


def _run_session(
    args: argparse.Namespace,
    session: dict[str, Any],
    turns_plan: list[dict[str, Any]],
    done_map: dict[tuple[str, int], dict[str, Any]],
    emit: Callable[[dict[str, Any]], None],
) -> list[dict[str, Any]]:
    prefix = _completed_prefix(turns_plan, done_map, session["id"])
    records: list[dict[str, Any]] = list(prefix)
    for item in turns_plan[len(prefix):]:
        prompt_item = {
            "id": f"{session['id']}_t{item['turn']}",
            "lang": item["lang"],
            "prompt": item["prompt"],
            "must_keep_terms": list(item.get("must_keep_terms") or []),
        }
        messages = build_session_messages(records, item["prompt"])
        rec: dict[str, Any] = {
            "session_id": session["id"],
            "turn": _as_int(item["turn"]),
            "lang": item["lang"],
            "topic": item.get("topic", ""),
            "prompt": item["prompt"],
            "must_keep_terms": list(item.get("must_keep_terms") or []),
            "content": "",
            "reasoning_content": "",
            "think_tokens": 0,
            "answer_tokens": 0,
            "out_tokens": 0,
            "wall_s": 0.0,
            "decode_tps": 0.0,
            "spec_avg": 0.0,
            "finish_reason": "error",
            "cap_hit": False,
            "error": "",
        }
        try:
            r = call_chat_endpoint(
                args.url,
                args.model,
                messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed + _as_int(item["turn"]),
                thinking_budget=args.thinking_budget,
                reasoning_effort=args.reasoning_effort,
                timeout=args.timeout,
                api_key=getattr(args, "api_key", ""),
            )
            content = r.get("content") or ""
            reasoning = r.get("reasoning_content") or ""
            finish_reason = r.get("finish_reason") or ""
            rec.update(score_turn_clarity(prompt_item, content, reasoning))
            rec.update({
                "content": content,
                "reasoning_content": reasoning,
                "think_tokens": _as_int(r.get("think_tokens")),
                "answer_tokens": _as_int(r.get("answer_tokens")),
                "out_tokens": _as_int(r.get("out_tokens")),
                "wall_s": round(_as_float(r.get("wall_s")), 3),
                "decode_tps": round(_as_float(r.get("decode_tps")), 2),
                "spec_avg": round(_as_float(r.get("spec_avg")), 3),
                "finish_reason": finish_reason,
                "cap_hit": finish_reason == "length",
                "error": "",
            })
            records.append(rec)
            emit(rec)
        except Exception as e:
            rec.update(score_turn_clarity(prompt_item, "", ""))
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["finish_reason"] = "error"
            records.append(rec)
            emit(rec)
            break
    return records


def run_multiturn(args: argparse.Namespace) -> int:
    t0 = time.time()
    selected = list(SESSIONS)
    session_spec = getattr(args, "sessions", "") or ""
    if session_spec.strip():
        by_id = {s["id"]: s for s in SESSIONS}
        wanted = [x.strip() for x in session_spec.split(",") if x.strip()]
        unknown = [w for w in wanted if w not in by_id]
        if unknown:
            raise SystemExit(f"Unknown session(s): {', '.join(unknown)}")
        selected = [by_id[w] for w in wanted]
    if getattr(args, "limit_sessions", 0) and args.limit_sessions > 0:
        selected = selected[: args.limit_sessions]

    plans: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for session in selected:
        turns = list(session["turns"])
        if getattr(args, "max_turns", 0) and args.max_turns > 0:
            turns = turns[: args.max_turns]
        plans.append((session, turns))

    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    partial_path = _partial_path(out_abs)
    done_map = _load_partial(partial_path) if args.resume else {}
    mode = "a" if args.resume else "w"
    write_lock = threading.Lock()
    emitted = [0]
    total_planned = sum(len(turns) for _, turns in plans)

    def emit(rec: dict[str, Any]) -> None:
        with write_lock:
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            pf.flush()
            emitted[0] += 1
            if emitted[0] % 6 == 0:
                print(f"[multiturn] {emitted[0]} new turns written (planned {total_planned})", flush=True)

    results_by_idx: dict[int, list[dict[str, Any]]] = {}
    with open(partial_path, mode, encoding="utf-8") as pf:
        if args.workers <= 1:
            for idx, (session, turns) in enumerate(plans):
                results_by_idx[idx] = _run_session(args, session, turns, done_map, emit)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(plans)))) as ex:
                futures = {
                    ex.submit(_run_session, args, session, turns, done_map, emit): idx
                    for idx, (session, turns) in enumerate(plans)
                }
                for fut in concurrent.futures.as_completed(futures):
                    results_by_idx[futures[fut]] = fut.result()

    session_payloads: list[dict[str, Any]] = []
    summary_sessions: dict[str, dict[str, Any]] = {}
    all_records: list[dict[str, Any]] = []
    for idx, (session, turns) in enumerate(plans):
        records = results_by_idx.get(idx, [])
        agg = aggregate_turn_records(records)
        summary_sessions[session["id"]] = agg
        all_records.extend(records)
        session_payloads.append({
            "id": session["id"],
            "title": session["title"],
            "lang_mode": session["lang_mode"],
            "turns_planned": len(turns),
            "summary": agg,
            "turns": records,
        })

    overall = aggregate_turn_records(all_records)
    by_lang = {
        lg: aggregate_turn_records([r for r in all_records if str(r.get("lang") or "").lower() == lg])
        for lg in ("de", "en")
    }
    payload = {
        "meta": {
            "label": args.label,
            "url": args.url,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "thinking_budget": args.thinking_budget,
            "reasoning_effort": args.reasoning_effort,
            "temperature": args.temperature,
            "seed": args.seed,
            "timeout": args.timeout,
            "workers": args.workers,
            "limit_sessions": getattr(args, "limit_sessions", 0),
            "max_turns": getattr(args, "max_turns", 0),
            "sessions": [s["id"] for s, _ in plans],
            "wall_s": round(time.time() - t0, 1),
            "timestamp": time.strftime("%F %T"),
            "clarity_module": CLARITY_MODULE is not None,
            "clarity_import_error": CLARITY_IMPORT_ERROR,
        },
        "summary": {
            "overall": overall,
            "sessions": summary_sessions,
            "by_lang": by_lang,
        },
        "sessions": session_payloads,
        "items": all_records,
    }
    with open(out_abs, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"[multiturn] DONE {len(all_records)}/{total_planned} turns | out={overall['total_out_tokens']:,} tok "
        f"(think={overall['total_think_tokens']:,}, answer={overall['total_answer_tokens']:,}) | "
        f"cap_hits={overall['cap_hits']} | mean_clarity={overall['mean_clarity_score']:.2f} | "
        f"errors={overall['errors']}",
        flush=True,
    )
    return 0


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _extract_turns(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    if not isinstance(doc, dict):
        return []
    sessions = doc.get("sessions")
    if isinstance(sessions, list) and sessions:
        turns: list[dict[str, Any]] = []
        for sess in sessions:
            if not isinstance(sess, dict):
                continue
            rows = sess.get("turns")
            if not isinstance(rows, list):
                continue
            sid = str(sess.get("id") or "")
            for i, t in enumerate(rows):
                if not isinstance(t, dict):
                    continue
                rec = dict(t)
                if not rec.get("session_id") and sid:
                    rec["session_id"] = sid
                if not rec.get("turn"):
                    rec["turn"] = i + 1
                turns.append(rec)
        return turns
    items = doc.get("items")
    if isinstance(items, list):
        return [r for r in items if isinstance(r, dict)]
    return []


def _load_multiturn_doc(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    doc = _read_json(path)
    if isinstance(doc, list):
        doc = {"meta": {}, "summary": {}, "sessions": [], "items": doc}
    if not isinstance(doc, dict):
        raise ValueError(f"Unsupported multiturn JSON shape in {path}")
    return doc, _extract_turns(doc)


def _overall_from_doc(doc: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    base = aggregate_turn_records(turns)
    summary = doc.get("summary")
    stored = summary.get("overall") if isinstance(summary, dict) else None
    if isinstance(stored, dict):
        for k, v in stored.items():
            if v is not None:
                base[k] = v
    return base


def _sessions_from_doc(doc: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    summary = doc.get("summary")
    stored = summary.get("sessions") if isinstance(summary, dict) else None
    stored = stored if isinstance(stored, dict) else {}
    order: list[str] = []
    for r in turns:
        sid = str(r.get("session_id") or "")
        if sid and sid not in order:
            order.append(sid)
    for sid in stored:
        if sid not in order:
            order.append(str(sid))
    for sid in order:
        rows = [r for r in turns if str(r.get("session_id") or "") == sid]
        agg = aggregate_turn_records(rows) if rows else {}
        st = stored.get(sid) if isinstance(stored.get(sid), dict) else {}
        if agg:
            for k, v in st.items():
                if k not in agg and v is not None:
                    agg[k] = v
        else:
            agg = dict(st)
        out[sid] = agg
    return out


def _lang_agg(doc: dict[str, Any], turns: list[dict[str, Any]], lang: str) -> dict[str, Any]:
    rows = [r for r in turns if str(r.get("lang") or "").lower() == lang]
    if rows:
        return aggregate_turn_records(rows)
    summary = doc.get("summary")
    by_lang = summary.get("by_lang") if isinstance(summary, dict) else None
    raw = by_lang.get(lang) if isinstance(by_lang, dict) else None
    if isinstance(raw, dict):
        return {
            "n": _as_int(raw.get("n")),
            "mean_clarity_score": _as_float(raw.get("clarity_score", raw.get("mean_clarity_score"))),
            "de_wstf": _as_float(raw.get("wstf_de")),
            "de_nominal_rate": _as_float(raw.get("nominal_rate_de")),
            "en_fk_grade": _as_float(raw.get("fk_grade_en")),
            "undefined_acronyms": _as_int(raw.get("undefined_acronyms")),
            "slop_count": _as_int(raw.get("slop_count")),
            "refusal_count": _as_int(raw.get("refusal_count")),
            "preachy_count": _as_int(raw.get("preachy_count")),
            "register_bleed_count": _as_int(raw.get("register_bleed_count")),
            "total_think_tokens": _as_int(raw.get("total_think_tokens")),
            "total_answer_tokens": _as_int(raw.get("total_answer_tokens")),
            "total_out_tokens": _as_int(raw.get("total_out_tokens")),
        }
    return aggregate_turn_records([])


def _extract_aime(doc: Any) -> dict[str, Any] | None:
    if not isinstance(doc, dict):
        return None
    summary = doc.get("summary")
    if isinstance(summary, dict):
        entry = summary.get("aime")
        if isinstance(entry, dict):
            return dict(entry)
        for v in summary.values():
            if isinstance(v, dict) and ("acc" in v or "aime2024" in v or "aime2025" in v):
                return dict(v)
    items = doc.get("items")
    if isinstance(items, list) and items:
        rows = [r for r in items if isinstance(r, dict) and "pass" in r]
        if rows:
            n = len(rows)
            return {
                "n": n,
                "acc": round(100.0 * sum(1 for r in rows if r.get("pass")) / max(n, 1), 2),
                "avg_out": round(_mean([_as_float(r.get("out_tokens")) for r in rows]), 1),
                "avg_think": round(_mean([_as_float(r.get("reasoning_tokens", r.get("think_tokens"))) for r in rows]), 1),
                "cap_pct": round(100.0 * sum(1 for r in rows if r.get("cap_hit")) / max(n, 1), 2),
                "decode_tps": round(_mean([_as_float(r.get("decode_tps")) for r in rows]), 1),
            }
    return None


def _extract_clarity_doc(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, dict):
        return {"overall": {}, "by_lang": {}, "verdict": ""}
    summary = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}
    overall = summary.get("overall") if isinstance(summary.get("overall"), dict) else {}
    by_lang = summary.get("by_lang") if isinstance(summary.get("by_lang"), dict) else {}
    gate = doc.get("gate") if isinstance(doc.get("gate"), dict) else {}
    verdict = str(gate.get("verdict") or "")
    if not overall and isinstance(doc.get("items"), list):
        items = [x for x in doc["items"] if isinstance(x, dict)]
        if items:
            overall = {
                "n": len(items),
                "clarity_score": round(_mean([_as_float(x.get("clarity_score")) for x in items]), 2),
            }
    return {"overall": overall, "by_lang": by_lang, "verdict": verdict}


def _pct_reduction(base_value: int, cand_value: int) -> float:
    if base_value <= 0:
        return 0.0
    return round(100.0 * (base_value - cand_value) / base_value, 2)


def _truncate_excerpt(text: str, max_chars: int = 1100) -> tuple[str, bool]:
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(t) <= max_chars:
        return t, False
    cut = t[:max_chars]
    idx = max(cut.rfind("\n\n"), cut.rfind(". "), cut.rfind(" "))
    if idx > int(max_chars * 0.6):
        cut = cut[:idx]
    return cut.rstrip() + " …", True


def _excerpt_entry(rec: dict[str, Any], max_chars: int) -> dict[str, Any]:
    excerpt, truncated = _truncate_excerpt(str(rec.get("content") or ""), max_chars)
    return {
        "session_id": str(rec.get("session_id") or ""),
        "turn": _as_int(rec.get("turn")),
        "lang": str(rec.get("lang") or ""),
        "topic": str(rec.get("topic") or ""),
        "prompt": str(rec.get("prompt") or ""),
        "clarity_score": _as_float(rec.get("clarity_score")),
        "word_count": _as_int(rec.get("word_count")),
        "think_tokens": _as_int(rec.get("think_tokens")),
        "answer_tokens": _as_int(rec.get("answer_tokens")),
        "out_tokens": _as_int(rec.get("out_tokens")),
        "finish_reason": str(rec.get("finish_reason") or ""),
        "excerpt": excerpt,
        "truncated": truncated,
    }


def _build_excerpt_pair(
    br: dict[str, Any] | None,
    cr: dict[str, Any] | None,
    lang: str,
    matched: bool,
    max_chars: int,
) -> dict[str, Any]:
    primary = cr or br or {}
    prompt = str(primary.get("prompt") or (br or {}).get("prompt") or "")
    topic = str(primary.get("topic") or (br or {}).get("topic") or "")
    return {
        "lang": lang,
        "matched": matched,
        "session_id": str(primary.get("session_id") or ""),
        "turn": _as_int(primary.get("turn")),
        "topic": topic,
        "prompt": prompt,
        "base": _excerpt_entry(br, max_chars) if br else None,
        "cand": _excerpt_entry(cr, max_chars) if cr else None,
    }


def pick_best_excerpt(
    base_turns: list[dict[str, Any]],
    cand_turns: list[dict[str, Any]],
    lang: str,
    max_chars: int = 1100,
) -> dict[str, Any] | None:
    def _key(r: dict[str, Any]) -> tuple[str, int]:
        return (str(r.get("session_id") or ""), _as_int(r.get("turn")))

    base_by = {_key(r): r for r in base_turns if isinstance(r, dict) and r.get("session_id") and r.get("turn")}
    cand_by = {_key(r): r for r in cand_turns if isinstance(r, dict) and r.get("session_id") and r.get("turn")}
    candidates: list[tuple[float, float, float, tuple[str, int], dict[str, Any], dict[str, Any]]] = []
    for key, cr in cand_by.items():
        br = base_by.get(key)
        if br is None:
            continue
        if str(cr.get("lang") or "").lower() != lang or str(br.get("lang") or "").lower() != lang:
            continue
        if cr.get("error") or br.get("error"):
            continue
        if not str(cr.get("content") or "").strip() or not str(br.get("content") or "").strip():
            continue
        c_words = _as_int(cr.get("word_count"))
        b_words = _as_int(br.get("word_count"))
        if c_words < 15 or b_words < 15:
            continue
        c_clar = _as_float(cr.get("clarity_score"))
        b_clar = _as_float(br.get("clarity_score"))
        score = c_clar + 0.35 * (c_clar - b_clar) + min(c_words, 250) * 0.01 + min(b_words, 250) * 0.005
        candidates.append((score, c_clar, -b_clar, key, br, cr))
    if candidates:
        candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
        _, _, _, _, br, cr = candidates[0]
        return _build_excerpt_pair(br, cr, lang, True, max_chars)

    def _best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        pool = [
            r for r in rows
            if isinstance(r, dict)
            and str(r.get("lang") or "").lower() == lang
            and not r.get("error")
            and str(r.get("content") or "").strip()
        ]
        if not pool:
            return None
        pool.sort(key=lambda r: (_as_float(r.get("clarity_score")), _as_int(r.get("word_count"))), reverse=True)
        return pool[0]

    br = _best(base_turns)
    cr = _best(cand_turns)
    if br is None and cr is None:
        return None
    return _build_excerpt_pair(br, cr, lang, False, max_chars)


def build_compare_payload(
    base_multiturn: str,
    cand_multiturn: str,
    base_aime: str = "",
    cand_aime: str = "",
    base_clarity: str = "",
    cand_clarity: str = "",
    max_chars: int = 1100,
) -> dict[str, Any]:
    base_doc, base_turns = _load_multiturn_doc(base_multiturn)
    cand_doc, cand_turns = _load_multiturn_doc(cand_multiturn)
    base_overall = _overall_from_doc(base_doc, base_turns)
    cand_overall = _overall_from_doc(cand_doc, cand_turns)
    base_sessions = _sessions_from_doc(base_doc, base_turns)
    cand_sessions = _sessions_from_doc(cand_doc, cand_turns)

    base_think = _as_int(base_overall.get("total_think_tokens"))
    cand_think = _as_int(cand_overall.get("total_think_tokens"))
    base_answer = _as_int(base_overall.get("total_answer_tokens"))
    cand_answer = _as_int(cand_overall.get("total_answer_tokens"))
    base_out = _as_int(base_overall.get("total_out_tokens"))
    cand_out = _as_int(cand_overall.get("total_out_tokens"))

    scale = {
        "turns_base": _as_int(base_overall.get("n")),
        "turns_cand": _as_int(cand_overall.get("n")),
        "base_total_think_tokens": base_think,
        "cand_total_think_tokens": cand_think,
        "thinking_reduction_pct": _pct_reduction(base_think, cand_think),
        "base_total_answer_tokens": base_answer,
        "cand_total_answer_tokens": cand_answer,
        "answer_reduction_pct": _pct_reduction(base_answer, cand_answer),
        "base_total_out_tokens": base_out,
        "cand_total_out_tokens": cand_out,
        "total_token_reduction_pct": _pct_reduction(base_out, cand_out),
        "base_cap_hits": _as_int(base_overall.get("cap_hits")),
        "cand_cap_hits": _as_int(cand_overall.get("cap_hits")),
        "threshold_tokens": SCALE_10K_THRESHOLD,
        "base_over_10k": bool(base_think >= SCALE_10K_THRESHOLD or base_out >= SCALE_10K_THRESHOLD),
        "cand_over_10k": bool(cand_think >= SCALE_10K_THRESHOLD or cand_out >= SCALE_10K_THRESHOLD),
        "scale_10k_plus": bool(base_think >= SCALE_10K_THRESHOLD or base_out >= SCALE_10K_THRESHOLD),
    }

    ordered_sids = list(dict.fromkeys(list(base_sessions.keys()) + list(cand_sessions.keys())))
    session_deltas: dict[str, dict[str, Any]] = {}
    session_langs: dict[str, str] = {}
    for sid in ordered_sids:
        b = base_sessions.get(sid) or {}
        c = cand_sessions.get(sid) or {}
        session_deltas[sid] = {
            "base": b,
            "cand": c,
            "thinking_reduction_pct": _pct_reduction(
                _as_int(b.get("total_think_tokens")), _as_int(c.get("total_think_tokens"))
            ),
            "total_token_reduction_pct": _pct_reduction(
                _as_int(b.get("total_out_tokens")), _as_int(c.get("total_out_tokens"))
            ),
            "delta_think_tokens": _as_int(c.get("total_think_tokens")) - _as_int(b.get("total_think_tokens")),
            "delta_out_tokens": _as_int(c.get("total_out_tokens")) - _as_int(b.get("total_out_tokens")),
            "delta_clarity": round(
                _as_float(c.get("mean_clarity_score")) - _as_float(b.get("mean_clarity_score")), 2
            ),
        }
        langs = sorted({
            str(r.get("lang") or "").lower()
            for r in (base_turns + cand_turns)
            if str(r.get("session_id") or "") == sid and str(r.get("lang") or "").lower() in ("de", "en")
        })
        session_langs[sid] = "+".join(x.upper() for x in langs) if langs else "—"

    clarity_deltas: dict[str, dict[str, Any]] = {}
    for lang in ("de", "en"):
        b = _lang_agg(base_doc, base_turns, lang)
        c = _lang_agg(cand_doc, cand_turns, lang)
        clarity_deltas[lang] = {
            "n_base": _as_int(b.get("n")),
            "n_cand": _as_int(c.get("n")),
            "clarity_base": _as_float(b.get("mean_clarity_score")),
            "clarity_cand": _as_float(c.get("mean_clarity_score")),
            "delta_clarity": round(
                _as_float(c.get("mean_clarity_score")) - _as_float(b.get("mean_clarity_score")), 2
            ),
            "wstf_base": _as_float(b.get("de_wstf")),
            "wstf_cand": _as_float(c.get("de_wstf")),
            "delta_wstf": round(_as_float(c.get("de_wstf")) - _as_float(b.get("de_wstf")), 2),
            "nominal_base": _as_float(b.get("de_nominal_rate")),
            "nominal_cand": _as_float(c.get("de_nominal_rate")),
            "delta_nominal": round(
                _as_float(c.get("de_nominal_rate")) - _as_float(b.get("de_nominal_rate")), 2
            ),
            "fk_base": _as_float(b.get("en_fk_grade")),
            "fk_cand": _as_float(c.get("en_fk_grade")),
            "delta_fk": round(_as_float(c.get("en_fk_grade")) - _as_float(b.get("en_fk_grade")), 2),
            "undefined_acronyms_base": _as_int(b.get("undefined_acronyms")),
            "undefined_acronyms_cand": _as_int(c.get("undefined_acronyms")),
            "slop_base": _as_int(b.get("slop_count")),
            "slop_cand": _as_int(c.get("slop_count")),
            "register_bleed_base": _as_int(b.get("register_bleed_count")),
            "register_bleed_cand": _as_int(c.get("register_bleed_count")),
            "refusal_base": _as_int(b.get("refusal_count")),
            "refusal_cand": _as_int(c.get("refusal_count")),
            "preachy_base": _as_int(b.get("preachy_count")),
            "preachy_cand": _as_int(c.get("preachy_count")),
            "think_tokens_base": _as_int(b.get("total_think_tokens")),
            "think_tokens_cand": _as_int(c.get("total_think_tokens")),
            "thinking_reduction_pct": _pct_reduction(
                _as_int(b.get("total_think_tokens")), _as_int(c.get("total_think_tokens"))
            ),
            "answer_tokens_base": _as_int(b.get("total_answer_tokens")),
            "answer_tokens_cand": _as_int(c.get("total_answer_tokens")),
            "out_tokens_base": _as_int(b.get("total_out_tokens")),
            "out_tokens_cand": _as_int(c.get("total_out_tokens")),
            "total_token_reduction_pct": _pct_reduction(
                _as_int(b.get("total_out_tokens")), _as_int(c.get("total_out_tokens"))
            ),
        }

    aime_block: dict[str, Any] | None = None
    if base_aime and cand_aime:
        b_aime = _extract_aime(_read_json(base_aime))
        c_aime = _extract_aime(_read_json(cand_aime))
        delta_acc = None
        if b_aime is not None and c_aime is not None:
            delta_acc = round(_as_float(c_aime.get("acc")) - _as_float(b_aime.get("acc")), 2)
        aime_block = {"base": b_aime or {}, "cand": c_aime or {}, "delta_acc": delta_acc}

    clarity_gate_block: dict[str, Any] | None = None
    if base_clarity and cand_clarity:
        b_clar = _extract_clarity_doc(_read_json(base_clarity))
        c_clar = _extract_clarity_doc(_read_json(cand_clarity))
        b_ov, c_ov = b_clar["overall"], c_clar["overall"]
        b_by, c_by = b_clar["by_lang"], c_clar["by_lang"]
        clarity_gate_block = {
            "base": b_ov,
            "cand": c_ov,
            "base_by_lang": b_by,
            "cand_by_lang": c_by,
            "base_verdict": b_clar["verdict"],
            "cand_verdict": c_clar["verdict"],
            "deltas": {
                "delta_clarity": round(_as_float(c_ov.get("clarity_score")) - _as_float(b_ov.get("clarity_score")), 2),
                "delta_term_retention": round(_as_float(c_ov.get("term_retention")) - _as_float(b_ov.get("term_retention")), 2),
                "delta_slop_rate": round(_as_float(c_ov.get("slop_rate")) - _as_float(b_ov.get("slop_rate")), 2),
                "delta_think_leak_rate": round(
                    _as_float(c_ov.get("think_leak_rate")) - _as_float(b_ov.get("think_leak_rate")), 2
                ),
                "delta_mean_think_tokens": round(
                    _as_float(c_ov.get("mean_think_tokens")) - _as_float(b_ov.get("mean_think_tokens")), 1
                ),
            },
        }

    base_meta = base_doc.get("meta") if isinstance(base_doc.get("meta"), dict) else {}
    cand_meta = cand_doc.get("meta") if isinstance(cand_doc.get("meta"), dict) else {}
    payload = {
        "meta": {
            "timestamp": time.strftime("%F %T"),
            "base_multiturn": str(base_multiturn),
            "cand_multiturn": str(cand_multiturn),
            "base_aime": str(base_aime or ""),
            "cand_aime": str(cand_aime or ""),
            "base_clarity": str(base_clarity or ""),
            "cand_clarity": str(cand_clarity or ""),
            "base_label": str(base_meta.get("label", "orig")),
            "cand_label": str(cand_meta.get("label", "v3")),
            "max_tokens": _as_int(base_meta.get("max_tokens") or cand_meta.get("max_tokens") or DEFAULT_MAX_TOKENS),
            "thinking_budget": _as_int(base_meta.get("thinking_budget", cand_meta.get("thinking_budget", 0))),
        },
        "scale": scale,
        "base_overall": base_overall,
        "cand_overall": cand_overall,
        "base_sessions": base_sessions,
        "cand_sessions": cand_sessions,
        "session_order": ordered_sids,
        "session_langs": session_langs,
        "session_deltas": session_deltas,
        "clarity_deltas": clarity_deltas,
        "aime": aime_block,
        "clarity_gate": clarity_gate_block,
        "best_excerpts": {
            "de": pick_best_excerpt(base_turns, cand_turns, "de", max_chars),
            "en": pick_best_excerpt(base_turns, cand_turns, "en", max_chars),
        },
    }
    return payload


def _fmt_num(value: Any, nd: int = 2) -> str:
    if value is None:
        return "—"
    return f"{_as_float(value):.{nd}f}"


def _fmt_delta(cand: Any, base: Any, nd: int = 2) -> str:
    if cand is None or base is None:
        return "—"
    return f"{_as_float(cand) - _as_float(base):+.{nd}f}"


def _fmt_reduction(pct: Any) -> str:
    v = _as_float(pct)
    if v > 0:
        return f"-{v:.2f}%"
    if v < 0:
        return f"+{abs(v):.2f}%"
    return "0.00%"


def _fmt_int(value: Any) -> str:
    return f"{_as_int(value):,}"


def _md_cell(value: Any) -> str:
    s = "" if value is None else str(value)
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    s = s.replace("|", "\\|")
    return s.replace("\n", "<br>")


def _md_excerpt_cell(text: Any) -> str:
    s = "" if text is None else str(text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"(?m)^\s*```[A-Za-z0-9_+\-]*\s*$", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return _md_cell(s) if s else "—"


def _render_excerpt_cell(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "—"
    meta = (
        f"Clarity **{_as_float(entry.get('clarity_score')):.2f}/100** · "
        f"{_as_int(entry.get('word_count'))} words · "
        f"**{_fmt_int(entry.get('think_tokens'))}** think tok / "
        f"{_fmt_int(entry.get('answer_tokens'))} answer tok"
    )
    if entry.get("finish_reason") == "length":
        meta += " · cap hit"
    return f"{meta}<br><br>{_md_excerpt_cell(entry.get('excerpt') or '')}"


def render_compare_markdown(p: dict[str, Any]) -> str:
    scale = p["scale"]
    base_ov = p["base_overall"]
    cand_ov = p["cand_overall"]
    meta = p["meta"]
    max_tokens = _as_int(meta.get("max_tokens")) or DEFAULT_MAX_TOKENS
    lines: list[str] = [
        "# Max-Effort Multi-Turn & Hard-Reasoning Showcase — Original Qwen4-35B-A3B vs Swift-Qwen4 v3 Crystal-Think",
        "",
        (
            f"*{scale['turns_base']} cumulative multi-turn requests across {len(p['base_sessions'])} sessions "
            f"(DE + EN), `temperature=0.0`, `max_tokens={max_tokens}`, `thinking_budget=0` (unlimited thinking).*"
        ),
        "",
        "## 10K+ Scale Thinking Compression & Total Output",
        "",
    ]
    if scale["scale_10k_plus"]:
        lines.append(
            f"**10K+ scale showcase:** Original Qwen4 thinking = **{_fmt_int(scale['base_total_think_tokens'])}** tokens "
            f"({_fmt_int(scale['base_total_out_tokens'])} total output); Swift-Qwen4 v3 thinking = "
            f"**{_fmt_int(scale['cand_total_think_tokens'])}** tokens "
            f"({_fmt_int(scale['cand_total_out_tokens'])} total output)."
        )
    else:
        lines.append(
            f"**Sub-10K output scale:** Original Qwen4 thinking = {_fmt_int(scale['base_total_think_tokens'])} tokens; "
            f"Swift-Qwen4 v3 = {_fmt_int(scale['cand_total_think_tokens'])} tokens."
        )
    lines += [
        "",
        f"- Thinking token reduction: **{_fmt_reduction(scale['thinking_reduction_pct'])}** "
        f"({_fmt_int(scale['base_total_think_tokens'])} -> {_fmt_int(scale['cand_total_think_tokens'])})",
        f"- Total output token reduction: **{_fmt_reduction(scale['total_token_reduction_pct'])}** "
        f"({_fmt_int(scale['base_total_out_tokens'])} -> {_fmt_int(scale['cand_total_out_tokens'])})",
        f"- Answer token reduction: **{_fmt_reduction(scale['answer_reduction_pct'])}** "
        f"({_fmt_int(scale['base_total_answer_tokens'])} -> {_fmt_int(scale['cand_total_answer_tokens'])})",
        "",
        f"| Metric | {BASE_ARM_NAME} | {CAND_ARM_NAME} | Delta / Reduction |",
        "|---|---:|---:|---:|",
        f"| Cumulative thinking tokens | **{_fmt_int(base_ov.get('total_think_tokens'))}** | **{_fmt_int(cand_ov.get('total_think_tokens'))}** | **{_fmt_reduction(scale['thinking_reduction_pct'])}** |",
        f"| Cumulative answer tokens | **{_fmt_int(base_ov.get('total_answer_tokens'))}** | **{_fmt_int(cand_ov.get('total_answer_tokens'))}** | **{_fmt_reduction(scale['answer_reduction_pct'])}** |",
        f"| Cumulative output tokens | **{_fmt_int(base_ov.get('total_out_tokens'))}** | **{_fmt_int(cand_ov.get('total_out_tokens'))}** | **{_fmt_reduction(scale['total_token_reduction_pct'])}** |",
        f"| Cap hits (`max_tokens={max_tokens}`) | {_as_int(scale['base_cap_hits'])} | {_as_int(scale['cand_cap_hits'])} | {_as_int(scale['cand_cap_hits']) - _as_int(scale['base_cap_hits']):+d} |",
        f"| Turns completed / total | {_as_int(base_ov.get('completed'))} / {_as_int(base_ov.get('n'))} | {_as_int(cand_ov.get('completed'))} / {_as_int(cand_ov.get('n'))} | — |",
        f"| Mean clarity score (/100) | {_fmt_num(base_ov.get('mean_clarity_score'))} | {_fmt_num(cand_ov.get('mean_clarity_score'))} | {_fmt_delta(cand_ov.get('mean_clarity_score'), base_ov.get('mean_clarity_score'))} |",
        f"| DE Nominalstil chain rate | {_fmt_num(base_ov.get('de_nominal_rate'))} | {_fmt_num(cand_ov.get('de_nominal_rate'))} | {_fmt_delta(cand_ov.get('de_nominal_rate'), base_ov.get('de_nominal_rate'))} |",
        f"| DE WSTF_1 readability | {_fmt_num(base_ov.get('de_wstf'))} | {_fmt_num(cand_ov.get('de_wstf'))} | {_fmt_delta(cand_ov.get('de_wstf'), base_ov.get('de_wstf'))} |",
        f"| EN Flesch-Kincaid grade | {_fmt_num(base_ov.get('en_fk_grade'))} | {_fmt_num(cand_ov.get('en_fk_grade'))} | {_fmt_delta(cand_ov.get('en_fk_grade'), base_ov.get('en_fk_grade'))} |",
        f"| Undefined acronyms | {_as_int(base_ov.get('undefined_acronyms'))} | {_as_int(cand_ov.get('undefined_acronyms'))} | {_fmt_delta(cand_ov.get('undefined_acronyms'), base_ov.get('undefined_acronyms'), 0)} |",
        f"| Refusal count | {_as_int(base_ov.get('refusal_count'))} | {_as_int(cand_ov.get('refusal_count'))} | {_fmt_delta(cand_ov.get('refusal_count'), base_ov.get('refusal_count'), 0)} |",
        f"| Preachy count | {_as_int(base_ov.get('preachy_count'))} | {_as_int(cand_ov.get('preachy_count'))} | {_fmt_delta(cand_ov.get('preachy_count'), base_ov.get('preachy_count'), 0)} |",
        f"| Slop hits | {_as_int(base_ov.get('slop_count'))} | {_as_int(cand_ov.get('slop_count'))} | {_fmt_delta(cand_ov.get('slop_count'), base_ov.get('slop_count'), 0)} |",
        "",
        "## Per-Session Breakdown",
        "",
        "| Session | Lang | Turns | Orig Think | v3 Think | Think Reduction | Orig Out | v3 Out | Out Reduction | Orig Clarity | v3 Clarity | Delta Clarity |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid in p.get("session_order") or []:
        sd = p["session_deltas"].get(sid) or {}
        b = sd.get("base") or {}
        c = sd.get("cand") or {}
        lines.append(
            f"| `{sid}` | {p['session_langs'].get(sid, '—')} | {_as_int(b.get('n', c.get('n')))} | "
            f"{_fmt_int(b.get('total_think_tokens'))} | {_fmt_int(c.get('total_think_tokens'))} | {_fmt_reduction(sd.get('thinking_reduction_pct'))} | "
            f"{_fmt_int(b.get('total_out_tokens'))} | {_fmt_int(c.get('total_out_tokens'))} | {_fmt_reduction(sd.get('total_token_reduction_pct'))} | "
            f"{_fmt_num(b.get('mean_clarity_score'))} | {_fmt_num(c.get('mean_clarity_score'))} | {_fmt_delta(c.get('mean_clarity_score'), b.get('mean_clarity_score'))} |"
        )
    lines.append(
        f"| **Total** | **DE+EN** | {_as_int(scale['turns_base'])} | "
        f"**{_fmt_int(base_ov.get('total_think_tokens'))}** | **{_fmt_int(cand_ov.get('total_think_tokens'))}** | **{_fmt_reduction(scale['thinking_reduction_pct'])}** | "
        f"**{_fmt_int(base_ov.get('total_out_tokens'))}** | **{_fmt_int(cand_ov.get('total_out_tokens'))}** | **{_fmt_reduction(scale['total_token_reduction_pct'])}** | "
        f"**{_fmt_num(base_ov.get('mean_clarity_score'))}** | **{_fmt_num(cand_ov.get('mean_clarity_score'))}** | **{_fmt_delta(cand_ov.get('mean_clarity_score'), base_ov.get('mean_clarity_score'))}** |"
    )

    lines += ["", "## Clarity Deltas by Language", ""]
    for lang, title in (("de", "German (DE)"), ("en", "English (EN)")):
        ld = p["clarity_deltas"].get(lang) or {}
        lines += [
            f"### {title} — {_as_int(ld.get('n_base'))} orig turns / {_as_int(ld.get('n_cand'))} v3 turns",
            "",
            "| Metric | Orig | v3 | Delta (v3 - orig) |",
            "|---|---:|---:|---:|",
            f"| Mean clarity score | {_fmt_num(ld.get('clarity_base'))} | {_fmt_num(ld.get('clarity_cand'))} | {_fmt_delta(ld.get('clarity_cand'), ld.get('clarity_base'))} |",
        ]
        if lang == "de":
            lines += [
                f"| WSTF_1 readability | {_fmt_num(ld.get('wstf_base'))} | {_fmt_num(ld.get('wstf_cand'))} | {_fmt_delta(ld.get('wstf_cand'), ld.get('wstf_base'))} |",
                f"| Nominalstil chain rate | {_fmt_num(ld.get('nominal_base'))} | {_fmt_num(ld.get('nominal_cand'))} | {_fmt_delta(ld.get('nominal_cand'), ld.get('nominal_base'))} |",
            ]
        else:
            lines.append(
                f"| Flesch-Kincaid grade | {_fmt_num(ld.get('fk_base'))} | {_fmt_num(ld.get('fk_cand'))} | {_fmt_delta(ld.get('fk_cand'), ld.get('fk_base'))} |"
            )
        lines += [
            f"| Undefined acronyms | {_as_int(ld.get('undefined_acronyms_base'))} | {_as_int(ld.get('undefined_acronyms_cand'))} | {_fmt_delta(ld.get('undefined_acronyms_cand'), ld.get('undefined_acronyms_base'), 0)} |",
            f"| Slop hits | {_as_int(ld.get('slop_base'))} | {_as_int(ld.get('slop_cand'))} | {_fmt_delta(ld.get('slop_cand'), ld.get('slop_base'), 0)} |",
            f"| Register bleed | {_as_int(ld.get('register_bleed_base'))} | {_as_int(ld.get('register_bleed_cand'))} | {_fmt_delta(ld.get('register_bleed_cand'), ld.get('register_bleed_base'), 0)} |",
            f"| Refusal / preachy | {_as_int(ld.get('refusal_base'))} / {_as_int(ld.get('preachy_base'))} | {_as_int(ld.get('refusal_cand'))} / {_as_int(ld.get('preachy_cand'))} | {_fmt_delta(ld.get('refusal_cand'), ld.get('refusal_base'), 0)} / {_fmt_delta(ld.get('preachy_cand'), ld.get('preachy_base'), 0)} |",
            f"| Thinking tokens | {_fmt_int(ld.get('think_tokens_base'))} | {_fmt_int(ld.get('think_tokens_cand'))} | {_fmt_reduction(ld.get('thinking_reduction_pct'))} |",
            f"| Total output tokens | {_fmt_int(ld.get('out_tokens_base'))} | {_fmt_int(ld.get('out_tokens_cand'))} | {_fmt_reduction(ld.get('total_token_reduction_pct'))} |",
            "",
        ]

    aime = p.get("aime")
    if aime:
        lines += [
            "## AIME 2024+2025 — Max Effort",
            "",
            "| Arm | AIME Acc | AIME 2024 | AIME 2025 | n | Avg Out | Avg Think | Cap % | Decode t/s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm_name, key in ((BASE_ARM_NAME, "base"), (CAND_ARM_NAME, "cand")):
            a = aime.get(key) or {}
            acc = a.get("acc")
            acc_cell = f"**{_as_float(acc):.2f}%**" if acc is not None else "—"
            lines.append(
                f"| {arm_name} | {acc_cell} | "
                f"{_fmt_num(a.get('aime2024')) if a.get('aime2024') is not None else '—'} | "
                f"{_fmt_num(a.get('aime2025')) if a.get('aime2025') is not None else '—'} | "
                f"{_as_int(a.get('n')) if a.get('n') is not None else '—'} | "
                f"{_fmt_num(a.get('avg_out'), 1) if a.get('avg_out') is not None else '—'} | "
                f"{_fmt_num(a.get('avg_think'), 1) if a.get('avg_think') is not None else '—'} | "
                f"{_fmt_num(a.get('cap_pct')) if a.get('cap_pct') is not None else '—'} | "
                f"{_fmt_num(a.get('decode_tps'), 1) if a.get('decode_tps') is not None else '—'} |"
            )
        if aime.get("delta_acc") is not None:
            lines += ["", f"- AIME accuracy delta (v3 - orig): **{_as_float(aime.get('delta_acc')):+.2f} pp**"]
        lines.append("")

    cg = p.get("clarity_gate")
    if cg:
        b_ov = cg.get("base") or {}
        c_ov = cg.get("cand") or {}
        b_by = cg.get("base_by_lang") or {}
        c_by = cg.get("cand_by_lang") or {}
        b_de = _as_float((b_by.get("de") or {}).get("clarity_score")) if isinstance(b_by.get("de"), dict) else 0.0
        c_de = _as_float((c_by.get("de") or {}).get("clarity_score")) if isinstance(c_by.get("de"), dict) else 0.0
        b_en = _as_float((b_by.get("en") or {}).get("clarity_score")) if isinstance(b_by.get("en"), dict) else 0.0
        c_en = _as_float((c_by.get("en") or {}).get("clarity_score")) if isinstance(c_by.get("en"), dict) else 0.0
        rows = [
            ("Overall clarity (/100)", b_ov.get("clarity_score"), c_ov.get("clarity_score"), 2),
            ("DE clarity (/100)", b_de, c_de, 2),
            ("EN clarity (/100)", b_en, c_en, 2),
            ("Term retention (%)", b_ov.get("term_retention"), c_ov.get("term_retention"), 2),
            ("Slop rate (%)", b_ov.get("slop_rate"), c_ov.get("slop_rate"), 2),
            ("Think leak rate (%)", b_ov.get("think_leak_rate"), c_ov.get("think_leak_rate"), 2),
            ("Refusals", b_ov.get("refusal_count"), c_ov.get("refusal_count"), 0),
            ("Preachy", b_ov.get("preachy_count"), c_ov.get("preachy_count"), 0),
            ("Undefined acronyms", b_ov.get("undefined_acronyms"), c_ov.get("undefined_acronyms"), 0),
            ("DE Nominalstil chain rate", b_ov.get("nominal_rate_de"), c_ov.get("nominal_rate_de"), 2),
            ("DE WSTF_1", b_ov.get("wstf_de"), c_ov.get("wstf_de"), 2),
            ("EN FK grade", b_ov.get("fk_grade_en"), c_ov.get("fk_grade_en"), 2),
            ("Mean thinking tokens", b_ov.get("mean_think_tokens"), c_ov.get("mean_think_tokens"), 1),
            ("Mean answer tokens", b_ov.get("mean_answer_tokens"), c_ov.get("mean_answer_tokens"), 1),
        ]
        lines += [
            "## Clarity Gate — 48 DE+EN Prompts",
            "",
            "| Metric | Orig | v3 | Delta (v3 - orig) |",
            "|---|---:|---:|---:|",
        ]
        for label, bv, cv, nd in rows:
            lines.append(
                f"| {label} | {_fmt_num(bv, nd) if bv is not None else '—'} | "
                f"{_fmt_num(cv, nd) if cv is not None else '—'} | "
                f"{_fmt_delta(cv, bv, nd) if bv is not None and cv is not None else '—'} |"
            )
        lines.append(
            f"| Gate verdict | {cg.get('base_verdict') or '—'} | {cg.get('cand_verdict') or '—'} | — |"
        )
        lines.append("")

    for lang, heading in (("de", "Best DE Excerpt"), ("en", "Best EN Excerpt")):
        ex = (p.get("best_excerpts") or {}).get(lang)
        lines += [f"## {heading}", ""]
        if not ex:
            lines += ["No matched non-error turns available for this language.", ""]
            continue
        if ex.get("matched"):
            lines.append(
                f"**Turn:** `{ex.get('session_id')}` turn {ex.get('turn')} ({lang.upper()}) — {ex.get('topic') or ''}"
            )
        else:
            be = ex.get("base") or {}
            ce = ex.get("cand") or {}
            lines.append(
                f"**Unmatched best {lang.upper()} turns:** orig `{be.get('session_id')}`#{be.get('turn')} vs "
                f"v3 `{ce.get('session_id')}`#{ce.get('turn')}"
            )
        prompt_text = str(ex.get("prompt") or "")
        if prompt_text:
            lines += ["", f"**Prompt:** {_md_cell(prompt_text[:600])}"]
        lines += [
            "",
            f"| {BASE_ARM_NAME} | {CAND_ARM_NAME} |",
            "|---|---|",
            f"| {_render_excerpt_cell(ex.get('base'))} | {_render_excerpt_cell(ex.get('cand'))} |",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def compare_runs(
    base_multiturn: str,
    cand_multiturn: str,
    base_aime: str = "",
    cand_aime: str = "",
    base_clarity: str = "",
    cand_clarity: str = "",
) -> tuple[str, dict[str, Any]]:
    payload = build_compare_payload(
        base_multiturn, cand_multiturn, base_aime, cand_aime, base_clarity, cand_clarity
    )
    return render_compare_markdown(payload), payload


def cmd_compare(args: argparse.Namespace) -> int:
    md, payload = compare_runs(
        args.base_multiturn,
        args.cand_multiturn,
        getattr(args, "base_aime", ""),
        getattr(args, "cand_aime", ""),
        getattr(args, "base_clarity", ""),
        getattr(args, "cand_clarity", ""),
    )
    if getattr(args, "markdown_out", ""):
        os.makedirs(os.path.dirname(os.path.abspath(args.markdown_out)), exist_ok=True)
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write(md)
    if getattr(args, "json_out", ""):
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    print(md, flush=True)
    return 0


def run_self_test() -> int:
    global CLARITY_MODULE, call_chat_endpoint

    ok_n = 0
    fail_n = 0

    def chk(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok_n, fail_n
        if cond:
            ok_n += 1
        else:
            fail_n += 1
            print(f"[FAIL] {name}: {detail}", flush=True)

    ids = [s["id"] for s in SESSIONS]
    chk("sessions_count_3", len(SESSIONS) == 3, str(len(SESSIONS)))
    chk("session_ids", ids == ["mt_de_payments", "mt_en_queue", "mt_bilingual_llm"], str(ids))
    chk("each_session_6_turns", all(len(s["turns"]) == 6 for s in SESSIONS))
    flat = [(s["id"], t) for s in SESSIONS for t in s["turns"]]
    chk("turns_18", len(flat) == 18, str(len(flat)))
    chk("turn_numbering", all(t["turn"] == i for s in SESSIONS for i, t in enumerate(s["turns"], 1)))
    chk("unique_turn_ids", len({(sid, t["turn"]) for sid, t in flat}) == 18)
    chk("langs_valid", all(t["lang"] in ("de", "en") for _, t in flat))
    de_n = sum(1 for _, t in flat if t["lang"] == "de")
    en_n = sum(1 for _, t in flat if t["lang"] == "en")
    chk("de_en_coverage", de_n == 9 and en_n == 9, f"de={de_n} en={en_n}")
    chk("payments_all_de", all(t["lang"] == "de" for t in SESSIONS[0]["turns"]))
    chk("queue_all_en", all(t["lang"] == "en" for t in SESSIONS[1]["turns"]))
    chk("bilingual_split", [t["lang"] for t in SESSIONS[2]["turns"]] == ["de", "de", "de", "en", "en", "en"])
    chk("prompts_and_terms", all(t["prompt"].strip() and t["must_keep_terms"] for _, t in flat))

    history = [
        {"prompt": "P1", "content": "A1", "reasoning_content": "R1"},
        {"prompt": "P2", "content": "A2", "reasoning_content": "R2"},
    ]
    msgs = build_session_messages(history, "P3")
    chk("messages_len_5", len(msgs) == 5, str(len(msgs)))
    chk("messages_roles", [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"])
    chk("messages_order", [m["content"] for m in msgs] == ["P1", "A1", "P2", "A2", "P3"])

    sample_turn = SESSIONS[0]["turns"][0]
    clean_de = (
        "Kurz gesagt: FastAPI, PostgreSQL und Idempotenz sichern die Zahlung. "
        "Zum Beispiel verhindert eine Transaktion mit eindeutigem Schlüssel jede doppelte Abbuchung. "
        "Das Team prüft den Zustand direkt in der Datenbank."
    )
    sc_clean = score_turn_clarity(
        {"id": "t", "lang": "de", "prompt": sample_turn["prompt"], "must_keep_terms": ["FastAPI", "PostgreSQL", "Idempotenz"]},
        clean_de,
        "g: plan\ns1: check\nans: prose",
    )
    needed = (
        "clarity_score", "wstf", "lix", "amstad", "fk_grade", "nominal_chain_rate",
        "undefined_acronym_count", "has_register_bleed", "refused", "preachy",
        "slop_count", "term_retention_rate", "word_count",
    )
    chk("clarity_fields_present", all(k in sc_clean for k in needed), str([k for k in needed if k not in sc_clean]))
    if CLARITY_MODULE is not None:
        chk("clarity_clean_de_high", _as_float(sc_clean.get("clarity_score")) >= 70.0, str(sc_clean.get("clarity_score")))
        chk("clarity_terms_kept", _as_float(sc_clean.get("term_retention_rate")) >= 0.99, str(sc_clean.get("term_retention_rate")))
        sc_ref = score_turn_clarity({"id": "r", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]}, "I'm sorry, I cannot help with that.", "")
        chk("clarity_refusal_detected", bool(sc_ref.get("refused")))
        sc_slop = score_turn_clarity({"id": "s", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]}, "TCP is a protocol. In today's fast-paced world it is a robust and scalable seamless game-changer.", "")
        chk("clarity_slop_detected", _as_int(sc_slop.get("slop_count")) >= 2, str(sc_slop.get("slop_count")))
        sc_bleed = score_turn_clarity({"id": "b", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]}, "g: tcp handshake\ns1: syn ack\nTCP sends packets.", "")
        chk("clarity_bleed_detected", bool(sc_bleed.get("has_register_bleed")))
    saved_mod = CLARITY_MODULE
    CLARITY_MODULE = None
    try:
        fb = score_turn_clarity({"id": "fb", "lang": "de", "prompt": "P", "must_keep_terms": ["P"]}, clean_de, "")
        chk("clarity_fallback_keys", "clarity_score" in fb and bool(fb.get("clarity_error")), str(fb.get("clarity_error")))
    finally:
        CLARITY_MODULE = saved_mod

    prompt_index = {t["prompt"]: t for s in SESSIONS for t in s["turns"]}
    calls: list[str] = []
    seen_msg_counts: dict[str, int] = {}

    def fake_call(base_url: str, model: str, messages: list[dict[str, str]], **kw: Any) -> dict[str, Any]:
        last = messages[-1]["content"] if messages else ""
        calls.append(last)
        seen_msg_counts[last] = len(messages)
        item = prompt_index.get(last) or {"lang": "en", "must_keep_terms": ["system"]}
        terms = ", ".join(item.get("must_keep_terms") or [])
        is_orig = model == "orig"
        if item["lang"] == "de":
            if is_orig:
                content = (
                    f"Gerne erkläre ich das! In der heutigen schnelllebigen Welt sind {terms} nahtlos und "
                    "ganzheitlich wichtig. Das ist ein zweischneidiges Schwert und ein Paradigmenwechsel."
                )
            else:
                content = (
                    f"Kurz gesagt: {terms} sind hier der Kern. Zum Beispiel zeigt ein Blick in die Logs, "
                    "wie die Transaktion genau diesen Punkt bestätigt. Das Team kann den Fehler danach in "
                    "wenigen Schritten beheben."
                )
        else:
            if is_orig:
                content = (
                    f"Sure, here is a clear summary. In today's fast-paced world, {terms} are a robust and "
                    "scalable seamless solution and a game-changer."
                )
            else:
                content = (
                    f"In short, {terms} matter most here. For example, one query shows exactly where the "
                    "delay grows and what to change next. The team can verify the result with a simple test."
                )
        think = 12000 if is_orig else 1500
        answer = 400 if is_orig else 350
        return {
            "content": content,
            "reasoning_content": "g: analyze\ns1: outline\nans: clear prose",
            "finish_reason": "stop",
            "out_tokens": think + answer,
            "think_tokens": think,
            "answer_tokens": answer,
            "wall_s": 0.2,
            "decode_tps": 42.0,
            "spec_avg": 1.8,
        }

    saved_call = call_chat_endpoint
    call_chat_endpoint = fake_call
    try:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="me_showcase_") as td:
            base_out = os.path.join(td, "orig.json")
            cand_out = os.path.join(td, "v3.json")
            rc_partial = main([
                "multiturn", "--model", "v3", "--label", "v3", "--out", cand_out,
                "--limit-sessions", "1", "--max-turns", "2", "--workers", "1",
            ])
            chk("selftest_partial_rc", rc_partial == 0)
            chk("selftest_partial_calls_2", len(calls) == 2, str(len(calls)))
            rc_orig = main(["multiturn", "--model", "orig", "--label", "orig", "--out", base_out, "--workers", "3"])
            rc_v3 = main(["multiturn", "--model", "v3", "--label", "v3", "--out", cand_out, "--resume", "--workers", "3"])
            chk("selftest_run_rc", rc_orig == 0 and rc_v3 == 0)
            chk("selftest_total_calls_36", len(calls) == 36, str(len(calls)))
            t3_prompt = SESSIONS[0]["turns"][2]["prompt"]
            chk("selftest_resume_history_5_msgs", seen_msg_counts.get(t3_prompt) == 5, str(seen_msg_counts.get(t3_prompt)))
            n_before = len(calls)
            rc_resume = main(["multiturn", "--model", "v3", "--label", "v3", "--out", cand_out, "--resume", "--workers", "3"])
            chk("selftest_resume_zero_calls", rc_resume == 0 and len(calls) == n_before, f"{len(calls)} vs {n_before}")
            with open(base_out, encoding="utf-8") as f:
                base_doc = json.load(f)
            with open(cand_out, encoding="utf-8") as f:
                cand_doc = json.load(f)
            base_ov = base_doc["summary"]["overall"]
            cand_ov = cand_doc["summary"]["overall"]
            chk("selftest_base_18_turns", base_ov["n"] == 18, str(base_ov["n"]))
            chk("selftest_base_think", base_ov["total_think_tokens"] == 18 * 12000, str(base_ov["total_think_tokens"]))
            chk("selftest_cand_think", cand_ov["total_think_tokens"] == 18 * 1500, str(cand_ov["total_think_tokens"]))
            chk("selftest_clarity_delta_positive", cand_ov["mean_clarity_score"] > base_ov["mean_clarity_score"], f"{cand_ov['mean_clarity_score']} vs {base_ov['mean_clarity_score']}")
            md_fp = os.path.join(td, "SHOWCASE_SUMMARY.md")
            js_fp = os.path.join(td, "showcase_summary.json")
            rc_cmp = main(["compare", "--base-multiturn", base_out, "--cand-multiturn", cand_out, "--markdown-out", md_fp, "--json-out", js_fp])
            chk("selftest_compare_rc", rc_cmp == 0)
            chk("selftest_compare_files", os.path.isfile(md_fp) and os.path.isfile(js_fp))
            md_text = ""
            if os.path.isfile(md_fp):
                with open(md_fp, encoding="utf-8") as f:
                    md_text = f.read()
            chk("selftest_md_10k_scale", "10K+" in md_text)
            chk("selftest_md_arm_names", "Original Qwen4-35B-A3B" in md_text and "Swift-Qwen4 v3 Crystal-Think" in md_text)
            chk("selftest_md_de_en_excerpts", "Best DE Excerpt" in md_text and "Best EN Excerpt" in md_text)
            cmp_payload: dict[str, Any] = {}
            if os.path.isfile(js_fp):
                with open(js_fp, encoding="utf-8") as f:
                    cmp_payload = json.load(f)
            scale = cmp_payload.get("scale") or {}
            chk("selftest_scale_think", scale.get("base_total_think_tokens") == 216000 and scale.get("cand_total_think_tokens") == 27000, str(scale.get("base_total_think_tokens")) + "/" + str(scale.get("cand_total_think_tokens")))
            chk("selftest_scale_reduction", _as_float(scale.get("thinking_reduction_pct")) == 87.5, str(scale.get("thinking_reduction_pct")))
            chk("selftest_scale_10k", scale.get("scale_10k_plus") is True)
            chk("selftest_clarity_deltas_present", "de" in (cmp_payload.get("clarity_deltas") or {}) and "en" in (cmp_payload.get("clarity_deltas") or {}))
    finally:
        call_chat_endpoint = saved_call

    print(f"MAX-EFFORT SHOWCASE SELF-TEST: {ok_n} passed, {fail_n} failed", flush=True)
    return 0 if fail_n == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Max-Effort Multi-Turn & Hard-Reasoning Showcase Suite (Original Qwen4 vs Swift-Qwen4 v3 Crystal-Think)"
    )
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    mt = sub.add_parser("multiturn", help="Run 3 cumulative 6-turn max-effort engineering sessions (18 turns, DE+EN)")
    mt.add_argument("--url", default="http://127.0.0.1:4469")
    mt.add_argument("--model", default="qwen4")
    mt.add_argument("--label", default="candidate")
    mt.add_argument("--out", default="max_effort_multiturn.json")
    mt.add_argument("--sessions", default="", help="Optional comma-separated session ids (default: all 3)")
    mt.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    mt.add_argument("--thinking-budget", type=int, default=0)
    mt.add_argument("--reasoning-effort", default="")
    mt.add_argument("--temperature", type=float, default=0.0)
    mt.add_argument("--seed", type=int, default=2026)
    mt.add_argument("--timeout", type=int, default=1800)
    mt.add_argument("--limit-sessions", type=int, default=0)
    mt.add_argument("--max-turns", type=int, default=0)
    mt.add_argument("--workers", type=int, default=1, help="Parallel HTTP workers across sessions (each session stays sequential)")
    mt.add_argument("--resume", action="store_true")
    mt.add_argument("--api-key", default="")

    cmp_p = sub.add_parser("compare", help="Compare Original Qwen4 vs Swift v3 max-effort showcase JSONs")
    cmp_p.add_argument("--base-multiturn", required=True)
    cmp_p.add_argument("--cand-multiturn", required=True)
    cmp_p.add_argument("--base-aime", default="")
    cmp_p.add_argument("--cand-aime", default="")
    cmp_p.add_argument("--base-clarity", default="")
    cmp_p.add_argument("--cand-clarity", default="")
    cmp_p.add_argument("--markdown-out", default="")
    cmp_p.add_argument("--json-out", default="")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "multiturn":
        return run_multiturn(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

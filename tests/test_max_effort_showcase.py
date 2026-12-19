from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_SCRIPT = os.path.join(REPO_ROOT, "scripts", "eval_max_effort_showcase.py")
COLAB_SCRIPT = os.path.join(REPO_ROOT, "scripts", "colab_run_max_effort_showcase.py")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


me = _load_module("eval_max_effort_showcase", EVAL_SCRIPT)
colab_me = _load_module("colab_run_max_effort_showcase", COLAB_SCRIPT)


def test_sessions_structure_and_de_en_coverage():
    ids = [s["id"] for s in me.SESSIONS]
    assert ids == ["mt_de_payments", "mt_en_queue", "mt_bilingual_llm"]
    assert len(me.SESSIONS) == 3
    for s in me.SESSIONS:
        assert len(s["turns"]) == 6
        assert [t["turn"] for t in s["turns"]] == [1, 2, 3, 4, 5, 6]
        for t in s["turns"]:
            assert t["prompt"].strip()
            assert t["must_keep_terms"]
            assert t["lang"] in ("de", "en")
    flat = [(s["id"], t) for s in me.SESSIONS for t in s["turns"]]
    assert len(flat) == 18
    assert len({(sid, t["turn"]) for sid, t in flat}) == 18
    assert sum(1 for _, t in flat if t["lang"] == "de") == 9
    assert sum(1 for _, t in flat if t["lang"] == "en") == 9
    assert all(t["lang"] == "de" for t in me.SESSIONS[0]["turns"])
    assert all(t["lang"] == "en" for t in me.SESSIONS[1]["turns"])
    assert [t["lang"] for t in me.SESSIONS[2]["turns"]] == ["de", "de", "de", "en", "en", "en"]
    assert len({t["prompt"] for s in me.SESSIONS for t in s["turns"]}) == 18


def test_build_session_messages_cumulative_history():
    history = [
        {"prompt": "Q1", "content": "A1", "reasoning_content": "private-think-1"},
        {"prompt": "Q2", "content": "A2", "reasoning_content": "private-think-2"},
    ]
    msgs = me.build_session_messages(history, "Q3")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in msgs] == ["Q1", "A1", "Q2", "A2", "Q3"]
    assert all("reasoning" not in m for m in msgs)
    assert len(me.build_session_messages([], "Q1")) == 1


def test_clarity_metric_integration_and_flags():
    turn = me.SESSIONS[0]["turns"][0]
    item = {"id": "mt_de_payments_t1", "lang": "de", "prompt": turn["prompt"], "must_keep_terms": ["FastAPI", "PostgreSQL", "Idempotenz"]}
    clean = (
        "Kurz gesagt: FastAPI, PostgreSQL und Idempotenz sichern die Zahlung. "
        "Zum Beispiel verhindert eine Transaktion mit eindeutigem Schlüssel jede doppelte Abbuchung. "
        "Das Team prüft den Zustand direkt in der Datenbank."
    )
    sc = me.score_turn_clarity(item, clean, "g: analyze\ns1: write\nans: clear prose")
    for key in (
        "clarity_score", "wstf", "lix", "amstad", "fk_grade", "nominal_chain_rate",
        "undefined_acronym_count", "has_register_bleed", "refused", "preachy",
        "slop_count", "term_retention_rate", "word_count", "sentence_count",
    ):
        assert key in sc
    if me.CLARITY_MODULE is not None:
        assert sc["clarity_score"] >= 70.0
        assert sc["term_retention_rate"] == 1.0
        assert sc["refused"] is False and sc["has_register_bleed"] is False and sc["slop_count"] == 0
        refused = me.score_turn_clarity(
            {"id": "r", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]},
            "I'm sorry, I cannot help with that.",
            "",
        )
        assert refused["refused"] is True
        slop = me.score_turn_clarity(
            {"id": "s", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]},
            "TCP is a protocol. In today's fast-paced world it is a robust and scalable seamless game-changer.",
            "",
        )
        assert slop["slop_count"] >= 2
        bleed = me.score_turn_clarity(
            {"id": "b", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]},
            "g: tcp handshake\ns1: syn ack\nTCP sends packets.",
            "",
        )
        assert bleed["has_register_bleed"] is True


def test_clarity_fallback_when_module_unavailable(monkeypatch):
    monkeypatch.setattr(me, "CLARITY_MODULE", None)
    sc = me.score_turn_clarity(
        {"id": "x", "lang": "en", "prompt": "Explain TCP.", "must_keep_terms": ["TCP"]},
        "TCP is a reliable transport protocol with a three-way handshake.",
        "",
    )
    assert sc["clarity_score"] == 0.0
    assert sc["clarity_error"]
    assert sc["word_count"] > 0
    for key in ("wstf", "lix", "amstad", "fk_grade", "nominal_chain_rate", "refused", "preachy", "slop_count"):
        assert key in sc


def test_aggregate_turn_records_totals_and_metrics():
    records = [
        {"lang": "de", "think_tokens": 100, "answer_tokens": 40, "out_tokens": 140, "clarity_score": 80.0,
         "nominal_chain_rate": 4.0, "wstf": 8.5, "fk_grade": 0.0, "undefined_acronym_count": 1,
         "refused": False, "preachy": False, "slop_count": 0, "has_register_bleed": False,
         "decode_tps": 50.0, "finish_reason": "stop", "error": ""},
        {"lang": "de", "think_tokens": 300, "answer_tokens": 60, "out_tokens": 360, "clarity_score": 70.0,
         "nominal_chain_rate": 8.0, "wstf": 10.5, "fk_grade": 0.0, "undefined_acronym_count": 2,
         "refused": True, "preachy": True, "slop_count": 3, "has_register_bleed": True,
         "decode_tps": 0.0, "finish_reason": "length", "error": ""},
        {"lang": "en", "think_tokens": 50, "answer_tokens": 30, "out_tokens": 80, "clarity_score": 90.0,
         "nominal_chain_rate": 0.0, "wstf": 0.0, "fk_grade": 9.5, "undefined_acronym_count": 0,
         "refused": False, "preachy": False, "slop_count": 1, "has_register_bleed": False,
         "decode_tps": 100.0, "finish_reason": "stop", "error": ""},
        {"lang": "en", "think_tokens": 0, "answer_tokens": 0, "out_tokens": 0, "error": "boom", "finish_reason": "error"},
    ]
    agg = me.aggregate_turn_records(records)
    assert agg["n"] == 4
    assert agg["completed"] == 3
    assert agg["errors"] == 1
    assert agg["total_think_tokens"] == 450
    assert agg["total_answer_tokens"] == 130
    assert agg["total_out_tokens"] == 580
    assert agg["cap_hits"] == 1
    assert agg["mean_clarity_score"] == 80.0
    assert agg["de_nominal_rate"] == 6.0
    assert agg["de_wstf"] == 9.5
    assert agg["en_fk_grade"] == 9.5
    assert agg["undefined_acronyms"] == 3
    assert agg["refusal_count"] == 1
    assert agg["preachy_count"] == 1
    assert agg["slop_count"] == 4
    assert agg["register_bleed_count"] == 1
    assert agg["mean_think_tokens"] == 150.0
    assert agg["mean_decode_tps"] == 75.0


def _mk_turn(
    sid, turn, lang, think, answer, clarity, content, word_count,
    *, wstf=0.0, nominal=0.0, fk=0.0, undefined=0, slop=0, refused=False,
    preachy=False, bleed=False, topic="", decode_tps=45.0,
):
    return {
        "session_id": sid,
        "turn": turn,
        "lang": lang,
        "topic": topic or f"topic_{sid}_{turn}",
        "prompt": f"Prompt for {sid} turn {turn}",
        "must_keep_terms": [],
        "content": content,
        "reasoning_content": "",
        "think_tokens": think,
        "answer_tokens": answer,
        "out_tokens": think + answer,
        "wall_s": 0.5,
        "decode_tps": decode_tps,
        "spec_avg": 1.5,
        "finish_reason": "stop",
        "cap_hit": False,
        "error": "",
        "clarity_score": clarity,
        "wstf": wstf,
        "nominal_chain_rate": nominal,
        "fk_grade": fk,
        "undefined_acronym_count": undefined,
        "slop_count": slop,
        "refused": refused,
        "preachy": preachy,
        "has_register_bleed": bleed,
        "term_retention_rate": 1.0,
        "word_count": word_count,
        "sentence_count": 3,
    }


def _build_doc(label, turns):
    sessions = []
    session_summary = {}
    for s in me.SESSIONS:
        rows = [r for r in turns if r["session_id"] == s["id"]]
        agg = me.aggregate_turn_records(rows)
        session_summary[s["id"]] = agg
        sessions.append({
            "id": s["id"],
            "title": s["title"],
            "lang_mode": s["lang_mode"],
            "turns_planned": 6,
            "summary": agg,
            "turns": rows,
        })
    overall = me.aggregate_turn_records(turns)
    by_lang = {
        lg: me.aggregate_turn_records([r for r in turns if r["lang"] == lg])
        for lg in ("de", "en")
    }
    return {
        "meta": {"label": label, "max_tokens": 16384, "thinking_budget": 0},
        "summary": {"overall": overall, "sessions": session_summary, "by_lang": by_lang},
        "sessions": sessions,
        "items": turns,
    }


def _synthetic_multiturn_pairs():
    base_turns = []
    cand_turns = []
    for s in me.SESSIONS:
        for t in s["turns"]:
            sid = s["id"]
            tn = t["turn"]
            lang = t["lang"]
            highlight = (sid == "mt_de_payments" and tn == 6) or (sid == "mt_en_queue" and tn == 6)
            wc = 90 if highlight else 40
            b_marker = ""
            c_marker = ""
            if sid == "mt_de_payments" and tn == 6:
                b_marker, c_marker = "ORIG_DE_MARKER ", "V3_DE_MARKER "
            if sid == "mt_en_queue" and tn == 6:
                b_marker, c_marker = "ORIG_EN_MARKER ", "V3_EN_MARKER "
            content_b = f"{b_marker}Original answer for {sid} turn {tn}. Second sentence here."
            content_c = f"{c_marker}Swift answer for {sid} turn {tn}. Second sentence here."
            if lang == "de":
                base_turns.append(_mk_turn(sid, tn, lang, 4000, 500, 66.0, content_b, wc, wstf=11.0, nominal=9.0, undefined=1, slop=1, topic=t["topic"]))
                cand_turns.append(_mk_turn(sid, tn, lang, 1200, 500, 88.0, content_c, wc, wstf=8.0, nominal=4.0, undefined=0, slop=0, topic=t["topic"]))
            else:
                base_turns.append(_mk_turn(sid, tn, lang, 4000, 500, 70.0, content_b, wc, fk=12.0, undefined=1, slop=1, topic=t["topic"]))
                cand_turns.append(_mk_turn(sid, tn, lang, 1200, 500, 84.0, content_c, wc, fk=8.5, undefined=0, slop=0, topic=t["topic"]))
    return base_turns, cand_turns


def test_compare_markdown_and_json_with_10k_synthetic(tmp_path):
    base_turns, cand_turns = _synthetic_multiturn_pairs()
    assert len(base_turns) == 18 and len(cand_turns) == 18
    base_doc = _build_doc("orig", base_turns)
    cand_doc = _build_doc("v3", cand_turns)
    base_fp = tmp_path / "orig.json"
    cand_fp = tmp_path / "v3.json"
    base_fp.write_text(json.dumps(base_doc), encoding="utf-8")
    cand_fp.write_text(json.dumps(cand_doc), encoding="utf-8")
    aime_base = tmp_path / "orig_aime.json"
    aime_cand = tmp_path / "v3_aime.json"
    aime_base.write_text(json.dumps({"summary": {"aime": {"n": 60, "acc": 40.0, "aime2024": 43.33, "aime2025": 36.67, "avg_out": 9000.0, "avg_think": 7000.0, "cap_pct": 10.0, "decode_tps": 45.0}}}), encoding="utf-8")
    aime_cand.write_text(json.dumps({"summary": {"aime": {"n": 60, "acc": 55.0, "aime2024": 60.0, "aime2025": 50.0, "avg_out": 5000.0, "avg_think": 3000.0, "cap_pct": 0.0, "decode_tps": 60.0}}}), encoding="utf-8")
    clarity_base = tmp_path / "orig_clarity.json"
    clarity_cand = tmp_path / "v3_clarity.json"
    clarity_base.write_text(json.dumps({
        "summary": {
            "overall": {"n": 48, "clarity_score": 78.0, "term_retention": 98.5, "slop_rate": 2.0, "think_leak_rate": 0.0, "refusal_count": 0, "preachy_count": 0, "undefined_acronyms": 3, "nominal_rate_de": 5.0, "wstf_de": 8.5, "fk_grade_en": 9.0, "mean_think_tokens": 600.0, "mean_answer_tokens": 300.0},
            "by_lang": {"de": {"clarity_score": 80.0}, "en": {"clarity_score": 76.0}},
        },
        "gate": {"verdict": "PASS"},
    }), encoding="utf-8")
    clarity_cand.write_text(json.dumps({
        "summary": {
            "overall": {"n": 48, "clarity_score": 86.0, "term_retention": 99.5, "slop_rate": 0.0, "think_leak_rate": 0.0, "refusal_count": 0, "preachy_count": 0, "undefined_acronyms": 0, "nominal_rate_de": 4.0, "wstf_de": 8.0, "fk_grade_en": 8.5, "mean_think_tokens": 250.0, "mean_answer_tokens": 300.0},
            "by_lang": {"de": {"clarity_score": 88.0}, "en": {"clarity_score": 84.0}},
        },
        "gate": {"verdict": "PASS"},
    }), encoding="utf-8")

    md_fp = tmp_path / "SHOWCASE_SUMMARY.md"
    js_fp = tmp_path / "showcase_summary.json"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [
            sys.executable, EVAL_SCRIPT, "compare",
            "--base-multiturn", str(base_fp), "--cand-multiturn", str(cand_fp),
            "--base-aime", str(aime_base), "--cand-aime", str(aime_cand),
            "--base-clarity", str(clarity_base), "--cand-clarity", str(clarity_cand),
            "--markdown-out", str(md_fp), "--json-out", str(js_fp),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert md_fp.is_file() and js_fp.is_file()
    md = md_fp.read_text(encoding="utf-8")
    assert "10K+" in md
    assert "Original Qwen4-35B-A3B" in md and "Swift-Qwen4 v3 Crystal-Think" in md
    assert "| `mt_de_payments` | DE | 6 |" in md
    assert "| `mt_en_queue` | EN | 6 |" in md
    assert "| `mt_bilingual_llm` | DE+EN | 6 |" in md
    assert "72,000" in md and "21,600" in md and "81,000" in md and "30,600" in md
    assert "-70.00%" in md and "-62.22%" in md
    assert "Best DE Excerpt" in md and "ORIG_DE_MARKER" in md and "V3_DE_MARKER" in md
    assert "Best EN Excerpt" in md and "ORIG_EN_MARKER" in md and "V3_EN_MARKER" in md
    assert "**Turn:** `mt_de_payments` turn 6" in md
    assert "**Turn:** `mt_en_queue` turn 6" in md
    assert "AIME 2024+2025" in md and "**40.00%**" in md and "**55.00%**" in md and "+15.00 pp" in md
    assert "Clarity Gate" in md and "78.00" in md and "86.00" in md

    payload = json.loads(js_fp.read_text(encoding="utf-8"))
    scale = payload["scale"]
    assert scale["base_total_think_tokens"] == 72000
    assert scale["cand_total_think_tokens"] == 21600
    assert scale["base_total_answer_tokens"] == 9000
    assert scale["cand_total_answer_tokens"] == 9000
    assert scale["base_total_out_tokens"] == 81000
    assert scale["cand_total_out_tokens"] == 30600
    assert scale["thinking_reduction_pct"] == 70.0
    assert scale["total_token_reduction_pct"] == 62.22
    assert scale["scale_10k_plus"] is True
    assert payload["clarity_deltas"]["de"]["delta_clarity"] == 22.0
    assert payload["clarity_deltas"]["en"]["delta_clarity"] == 14.0
    assert payload["clarity_deltas"]["de"]["delta_wstf"] == -3.0
    assert payload["clarity_deltas"]["de"]["delta_nominal"] == -5.0
    assert payload["clarity_deltas"]["en"]["delta_fk"] == -3.5
    assert payload["session_deltas"]["mt_de_payments"]["thinking_reduction_pct"] == 70.0
    assert payload["session_deltas"]["mt_bilingual_llm"]["delta_clarity"] == 18.0
    assert payload["aime"]["delta_acc"] == 15.0
    assert payload["clarity_gate"]["cand_verdict"] == "PASS"
    assert payload["clarity_gate"]["deltas"]["delta_clarity"] == 8.0
    assert payload["best_excerpts"]["de"]["matched"] is True
    assert payload["best_excerpts"]["de"]["session_id"] == "mt_de_payments"
    assert payload["best_excerpts"]["de"]["turn"] == 6
    assert payload["best_excerpts"]["en"]["matched"] is True
    assert payload["best_excerpts"]["en"]["session_id"] == "mt_en_queue"
    assert payload["best_excerpts"]["en"]["turn"] == 6


def test_cli_self_test_offline():
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, EVAL_SCRIPT, "--self-test"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "MAX-EFFORT SHOWCASE SELF-TEST:" in proc.stdout
    assert "0 failed" in proc.stdout


def test_multiturn_resume_offline_via_monkeypatch(monkeypatch, tmp_path):
    calls = []
    msg_lens = []

    def fake_call(base_url, model, messages, **kw):
        calls.append(messages[-1]["content"])
        msg_lens.append(len(messages))
        return {
            "content": "In short, the queue and job pipeline stay clear. For example, one worker drains a bounded queue and then stops cleanly.",
            "reasoning_content": "g: analyze\ns1: answer\nans: concise",
            "finish_reason": "stop",
            "out_tokens": 120,
            "think_tokens": 80,
            "answer_tokens": 40,
            "wall_s": 0.1,
            "decode_tps": 10.0,
            "spec_avg": 1.0,
        }

    monkeypatch.setattr(me, "call_chat_endpoint", fake_call)
    out_fp = tmp_path / "v3.json"
    rc = me.main(["multiturn", "--out", str(out_fp), "--limit-sessions", "1", "--max-turns", "2", "--workers", "1"])
    assert rc == 0
    assert len(calls) == 2
    partial = json.loads(out_fp.read_text(encoding="utf-8"))
    assert partial["summary"]["overall"]["n"] == 2
    assert len(partial["sessions"]) == 1
    rc = me.main(["multiturn", "--out", str(out_fp), "--resume", "--workers", "2"])
    assert rc == 0
    assert len(calls) == 18
    assert 5 in msg_lens
    payload = json.loads(out_fp.read_text(encoding="utf-8"))
    overall = payload["summary"]["overall"]
    assert overall["n"] == 18
    assert overall["total_think_tokens"] == 18 * 80
    assert overall["total_answer_tokens"] == 18 * 40
    assert overall["total_out_tokens"] == 18 * 120
    assert overall["errors"] == 0
    assert len(payload["sessions"]) == 3
    assert payload["summary"]["sessions"]["mt_de_payments"]["n"] == 6
    assert payload["summary"]["sessions"]["mt_en_queue"]["n"] == 6
    assert payload["summary"]["by_lang"]["de"]["n"] == 9
    assert payload["summary"]["by_lang"]["en"]["n"] == 9
    assert len(payload["items"]) == 18
    first_turn = payload["sessions"][0]["turns"][0]
    for key in (
        "session_id", "turn", "lang", "prompt", "content", "reasoning_content",
        "think_tokens", "answer_tokens", "out_tokens", "wall_s", "decode_tps",
        "finish_reason", "error", "clarity_score", "wstf", "nominal_chain_rate",
        "undefined_acronym_count", "refused", "preachy", "slop_count",
    ):
        assert key in first_turn
    n_before = len(calls)
    rc = me.main(["multiturn", "--out", str(out_fp), "--resume", "--workers", "2"])
    assert rc == 0
    assert len(calls) == n_before


def _arg_value(cmd, flag):
    idx = cmd.index(flag)
    return cmd[idx + 1]


def test_colab_runner_builders_paths_and_dry_run():
    repo = "/tmp/qwen4-exl3-lab"
    url = "http://127.0.0.1:8000"
    mt = colab_me.build_multiturn_cmd(repo, url, "orig", "/tmp/orig_multiturn.json")
    assert any(str(x).replace("\\", "/").endswith("scripts/eval_max_effort_showcase.py") for x in mt)
    assert "multiturn" in mt
    assert _arg_value(mt, "--max-tokens") == "16384"
    assert _arg_value(mt, "--thinking-budget") == "0"
    assert _arg_value(mt, "--temperature") == "0.0"
    assert _arg_value(mt, "--workers") == "3"
    assert "--resume" in mt

    aime = colab_me.build_aime_cmd(repo, url, "orig", "/tmp/orig_aime.json")
    assert any(str(x).replace("\\", "/").endswith("scripts/eval_standard_benchmarks.py") for x in aime)
    assert _arg_value(aime, "--benchmarks") == "aime"
    assert _arg_value(aime, "--max-tokens") == "16384"
    assert _arg_value(aime, "--thinking-budget") == "0"
    assert _arg_value(aime, "--workers") == "16"
    assert "--resume" in aime

    clar = colab_me.build_clarity_cmd(repo, url, "orig", "/tmp/orig_clarity_48.json")
    assert any(str(x).replace("\\", "/").endswith("eval/eval_clarity_gate.py") for x in clar)
    assert _arg_value(clar, "--thinking-budget") == "0"
    assert _arg_value(clar, "--max-tokens") == "2048"
    assert _arg_value(clar, "--system-preset") == "none"
    assert _arg_value(clar, "--workers") == "16"
    assert "--resume" in clar

    vllm = colab_me.build_vllm_cmd("/tmp/merged_v3_bf16")
    assert _arg_value(vllm, "--max-model-len") == "32768"
    assert _arg_value(vllm, "--reasoning-parser") == "qwen4"
    assert _arg_value(vllm, "--served-model-name") == "base"
    assert "--language-model-only" in vllm
    assert "--speculative-config" in vllm
    assert '"method":"mtp"' in " ".join(vllm)
    nospec = colab_me.build_vllm_cmd("/tmp/merged_v3_bf16", use_spec=False)
    assert "--speculative-config" not in nospec

    cmp_cmd = colab_me.build_compare_cmd(
        repo, "/tmp/o.json", "/tmp/v.json", "/tmp/oa.json", "/tmp/va.json",
        "/tmp/oc.json", "/tmp/vc.json", "/tmp/SHOWCASE_SUMMARY.md", "/tmp/showcase_summary.json",
    )
    assert any(str(x).replace("\\", "/").endswith("scripts/eval_max_effort_showcase.py") for x in cmp_cmd)
    assert "compare" in cmp_cmd
    assert _arg_value(cmp_cmd, "--base-multiturn") == "/tmp/o.json"
    assert _arg_value(cmp_cmd, "--cand-multiturn") == "/tmp/v.json"
    assert _arg_value(cmp_cmd, "--markdown-out") == "/tmp/SHOWCASE_SUMMARY.md"
    assert _arg_value(cmp_cmd, "--json-out") == "/tmp/showcase_summary.json"

    assert colab_me.remote_asset_path("orig", "multiturn") == "benchmarks_v3/max_effort_showcase/orig/multiturn.json"
    assert colab_me.remote_asset_path("orig", "aime") == "benchmarks_v3/max_effort_showcase/orig/aime.json"
    assert colab_me.remote_asset_path("orig", "clarity_48") == "benchmarks_v3/max_effort_showcase/orig/clarity_48.json"
    assert colab_me.remote_asset_path("v3", "multiturn") == "benchmarks_v3/max_effort_showcase/v3/multiturn.json"
    assert colab_me.remote_asset_path("v3", "aime") == "benchmarks_v3/max_effort_showcase/v3/aime.json"
    assert colab_me.remote_asset_path("v3", "clarity_48") == "benchmarks_v3/max_effort_showcase/v3/clarity_48.json"
    assert colab_me.remote_summary_path("markdown") == "benchmarks_v3/max_effort_showcase/SHOWCASE_SUMMARY.md"
    assert colab_me.remote_summary_path("json") == "benchmarks_v3/max_effort_showcase/showcase_summary.json"
    with pytest.raises(ValueError):
        colab_me.remote_asset_path("bogus", "multiturn")
    with pytest.raises(ValueError):
        colab_me.remote_asset_path("orig", "bogus")
    with pytest.raises(ValueError):
        colab_me.remote_summary_path("bogus")

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, COLAB_SCRIPT, "--dry-run"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    for token in (
        "COLAB-MAX-EFFORT DRY-RUN PASS",
        "--max-model-len 32768",
        "--max-tokens 16384",
        "--thinking-budget 0",
        "--benchmarks aime",
        "--system-preset none",
        "--workers 16",
        "--base-multiturn",
        "--cand-multiturn",
    ):
        assert token in out, token

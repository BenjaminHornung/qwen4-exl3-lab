from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_PATH = os.path.join(REPO_ROOT, "scripts", "colab_run_v3_full_benchmarks.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("colab_run_v3_full_benchmarks", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_run_v3_full_benchmarks"] = mod
    spec.loader.exec_module(mod)
    return mod


fb = _load_module()


def _joined(cmd):
    return " ".join(cmd)


def test_parse_targets_order_dedupe_and_invalid():
    assert fb.parse_targets("v3,v2,orig") == ["v3", "v2", "orig"]
    assert fb.parse_targets(" v3 , v3 , orig ") == ["v3", "orig"]
    assert fb.parse_targets("") == []
    with pytest.raises(ValueError):
        fb.parse_targets("v3,bogus")


def test_parse_suites_all_subset_and_invalid():
    all_suites = fb.parse_suites("all")
    assert all_suites == list(fb.SUITES)
    assert len(all_suites) == 11
    assert fb.parse_suites("aime,hidden_bugs_9mod,aime") == ["aime", "hidden_bugs_9mod"]
    assert fb.parse_suites("") == []
    with pytest.raises(ValueError):
        fb.parse_suites("aime,not_a_suite")


def test_pick_tool_call_parser_preference_and_absence():
    assert fb.pick_tool_call_parser("{qwen3_xml,hermes,qwen3_coder}") == "qwen3_coder"
    assert fb.pick_tool_call_parser("--tool-call-parser {hermes,qwen3_xml}") == "qwen3_xml"
    assert fb.pick_tool_call_parser("choices: aider, hermes") == "hermes"
    assert fb.pick_tool_call_parser("aider, mistral, pythonic") is None
    assert fb.pick_tool_call_parser("qwen3_coder_legacy") is None
    assert fb.pick_tool_call_parser("") is None


def test_build_qwen4_vllm_cmd_required_flags_and_spec_fallback():
    cmd = fb.build_qwen4_vllm_cmd(
        "/tmp/merged_v3_bf16",
        "qwen3_coder",
        port=8000,
        vllm_bin="/content/vllm-venv/bin/vllm",
    )
    text = _joined(cmd)
    assert cmd[:3] == ["/content/vllm-venv/bin/vllm", "serve", "/tmp/merged_v3_bf16"]
    for expected in (
        "--served-model-name base",
        "--host 127.0.0.1",
        "--port 8000",
        "--trust-remote-code",
        "--tensor-parallel-size 1",
        "--max-model-len 36864",
        "--max-num-seqs 32",
        "--gpu-memory-utilization 0.92",
        "--language-model-only",
        "--reasoning-parser qwen4",
        "--generation-config vllm",
        "--seed 0",
        "--enable-auto-tool-choice",
        "--tool-call-parser qwen3_coder",
    ):
        assert expected in text
    assert "--speculative-config" in cmd
    assert '"method":"qwen4_mtp"' in text
    assert '"num_speculative_tokens":3' in text
    no_spec = fb.build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", "qwen3_coder", use_spec=False)
    assert "--speculative-config" not in no_spec
    assert "--enable-auto-tool-choice" in no_spec
    no_tool = fb.build_qwen4_vllm_cmd("/tmp/merged_v3_bf16", None)
    assert "--enable-auto-tool-choice" not in no_tool
    assert "--reasoning-parser qwen4" in _joined(no_tool)


def test_build_judge_vllm_cmd_has_no_qwen4_only_flags():
    cmd = fb.build_judge_vllm_cmd("/tmp/judge_nemo", port=8000, vllm_bin="/content/vllm-venv/bin/vllm")
    text = _joined(cmd)
    assert cmd[:3] == ["/content/vllm-venv/bin/vllm", "serve", "/tmp/judge_nemo"]
    for expected in (
        "--served-model-name judge",
        "--host 127.0.0.1",
        "--port 8000",
        "--trust-remote-code",
        "--tensor-parallel-size 1",
        "--max-model-len 8192",
        "--max-num-seqs 32",
        "--gpu-memory-utilization 0.88",
        "--generation-config vllm",
        "--seed 0",
    ):
        assert expected in text
    assert "--language-model-only" not in cmd
    assert "--reasoning-parser" not in cmd
    assert "qwen4" not in text
    assert "--speculative-config" not in cmd


def test_build_heldout_and_clarity_commands():
    held = fb.build_heldout_cmd("http://127.0.0.1:8000", "/tmp/heldout.json")
    htxt = _joined(held)
    assert "eval/eval_heldout_gate_v2.py" in htxt
    assert "--url http://127.0.0.1:8000" in htxt
    assert "--model base" in htxt
    assert "--mode full" in htxt
    assert "--max-tokens 2048" in htxt
    assert "--out /tmp/heldout.json" in htxt
    clar = fb.build_clarity_cmd("http://127.0.0.1:8000", "/tmp/clarity.json", 24)
    ctxt = _joined(clar)
    assert "eval/eval_clarity_gate.py" in ctxt
    for flag in (
        "--url http://127.0.0.1:8000",
        "--model base",
        "--workers 24",
        "--thinking-budget 0",
        "--max-tokens 1536",
        "--system-preset none",
        "--out /tmp/clarity.json",
    ):
        assert flag in ctxt


@pytest.mark.parametrize(
    "builder,bench,expected_tokens",
    [
        (fb.build_humaneval_plus_cmd, "humaneval_plus", "2048"),
        (fb.build_mbpp_plus_cmd, "mbpp_plus", "2048"),
        (fb.build_ifeval_cmd, "ifeval", "2048"),
        (fb.build_aime_cmd, "aime", "4096"),
        (fb.build_mmlu_pro_cmd, "mmlu_pro", "2048"),
        (fb.build_mmmlu_de_cmd, "mmmlu_de", "2048"),
    ],
)
def test_build_standard_benchmark_commands(builder, bench, expected_tokens):
    cmd = builder("http://127.0.0.1:8000", f"/tmp/{bench}.json", 24)
    text = _joined(cmd)
    assert "scripts/eval_standard_benchmarks.py" in text
    assert f"--benchmarks {bench}" in text
    assert "--workers 24" in text
    assert f"--max-tokens {expected_tokens}" in text
    assert f"--out /tmp/{bench}.json" in text
    assert "--url http://127.0.0.1:8000" in text
    assert "--model base" in text


def test_build_mmlu_pro_and_mmmlu_de_specific_flags():
    mmlu = _joined(fb.build_mmlu_pro_cmd("http://127.0.0.1:8000", "/tmp/mmlu.json", 24, 100))
    assert "--mmlu-pro-per-cat 100" in mmlu
    assert "--workers 24" in mmlu
    assert "--max-tokens 2048" in mmlu
    mmmlu = _joined(fb.build_mmmlu_de_cmd("http://127.0.0.1:8000", "/tmp/mmmlu.json", 24, 500))
    assert "--mmmlu-de-size 500" in mmmlu
    assert "--workers 24" in mmmlu
    assert "--max-tokens 2048" in mmmlu


def test_build_bigcodebench_hard_command():
    cmd = fb.build_bigcodebench_hard_cmd("http://127.0.0.1:8000", "/tmp/bcb.json", 24)
    text = _joined(cmd)
    assert "scripts/eval_hard_frontier_suite.py" in text
    for flag in (
        "--url http://127.0.0.1:8000",
        "--model base",
        "--split v0.1.4",
        "--prompt-mode instruct",
        "--thinking-budget 0",
        "--max-tokens 2048",
        "--workers 24",
        "--out /tmp/bcb.json",
    ):
        assert flag in text


def test_build_bfcl_v4_core_commands_and_threads():
    gen, ev = fb.build_bfcl_v4_core_cmd("/content/venv-bfcl/bin/bfcl", model="base", workers=24)
    gtxt = _joined(gen)
    etxt = _joined(ev)
    assert gen[:2] == ["/content/venv-bfcl/bin/bfcl", "generate"]
    assert ev[:2] == ["/content/venv-bfcl/bin/bfcl", "evaluate"]
    assert "--model base" in gtxt and "--model base" in etxt
    assert "--num-threads 24" in gtxt
    assert "--skip-server-setup" in gtxt
    assert fb.BFCL_CATEGORIES_CSV in gtxt
    assert fb.BFCL_CATEGORIES_CSV in etxt
    for cat in ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "multi_turn_base", "memory"):
        assert cat in gtxt and cat in etxt


def test_build_hidden_bugs_command():
    cmd = fb.build_hidden_bugs_cmd("http://127.0.0.1:8000", "/tmp/hb.json")
    text = _joined(cmd)
    assert "scripts/eval_hidden_bugs_suite.py" in text
    for flag in (
        "--url http://127.0.0.1:8000",
        "--model base",
        "--mode tierA-full",
        "--max-tokens 2048",
        "--thinking-budget 0",
        "--out /tmp/hb.json",
    ):
        assert flag in text
    assert "--workers" not in cmd
    assert "--modules" not in cmd
    explicit = fb.build_hidden_bugs_cmd("/tmp", "/tmp/hb2.json", modules=fb.HIDDEN_BUGS_MODULES)
    assert f"--modules {fb.HIDDEN_BUGS_MODULES}" in _joined(explicit)


def test_build_pairwise_judge_command():
    cmd = fb.build_pairwise_judge_cmd(
        "/tmp/v2_clarity.json",
        "/tmp/v3_clarity.json",
        "/tmp/pairwise.json",
        24,
        judge_url="http://127.0.0.1:8000",
        judge_model="judge",
        strip_markdown_mode="always",
    )
    text = _joined(cmd)
    assert "eval/eval_clarity_pairwise_judge.py" in text
    for flag in (
        "--base /tmp/v2_clarity.json",
        "--cand /tmp/v3_clarity.json",
        "--judge-url http://127.0.0.1:8000",
        "--judge-model judge",
        "--strip-markdown-mode always",
        "--workers 24",
        "--out /tmp/pairwise.json",
    ):
        assert flag in text


def test_parse_bfcl_scores_csv_and_json_inputs():
    csv_text = (
        "Rank,Overall Acc,Model,Python Simple AST,Multiple AST,Parallel AST,"
        "Parallel Multiple AST,Irrelevance Detection,Multi Turn Base\n"
        "1,75.00%,base,80.00%,70.00%,60.00%,50.00%,90.00%,72.00%\n"
    )
    parsed = fb.parse_bfcl_scores(csv_text, categories=fb.BFCL_CATEGORIES)
    assert parsed["overall"] == 75.0
    assert parsed["categories"]["simple_python"] == 80.0
    assert parsed["categories"]["multiple"] == 70.0
    assert parsed["categories"]["multi_turn_base"] == 72.0
    assert parsed["simple_python"] == 80.0
    json_out = fb.parse_bfcl_scores(
        {"summary": {"bfcl_v4_core": {"acc": 66.67, "n": 150, "categories": {"simple_python": 70.0, "memory": 55.0}}}},
        categories=fb.BFCL_CATEGORIES,
    )
    assert json_out["overall"] == 66.67
    assert json_out["n"] == 150
    assert json_out["categories"]["simple_python"] == 70.0
    assert json_out["categories"]["memory"] == 55.0


def test_parse_bfcl_scores_score_directory_csv_and_json():
    with tempfile.TemporaryDirectory() as td:
        score_dir = os.path.join(td, "score")
        cat_dir = os.path.join(score_dir, "base", "non_live")
        os.makedirs(cat_dir)
        with open(os.path.join(cat_dir, "BFCL_v4_simple_python_score.json"), "w", encoding="utf-8") as f:
            json.dump([{"accuracy": 0.8, "correct_count": 8, "total_count": 10}, {"valid": True}], f)
        with open(os.path.join(score_dir, "data_non_live.csv"), "w", encoding="utf-8") as f:
            f.write("Rank,Overall Acc,Multiple AST,Parallel AST\n1,75.00%,70.00%,60.00%\n")
        parsed = fb.parse_bfcl_scores(score_dir, categories=fb.BFCL_CATEGORIES)
        assert parsed["categories"]["simple_python"] == 80.0
        assert parsed["categories"]["multiple"] == 70.0
        assert parsed["categories"]["parallel"] == 60.0
        assert parsed["counts"].get("simple_python") == 10


def test_summarize_all_benchmarks_reads_filesystem_partial():
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "v3"))
        os.makedirs(os.path.join(td, "v2"))
        with open(os.path.join(td, "v3", "heldout_n1413.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "items": [
                        {"cat": "math500", "pass": True, "out_tokens": 100, "cap_hit": False},
                        {"cat": "math500", "pass": False, "out_tokens": 300, "cap_hit": True},
                    ]
                },
                f,
            )
        with open(os.path.join(td, "v3", "aime.json"), "w", encoding="utf-8") as f:
            json.dump({"summary": {"aime": {"n": 60, "acc": 35.0, "avg_out": 400.0, "decode_tps": 210.0}}}, f)
        with open(os.path.join(td, "v2", "clarity_48.json"), "w", encoding="utf-8") as f:
            json.dump({"summary": {"overall": {"n": 48, "clarity_score": 74.5}}, "gate": {"verdict": "PASS"}}, f)
        summary = fb.summarize_all_benchmarks(td, targets=["v3", "v2"], suites=list(fb.SUITES))
        assert summary["targets"] == ["v3", "v2"]
        assert summary["results"]["v3"]["heldout_n1413"]["primary"] == 50.0
        assert summary["results"]["v3"]["aime"]["primary"] == 35.0
        assert summary["results"]["v3"]["clarity_48"] is None
        assert summary["results"]["v2"]["clarity_48"]["primary"] == 74.5
        assert summary["results"]["v2"]["heldout_n1413"] is None
        assert summary["pairwise_judge"] is None
        assert summary["present_count"] == 3
        assert summary["missing_count"] == 19


def test_summarize_in_memory_bfcl_hidden_bugs_and_pairwise():
    data = {
        "v3": {
            "bfcl_v4_core": {"summary": {"bfcl_v4_core": {"acc": 61.25, "n": 200, "categories": {"simple_python": 70.0}}}},
            "hidden_bugs_9mod": {
                "overall_verdict": "PASS",
                "modules": {"A1.1": {"verdict": "PASS"}, "A1.3": {"verdict": "PASS"}},
                "meta": {"n_calls": 12},
            },
            "bigcodebench_hard": {"summary": {"bigcodebench_hard": {"n": 148, "acc": 44.5, "avg_out": 300.0, "decode_tps": 190.0}}},
            "mmlu_pro": {"summary": {"mmlu_pro": {"n": 1400, "acc": 58.0}}},
            "mmmlu_de": {"summary": {"mmmlu_de": {"n": 500, "acc": 62.5}}},
        },
        "pairwise_judge": {
            "summary": {
                "n": 48,
                "wins_base_A": 10,
                "wins_cand_B": 30,
                "ties": 8,
                "position_inconsistent": 1,
                "binomial_p_two_sided": 0.002,
                "verdict": "PASS",
            }
        },
    }
    summary = fb.summarize_all_benchmarks(data, targets=["v3"], suites=list(fb.SUITES))
    rec = summary["results"]["v3"]
    assert rec["bfcl_v4_core"]["primary"] == 61.25
    assert rec["hidden_bugs_9mod"]["primary"] == "PASS"
    assert rec["hidden_bugs_9mod"]["metrics"]["pass_modules"] == 2
    assert rec["bigcodebench_hard"]["primary"] == 44.5
    assert rec["mmlu_pro"]["primary"] == 58.0
    assert rec["mmmlu_de"]["primary"] == 62.5
    assert rec["ifeval"] is None
    judge = summary["pairwise_judge"]
    assert judge["verdict"] == "PASS"
    assert judge["metrics"]["wins_cand_B"] == 30


def test_render_markdown_report_uses_emdash_for_missing_without_fabrication():
    partial = {
        "v3": {
            "heldout_n1413": {"items": [{"cat": "math500", "pass": True, "out_tokens": 120}]},
            "clarity_48": {"summary": {"overall": {"n": 48, "clarity_score": 80.0}}, "gate": {"verdict": "PASS"}},
        },
        "v2": {"clarity_48": {"summary": {"overall": {"n": 48, "clarity_score": 76.0}}}},
    }
    summary = fb.summarize_all_benchmarks(partial, targets=["v3", "v2"], suites=list(fb.SUITES))
    md = fb.render_markdown_report(summary)
    assert "# Qwen4 EXL3 Lab" in md
    assert "| `heldout_n1413` | 100.00% (n=1), 120t | — |" in md
    assert "| `clarity_48` | clarity 80.00/100 (n=48) [PASS] | clarity 76.00/100 (n=48) |" in md
    assert "| `humaneval_plus` | — | — |" in md
    assert "| `bfcl_v4_core` | — | — |" in md
    assert "| `humaneval_plus` | 0" not in md
    assert "| `aime` | 0" not in md
    assert "—" in md.split("## Blind Pairwise Clarity Judge", 1)[1]


def test_render_markdown_report_with_pairwise_judge():
    summary = fb.summarize_all_benchmarks(
        {
            "v3": {"clarity_48": {"summary": {"overall": {"n": 48, "clarity_score": 80.0}}}},
            "pairwise_judge": {
                "summary": {"n": 48, "wins_base_A": 12, "wins_cand_B": 28, "ties": 8, "binomial_p_two_sided": 0.0123, "verdict": "PASS"}
            },
        },
        targets=["v3"],
        suites=list(fb.SUITES),
    )
    md = fb.render_markdown_report(summary)
    assert "PASS (B=28 vs A=12, ties=8), p=0.0123" in md
    assert "| `wins_cand_B` | 28 |" in md


def test_cli_dry_run_exits_zero_and_reports_pass():
    proc = subprocess.run(
        [sys.executable, SCRIPT_PATH, "--dry-run"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "COLAB FULL-BENCHMARKS DRY-RUN PASS" in proc.stdout
    assert "--max-model-len 36864" in proc.stdout


def test_cli_list_suites_exits_zero_and_lists_all_eleven():
    proc = subprocess.run(
        [sys.executable, SCRIPT_PATH, "--list-suites"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for suite in fb.SUITES:
        assert suite in proc.stdout
    for target in ("v3", "v2", "orig"):
        assert target in proc.stdout


def test_gate_asset_mapping_and_generic_suite_dispatcher():
    assert fb.gate_assets_for("heldout_n1413", "v3") == ["gates/colab_v3_crystal_think_bf16_full.json"]
    assert fb.gate_assets_for("heldout_n1413", "v2") == ["gates/colab_c3v2_c2_gdn0x_r64_full.json"]
    assert fb.gate_assets_for("heldout_n1413", "orig") == ["gates/colab_orig_qwen4_full.json"]
    assert fb.gate_assets_for("heldout_n1413", "missing") == []
    assert fb.gate_assets_for("clarity_48", "v3") == ["gates/colab_v3_clarity_bf16.json"]
    assert fb.gate_assets_for("aime", "v3") == []
    cmd = fb.build_suite_cmd("clarity_48", url="http://127.0.0.1:8000", out="/tmp/c.json", workers=12)
    assert "--workers 12" in _joined(cmd)
    bfcl_cmds = fb.build_suite_cmd("bfcl_v4_core", workers=12)
    assert len(bfcl_cmds) == 2
    assert "--num-threads 12" in _joined(bfcl_cmds[0])
    with pytest.raises(ValueError):
        fb.build_suite_cmd("not_a_suite")


def test_summary_is_json_serializable_without_fake_zeros():
    summary = fb.summarize_all_benchmarks({"v3": {"aime": {"summary": {"aime": {"n": 60, "acc": 36.67}}}}}, targets=["v3"], suites=list(fb.SUITES))
    encoded = json.dumps(summary, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["results"]["v3"]["aime"]["primary"] == 36.67
    assert decoded["results"]["v3"]["heldout_n1413"] is None
    assert "primary" not in (decoded["results"]["v3"]["heldout_n1413"] or {})

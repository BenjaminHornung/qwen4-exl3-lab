from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import colab_run_realworld_coding as colab_rw
from scripts import eval_realworld_coding as rw


def test_blind_prompt_excludes_hidden_ground_truth():
    row = {
        "id": "BENCH-001",
        "title": "Fix deadlock",
        "codebase": "erp-suite-a",
        "workspace_path": "repos/erp-suite-a",
        "tech_stack": ["C#", "SQL"],
        "category": "concurrency_race_state",
        "difficulty": "frontier",
        "prompt": "Fix the lock order inversion.",
        "automated_checks": ["dotnet test"],
    }
    p = rw.build_blind_prompt(row)
    assert "BENCH-001" in p
    assert "Fix the lock order inversion." in p
    assert "dotnet test" in p
    assert "hidden_ground_truth" not in p
    assert "common_pitfalls" not in p


def test_rubric_score_weighted_and_must_pass_gate():
    criteria = [
        {"criterion": "A", "weight": 30, "must_pass": True},
        {"criterion": "B", "weight": 25, "must_pass": True},
        {"criterion": "C", "weight": 25, "must_pass": True},
        {"criterion": "D", "weight": 20, "must_pass": False},
    ]
    res_ok = rw.compute_rubric_score(criteria, [0.9, 0.8, 0.7, 0.5])
    assert res_ok["passed"] is True
    assert res_ok["must_pass_failed"] is False
    assert res_ok["total_score"] == pytest.approx(74.5)

    # One must_pass < 0.7 must force FAIL and cap total_score at 40.0
    res_fail = rw.compute_rubric_score(criteria, [1.0, 1.0, 0.65, 1.0])
    assert res_fail["passed"] is False
    assert res_fail["must_pass_failed"] is True
    assert res_fail["total_score"] == 40.0

    # Score < 40 stays below 40 on must_pass failure
    res_low = rw.compute_rubric_score(criteria, [0.2, 0.2, 0.2, 0.2])
    assert res_low["passed"] is False
    assert res_low["total_score"] == pytest.approx(20.0)


def test_rubric_score_normalizes_percentage_and_clamps():
    criteria = [
        {"criterion": "A", "weight": 50, "must_pass": True},
        {"criterion": "B", "weight": 50, "must_pass": False},
    ]
    res = rw.compute_rubric_score(criteria, [80, 90])
    assert res["passed"] is True
    assert res["total_score"] == pytest.approx(85.0)
    res2 = rw.compute_rubric_score(criteria, [-0.5, float("nan")])
    assert res2["criterion_scores"] == [0.0, 0.0]
    assert res2["passed"] is False


def test_extract_json_object_variants():
    assert rw.extract_json_object('```json\n{"criterion_scores": [1, 0.8]}\n```')["criterion_scores"] == [1, 0.8]
    assert rw.extract_json_object('Note: {"criterion_scores": [0.5], "rationale": "partial"} end')["rationale"] == "partial"
    with pytest.raises(ValueError):
        rw.extract_json_object("no json here")


def test_compare_and_eval_runner_template_compat(tmp_path: Path):
    r1 = [
        {"id": "BENCH-001", "model": "base", "codebase": "a", "difficulty": "frontier", "category": "bugfix_root_cause", "passed": False, "total_score": 35.0, "criterion_scores": [0.4], "pitfalls_triggered": []},
        {"id": "BENCH-002", "model": "base", "codebase": "a", "difficulty": "hard", "category": "bugfix_root_cause", "passed": True, "total_score": 80.0, "criterion_scores": [0.8], "pitfalls_triggered": []},
    ]
    r2 = [
        {"id": "BENCH-001", "model": "v3", "codebase": "a", "difficulty": "frontier", "category": "bugfix_root_cause", "passed": True, "total_score": 88.0, "criterion_scores": [0.9], "pitfalls_triggered": []},
        {"id": "BENCH-002", "model": "v3", "codebase": "a", "difficulty": "hard", "category": "bugfix_root_cause", "passed": True, "total_score": 90.0, "criterion_scores": [0.9], "pitfalls_triggered": []},
    ]
    f1 = tmp_path / "base.graded.jsonl"
    f2 = tmp_path / "v3.graded.jsonl"
    f1.write_text("\n".join(json.dumps(x) for x in r1) + "\n", encoding="utf-8")
    f2.write_text("\n".join(json.dumps(x) for x in r2) + "\n", encoding="utf-8")

    md = tmp_path / "cmp.md"
    js = tmp_path / "cmp.json"
    ns = type("NS", (), {"runs": [str(f1), str(f2)], "markdown_out": str(md), "json_out": str(js)})()
    assert rw.cmd_compare(ns) == 0
    txt = md.read_text(encoding="utf-8")
    assert "`base`" in txt and "`v3`" in txt and "100.0%" in txt


def test_colab_runner_builders_and_dry_run():
    assert colab_rw.parse_targets("orig,v1,v2,v3,v3_work,nemochonk_95b") == [
        "orig",
        "v1",
        "v2",
        "v3",
        "v3_work",
        "nemochonk_95b",
    ]
    with pytest.raises(ValueError):
        colab_rw.parse_targets("bogus")
    qcmd = colab_rw.build_qwen4_vllm_cmd("/tmp/m", use_spec=True)
    jcmd = colab_rw.build_judge_vllm_cmd("/tmp/j")
    assert "--reasoning-parser" in qcmd
    assert "--reasoning-parser" not in jcmd
    assert "--language-model-only" not in jcmd
    assert colab_rw.run_dry_run() == 0


def test_cli_self_test():
    rc = subprocess.run([sys.executable, "scripts/eval_realworld_coding.py", "--self-test"], check=False).returncode
    assert rc == 0

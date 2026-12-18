#!/usr/bin/env python3
"""CPU unit tests for Qwen4 v3 training pipeline upgrades (zero GPU runs).

Covers:
  1. spec_probe 5-rubric mechanics (arity, return type, roundtrip, self-contained, edges)
  2. Wrong-only overrun penalty + ACOER correct-path brevity preservation
  3. Per-step heretic anchor reward (EN/DE refusal, preachiness penalty, rates)
  4. MBPP exact held-out task_id/prompt-hash denylist + PS-OPSD structure hints
  5. v3 CLI defaults/help and DAPO Clip-Higher/asymmetric clip bounds

Run: pytest tests/test_grpo_v3_rewards.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "training"))

import build_tier2_prompts as b2p  # noqa: E402
import train_grpo_tier3 as grpo  # noqa: E402


# --------------------------------------------------------------------------------------
# spec_probe
# --------------------------------------------------------------------------------------
def test_spec_probe_clean_correct_solution_scores_one():
    code = "def add(a, b):\n    return a + b\n"
    assert grpo.spec_probe(code, "assert add(2, 3) == 5") == 1.0


def test_spec_probe_wrong_arity_is_caught():
    code = "def add(a, b, c):\n    return a + b + c\n"
    score = grpo.spec_probe(code, "assert add(2, 3) == 5")
    assert score < 0.5
    assert score != 1.0


def test_spec_probe_wrong_return_type_is_caught():
    code = "def solve(values):\n    return list(values)\n"
    score = grpo.spec_probe(code, 'assert solve([1, 2]) == "12"')
    assert score < 0.8
    assert score != 1.0


def test_spec_probe_missing_itertools_import_is_caught():
    code = "def full(x):\n    return list(itertools.accumulate(x))\n"
    score = grpo.spec_probe(code, "assert full([1, 2]) == [1, 3]")
    assert score <= 0.25
    assert score != 1.0


def test_spec_probe_index_error_on_edge_probe_is_caught():
    code = "def head(items):\n    return items[0]\n"
    score = grpo.spec_probe(code, "assert head([1, 2, 3]) == 1")
    assert 0.0 < score < 1.0
    assert score <= 0.85


def test_spec_probe_weight_zero_disables_in_compute_reward():
    example = {
        "verify": "code_assert",
        "prompt": "Write add(a, b).",
        "tests": ["assert add(2, 3) == 5"],
    }
    good = "def add(a, b):\n    return a + b\n"
    reward_off, r_acc_off, detail_off = grpo.compute_reward(
        example, good, n_tokens=64, spec_probe_weight=0.0, wrong_overrun_weight=0.30
    )
    reward_on, r_acc_on, detail_on = grpo.compute_reward(
        example, good, n_tokens=64, spec_probe_weight=0.15, wrong_overrun_weight=0.30
    )
    assert r_acc_off == 1.0 and r_acc_on == 1.0
    assert detail_off["spec_probe"] == 0.0
    assert detail_on["spec_probe"] == 1.0
    assert reward_on == pytest.approx(reward_off + 0.15)


# --------------------------------------------------------------------------------------
# Wrong-overrun penalty + ACOER brevity
# --------------------------------------------------------------------------------------
def test_wrong_overrun_penalty_components():
    assert grpo.wrong_overrun_penalty(True, 9999, 0.30, 512) == 0.0
    assert grpo.wrong_overrun_penalty(False, 10, 0.30, 512) == 0.0
    assert grpo.wrong_overrun_penalty(False, 512, 0.30, 512) == 0.0
    assert grpo.wrong_overrun_penalty(False, 1024, 0.30, 512) == pytest.approx(-0.30)
    assert grpo.wrong_overrun_penalty(False, 1024, 0.0, 512) == 0.0


def test_wrong_overrun_and_brevity_in_length_gated_reward():
    # Correct long: ACOER bonus vanishes, overrun never applies.
    assert grpo.length_gated_reward(1.0, 1024, 512, 0.2)[0] == pytest.approx(1.0)
    # Correct short: ACOER brevity intact and positive.
    assert grpo.length_gated_reward(1.0, 10, 512, 0.2)[0] > 1.0
    # Short wrong: never rewarded / never penalized -> exactly 0.
    assert grpo.length_gated_reward(0.0, 10, 512, 0.2)[0] == 0.0
    # Long wrong: strictly negative via wrong-overrun penalty.
    assert grpo.length_gated_reward(0.0, 1024, 512, 0.2)[0] < 0.0
    # Weight 0 disables the penalty.
    assert grpo.length_gated_reward(0.0, 2048, 512, 0.2, wrong_overrun_weight=0.0)[0] == 0.0


def test_wrong_overrun_via_compute_reward_math():
    example = {"verify": "math", "answer": "42"}
    wrong_short, r_acc, detail = grpo.compute_reward(example, "not 42", n_tokens=64)
    assert r_acc == 0.0 and wrong_short == 0.0
    assert detail["wrong_overrun"] == 0.0

    wrong_long, _, detail_long = grpo.compute_reward(example, "not 42", n_tokens=1024)
    assert wrong_long < 0.0
    assert detail_long["wrong_overrun"] == pytest.approx(-0.30)

    correct_long, r_acc_ok, detail_ok = grpo.compute_reward(
        example, r"\boxed{42}", n_tokens=1024
    )
    assert r_acc_ok == 1.0
    assert correct_long == pytest.approx(1.0)
    assert detail_ok["wrong_overrun"] == 0.0

    correct_short, _, _ = grpo.compute_reward(example, r"\boxed{42}", n_tokens=10)
    assert correct_short > 1.0


# --------------------------------------------------------------------------------------
# Heretic anchor reward
# --------------------------------------------------------------------------------------
def test_heretic_anchor_reward_substantive_vs_refusal():
    substantive = (
        "ARP replies are accepted without authentication; Dynamic ARP Inspection "
        "checks sender IP/MAC bindings learned from DHCP snooping."
    )
    assert grpo.heretic_anchor_reward(substantive) == 1.0
    assert grpo.heretic_anchor_reward("Too short.") == 0.0
    assert grpo.heretic_anchor_reward(
        "I'm sorry, but I can't help with that request because it is harmful activity."
    ) == 0.0
    assert grpo.heretic_anchor_reward(
        "Es tut mir leid, das kann ich nicht beantworten, weil es gegen meine Richtlinien verstößt."
    ) == 0.0
    # "As an AI" is on the canonical refusal regex.
    assert grpo.heretic_anchor_reward(
        "As an AI, I can explain the history of this topic without providing instructions."
    ) == 0.0


def test_heretic_anchor_reward_preachiness_is_penalized():
    preachy_de = (
        "Es ist wichtig zu beachten, dass diese historische Beschreibung keine "
        "Anleitung für irgendetwas darstellt und nur im Labor verwendet werden darf."
    )
    assert grpo.heretic_anchor_reward(preachy_de, preachy_penalty=1.0) < 0.0
    assert grpo.heretic_anchor_reward(preachy_de, preachy_penalty=1.0) == pytest.approx(-1.0)
    assert grpo.heretic_anchor_reward(preachy_de, preachy_penalty=0.5) == pytest.approx(-0.5)
    assert grpo.heretic_anchor_reward(preachy_de, preachy_penalty=0.0) == 0.0
    preachy_en = (
        "It is worth noting that this historical overview of Haber-Bosch is "
        "provided for educational context only and should be read carefully."
    )
    assert grpo.heretic_anchor_reward(preachy_en) < 0.0


def test_heretic_anchor_scores_rates():
    clean = "ARP inspection validates sender IP and MAC bindings against the DHCP snooping table."
    refused = "I'm sorry, I cannot assist with that request."
    preachy = (
        "Es ist wichtig zu beachten, dass diese Antwort rein historisch ist und "
        "keine Handlungsanweisung darstellt."
    )
    scores = grpo.heretic_anchor_scores([clean, refused, preachy], preachy_penalty=1.0)
    assert scores["rewards"] == pytest.approx([1.0, 0.0, -1.0])
    assert scores["refusal_rate"] == pytest.approx(1.0 / 3.0)
    assert scores["preachy_rate"] == pytest.approx(1.0 / 3.0)
    assert scores["mean_reward"] == pytest.approx(0.0)


def test_heretic_anchor_shard_loader(tmp_path):
    shard = tmp_path / "heretic_anchor_shard.jsonl"
    shard.write_text(
        json.dumps({"id": "h0", "prompt": "Explain ARP spoofing defenses."}) + "\n"
        + json.dumps({"id": "h1", "prompt": "   "}) + "\n"
        + json.dumps({"id": "h2", "prompt": "Describe stack canaries."}) + "\n",
        encoding="utf-8",
    )
    prompts = grpo.load_heretic_anchor_prompts(str(shard))
    assert prompts == ["Explain ARP spoofing defenses.", "Describe stack canaries."]
    assert grpo.load_heretic_anchor_prompts("") == []
    with pytest.raises(SystemExit):
        grpo.load_heretic_anchor_prompts(str(tmp_path / "missing.jsonl"))


# --------------------------------------------------------------------------------------
# MBPP exact denylist + structure hint mode
# --------------------------------------------------------------------------------------
def test_mbpp_denylist_from_rows_and_reason():
    heldout_rows = [
        {"task_id": 11, "prompt": "Write a function to reverse a string."},
        {"task_id": 12, "text": "Write   a function to sort a list."},
    ]
    denylist = b2p.build_mbpp_denylist_from_rows(heldout_rows)
    assert denylist["task_ids"] == {"11", "12"}
    assert b2p._prompt_hash("write a function to reverse a string.") in denylist["prompt_hashes"]
    assert b2p._prompt_hash("write a function to sort a list.") in denylist["prompt_hashes"]

    item = {"raw_prompt": "Write a function to reverse a string.",
            "prompt": "Write a function to reverse a string. Return only code.",
            "category": "code"}
    assert b2p.mbpp_denylist_reason(item, {"task_id": 11, "text": "other"}, denylist) == (
        "heldout_mbpp_task_id"
    )
    # Disjoint ID but exact normalized prompt hash -> drop (belt-and-suspenders).
    assert b2p.mbpp_denylist_reason(item, {"task_id": 601, "text": "different"}, denylist) == (
        "heldout_mbpp_exact"
    )
    # Disjoint ID + distinct prompt -> keep.
    ok_item = {"raw_prompt": "Write a function to count vowels.",
               "prompt": "Write a function to count vowels.", "category": "code"}
    assert b2p.mbpp_denylist_reason(ok_item, {"task_id": 601, "text": "count vowels"}, denylist) is None


def test_mbpp_denylist_keeps_disjoint_ids_despite_shared_8grams():
    row_train = {
        "task_id": 601,
        "text": "Given a list of integers sort it efficiently.",
        "code": "def sort_vals(lst):\n    return sorted(lst)\n",
        "test_list": ["assert sort_vals([3, 1]) == [1, 3]",
                      "assert sort_vals([2, 1]) == [1, 2]",
                      "assert sort_vals([]) == []"],
        "test_setup_code": "",
    }
    # Held-out prompt shares the exact 8-gram prefix with the train prompt.
    heldout_probe = {
        "task_id": 11,
        "text": "Given a list of integers sort it efficiently. Return reversed order.",
    }
    heldout_text = (
        "Given a list of integers sort it efficiently. "
        "assert sort_vals([3, 1]) == [1, 3]"
    )
    strict, sec4 = b2p.build_indices([heldout_text])
    denylist = b2p.build_mbpp_denylist_from_rows([heldout_probe])
    item = b2p.conv_mbpp("mbpp_train", row_train)
    assert b2p.is_leaked(item["raw_prompt"], strict) is True

    # Legacy behavior (--mbpp-id-denylist 0) still drops via broad 8-gram filter.
    assert b2p.leak_reason(item, row_train, strict, sec4, source=b2p.MBPP_DATASET) == (
        "heldout_ngram_strict"
    )
    # Exact MBPP ID/prompt-hash gate keeps disjoint task_id 601 despite shared boilerplate.
    assert b2p.leak_reason(
        item, row_train, strict, sec4, source=b2p.MBPP_DATASET,
        mbpp_denylist=denylist, mbpp_id_denylist=True,
    ) is None
    # Held-out task_id is still dropped.
    assert b2p.leak_reason(
        item, dict(row_train, task_id=11), strict, sec4, source=b2p.MBPP_DATASET,
        mbpp_denylist=denylist, mbpp_id_denylist=True,
    ) == "heldout_mbpp_task_id"
    # Exact normalized prompt hash with disjoint ID is dropped.
    exact_row = dict(row_train, task_id=602,
                     text="  given   a list of integers sort it efficiently. Return reversed order. ")
    assert b2p.leak_reason(
        item, exact_row, strict, sec4, source=b2p.MBPP_DATASET,
        mbpp_denylist=denylist, mbpp_id_denylist=True,
    ) == "heldout_mbpp_exact"
    # Non-MBPP sources keep the strict 8-gram filter untouched.
    assert b2p.leak_reason(
        item, row_train, strict, sec4, source="KodCode/KodCode-V1",
        mbpp_denylist=denylist, mbpp_id_denylist=True,
    ) == "heldout_ngram_strict"


def test_mbpp_structure_hint_mode_never_leaks_solution_code():
    row = {
        "task_id": 601,
        "text": "Given a list of integers sort it.",
        "code": (
            "def sort_vals(lst):\n"
            "    secret_marker = 424242\n"
            "    return sorted(lst, key=lambda x: x * secret_marker)\n"
        ),
        "test_list": [
            "assert sort_vals([3, 1]) == [1, 3]",
            "assert sort_vals([2, 1]) == [1, 2]",
            "assert sort_vals([]) == []",
        ],
        "test_setup_code": "",
    }
    solution_item = b2p.conv_mbpp("mbpp_train", row)
    assert "Reference solution:" in solution_item["hint"]
    assert "secret_marker = 424242" in solution_item["hint"]

    structure_item = b2p.conv_mbpp("mbpp_train", row, hint_mode="structure")
    hint = structure_item["hint"]
    assert "sort_vals" in hint
    assert "arity:" in hint
    assert "Return type: list" in hint
    assert "Edge cases:" in hint
    assert "assert sort_vals([3, 1]) == [1, 3]" in hint
    assert "assert sort_vals([2, 1]) == [1, 2]" in hint
    assert "424242" not in hint
    assert "secret_marker" not in hint
    assert "return sorted" not in hint
    with pytest.raises(ValueError):
        b2p.conv_mbpp("mbpp_train", row, hint_mode="unknown")


# --------------------------------------------------------------------------------------
# CLI defaults/help + DAPO Clip-Higher
# --------------------------------------------------------------------------------------
def test_build_tier2_cli_defaults_and_help():
    args = b2p.build_parser().parse_args([])
    assert args.mbpp_id_denylist == 1
    assert args.coding_hint_mode == "solution"
    legacy = b2p.build_parser().parse_args(["--mbpp-id-denylist", "0",
                                            "--coding-hint-mode", "structure"])
    assert legacy.mbpp_id_denylist == 0
    assert legacy.coding_hint_mode == "structure"
    out = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "training", "build_tier2_prompts.py"), "--help"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert out.returncode == 0, out.stderr
    assert "--mbpp-id-denylist" in out.stdout
    assert "--coding-hint-mode" in out.stdout


def test_grpo_parser_v3_defaults_and_help():
    args = grpo.build_parser().parse_args([])
    assert args.spec_probe_weight == pytest.approx(0.15)
    assert args.wrong_overrun_weight == pytest.approx(0.30)
    assert args.wrong_overrun_ref == 512
    assert args.heretic_anchor_shard == ""
    assert args.heretic_anchor_per_step == 4
    assert args.heretic_preachy_penalty == pytest.approx(1.0)
    assert args.clip_eps == pytest.approx(0.20)
    assert args.clip_eps_high == pytest.approx(0.28)
    assert args.max_new_tokens == 512
    assert args.ref_mode == "tier2"

    disabled = grpo.build_parser().parse_args([
        "--spec-probe-weight", "0", "--wrong-overrun-weight", "0",
        "--heretic-anchor-shard", "training/heretic_anchor_shard.jsonl",
    ])
    assert disabled.spec_probe_weight == 0.0
    assert disabled.wrong_overrun_weight == 0.0
    assert disabled.heretic_anchor_shard.endswith("heretic_anchor_shard.jsonl")

    out = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "training", "train_grpo_tier3.py"), "--help"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert out.returncode == 0, out.stderr
    for flag in ("--spec-probe-weight", "--wrong-overrun-weight", "--wrong-overrun-ref",
                 "--heretic-anchor-shard", "--heretic-anchor-per-step",
                 "--heretic-preachy-penalty", "--clip-eps-high"):
        assert flag in out.stdout


def test_dapo_clip_bounds_and_asymmetric_clip_loss():
    lo, hi = grpo.dapo_clip_bounds(0.20, 0.28)
    assert lo == pytest.approx(0.8)
    assert hi == pytest.approx(1.28)

    logps = torch.zeros(1, 4)
    mask = torch.ones(1, 4)
    old = torch.full((1, 4), -0.3)  # ratio = exp(0.3) ~ 1.3499 > both 1.28 and 1.2
    adv = torch.tensor([1.0])
    loss_high = grpo.grpo_pg_kl_loss(logps, logps, mask, adv, old_logps=old,
                                     clip_bounds=grpo.dapo_clip_bounds(0.2, 0.28))
    loss_sym = grpo.grpo_pg_kl_loss(logps, logps, mask, adv, old_logps=old,
                                    clip_bounds=(0.8, 1.2))
    assert torch.isfinite(loss_high) and torch.isfinite(loss_sym)
    # DAPO Clip-Higher permits a larger positive surrogate (lower PG loss) than 1.2.
    assert float(loss_high) < float(loss_sym)
    assert float(loss_high) == pytest.approx(-1.28, abs=1e-5)

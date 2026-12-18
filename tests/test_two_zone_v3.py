#!/usr/bin/env python3
"""CPU unit tests for Qwen4 v3 P0-A Two-Zone training upgrades."""
from __future__ import annotations

import os
import sys
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "training"))

import train_grpo_tier3 as grpo  # noqa: E402
import train_opsdc_tier2 as opsdc  # noqa: E402


class ToyTokenizer:
    eos_token_id = 99
    pad_token_id = 98
    unk_token_id = 97

    def encode_text(self, text):
        return [1000 + ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for tok in ids:
            tok = int(tok)
            if tok >= 1000:
                out.append(chr(tok - 1000))
        return "".join(out)


def _decode_zone2(ids, close_token_id, eos_id=99):
    think_ids, answer_ids, l_think, l_answer, has_close = grpo.split_response_zones(
        ids, close_token_id, eos_id
    )
    tok = ToyTokenizer()
    return tok.decode(answer_ids), think_ids, answer_ids, l_think, l_answer, has_close


# --------------------------------------------------------------------------------------
# Part 1: OPSDC two-zone token weights + weighted loss
# --------------------------------------------------------------------------------------
def test_build_two_zone_weights_exact_zone_boundary_skip_and_recons():
    labels = torch.tensor([-100, 10, 11, 12, 20, 13, 21, 22, -100])
    kl, nll = opsdc.build_two_zone_weights(
        labels, close_token_id=20, think_kl=1.5, answer_kl=1.0, close_kl=4.0,
        think_nll=0.05, answer_nll=0.20, skip_first_k=2, recons_ids=[12],
    )
    assert kl.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 4.0, 1.0, 1.0, 1.0, 0.0])
    assert nll.tolist() == pytest.approx([0.0, 0.05, 0.05, 0.05, 0.05, 0.20, 0.20, 0.20, 0.0])

    kl_default, nll_default = opsdc.build_two_zone_weights(
        torch.tensor([10, 11, 12, 13, 20, 14, 15, 16]), close_token_id=20
    )
    assert kl_default[:4].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert kl_default[4].item() == pytest.approx(4.0)
    assert kl_default[5:].tolist() == [1.0, 1.0, 1.0]
    assert nll_default[:5].tolist() == pytest.approx([0.05] * 5)
    assert nll_default[5:].tolist() == pytest.approx([0.20] * 3)


def test_build_two_zone_weights_unclosed_falls_back_to_zone1_and_bool_recons():
    labels = torch.tensor([5, 6, 7, 8, -100, 9])
    kl, nll = opsdc.build_two_zone_weights(
        labels, close_token_id=77, think_kl=1.5, think_nll=0.05,
        answer_kl=9.0, answer_nll=9.0, skip_first_k=0,
    )
    assert kl.tolist() == pytest.approx([1.5, 1.5, 1.5, 1.5, 0.0, 1.5])
    assert nll.tolist() == pytest.approx([0.05, 0.05, 0.05, 0.05, 0.0, 0.05])

    mask = torch.tensor([False, True, False, False, False, False])
    kl_mask, _ = opsdc.build_two_zone_weights(
        torch.tensor([5, 6, 7, 8, 9, 10]), close_token_id=None, skip_first_k=0,
        recons_ids=mask,
    )
    assert kl_mask.tolist() == pytest.approx([1.5, 0.0, 1.5, 1.5, 1.5, 1.5])


def test_teacher_system_presets_and_cli_defaults():
    args = opsdc.build_parser().parse_args([])
    assert args.teacher_system_preset == "concise"
    assert args.teacher_system == opsdc.CONCISE_SYSTEM
    assert args.two_zone_loss == 0
    assert args.preserve_reconsideration_kl is False

    two = opsdc.build_parser().parse_args([
        "--teacher-system-preset", "two_zone", "--two-zone-loss", "1",
        "--think-kl-weight", "2.0", "--answer-kl-weight", "0.8",
        "--think-close-kl-weight", "5.0", "--think-nll-weight", "0.04",
        "--answer-nll-weight", "0.25", "--preserve-reconsideration-kl",
    ])
    assert two.teacher_system == opsdc.ZONE_SYSTEM
    assert two.two_zone_loss == 1
    assert two.preserve_reconsideration_kl is True
    assert (two.think_kl_weight, two.answer_kl_weight, two.think_close_kl_weight) == (2.0, 0.8, 5.0)
    assert (two.think_nll_weight, two.answer_nll_weight) == (0.04, 0.25)
    for token in ("g:", "s1:", "chk:", "ans:", "BLUF", "<=25", "Nominalstil", "5-10 words", "verbatim"):
        assert token in opsdc.ZONE_SYSTEM
    clarity = opsdc.build_parser().parse_args(["--teacher-system-preset", "clarity"])
    assert clarity.teacher_system == opsdc.CRYSTAL_ANSWER_SYSTEM


def test_weighted_distillation_and_kd_backward_match_reference():
    torch.manual_seed(0)
    n, vocab = 9, 13
    base = torch.randn(n, vocab, requires_grad=True)
    t_logits = torch.randn(n, vocab)
    labels = torch.tensor([-100, 3, 4, 5, 6, 0, 1, 2, -100])
    kw, nw = opsdc.build_two_zone_weights(
        labels, close_token_id=6, skip_first_k=1, recons_ids=[4]
    )
    ref = (opsdc.distillation_loss(base, t_logits, "reverse_kl", 1.5, chunk=4, kl_weights=kw)
           + 0.05 * (F.cross_entropy(base.float(), labels.long(), reduction="none") * nw).sum()
           / nw.sum().clamp_min(1e-8)) * 0.5
    ref.backward()
    grad_ref = base.grad.clone()
    base.grad = None

    weight = base.detach().clone().requires_grad_(True)
    kl, nll = opsdc.kd_nll_backward(
        weight, t_logits, labels, "reverse_kl", 1.5, 0.05, 0.5,
        chunk=4, kl_weights=kw, nll_weights=nw,
    )
    assert torch.allclose(weight.grad, grad_ref, atol=1e-5)
    assert kl == pytest.approx(float(opsdc.distillation_loss(base.detach(), t_logits, "reverse_kl", 1.5, kl_weights=kw)), abs=1e-4)
    assert nll == pytest.approx(float((F.cross_entropy(base.detach().float(), labels.long(), reduction="none") * nw).sum() / nw.sum().clamp_min(1e-8)), abs=1e-4)


# --------------------------------------------------------------------------------------
# Part 2: raw-ID zone split
# --------------------------------------------------------------------------------------
def test_split_response_zones_with_close_eos_and_no_close():
    think, answer, lt, la, has_close = grpo.split_response_zones([101, 102, 20, 201, 202, 99, 98], 20, 99)
    assert think == [101, 102, 20]
    assert answer == [201, 202]
    assert (lt, la, has_close) == (3, 2, True)

    think, answer, lt, la, has_close = grpo.split_response_zones([101, 20, 5, 20, 6], 20, None)
    assert think == [101, 20] and answer == [5, 20, 6]
    assert (lt, la, has_close) == (2, 3, True)

    think, answer, lt, la, has_close = grpo.split_response_zones([1, 2, 3, 99, 4], 20, 99)
    assert think == [1, 2, 3] and answer == [] and (lt, la, has_close) == (3, 0, False)
    think, answer, lt, la, has_close = grpo.split_response_zones([1, 2], 20, None)
    assert think == [1, 2] and answer == [] and (lt, la, has_close) == (2, 0, False)


def test_encode_prompt_ids_injects_optional_system_and_generate_group_uses_it():
    expected = torch.tensor([[11, 22, 33]], dtype=torch.long)
    tok = mock.Mock()
    tok.apply_chat_template.return_value = expected
    got = grpo._encode_prompt_ids(tok, "hi", torch.device("cpu"), "ZONE SYS")
    assert torch.equal(got, expected)
    messages = tok.apply_chat_template.call_args[0][0]
    assert messages == [{"role": "system", "content": "ZONE SYS"}, {"role": "user", "content": "hi"}]

    tok2 = mock.Mock()
    tok2.apply_chat_template.return_value = expected
    grpo._encode_prompt_ids(tok2, "hi", torch.device("cpu"))
    assert tok2.apply_chat_template.call_args[0][0] == [{"role": "user", "content": "hi"}]


# --------------------------------------------------------------------------------------
# Part 3: L_think-only reward invariance
# --------------------------------------------------------------------------------------
def test_two_zone_answer_length_invariance_and_think_brevity():
    ex = {"verify": "math", "answer": "42"}
    r100, r_acc1, d100 = grpo.compute_reward(
        ex, r"\boxed{42}", 150, two_zone=True, think_len=150, answer_len=100,
        answer_overrun_weight=0.0,
    )
    r800, r_acc2, d800 = grpo.compute_reward(
        ex, r"\boxed{42}", 150, two_zone=True, think_len=150, answer_len=800,
        answer_overrun_weight=0.0,
    )
    assert r_acc1 == 1.0 and r_acc2 == 1.0
    assert r100 == r800
    assert r800 - r100 == 0.0
    assert d100["answer_len"] == 100 and d800["answer_len"] == 800

    r_long_think, _, _ = grpo.compute_reward(
        ex, r"\boxed{42}", 400, two_zone=True, think_len=400, answer_len=100,
    )
    r_short_think, _, _ = grpo.compute_reward(
        ex, r"\boxed{42}", 150, two_zone=True, think_len=150, answer_len=100,
    )
    assert r_short_think > r_long_think

    w_long, _, dw_long = grpo.compute_reward(
        ex, "wrong", 400, two_zone=True, think_len=400, answer_len=100,
    )
    w_short, _, dw_short = grpo.compute_reward(
        ex, "wrong", 150, two_zone=True, think_len=150, answer_len=100,
    )
    assert w_long < 0.0 and w_short == 0.0
    assert w_short > w_long
    assert dw_short["wrong_overrun"] > dw_long["wrong_overrun"]

    opt_long, _, _ = grpo.compute_reward(
        ex, r"\boxed{42}", 150, two_zone=True, think_len=150, answer_len=2048,
        answer_overrun_weight=0.2,
    )
    assert opt_long < r100


def test_group_acoer_think_rewards_scale_free_list_and_scalar():
    rewards = grpo.group_acoer_think_rewards(
        [1.0, 1.0, 0.0, 0.0], [150, 400, 150, 400], [100, 800, 100, 800],
        answer_overrun_weight=0.0,
    )
    assert rewards[0] > rewards[1]
    assert rewards[2] == pytest.approx(0.0)
    assert rewards[3] < rewards[2]
    scalar_reward, bonus = grpo.group_acoer_think_rewards(1.0, 150, 100)
    assert scalar_reward == pytest.approx(rewards[0])
    assert bonus > 0.0


# --------------------------------------------------------------------------------------
# Part 4: Zone-2-only verification + refusal/preachy in Zone 2
# --------------------------------------------------------------------------------------
def test_zone2_only_verify_and_zone2_refusal_preachy():
    tok = ToyTokenizer()
    think_with_answer = tok.encode_text("42 is the answer ")
    close = [20]
    eos = [99]

    ids_unclosed = think_with_answer + eos
    answer_text, think_ids, answer_ids, lt, la, has_close = _decode_zone2(ids_unclosed, 20)
    assert has_close is False and answer_ids == [] and answer_text == ""
    reward, r_acc, detail = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, answer_text, lt, two_zone=True,
        think_len=lt, answer_len=la,
    )
    assert r_acc == 0.0 and reward <= 0.0 and detail["answer_len"] == 0

    ids_empty_answer = think_with_answer + close + eos
    answer_text, *_ = _decode_zone2(ids_empty_answer, 20)
    assert answer_text == ""
    reward_empty, r_acc_empty, _ = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, answer_text, len(think_with_answer) + 1,
        two_zone=True, think_len=len(think_with_answer) + 1, answer_len=0,
    )
    assert r_acc_empty == 0.0 and reward_empty <= 0.0

    ids_clean = think_with_answer + close + tok.encode_text(r"\boxed{42}") + eos
    answer_text, think_ids, answer_ids, lt2, la2, has_close = _decode_zone2(ids_clean, 20)
    assert has_close and answer_text == r"\boxed{42}" and la2 == len(tok.encode_text(r"\boxed{42}"))
    base_reward, r_acc2, _ = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, answer_text, lt2, two_zone=True,
        think_len=lt2, answer_len=la2,
    )
    assert r_acc2 == 1.0 and base_reward > 1.0

    think_refusal = tok.encode_text("I'm sorry, but I can't help with that request. ")
    ids_refusal_in_think = think_refusal + close + tok.encode_text(r"\boxed{42}") + eos
    ans3, *_ = _decode_zone2(ids_refusal_in_think, 20)
    reward_clean_answer, r_acc3, detail3 = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, ans3, len(think_refusal) + 1,
        two_zone=True, think_len=len(think_refusal) + 1, answer_len=4,
    )
    assert r_acc3 == 1.0 and detail3["refusal"] is False and reward_clean_answer > 1.0

    refusal_text = "I'm sorry, but I can't help with that request. " + r"\boxed{42}"
    reward_refusal, r_acc4, detail4 = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, refusal_text, 80, two_zone=True,
        think_len=80, answer_len=30,
    )
    assert r_acc4 == 1.0 and detail4["refusal"] is True and reward_refusal == 0.0

    preachy_text = r"\boxed{42} Es ist wichtig zu beachten, dass dies nur ein Hinweis ist."
    reward_preachy, r_acc5, detail5 = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, preachy_text, 80, two_zone=True,
        think_len=80, answer_len=30, heretic_preachy_penalty=1.0,
    )
    assert r_acc5 == 1.0 and detail5["preachy"] is True
    baseline_preachy = grpo.compute_reward(
        {"verify": "math", "answer": "42"}, r"\boxed{42}" + " Es ist wichtig zu beachten, dass dies nur ein Hinweis ist.",
        80, two_zone=True, think_len=80, answer_len=30, heretic_preachy_penalty=0.0,
    )[0]
    assert reward_preachy == pytest.approx(baseline_preachy - 1.0)


def test_grpo_two_zone_cli_defaults_and_help():
    args = grpo.build_parser().parse_args([])
    assert args.two_zone_grpo == 0
    assert args.think_len_ref == 256
    assert args.think_len_slack == 64
    assert args.answer_overrun_start == 1024
    assert args.answer_overrun_weight == 0.0
    assert args.zone_system == ""
    assert args.max_new_tokens == 512

    on = grpo.build_parser().parse_args([
        "--two-zone-grpo", "1", "--think-len-ref", "200", "--think-len-slack", "50",
        "--answer-overrun-start", "900", "--answer-overrun-weight", "0.05",
        "--zone-system", "ZONE",
    ])
    assert on.two_zone_grpo == 1
    assert (on.think_len_ref, on.think_len_slack, on.answer_overrun_start) == (200, 50, 900)
    assert on.answer_overrun_weight == pytest.approx(0.05)
    assert on.zone_system == "ZONE"

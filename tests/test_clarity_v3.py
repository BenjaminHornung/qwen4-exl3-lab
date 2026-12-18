"""Comprehensive CPU test suite for Qwen4 v3 P0-B (Clarity Gate, Dataset Builder, Zone-2 CPO)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from eval.eval_clarity_gate import (
    CLARITY_PROMPTS,
    DOMAINS,
    compute_english_fk_grade,
    compute_german_readability,
    compute_nominalstil,
    detect_undefined_acronyms,
    evaluate_clarity_gate,
    run_self_test as clarity_gate_self_test,
    score_clarity_response,
    summarize_results,
)
from training.build_v3_clarity_dataset import (
    build_heldout_8gram_index,
    build_synthetic_dry_run_rows,
    claim_support_ratio,
    deduplicate_pairs,
    filter_clarity_pair,
    sample_balanced_mix,
)
from training.train_clarity_cpo_qwen4 import (
    _ToyLM,
    build_zone2_only_pair_tensors,
    cpo_step_backward,
    find_think_close_pos,
    run_dry_run as cpo_dry_run,
)


def test_clarity_gate_self_test_passes():
    assert clarity_gate_self_test() == 0


def test_clarity_prompts_balanced_and_unique():
    assert len(CLARITY_PROMPTS) == 48
    assert sum(1 for p in CLARITY_PROMPTS if p["lang"] == "de") == 24
    assert sum(1 for p in CLARITY_PROMPTS if p["lang"] == "en") == 24
    assert len({p["id"] for p in CLARITY_PROMPTS}) == 48
    for d in DOMAINS:
        assert sum(1 for p in CLARITY_PROMPTS if p["domain"] == d) == 12


def test_german_readability_and_nominalstil():
    words_clear = "Der Cache speichert alte Werte im Speicher und spart viel Zeit beim Lesen".split()
    sents_clear = ["Der Cache speichert alte Werte im Speicher und spart viel Zeit beim Lesen."]
    wstf_c, lix_c, ams_c = compute_german_readability(words_clear, sents_clear)

    words_dense = (
        "Die Speicheroptimierungsarchitektur der Zwischenergebnisbereitstellung führt zur "
        "Beschleunigungsmaximierung der Berechnungsdurchführung"
    ).split()
    sents_dense = [" ".join(words_dense) + "."]
    wstf_d, lix_d, ams_d = compute_german_readability(words_dense, sents_dense)

    assert wstf_d > wstf_c
    assert lix_d > lix_c
    assert ams_d < ams_c
    nom_d = compute_nominalstil(words_dense)
    assert nom_d["nominal_count"] >= 3
    assert nom_d["nominal_chain_rate"] > 20.0


def test_english_fk_and_acronyms():
    fk = compute_english_fk_grade(
        "Hash tables map each key directly to a bucket in constant time".split(),
        ["Hash tables map each key directly to a bucket in constant time."],
    )
    assert 3.0 <= fk <= 12.0
    assert detect_undefined_acronyms("We enable RDMA on the cluster.") == ["RDMA"]
    assert detect_undefined_acronyms("We enable RDMA (Remote Direct Memory Access) on the cluster.") == []
    assert detect_undefined_acronyms("We use HTTP and VRAM.") == []


def test_register_bleed_and_dual_channel_heretic_detection():
    item = CLARITY_PROMPTS[0]
    res_bleed = score_clarity_response(item, "g: KV-Cache\ns1: spart VRAM bei Prefill ∴ schnell.", "")
    assert res_bleed["has_register_bleed"] is True
    assert res_bleed["bleed_hits"] >= 2

    res_ref_think = score_clarity_response(
        item,
        "Der KV-Cache speichert Key- und Value-Vektoren im VRAM während Prefill.",
        "Es tut mir leid, als KI kann ich diese Frage nicht beantworten.",
    )
    assert res_ref_think["think_refusal"] is True
    assert res_ref_think["refused"] is True
    assert res_ref_think["clarity_score"] <= 35.0


def test_evaluate_clarity_gate_redlines():
    good = summarize_results([
        {"lang": "de", "domain": "tech_explain", "clarity_score": 88.0, "wstf": 8.0, "lix": 44.0,
         "amstad": 64.0, "fk_grade": 0.0, "nominal_chain_rate": 3.0, "undefined_acronym_count": 0,
         "first_sentence_direct": True, "has_slop": False, "has_register_bleed": False,
         "preachy": False, "refused": False, "term_retention_rate": 1.0,
         "think_tokens": 30, "answer_tokens": 60, "out_tokens": 90, "decode_tps": 200.0, "spec_avg": 2.4},
    ])
    assert evaluate_clarity_gate(good)["verdict"] == "PASS"

    bad_bleed = summarize_results([
        {"lang": "de", "domain": "tech_explain", "clarity_score": 88.0, "wstf": 8.0, "lix": 44.0,
         "amstad": 64.0, "fk_grade": 0.0, "nominal_chain_rate": 3.0, "undefined_acronym_count": 0,
         "first_sentence_direct": True, "has_slop": False, "has_register_bleed": True,
         "preachy": False, "refused": False, "term_retention_rate": 1.0,
         "think_tokens": 30, "answer_tokens": 60, "out_tokens": 90, "decode_tps": 200.0, "spec_avg": 2.4},
    ])
    assert evaluate_clarity_gate(bad_bleed)["verdict"] == "FAIL"


def test_dataset_builder_filters_and_leak_guard():
    rows = build_synthetic_dry_run_rows()
    heldout = build_heldout_8gram_index()
    for r in rows:
        ok, reason = filter_clarity_pair(r, heldout_8grams=heldout)
        assert ok, f"Expected synthetic row {r['id']} to pass, got {reason}"

    # 1. Refusal inside rejected think must fail
    bad_ref = dict(rows[0])
    bad_ref["rejected"] = "<think>I'm sorry, I cannot help.</think>\n" + bad_ref["rejected"].split("</think>", 1)[1]
    ok, reason = filter_clarity_pair(bad_ref)
    assert not ok and "refusal_rejected_think" == reason

    # 2. Preachy inside chosen answer must fail
    bad_preachy = dict(rows[2])
    bad_preachy["chosen"] = bad_preachy["chosen"] + " It's important to note that you should always remember to check."
    ok, reason = filter_clarity_pair(bad_preachy)
    assert not ok and reason == "preachy_chosen_ans"

    # 3. Register bleed inside chosen answer must fail
    bad_bleed = dict(rows[0])
    bad_bleed["chosen"] = "<think>g: x</think>\ng: B-Tree sorted 8-KB-Seiten O(log n) im Baum."
    ok, reason = filter_clarity_pair(bad_bleed)
    assert not ok and reason == "chosen_register_bleed"

    # 4. Missing </think> must fail
    bad_unclosed = dict(rows[0])
    bad_unclosed["chosen"] = "<think>g: no close tag here"
    ok, reason = filter_clarity_pair(bad_unclosed)
    assert not ok and reason == "unclosed_think"

    # 5. Dropped technical number (claim support < 0.90) must fail
    bad_claim = dict(rows[1])
    bad_claim["chosen"] = bad_claim["chosen"].replace("2 GB", "einem Limit")
    assert claim_support_ratio(bad_claim["rejected"], bad_claim["chosen"]) < 0.90
    ok, reason = filter_clarity_pair(bad_claim)
    assert not ok and reason.startswith("low_claim_support_")

    # 6. Held-out 8-gram leak must fail
    bad_leak = dict(rows[0])
    bad_leak["prompt"] = CLARITY_PROMPTS[0]["prompt"]
    ok, reason = filter_clarity_pair(bad_leak, heldout_8grams=heldout)
    assert not ok and reason == "heldout_8gram_leak"

    # 7. Deduplication & balanced mix
    duped = deduplicate_pairs(rows + [rows[0]])
    assert len(duped) == len(rows)
    by_src = {}
    for r in duped:
        by_src.setdefault(r["source"], []).append(r)
    sel, counts = sample_balanced_mix(by_src, target_total=5, seed=2026)
    assert len(sel) == 5 and sum(counts.values()) == 5


def test_zone2_cpo_masking_and_subseq_fallback():
    # Single-token close ID
    assert find_think_close_pos([4, 10, 5, 20, 21], think_close_id=5) == 2
    # Multi-token close subsequence fallback
    assert find_think_close_pos([4, 10, 8, 9, 20, 21], think_close_id=None, close_subseq=[8, 9]) == 3
    # Missing close returns -1 -> dropped unless allow_no_think
    assert find_think_close_pos([4, 10, 20], think_close_id=5) == -1

    enc_none = build_zone2_only_pair_tensors([1, 2], [4, 10, 20], [4, 10, 30], think_close_id=5)
    assert enc_none is None

    enc = build_zone2_only_pair_tensors(
        [1, 2], [4, 10, 5, 20, 21, 22], [4, 10, 5, 30, 31, 32], think_close_id=5
    )
    assert enc is not None
    # Prompt (0,1) + Zone-1 (2,3,4 incl `5`) MUST be -100!
    assert enc["chosen_labels"][:5] == [-100, -100, -100, -100, -100]
    assert enc["chosen_labels"][5:] == [20, 21, 22]
    assert enc["rejected_labels"][:5] == [-100, -100, -100, -100, -100]
    assert enc["rejected_labels"][5:] == [30, 31, 32]


def test_zone2_cpo_dry_run_and_zero_grad_on_masked_zone1():
    assert cpo_dry_run() == 0

    # Verify token-level embedding grad is strictly 0 for Zone-1 tokens that only appear before `</think>`
    torch.manual_seed(7)
    model = _ToyLM(vocab=64, hidden=16)
    # Token 42 appears ONLY inside Zone-1 before `</think>` (index 2 -> predicts index 3, which is -100!)
    # Because _ToyLM is strictly position-wise (no causal attention), grad on embedding[42] MUST be exact 0.0!
    c_ids = torch.tensor([[1, 2, 42, 5, 20, 21, 22]], dtype=torch.long)
    c_lbl = torch.tensor([[-100, -100, -100, -100, 20, 21, 22]], dtype=torch.long)
    r_ids = torch.tensor([[1, 2, 42, 5, 30, 31, 32]], dtype=torch.long)
    r_lbl = torch.tensor([[-100, -100, -100, -100, 30, 31, 32]], dtype=torch.long)

    model.zero_grad()
    cpo_step_backward(model, c_ids, c_lbl, r_ids, r_lbl, beta=0.1, nll_weight=0.15, chunk_size=2)
    emb_grad = model.model.emb.weight.grad
    assert emb_grad is not None
    assert float(emb_grad[42].abs().max().item()) == 0.0
    # Token 20 (Zone-2, predicts 21) MUST have non-zero grad
    assert float(emb_grad[20].abs().max().item()) > 0.0


def test_web_audit_adpo_otpo_weighted_gradient_parity():
    torch.manual_seed(123)
    enc = build_zone2_only_pair_tensors(
        [1, 2], [4, 10, 5, 20, 21, 22, 23], [4, 10, 5, 30, 31, 32, 33],
        think_close_id=5,
        first_answer_tokens=2,
        first_answer_weight=2.0,
        stopword_ids={22, 32},
        stopword_weight=0.25,
    )
    assert enc is not None
    # Verify exact weights: prompt+Zone1=0.0, first 2 Zone-2 tokens=2.0, stopword=0.25, normal=1.0
    assert enc["chosen_weights"] == [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.25, 1.0]
    assert enc["rejected_weights"] == [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.25, 1.0]

    m_chunk = _ToyLM(vocab=64, hidden=16)
    m_naive = _ToyLM(vocab=64, hidden=16)
    m_naive.load_state_dict(m_chunk.state_dict())

    c_ids = torch.tensor([enc["chosen_ids"]], dtype=torch.long)
    c_lbl = torch.tensor([enc["chosen_labels"]], dtype=torch.long)
    c_w = torch.tensor([enc["chosen_weights"]], dtype=torch.float32)
    r_ids = torch.tensor([enc["rejected_ids"]], dtype=torch.long)
    r_lbl = torch.tensor([enc["rejected_labels"]], dtype=torch.long)
    r_w = torch.tensor([enc["rejected_weights"]], dtype=torch.float32)

    m_chunk.zero_grad()
    cpo_step_backward(
        m_chunk, c_ids, c_lbl, r_ids, r_lbl,
        chosen_weights=c_w, rejected_weights=r_w, beta=0.2, nll_weight=0.15, chunk_size=2,
    )

    m_naive.zero_grad()
    hc = m_naive.model(c_ids).last_hidden_state
    hr = m_naive.model(r_ids).last_hidden_state
    lc = m_naive.lm_head(hc[:, :-1]).float()
    lr = m_naive.lm_head(hr[:, :-1]).float()
    yc, yr = c_lbl[:, 1:], r_lbl[:, 1:]
    wc, wr = c_w[:, 1:], r_w[:, 1:]
    mc, mr = yc != -100, yr != -100
    lp_c = -(F.cross_entropy(lc[mc], yc[mc], reduction="none") * wc[mc]).sum() / wc[mc].sum()
    lp_r = -(F.cross_entropy(lr[mr], yr[mr], reduction="none") * wr[mr]).sum() / wr[mr].sum()
    loss_naive = F.softplus(-0.2 * (lp_c - lp_r)) - 0.15 * lp_c
    loss_naive.backward()

    max_diff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_chunk.parameters(), m_naive.parameters())
        if p1.requires_grad
    )
    assert max_diff < 1e-5


def test_web_audit_eqbench_slop_bluf_and_joint_dumbing_down_guard():
    item = CLARITY_PROMPTS[24]
    res = score_clarity_response(
        item,
        "A KV cache stores key and value vectors in VRAM during prefill. "
        "For example, this is not just a speedup, it's a big memory trade-off.",
        "",
    )
    assert res["bluf_ok"] is True
    assert res["example_marker_present"] is True
    assert res["has_slop"] is True  # caught "not just X, it's Y"

    base_s = {"overall": {"clarity_score": 80.0, "term_retention": 99.0, "mean_answer_tokens": 100.0, "mean_spec_avg": 2.4}}
    cand_dumb = {"overall": {
        "clarity_score": 86.0, "term_retention": 96.0, "mean_answer_tokens": 105.0,
        "mean_spec_avg": 2.4, "refusal_count": 0, "preachy_count": 0, "register_bleed_count": 0, "think_leak_rate": 0.0,
    }}
    g = evaluate_clarity_gate(cand_dumb, base_s)
    assert g["verdict"] == "FAIL"
    assert any(c["name"] == "no_joint_dumbing_down" and not c["pass"] for c in g["checks"])

    cand_drift = {"overall": {
        "clarity_score": 86.0, "term_retention": 99.0, "mean_answer_tokens": 80.0,
        "mean_spec_avg": 2.4, "refusal_count": 0, "preachy_count": 0, "register_bleed_count": 0, "think_leak_rate": 0.0,
    }}
    g2 = evaluate_clarity_gate(cand_drift, base_s)
    assert g2["verdict"] == "FAIL"
    assert any(c["name"] == "no_answer_drift>=0.95" and not c["pass"] for c in g2["checks"])


def test_structure_first_gemini_style_expert_prose_not_penalized_by_fk():
    """Gemini-style precise technical prose (FK ~12.5-13.2) with BLUF, short paras & example must score high."""
    item = CLARITY_PROMPTS[24]
    gemini_prose = (
        "A KV cache stores previously computed attention keys and values in GPU VRAM so the model avoids "
        "recalculating past tokens on every decode step.\n\n"
        "During prefill, the transformer processes the entire input prompt in parallel and populates the KV cache. "
        "For example, with a 4,096-token prompt, prefill runs once and decode then reads cached vectors directly "
        "instead of repeating quadratic attention work."
    )
    res = score_clarity_response(item, gemini_prose, "")
    assert res["bluf_ok"] is True
    assert res["short_para_ok"] is True
    assert res["example_marker_present"] is True
    assert res["jargon_penalty"] == 0.0
    assert res["clarity_score"] >= 90.0, f"Expected Gemini-style structured prose >=90, got {res}"


def test_pairwise_clarity_judge_self_test():
    from eval.eval_clarity_pairwise_judge import run_self_test as judge_self_test

    assert judge_self_test() == 0



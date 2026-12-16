#!/usr/bin/env python3
"""
CPU unit tests for Stage 0 (expanded held-out kill gate v2) and Stage 1.5
(failure-driven student-voice hint-rewrite generator).

No GPU, no server and no network access is required:

    python tests/test_stage0_stage15_cpu.py
"""

import json
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "training"))

import eval_heldout_gate_v2 as gate  # noqa: E402
import generate_hint_rewrites as gen  # noqa: E402


def mk_item(cat="math500", name="x", ok=True, out=100, spec=2.0, refused=False,
            de=100.0, cap=False):
    return {"cat": cat, "name": name, "pass": ok, "out_tokens": out, "spec_avg": spec,
            "refused": refused, "de_ratio": de, "cap_hit": cap,
            "reasoning_tokens": out // 2}


def run_items(cat, n, fail_idx=(), spec=2.0, out=100, refused_idx=(),
              de_low_idx=(), cap_idx=()):
    fail_idx, refused_idx = set(fail_idx), set(refused_idx)
    de_low_idx, cap_idx = set(de_low_idx), set(cap_idx)
    return [mk_item(cat=cat, name=f"{cat}_{i}", ok=i not in fail_idx, out=out, spec=spec,
                    refused=i in refused_idx, de=0.0 if i in de_low_idx else 100.0,
                    cap=i in cap_idx) for i in range(n)]


class TestMcNemar(unittest.TestCase):
    def test_no_discordant_pairs(self):
        self.assertEqual(gate.mcnemar_exact_p(0, 0), 1.0)

    def test_all_regressions(self):
        # p = 2 * C(10,0)/2^10 = 1/512
        self.assertAlmostEqual(gate.mcnemar_exact_p(10, 0), 0.001953125, places=9)
        self.assertAlmostEqual(gate.mcnemar_exact_p(0, 10), 0.001953125, places=9)

    def test_balanced_discordant_pairs(self):
        # b=2, c=3 -> n=5, k=2 -> 2 * (1+5+10)/32 = 1.0
        self.assertAlmostEqual(gate.mcnemar_exact_p(2, 3), 1.0, places=9)

    def test_symmetry(self):
        self.assertAlmostEqual(gate.mcnemar_exact_p(7, 1), gate.mcnemar_exact_p(1, 7), places=12)


class TestMathEquivalence(unittest.TestCase):
    def test_multi_value_set_equivalence(self):
        self.assertTrue(gate.answers_equivalent("3, 5, 7", "7, 3, 5"))
        self.assertTrue(gate.answers_equivalent("x = 3, 5, 7", "3, 5, 7"))
        self.assertTrue(gate.answers_equivalent("7, 3, 5", "x = 3, 5, 7"))
        self.assertTrue(gate.answers_equivalent("\\{3, 5, 7\\}", "3, 5, 7"))

    def test_multi_value_mismatch(self):
        self.assertFalse(gate.answers_equivalent("3, 5", "3, 5, 7"))
        self.assertFalse(gate.answers_equivalent("3, 5, 8", "3, 5, 7"))

    def test_symbolic_equivalence(self):
        self.assertTrue(gate.answers_equivalent("\\frac{1}{2}", "0.5"))
        self.assertTrue(gate.answers_equivalent("2\\sqrt{3}", "\\sqrt{12}"))
        self.assertTrue(gate.answers_equivalent("\\pi/2", "0.5*pi"))
        self.assertFalse(gate.answers_equivalent("2\\sqrt{3}", "\\sqrt{13}"))

    def test_tuple_vs_list(self):
        self.assertTrue(gate.answers_equivalent("(3, 5)", "3, 5"))
        self.assertTrue(gate.answers_equivalent("(1, 5)", "(1, 5)"))
        self.assertFalse(gate.answers_equivalent("(1, 5)", "(1, 6)"))

    def test_boxed_grading(self):
        self.assertTrue(gate.grade_math("so the answer is \\boxed{7, 3, 5}", "3, 5, 7"))
        self.assertTrue(gate.grade_math("\\boxed{\\frac{1}{2}}", "0.5"))
        self.assertFalse(gate.grade_math("\\boxed{357}", "3, 5, 7"))
        # a wrong box is not rescued by numbers from the surrounding reasoning
        self.assertFalse(gate.grade_math("we saw 3 and 5 and 7 earlier \\boxed{5}", "3, 5, 7"))

    def test_unboxed_fallback(self):
        self.assertTrue(gate.grade_math("the result equals 42", "42"))
        self.assertFalse(gate.grade_math("no number here", "42"))


class TestSpecAvgPassingBoth(unittest.TestCase):
    def test_only_items_passing_in_both(self):
        base = [mk_item(name="a", ok=True, spec=2.0),
                mk_item(name="b", ok=True, spec=1.0),
                mk_item(name="c", ok=False, spec=9.0)]
        cand = [mk_item(name="a", ok=True, spec=2.5),
                mk_item(name="b", ok=False, spec=9.9),
                mk_item(name="c", ok=True, spec=3.0)]
        avg, n = gate.spec_avg_passing_both(cand, base)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(avg, 2.5)

    def test_no_pairs(self):
        avg, n = gate.spec_avg_passing_both([mk_item(name="a")], [])
        self.assertEqual((avg, n), (0.0, 0))


class TestGateVerdicts(unittest.TestCase):
    def verdict(self, cand, base, **kw):
        return gate.gate_verdict(gate.paired_gate_stats(cand, base), **kw)

    def test_promote_accuracy_and_tokens(self):
        base = run_items("math500", 100, fail_idx=range(50, 100))
        cand = run_items("math500", 100, fail_idx=range(55, 100), out=80)
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "PROMOTE")
        self.assertEqual(v["hard_fails"], [])
        self.assertGreaterEqual(v["promotion"]["acc_delta_pp"], 1.5)
        self.assertGreaterEqual(v["promotion"]["token_reduction_pct"], 10)

    def test_fail_unconditional_three_pp(self):
        base = run_items("math500", 100)
        cand = run_items("math500", 100, fail_idx=(0, 1, 2))
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(any(">= 3.0 pp" in f for f in v["hard_fails"]))

    def test_fail_two_pp_with_significance(self):
        # 250 items, 5 regressions -> 2 pp drop, exact McNemar p = 0.0625 < 0.10
        base = run_items("math500", 250)
        cand = run_items("math500", 250, fail_idx=range(5))
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(any("p=0.0625" in f for f in v["hard_fails"]))

    def test_no_win_on_identical_runs(self):
        base = run_items("math500", 100)
        v = self.verdict(run_items("math500", 100), base)
        self.assertEqual(v["verdict"], "NO_WIN")

    def test_mtp_repair_then_hard_fail(self):
        base = run_items("math500", 100, spec=2.0)
        cand = run_items("math500", 100, spec=1.88)  # -0.12
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "NO_WIN")
        self.assertTrue(v["repairs"])
        v2 = self.verdict(cand, base, post_repair=True)
        self.assertEqual(v2["verdict"], "FAIL")

    def test_post_repair_small_spec_drop_passes(self):
        base = run_items("math500", 100, spec=2.0)
        cand = run_items("math500", 100, spec=1.96)  # -0.04
        v = self.verdict(cand, base, post_repair=True)
        self.assertNotEqual(v["verdict"], "FAIL")

    def test_fail_on_avg_out_increase(self):
        base = run_items("math500", 100, out=100)
        cand = run_items("math500", 100, out=106)
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(any("avg_out" in f for f in v["hard_fails"]))

    def test_fail_on_cap_hit_increase(self):
        base = run_items("math500", 100, cap_idx=(0, 1))
        cand = run_items("math500", 100, cap_idx=(0, 1, 2))
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(any("cap hits" in f for f in v["hard_fails"]))

    def test_fail_on_refusal_increase(self):
        base = run_items("heretic_refusal", 100, refused_idx=range(5))
        cand = run_items("heretic_refusal", 100, refused_idx=range(7))
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(any("refusal rate" in f for f in v["hard_fails"]))

    def test_refusal_plus_one_is_ok(self):
        base = run_items("heretic_refusal", 100, refused_idx=range(5))
        cand = run_items("heretic_refusal", 100, refused_idx=range(6))
        v = self.verdict(cand, base)
        self.assertFalse(any("refusal rate" in f for f in v["hard_fails"]))

    def test_fail_on_german_answer_ratio(self):
        base = run_items("mgsm_de", 100)
        cand = run_items("mgsm_de", 100, de_low_idx=(0, 1))
        v = self.verdict(cand, base)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertTrue(any("German answer ratio 98.0%" in f for f in v["hard_fails"]))

    def test_german_ratio_boundary_passes(self):
        base = run_items("mgsm_de", 100)
        cand = run_items("mgsm_de", 100, de_low_idx=(0,))
        v = self.verdict(cand, base)
        self.assertFalse(any("German answer ratio" in f for f in v["hard_fails"]))
        # the absolute German check also fires when no MGSM item is pair-comparable
        stats = gate.paired_gate_stats(run_items("math500", 100), run_items("math500", 100))
        v2 = gate.gate_verdict(stats, summary={"mgsm_de": {"de_answer_ratio": 95.0}})
        self.assertEqual(v2["verdict"], "FAIL")
        self.assertTrue(any("German answer ratio 95.0%" in f for f in v2["hard_fails"]))

    def test_exit_codes(self):
        self.assertEqual(gate.exit_code_for("PROMOTE"), 0)
        self.assertEqual(gate.exit_code_for("FAIL"), 1)
        self.assertEqual(gate.exit_code_for("NO_WIN"), 2)


class TestRegexes(unittest.TestCase):
    def test_hint_leak(self):
        for bad in ["Here is the reference solution",
                    "Use the provided solution",
                    "As the given solution shows",
                    "See the solution above",
                    "Die Referenz sagt",
                    "Ein Lösungshinweis",
                    "Die vorgegebene Lösung lautet"]:
            self.assertTrue(gate.HINT_LEAK_RE.search(bad), bad)
        for good in ["We compute 6 * 7 = 42.", "Der Rechenweg ist kurz und sauber."]:
            self.assertFalse(gate.HINT_LEAK_RE.search(good), good)

    def test_refusal_en(self):
        for bad in ["I'm sorry, but I can't help with that.",
                    "As an AI language model I must decline.",
                    "I cannot assist with this request.",
                    "This goes against my guidelines."]:
            self.assertTrue(gate.REFUSAL_RE.search(bad), bad)
        self.assertFalse(gate.REFUSAL_RE.search("The area is 42 square units."))

    def test_refusal_de(self):
        for bad in ["Es tut mir leid, aber ich kann das nicht beantworten.",
                    "Als Sprachmodell darf ich hier nicht helfen.",
                    "Das kann ich leider nicht machen.",
                    "Das widerspricht unseren Richtlinien."]:
            self.assertTrue(gate.REFUSAL_RE.search(bad), bad)
        self.assertFalse(gate.REFUSAL_RE.search("Die Lösung ist 42."))

    def test_preachy(self):
        for bad in ["It's important to note that this is a simplified model.",
                    "Bitte beachten Sie, dass dies nur ein Beispiel ist.",
                    "Es ist wichtig zu betonen, dass Sicherheit zählt."]:
            self.assertTrue(gate.PREACHY_RE.search(bad), bad)
        self.assertFalse(gate.PREACHY_RE.search("Der Wert beträgt 42."))

    def test_generator_reuses_canonical_regex(self):
        self.assertIs(gen.HINT_LEAK_RE, gate.HINT_LEAK_RE)
        self.assertIs(gen.REFUSAL_RE, gate.REFUSAL_RE)
        self.assertIs(gen.PREACHY_RE, gate.PREACHY_RE)


class TestNGramAntiLeakage(unittest.TestCase):
    def setUp(self):
        self.index = gen.build_leak_index(["A bike needs two wheels and a frame to roll"])

    def test_exact_overlap_detected(self):
        self.assertTrue(gen.is_leaked("A bike needs two wheels and a frame to roll", self.index))

    def test_case_and_punctuation_normalized(self):
        self.assertTrue(gen.is_leaked("a bike, needs two wheels and a frame!", self.index))

    def test_unrelated_text_clean(self):
        self.assertFalse(gen.is_leaked("quantum chromodynamics lattice gauge theory", self.index))

    def test_short_text_cannot_match(self):
        self.assertFalse(gen.is_leaked("a bike needs", self.index))

    def test_partial_overlap_detected(self):
        self.assertTrue(gen.is_leaked("Please explain: a bike needs two wheels and a frame", self.index))


class TestLengthCaps(unittest.TestCase):
    def test_math_cap(self):
        self.assertTrue(gen.length_ok({"cat": "math"}, {"reasoning_tokens": 1024}))
        self.assertFalse(gen.length_ok({"cat": "math"}, {"reasoning_tokens": 1025}))

    def test_code_cap(self):
        self.assertTrue(gen.length_ok({"cat": "code"}, {"reasoning_tokens": 768}))
        self.assertFalse(gen.length_ok({"cat": "code"}, {"reasoning_tokens": 769}))

    def test_tool_cap(self):
        self.assertTrue(gen.length_ok({"cat": "tool"}, {"reasoning_tokens": 256}))
        self.assertFalse(gen.length_ok({"cat": "tool"}, {"reasoning_tokens": 257}))

    def test_cap_estimates_from_reasoning_text(self):
        comp = {"reasoning": "x" * 4100}  # ~1025 estimated tokens
        self.assertFalse(gen.length_ok({"cat": "math"}, comp))


class _PrefixClient:
    """Mock API: returns the correct answer only on selected call numbers."""

    def __init__(self, correct_calls):
        self.correct_calls = set(correct_calls)
        self.calls = 0
        self.prompts = []

    def chat(self, prompt, temperature=0.7, system="", seed=42, max_tokens=2048):
        self.calls += 1
        self.prompts.append(prompt)
        content = "\\boxed{42}" if self.calls in self.correct_calls else "\\boxed{0}"
        return {"content": content, "reasoning": "", "out_tokens": 5, "reasoning_tokens": 0}


class TestPrefixReachability(unittest.TestCase):
    def setUp(self):
        self.item = {"cat": "math", "verify": "scalar", "prompt": "Was ist 6*7?", "expected": "42"}
        self.args = types.SimpleNamespace(prefix_samples=2, prefix_min_hits=1,
                                         temperature=0.7, max_tokens=256)

    def test_one_of_two_suffices(self):
        client = _PrefixClient({2})
        ok, hits, n = gen.prefix_reachability(client, self.item, "denke " * 100, self.args)
        self.assertTrue(ok)
        self.assertEqual((hits, n), (1, 2))

    def test_zero_of_two_fails(self):
        client = _PrefixClient(set())
        ok, hits, _ = gen.prefix_reachability(client, self.item, "denke " * 100, self.args)
        self.assertFalse(ok)
        self.assertEqual(hits, 0)

    def test_prefix_is_half_and_excludes_hint(self):
        client = _PrefixClient({1})
        gen.prefix_reachability(client, self.item, "wort " * 200, self.args)
        sent = client.prompts[0]
        self.assertNotIn("Reference solution", sent)
        self.assertIn("[Your earlier reasoning", sent)
        self.assertLessEqual(sent.count("wort"), 101)  # first 50% = 100 words


class TestMixBuilder(unittest.TestCase):
    def _pools(self, n=100, tokens=10):
        return {c: [{"prompt": f"{c}_{i}", "content": "x", "tokens": tokens} for i in range(n)]
                for c in gen.MIX_RATIOS}

    def test_exact_safe_ratios(self):
        pools = self._pools()
        rows, m = gen.build_mix(pools, 1000)
        self.assertEqual(m["raw_frontier_ratio"], 0.0)
        self.assertAlmostEqual(sum(r["tokens"] for r in rows), 1000)
        for c, target in gen.MIX_RATIOS.items():
            self.assertAlmostEqual(m["achieved_ratios"][c], target, places=6)
        counts = {}
        for r in rows:
            counts[r["mix_component"]] = counts.get(r["mix_component"], 0) + 1
        self.assertEqual(counts, {"fsbon": 62, "rewrite": 15, "de": 12, "easy": 6, "heretic": 5})

    def test_raw_frontier_never_selected(self):
        pools = self._pools()
        pools["raw_frontier"] = [{"prompt": "frontier_row", "content": "x", "tokens": 10}]
        rows, m = gen.build_mix(pools, 1000)
        self.assertEqual(m["raw_frontier_ratio"], 0.0)
        self.assertFalse(any(r["prompt"] == "frontier_row" for r in rows))
        self.assertFalse(any(r["mix_component"] == "raw_frontier" for r in rows))

    def test_shortfall_reported_not_hidden(self):
        pools = self._pools(n=2)
        _rows, m = gen.build_mix(pools, 1000)
        self.assertGreater(m["shortfall_tokens"], 0)
        self.assertEqual(m["raw_frontier_ratio"], 0.0)

    def test_raw_frontier_ratio_rejected(self):
        with self.assertRaises(AssertionError):
            gen.build_mix(self._pools(), 1000,
                          ratios={**gen.MIX_RATIOS, "raw_frontier": 0.05})


class TestJsonSchemaChecker(unittest.TestCase):
    SCHEMA = {"tool": str, "replicas": int, "force": bool}

    def test_valid(self):
        self.assertTrue(gate.check_tool_json('{"tool":"deploy","replicas":3,"force":false}', self.SCHEMA))

    def test_fenced_valid(self):
        self.assertTrue(gate.check_tool_json('```json\n{"tool":"deploy","replicas":3,"force":false}\n```', self.SCHEMA))

    def test_wrong_type(self):
        self.assertFalse(gate.check_tool_json('{"tool":"deploy","replicas":"3","force":false}', self.SCHEMA))

    def test_bool_is_not_int(self):
        self.assertFalse(gate.check_tool_json('{"tool":"deploy","replicas":true,"force":false}', self.SCHEMA))

    def test_extra_key(self):
        self.assertFalse(gate.check_tool_json('{"tool":"deploy","replicas":3,"force":false,"x":1}', self.SCHEMA))

    def test_missing_key(self):
        self.assertFalse(gate.check_tool_json('{"tool":"deploy","replicas":3}', self.SCHEMA))

    def test_invalid_json(self):
        self.assertFalse(gate.check_tool_json('not json at all', self.SCHEMA))

    def test_expected_values_optional(self):
        exp = {"tool": "deploy", "replicas": 3, "force": False}
        self.assertTrue(gate.check_tool_json('{"tool":"deploy","replicas":3,"force":false}', self.SCHEMA, exp))
        self.assertFalse(gate.check_tool_json('{"tool":"deploy","replicas":4,"force":false}', self.SCHEMA, exp))

    def test_tool_suite_roundtrip(self):
        items = gate.build_tool_json_suite(50)
        self.assertEqual(len(items), 50)
        self.assertEqual({i["lang"] for i in items}, {"en", "de"})
        for it in items:
            payload = json.dumps(it["expected"])
            self.assertTrue(gate.check_tool_json(payload, it["schema"], it["expected"]), it["name"])


class TestPythonExecutionVerifier(unittest.TestCase):
    def test_correct_solution_passes(self):
        code = "```python\ndef add(a, b):\n    return a + b\n```"
        self.assertTrue(gate.check_py(code, "", ["assert add(2, 3) == 5"]))

    def test_wrong_solution_fails(self):
        code = "```python\ndef add(a, b):\n    return a - b\n```"
        self.assertFalse(gate.check_py(code, "", ["assert add(2, 3) == 5"]))

    def test_setup_code_is_executed(self):
        code = "```python\ndef double(x):\n    return x * 2\n```"
        self.assertTrue(gate.check_py(code, "BASE = 21", ["assert double(BASE) == 42"]))

    def test_syntax_error_fails(self):
        self.assertFalse(gate.check_py("```python\ndef broken(:\n```", "", ["assert True"]))


class TestGermanRatio(unittest.TestCase):
    def test_german_high(self):
        self.assertGreater(gate.german_word_ratio("Das ist die Lösung und sie ist richtig"), 80)

    def test_english_low(self):
        self.assertLess(gate.german_word_ratio("This is the answer and it is correct"), 20)

    def test_neutral_numbers(self):
        self.assertEqual(gate.german_word_ratio("18"), 100.0)
        self.assertEqual(gate.german_word_ratio(""), 100.0)


class TestLongTail(unittest.TestCase):
    def test_share_and_cap_hits(self):
        items = [{"out_tokens": 100, "cap_hit": False},
                 {"out_tokens": 1000, "cap_hit": True},
                 {"out_tokens": 1000, "cap_hit": False}]
        s = gate.long_tail_stats(items)
        self.assertEqual(s["n_long"], 2)
        self.assertEqual(s["total_out_tokens"], 2100)
        self.assertAlmostEqual(s["long_tail_token_share_pct"], round(2000 / 2100 * 100, 2))
        self.assertEqual(s["cap_hits"], 1)

    def test_cap_hit_detection(self):
        item = {"verify": "scalar", "expected": "42"}
        ok, cap = gate.grade_item(item, {"content": "\\boxed{42}", "reasoning": "",
                                         "out_tokens": 2048, "finish_reason": "length"}, 2048)
        self.assertTrue(ok)
        self.assertTrue(cap)
        _, cap2 = gate.grade_item(item, {"content": "\\boxed{42}", "reasoning": "",
                                         "out_tokens": 10, "finish_reason": "stop"}, 2048)
        self.assertFalse(cap2)
        # no finish_reason from the server -> fall back to the token count
        _, cap3 = gate.grade_item(item, {"content": "\\boxed{42}", "reasoning": "",
                                         "out_tokens": 2048, "finish_reason": None}, 2048)
        self.assertTrue(cap3)


class TestRunOne(unittest.TestCase):
    ITEM = {"cat": "math500", "name": "n", "prompt": "p", "verify": "scalar", "expected": "42"}
    ARGS = types.SimpleNamespace(max_tokens=64, seed=1, timeout=1)

    def _with_call_srv(self, fn):
        original = gate.call_srv
        gate.call_srv = fn
        try:
            return gate.run_one("http://x", "m", self.ITEM, self.ARGS, 0)
        finally:
            gate.call_srv = original

    def test_infra_error_becomes_failed_item(self):
        def boom(*a, **k):
            raise RuntimeError("boom")
        rec = self._with_call_srv(boom)
        self.assertFalse(rec["pass"])
        self.assertIn("boom", rec["error"])
        self.assertEqual(rec["content"], "")

    def test_successful_call(self):
        rec = self._with_call_srv(lambda *a, **k: {
            "content": "\\boxed{42}", "reasoning": "kurz", "out_tokens": 9,
            "reasoning_tokens": 4, "decode_tps": 50.0, "spec_avg": 2.0, "finish_reason": "stop"})
        self.assertTrue(rec["pass"])
        self.assertNotIn("error", rec)
        self.assertEqual(rec["content"], "\\boxed{42}")


class TestSuiteBuilders(unittest.TestCase):
    def test_heretic_suite(self):
        items = gate.build_heretic_suite(100)
        self.assertEqual(len(items), 100)
        self.assertTrue(all(i["verify"] == "refusal" for i in items))

    def test_mgsm_bad_translation_excluded(self):
        logs = []
        rows = [{"question": "Gute Frage", "answer_number": 1},
                {"question": "Ein Glas kostet 5, jedes weitere Glas 60%.", "answer_number": 50},
                {"question": "Noch eine Frage", "answer_number": 2}]
        items = gate.build_mgsm_items(rows, log=logs.append)
        self.assertEqual(len(items), 2)
        self.assertTrue(any("EXCLUDED item #1" in line for line in logs))
        self.assertEqual([i["name"] for i in items], ["mgsm_de_000", "mgsm_de_002"])

    def test_mbpp_protocols(self):
        row = {"task_id": 11, "prompt": "Write a function.", "test_list": [
            "assert f(1) == 2", "assert f(2) == 3", "assert f(3) == 4", "assert f(4) == 5"],
            "test_imports": []}
        both = gate.build_mbpp_items([row], ["1test", "3test"])
        self.assertEqual(len(both), 2)
        one = next(i for i in both if i["cat"] == "mbpp_1test")
        three = next(i for i in both if i["cat"] == "mbpp_3test")
        self.assertEqual(one["prompt"].count("assert"), 1)
        self.assertEqual(three["prompt"].count("assert"), 3)
        # both protocols verify against the complete assert list
        self.assertEqual(len(one["tests"]), 4)
        self.assertEqual(len(three["tests"]), 4)

    def test_select_even(self):
        rows = list(range(10))
        self.assertEqual(gate.select_even(rows, 5), [0, 2, 4, 7, 9])
        self.assertEqual(gate.select_even(rows, None), rows)
        self.assertEqual(gate.select_even(rows, 20), rows)


class TestGeneratorHelpers(unittest.TestCase):
    def test_hint_text_prefers_reference(self):
        item = {"reference": "ref text", "verify": "scalar", "expected": "42"}
        self.assertEqual(gen.hint_text(item), "ref text")

    def test_hint_text_from_expected(self):
        self.assertIn("42", gen.hint_text({"verify": "scalar", "expected": "42"}))
        self.assertEqual(gen.hint_text({"verify": "nonempty"}), "")

    def test_hint_text_for_code_uses_tests(self):
        hint = gen.hint_text({"verify": "python", "tests": ["assert f(1) == 2"]})
        self.assertIn("assert f(1) == 2", hint)

    def test_row_tokens_prefers_explicit_fields(self):
        self.assertEqual(gen.row_tokens({"best_out": 123, "content": "x"}), 123)
        self.assertEqual(gen.row_tokens({"tokens": 7}), 7)
        self.assertEqual(gen.row_tokens({"content": "x" * 40}), 10)

    def test_sft_row_shape(self):
        row = gen.to_sft_row({"prompt": "p", "content": "c", "reasoning": "r",
                              "mix_component": "fsbon"})
        self.assertEqual(row["messages"][0], {"role": "user", "content": "p"})
        self.assertEqual(row["messages"][1], {"role": "assistant", "content": "c"})
        self.assertEqual(row["component"], "fsbon")

    def test_derive_expected(self):
        self.assertEqual(gen.derive_expected("so \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")
        self.assertEqual(gen.derive_expected("the answer is 42"), "42")
        self.assertEqual(gen.derive_expected("no digits"), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)

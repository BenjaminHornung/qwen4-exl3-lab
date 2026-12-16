#!/usr/bin/env python3
"""CPU tests for C3 (Tier-2 privileged-context OPSDC). No GPU, no model download, no network.

Run: python tests/test_tier2_c3_cpu.py
"""
import os
import py_compile
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "training"))

import qwen4_train_common as common  # noqa: E402
import train_opsdc_tier2 as opsdc  # noqa: E402
import train_thinking_lora as think  # noqa: E402


def run_py(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=REPO_ROOT, env=env)


class TestSharedLoader(unittest.TestCase):
    def test_target_regex_identical_to_tier1(self):
        for mult in (0.0, 0.4):
            self.assertEqual(common.build_target_regex(mult), think.build_target_regex(mult))

    def test_device_map_only_ngram_on_cpu(self):
        params = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
                  "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                  "model.layers.1.ple.ple_embedding.out.weight", "lm_head.weight"]
        buffers = ["model.layers.1.ple.ple_embedding.hash_mods", "model.layers.1.ple.ple_embedding.ngram_embedding.x"]
        dmap = common.device_map_from_names(params, buffers)
        self.assertNotIn("", dmap)
        self.assertNotIn(common.NGRAM_MOD, dmap)
        self.assertNotIn(common.PLE_EMBED, dmap)
        self.assertEqual(dmap["model.layers.1.ple.ple_embedding.hash_mods"], 0)
        self.assertNotIn("model.layers.1.ple.ple_embedding.ngram_embedding.x", dmap)
        self.assertTrue(all(v == 0 for v in dmap.values()))

    def test_no_kbit_prep_in_trainers(self):
        for f in ("train_opsdc_tier2.py", "train_grpo_tier3.py"):
            src = open(os.path.join(REPO_ROOT, "training", f), encoding="utf-8").read()
            self.assertNotIn("prepare_model_for_kbit_training(", src, f)
            self.assertNotIn('{"": 0}', src, f)

    def test_adapter_spec(self):
        self.assertEqual(common.parse_adapter_spec("o/r/c2_a"), ("hf", "o/r", "c2_a"))
        self.assertEqual(common.parse_adapter_spec("o/r", "c2_b"), ("hf", "o/r", "c2_b"))
        self.assertEqual(common.parse_adapter_spec(REPO_ROOT), ("local", REPO_ROOT, ""))


class TestOpsdc(unittest.TestCase):
    def test_self_tests(self):
        opsdc.self_test_losses()
        opsdc.self_test_alignment()
        opsdc.self_test_misc()

    def test_rows_without_hint_fall_back_to_concise(self):
        tok = opsdc.DryRunChatTokenizer()
        row = opsdc.normalize_rollout_row({"prompt": "Hi", "response": "Hello there, friend."}, 0)
        ex, why = opsdc.encode_example(tok, row, 512, opsdc.CONCISE_SYSTEM, "hint")
        self.assertIsNone(why)
        self.assertFalse(ex["has_hint"])
        enc, reasons = opsdc.encode_rollouts([row], tok, 512, "", "hint")
        self.assertEqual(enc, [])  # teacher == student -> nothing to distill
        self.assertEqual(reasons["teacher_equals_student"], 1)

    def test_dry_runs(self):
        for args in (["training/train_opsdc_tier2.py", "--dry-run", "--teacher-context", "hint"],
                     ["training/train_grpo_tier3.py", "--dry-run"],
                     ["training/generate_tier2_rollouts.py", "--dry-run"],
                     ["training/build_tier2_prompts.py", "--dry-run"]):
            r = run_py(*args)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("DRY-RUN OK", r.stdout)

    def test_runner_compiles(self):
        py_compile.compile(os.path.join(REPO_ROOT, "scripts", "colab_run_c3_opsdc.py"), doraise=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)

#!/usr/bin/env python3
"""
CPU unit tests for the 2026 research upgrades (no GPU, no model download):

  1. Heretic 44-tensor protection + fixed-route sensitivity (arXiv:2612.20436)
  2. Two-stage Soft-MTP (arXiv:2610.38331 + 2607.04244)
  3. OC-GRPO (arXiv:2607.19313) + DASH tail signals (arXiv:2607.00482) + verifier datasets
  4. GDN=0x toggle + MoE-Sieve (arXiv:2603.24044) + rsLoRA
  5. e2e_qp_recovery.py: GEMQ (2605.23078) + ProQuant RoCo (2610.30779) + Stage-2 OPD (2609.26708)

Run: python tests/test_2026_upgrades_cpu.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "training"))
sys.path.insert(0, os.path.join(REPO_ROOT, "exl3_v5"))

import e2e_qp_recovery as e2e  # noqa: E402
import distill_mtp_head as mtp  # noqa: E402
import measure_sensitivity as ms  # noqa: E402
import train_grpo_tier3 as grpo  # noqa: E402
import train_thinking_lora as think  # noqa: E402

RECIPES = os.path.join(REPO_ROOT, "exl3_v5", "recipes")
R4070 = {"rtx4070s_2bpw_256k.yaml": 256 * 1024, "rtx4070s_1p8bpw_360k.yaml": 360 * 1024}


def run_py(*args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=REPO_ROOT)


class TestHereticProtection(unittest.TestCase):
    def test_exactly_44_tensors_in_layers_18_to_39(self):
        self.assertEqual(len(ms.HERETIC_44_TENSORS), 44)
        counts = Counter(s.split(".", 2)[-1] for s, _ in ms.HERETIC_44_TENSORS)
        self.assertEqual(counts["mlp.shared_expert.down_proj"], 22)
        self.assertEqual(counts["self_attn.o_proj"], 6)
        self.assertEqual(counts["linear_attn.out_proj"], 16)
        layers = {int(s.split(".")[1]) for s, _ in ms.HERETIC_44_TENSORS}
        self.assertGreaterEqual(min(layers), 18)
        self.assertLessEqual(max(layers), 39)

    def test_floors(self):
        self.assertEqual(ms.heretic_floor("model.layers.18.linear_attn.out_proj"), 6)
        self.assertEqual(ms.heretic_floor("model.layers.39.mlp.shared_expert.down_proj"), 5)
        self.assertEqual(ms.heretic_floor("model.layers.19.self_attn.o_proj"), 5)
        self.assertIsNone(ms.heretic_floor("model.layers.17.linear_attn.out_proj"))

    def test_both_4070s_recipes_cover_all_44(self):
        for fname in ms.HERETIC_RECIPES:
            recipe = ms.parse_recipe(os.path.join(RECIPES, fname))
            for name, floor in ms.HERETIC_44_TENSORS:
                bits = ms.resolve_bits(recipe, f"model.{name}")
                self.assertGreaterEqual(bits, floor, f"{fname}: {name} at {bits} < {floor}")

    def test_both_4070s_recipes_within_bpw_and_12gb_budget(self):
        for fname, ctx in R4070.items():
            recipe = ms.parse_recipe(os.path.join(RECIPES, fname))
            nominal, _ = ms.trunk_bpw(recipe, with_overhead=False)
            self.assertLessEqual(abs(nominal - recipe["target_bpw"]), 0.02, fname)
            vram = ms.estimate_vram_gib(recipe, ctx)
            self.assertLess(vram["total_gib"], 12.0, f"{fname}: {vram['total_gib']:.2f} GiB")

    def test_enforce_floors_pins_only_missing(self):
        pinned = ms.enforce_heretic_floors([("*.linear_attn.*", 4)])
        recipe = {"tensors": pinned}
        self.assertEqual(ms.resolve_bits(recipe, "model.layers.18.linear_attn.out_proj"), 6)
        self.assertEqual(ms.resolve_bits(recipe, "model.layers.18.linear_attn.in_proj_qkv"), 4)
        already = [(f"*.{name}", float(floor)) for name, floor in ms.HERETIC_44_TENSORS]
        self.assertEqual(len(ms.enforce_heretic_floors(already)), 44)


class TestFixedRoute(unittest.TestCase):
    def test_shares_are_masked_to_the_topk_route(self):
        torch.manual_seed(0)
        logits = torch.randn(6, 8)
        shares = ms.fixed_route_expert_shares(logits, top_k=2)
        self.assertAlmostEqual(float(shares.sum()), 1.0, places=5)
        allowed = set(torch.topk(torch.softmax(logits, -1), 2, dim=-1).indices.reshape(-1).tolist())
        for e in range(8):
            if e in allowed:
                self.assertGreater(float(shares[e]), 0.0)
            else:
                self.assertEqual(float(shares[e]), 0.0)

    def test_single_topk_is_one_hot(self):
        shares = ms.fixed_route_expert_shares(torch.tensor([[4.0, 1.0, 0.5, 0.0]]), top_k=1)
        self.assertAlmostEqual(float(shares[0]), 1.0, places=6)
        self.assertAlmostEqual(float(shares[1:].sum()), 0.0, places=6)


    def test_accumulate_router_shares_per_layer(self):
        routes = {}
        out = torch.randn(3, ms.MODEL_SPEC["experts"])
        ms.accumulate_router_shares(routes, out, 7, top_k=4)
        ms.accumulate_router_shares(routes, out, 7, top_k=4)
        self.assertEqual(set(routes), {7})
        self.assertAlmostEqual(float(routes[7].sum()), 2.0, places=4)
        ms.accumulate_router_shares(routes, torch.randn(3, 5), 8, top_k=4)  # wrong width: ignored
        self.assertEqual(set(routes), {7})
    def test_cli_flag_defaults_on_and_can_be_disabled(self):
        out = run_py(os.path.join(REPO_ROOT, "exl3_v5", "measure_sensitivity.py"), "--help")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--fixed-route", out.stdout)
        self.assertIn("--no-fixed-route", out.stdout)


class TestSoftMTP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab, self.hid, self.tokens = 64, 8, 5
        self.w = torch.randn(self.vocab, self.hid)
        self.h_tgt = torch.randn(self.tokens, self.hid)
        self.h_mtp = torch.randn(self.tokens, self.hid, requires_grad=True)
        self.labels = torch.randint(0, self.vocab, (self.tokens,))

    def test_forward_equals_target_ce(self):
        loss = mtp.soft_mtp_loss(self.w, self.h_tgt, self.h_mtp, self.labels)
        ref = torch.nn.functional.cross_entropy(self.h_tgt @ self.w.T, self.labels)
        self.assertTrue(torch.allclose(loss.detach(), ref, atol=1e-5),
                        (float(loss.detach()), float(ref)))

    def test_gradient_flows_exactly_to_h_mtp(self):
        loss = mtp.soft_mtp_loss(self.w, self.h_tgt, self.h_mtp, self.labels)
        loss.backward()
        ref_tgt = self.h_tgt.clone().requires_grad_(True)
        ref = torch.nn.functional.cross_entropy(ref_tgt @ self.w.T, self.labels)
        ref_grad, = torch.autograd.grad(ref, ref_tgt)
        self.assertTrue(torch.allclose(self.h_mtp.grad, ref_grad, atol=1e-4))

    def test_no_vocab_width_tensor_is_kept(self):
        loss = mtp.soft_mtp_loss(self.w, self.h_tgt, self.h_mtp, self.labels)
        shapes = mtp._saved_tensor_shapes(loss)
        self.assertTrue(shapes)
        self.assertTrue(all(s[-1] != self.vocab for s in shapes), shapes)

    def test_shifted_st_forward_and_tail_gradient(self):
        hk = torch.randn(self.tokens, self.hid, requires_grad=True)
        out = mtp.soft_mtp_hidden(self.h_tgt, hk, shift=2)
        self.assertTrue(out.detach().equal(self.h_tgt))
        out.sum().backward()
        self.assertEqual(float(hk.grad[:, :2].abs().sum()), 0.0)
        self.assertGreater(float(hk.grad[:, 2:].abs().sum()), 0.0)

    def test_stage2_quant_target_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            torch.save({"input_ids": torch.randint(0, 50, (2, 4)),
                        "top_ids": torch.randint(0, self.vocab, (2, 4, 3)),
                        "top_logp": torch.randn(2, 4, 3),
                        "hidden": torch.randn(2, 4, self.hid),
                        "lengths": torch.tensor([4, 3])}, os.path.join(td, "mtp_targets.pt"))
            recs = mtp.load_quant_targets(td, topk=2)
            self.assertEqual(len(recs), 2)
            self.assertEqual(tuple(recs[1]["hidden"].shape), (3, self.hid))
            self.assertEqual(tuple(recs[0]["top_ids"].shape), (4, 2))

    def test_dry_run_cli(self):
        out = run_py(os.path.join(REPO_ROOT, "training", "distill_mtp_head.py"), "--dry-run",
                     "--stage", "2", "--loss-mode", "topk_kl", "--quant-target-dir", "/tmp/q")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("DRY-RUN OK", out.stdout)


class TestOCGRPOandDASH(unittest.TestCase):
    def test_oc_ratio_is_clipped(self):
        lp_new = torch.log(torch.tensor([2.0, 0.5, 1.0]))
        ratio = grpo.oc_grpo_ratio(lp_new, torch.zeros(3))
        self.assertTrue(torch.allclose(ratio, torch.tensor([1.28, 0.5, 1.0]), atol=1e-5), ratio)

    def test_oc_clip_bounds_change_the_loss(self):
        lp, ones, adv = torch.zeros(2, 3), torch.ones(2, 3), torch.tensor([1.0, 1.0])
        old = torch.full((2, 3), -3.0)  # ratio = e^3 = 20.1
        oc = grpo.grpo_pg_kl_loss(lp, lp, ones, adv, old_logps=old,
                                  clip_bounds=(grpo.OC_CLIP_LO, grpo.OC_CLIP_HI))
        ppo = grpo.grpo_pg_kl_loss(lp, lp, ones, adv, old_logps=old)
        self.assertLess(float(oc), float(ppo))

    def test_oc_hint_contains_failed_assertion(self):
        hint = grpo.build_oc_hint({"prompt": "Solve X", "tests": ["assert f(1) == 2"]},
                                  {"detail": "AssertionError: 1 != 2"})
        self.assertTrue(hint.startswith("Solve X"))
        self.assertIn("assert f(1) == 2", hint)
        self.assertIn("1 != 2", hint)

    def test_dash_s1_flags_a_loop(self):
        loop = " ".join(["a b c d"] * 40)
        sig = grpo.compute_dash_signals(loop, [100, 100], [False, False], 0)
        self.assertGreater(sig["S1"], 0.4)
        self.assertGreater(sig["penalty"], 0.0)
        clean = " ".join(f"w{i}" for i in range(200))
        self.assertLess(grpo.compute_dash_signals(clean, [100, 100], [True, True], 0)["S1"], 0.4)

    def test_dash_s3_abandonment(self):
        self.assertEqual(grpo.compute_dash_signals("Wait, let's start over and try Y", [10, 10])["S3"], 1.0)
        self.assertEqual(grpo.compute_dash_signals("plain reasoning", [10, 10])["S3"], 0.0)

    def test_dash_s6_is_asymmetric(self):
        clean = " ".join(f"w{i}" for i in range(200))
        lens = [100.0] * 5 + [1000.0]
        self.assertGreater(grpo.compute_dash_signals(clean, lens, [True] * 6, 5)["S6"], 2.0)
        # nobody solved the problem -> a long rollout is NOT punished
        self.assertEqual(grpo.compute_dash_signals(clean, lens, [False] * 6, 5)["S6"], 0.0)
        # only a long rollout was correct -> still no penalty for being long
        self.assertEqual(grpo.compute_dash_signals(clean, lens, [False] * 5 + [True], 5)["S6"], 0.0)
        # a short rollout is never penalized by the length z-score
        self.assertEqual(grpo.compute_dash_signals(clean, lens, [True] * 6, 0)["S6"], 0.0)

    def test_grips_is_held_out_denied(self):
        self.assertIn("ellamind/grips", grpo.DENY_DATASETS)

    def test_new_verifier_datasets_registered(self):
        hf_ids = {spec["hf"] for spec in grpo.TASK_REGISTRY.values()}
        for hf in ("openbmb/UltraData-RL-2609", "ByteDance-Seed/Code-Contests-Plus",
                   "microsoft/rStar-Coder", "Agent-Ark/Toucan-1.5M"):
            self.assertIn(hf, hf_ids)

    def test_grpo_dry_run_cli(self):
        out = run_py(os.path.join(REPO_ROOT, "training", "train_grpo_tier3.py"), "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("DRY-RUN OK", out.stdout)


class TestThinkingLoRA(unittest.TestCase):
    def test_gdn_zero_excludes_linear_attn(self):
        rx = think.build_target_regex(0.0)
        self.assertNotIn("linear_attn", rx)
        self.assertTrue(re.fullmatch(rx, "model.layers.3.self_attn.q_proj"))
        self.assertTrue(re.fullmatch(rx, "model.layers.3.mlp.shared_expert.gate_proj"))
        self.assertFalse(re.fullmatch(rx, "model.layers.3.linear_attn.out_proj"))
        self.assertTrue(re.fullmatch(think.build_target_regex(0.4), "model.layers.3.linear_attn.out_proj"))

    def test_select_hot_experts(self):
        counts = {0: torch.zeros(256)}
        counts[0][[5, 9, 9, 5, 5]] += 1  # expert 5: 3 hits, expert 9: 2 hits
        hot = think.select_hot_experts(counts, 0.125)
        self.assertEqual(hot[0], [5, 9])
        full = {0: torch.arange(256).float()}
        self.assertEqual(len(think.select_hot_experts(full, 0.125)[0]), 32)  # 32/256

    def test_moe_sieve_targets_merge_into_one_regex(self):
        extra = think.build_moe_sieve_targets({0: [3, 7]})
        rx = think.build_target_regex(0.4, extra_parts=extra)
        self.assertTrue(re.fullmatch(rx, "model.layers.0.mlp.experts.7.up_proj"))
        self.assertFalse(re.fullmatch(rx, "model.layers.1.mlp.experts.7.up_proj"))
        self.assertFalse(re.fullmatch(rx, "model.layers.0.mlp.experts.8.up_proj"))

    def test_parser_defaults(self):
        args = think.build_parser().parse_args(["--data", "x"])
        self.assertTrue(args.use_rslora)
        self.assertAlmostEqual(args.gdn_lr_mult, 0.4)
        self.assertAlmostEqual(args.moe_sieve_frac, 0.0)
        self.assertEqual(args.moe_sieve_rank, 8)
        over = think.build_parser().parse_args(
            ["--data", "x", "--no-use-rslora", "--gdn-lr-mult", "0.0", "--moe-sieve-frac", "0.125"])
        self.assertFalse(over.use_rslora)
        self.assertAlmostEqual(over.gdn_lr_mult, 0.0)
        self.assertAlmostEqual(over.moe_sieve_frac, 0.125)


class TestE2EQPRecovery(unittest.TestCase):
    def test_classify_param(self):
        self.assertEqual(e2e.classify_param("model.layers.0.mlp.experts.3.suh"), "exl3_scale")
        self.assertEqual(e2e.classify_param("model.layers.0.mlp.experts.3.svh"), "exl3_scale")
        self.assertEqual(e2e.classify_param("model.layers.0.mlp.experts.3.mul1"), "exl3_scale")
        self.assertEqual(e2e.classify_param("model.layers.0.mlp.gate.weight"), "router")
        self.assertEqual(e2e.classify_param("model.layers.0.mlp.experts.3.trellis"), "frozen_trellis")
        self.assertEqual(e2e.classify_param("model.layers.0.post_attention_layernorm.weight"), "frozen")
        self.assertEqual(e2e.classify_param("model.layers.0.post_attention_layernorm.weight",
                                            freeze_pre_moe_norm=False, co_optimize_norm=True), "norm")

    def test_plan_and_trainable_groups(self):
        plan = e2e.build_param_plan(["a.suh", "mlp.gate.weight", "x.trellis", "y"])
        self.assertEqual(plan["exl3_scale"], ["a.suh"])
        self.assertEqual(plan["router"], ["mlp.gate.weight"])
        self.assertEqual(plan["frozen_trellis"], ["x.trellis"])
        self.assertEqual(plan["frozen"], ["y"])
        params = {"a.suh": torch.nn.Parameter(torch.zeros(2)),
                  "mlp.gate.weight": torch.nn.Parameter(torch.zeros(2))}
        groups = e2e.trainable_groups(plan, params, lr_scale=1e-2, lr_router=1e-4)
        self.assertEqual([g["lr"] for g in groups], [1e-2, 1e-4])

    def test_output_kl(self):
        torch.manual_seed(0)
        a, b = torch.randn(4, 10), torch.randn(4, 10)
        self.assertAlmostEqual(float(e2e.output_kl(a, a)), 0.0, places=5)
        self.assertGreater(float(e2e.output_kl(a, b)), 0.0)
        mask = torch.tensor([[1, 0], [1, 1]])
        self.assertAlmostEqual(float(e2e.output_kl(a[:2, :2], a[:2, :2], mask=mask)), 0.0, places=5)

    def test_load_rollouts(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "r.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": "q", "response": "a"}) + "\n")
                f.write(json.dumps({"prompt": "q2", "completion": "b"}) + "\n")
                f.write(json.dumps({"prompt": "", "response": "c"}) + "\n")
            rows = e2e.load_rollouts(path)
            self.assertEqual([r["prompt"] for r in rows], ["q", "q2"])

    def test_dry_run_cli(self):
        out = run_py(os.path.join(REPO_ROOT, "exl3_v5", "e2e_qp_recovery.py"), "--dry-run")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("DRY-RUN OK", out.stdout)
        self.assertIn("trellis bit-identical", out.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""
CPU unit tests for the EXL3-v5 QEP (Quantization Error Propagation) down_proj
correction and its exact damped-Cholesky solve.

Runs without ExLlamaV3/CUDA (the patch module only imports torch at top level):

    python tests/test_exl3_v5_cpu.py
"""
import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exl3_v5.exl3_v5_patch import (  # noqa: E402
    _qep_solve_damped,
    _qep_sibling_key,
    qep_adjust_weight,
    qep_adjust_weight_from_stats,
)


def quantize_sym(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-output-channel symmetric uniform quantizer (stand-in for EXL3)."""
    qmax = float(2 ** (bits - 1) - 1)
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    return (w / scale).round().clamp(-qmax - 1, qmax) * scale


class TestQEPSolve(unittest.TestCase):
    def test_damped_solve_matches_linalg(self):
        torch.manual_seed(0)
        n = 24
        A = torch.randn(n, n, dtype=torch.float64)
        H = A @ A.T + 0.5 * torch.eye(n, dtype=torch.float64)
        B = torch.randn(n, 7, dtype=torch.float64)
        reg = 0.025
        ridge = reg * H.diagonal().mean()
        expected = torch.linalg.solve(H + ridge * torch.eye(n, dtype=torch.float64), B)
        got = _qep_solve_damped(H, B, reg)
        self.assertTrue(torch.allclose(got, expected, atol=1e-8, rtol=1e-6))

    def test_solve_survives_indefinite_hessian(self):
        torch.manual_seed(1)
        n = 16
        A = torch.randn(n, n)
        H = A @ A.T
        H[0, 0] = -1.0  # force a non-PD matrix: Cholesky fails, eigh fallback must run
        B = torch.randn(n, 3)
        out = _qep_solve_damped(H, B, reg=0.025)
        self.assertTrue(torch.isfinite(out).all())


class TestQEPSwiGLU(unittest.TestCase):
    def _setup(self, seed=0, d=64, h=128, out=32, rows=1024, gate_bits=3):
        torch.manual_seed(seed)
        X = torch.randn(rows, d)
        Wg = torch.randn(h, d) / d ** 0.5
        Wu = torch.randn(h, d) / d ** 0.5
        Wd = torch.randn(out, h) / h ** 0.5
        Wgq = quantize_sym(Wg, gate_bits)
        Wuq = quantize_sym(Wu, gate_bits)
        with torch.no_grad():
            mid_ref = F.silu(X @ Wg.T) * (X @ Wu.T)
            mid_q = F.silu(X @ Wgq.T) * (X @ Wuq.T)
            # Match ExLlamaV3 finalize_capture_H convention: H is per-token mean (1/rows) X^T X
            H = (mid_ref.T @ mid_ref) / float(rows)
            y_ref = mid_ref @ Wd.T
            y_base = mid_q @ Wd.T
        return X, Wg, Wu, Wd, Wgq, Wuq, mid_ref, mid_q, H, y_ref, y_base

    def test_qep_reduces_output_mse(self):
        _X, _Wg, _Wu, Wd, _Wgq, _Wuq, mid_ref, mid_q, H, y_ref, y_base = self._setup()
        Wd_adj = qep_adjust_weight(Wd, H, mid_ref, mid_q, alpha=0.5, reg=0.025)
        y_qep = mid_q @ Wd_adj.T
        mse_base = (y_base - y_ref).pow(2).mean().item()
        mse_qep = (y_qep - y_ref).pow(2).mean().item()
        self.assertLess(mse_qep, mse_base,
                        f"QEP must reduce MSE: base={mse_base:.6e} qep={mse_qep:.6e}")
        # The correction should be a meaningful fraction, not numerical noise.
        self.assertLess(mse_qep, 0.95 * mse_base,
                        f"QEP improvement too small: base={mse_base:.6e} qep={mse_qep:.6e}")

    def test_qep_written_order_is_finite(self):
        _X, _Wg, _Wu, Wd, _Wgq, _Wuq, mid_ref, mid_q, H, _y_ref, _y_base = self._setup(seed=2)
        Wd_adj = qep_adjust_weight(Wd, H, mid_ref, mid_q, alpha=0.5, reg=0.025, order="written")
        self.assertEqual(Wd_adj.shape, Wd.shape)
        self.assertTrue(torch.isfinite(Wd_adj).all())

    def test_qep_quant_cross_source_also_helps(self):
        _X, _Wg, _Wu, Wd, _Wgq, _Wuq, mid_ref, mid_q, H, y_ref, y_base = self._setup(seed=2)
        Wd_adj = qep_adjust_weight(Wd, H, mid_ref, mid_q, alpha=0.5, reg=0.025, cross_source="ref")
        mse_base = (y_base - y_ref).pow(2).mean().item()
        mse_qep = ((mid_q @ Wd_adj.T) - y_ref).pow(2).mean().item()
        self.assertLess(mse_qep, mse_base)

    def test_qep_in_out_transpose_matches_exl3_layout(self):
        # Verify the exact [in, out] -> .T -> qep_adjust_weight -> .T path used in quantize_exl3_v5
        _X, _Wg, _Wu, Wd, _Wgq, _Wuq, mid_ref, mid_q, H, y_ref, y_base = self._setup(seed=5)
        Wd_io = Wd.T.contiguous()  # [in, out]
        Wd_adj_io = qep_adjust_weight(Wd_io.T, H, mid_ref, mid_q, alpha=0.5, reg=0.025).T.contiguous()
        self.assertEqual(Wd_adj_io.shape, Wd_io.shape)
        mse_base = (y_base - y_ref).pow(2).mean().item()
        mse_qep = ((mid_q @ Wd_adj_io) - y_ref).pow(2).mean().item()
        self.assertLess(mse_qep, 0.95 * mse_base)

    def test_alpha_zero_is_identity(self):
        _X, _Wg, _Wu, Wd, _Wgq, _Wuq, mid_ref, mid_q, H, _y_ref, _y_base = self._setup(seed=3)
        Wd_adj = qep_adjust_weight(Wd, H, mid_ref, mid_q, alpha=0.0, reg=0.025)
        self.assertTrue(torch.allclose(Wd_adj, Wd, atol=1e-6))

    def test_empty_rows_is_identity(self):
        Wd = torch.randn(8, 12)
        H = torch.eye(12)
        empty = torch.zeros(0, 12)
        out = qep_adjust_weight(Wd, H, empty, empty)
        self.assertTrue(torch.equal(out, Wd))

    def test_sibling_keys(self):
        self.assertEqual(
            _qep_sibling_key("model.layers.3.mlp.experts.17.down_proj", "gate_proj"),
            "model.layers.3.mlp.experts.17.gate_proj",
        )
        self.assertEqual(
            _qep_sibling_key("model.layers.3.mlp.shared_expert.down_proj.slice.1", "up_proj"),
            "model.layers.3.mlp.shared_expert.up_proj.slice.1",
        )

class TestKillGate(unittest.TestCase):
    BASE = {
        "math500": {"n": 30, "acc": 50.0, "avg_out": 100, "avg_think": 50, "avg_spec": 2.50},
        "tool_json": {"n": 5, "acc": 80.0, "avg_out": 20, "avg_think": 0, "avg_spec": 2.00},
    }

    def test_spec_drop_over_015_is_hard_fail(self):
        from eval.eval_heldout_gate import kill_gate_verdict
        cur = {k: dict(v) for k, v in self.BASE.items()}
        cur["math500"]["avg_spec"] = 2.30  # -0.20
        fails, _warns = kill_gate_verdict(cur, self.BASE)
        self.assertTrue(any("spec_avg" in f for f in fails), fails)

    def test_small_spec_drop_passes(self):
        from eval.eval_heldout_gate import kill_gate_verdict
        cur = {k: dict(v) for k, v in self.BASE.items()}
        cur["math500"]["avg_spec"] = 2.40  # -0.10
        fails, warns = kill_gate_verdict(cur, self.BASE)
        self.assertEqual(fails, [])
        self.assertTrue(warns)

    def test_accuracy_drop_is_hard_fail(self):
        from eval.eval_heldout_gate import kill_gate_verdict
        cur = {k: dict(v) for k, v in self.BASE.items()}
        cur["math500"]["acc"] = 45.0
        fails, _ = kill_gate_verdict(cur, self.BASE)
        self.assertTrue(any("accuracy" in f for f in fails), fails)


class TestNariqCalHelpers(unittest.TestCase):
    def test_allocate_sums_to_total_and_covers_all_sources(self):
        from exl3_v5.build_nariq_cal import STOCK_WEIGHTS, allocate
        a = allocate(52, STOCK_WEIGHTS)
        self.assertEqual(sum(a.values()), 52)
        self.assertEqual(set(a), set(STOCK_WEIGHTS))
        self.assertTrue(all(v >= 1 for v in a.values()))

    def test_pack_traces_respects_width(self):
        from exl3_v5.build_nariq_cal import pack_traces
        traces = [[i % 100] * 1000 for i in range(10)]
        rows = pack_traces(traces, 4, 512)
        self.assertEqual(len(rows), 4)
        for ids, n in rows:
            self.assertLessEqual(len(ids), 512)
            self.assertEqual(n, len(ids))

class _FakeInner:
    def __init__(self, w):
        self.w = w
        self.swap_device = None
        self.trellis = object()

    def get_weight_tensor(self):
        return self.w

    def unswap_cpu(self):
        pass

    def swap_cpu(self):
        pass


class _FakeLinear:
    def __init__(self, key, qmap, in_features, out_features, first=0):
        self.key = key
        self.qmap = qmap
        self.in_features = in_features
        self.out_features = out_features
        self.first_in_feature = first
        self.inner = None


class TestQEPContext(unittest.TestCase):
    def test_capture_payload_pairing(self):
        from exl3_v5.exl3_v5_patch import _QEPContext
        torch.manual_seed(7)
        d, h, rows = 16, 8, 6
        ctx = _QEPContext(rows=4, alpha=0.5, reg=0.025)
        cap = {"L0.gu": {}, "L0.down": {}}
        g = _FakeLinear("L0.gate_proj", "L0.gu", d, h)
        u = _FakeLinear("L0.up_proj", "L0.gu", d, h)
        dn = _FakeLinear("L0.down_proj", "L0.down", h, d)
        x = torch.randn(rows, d)
        wg = torch.randn(d, h)  # EXL3 inner layout [in, out]
        wu = torch.randn(d, h)
        x16 = x.half().float()  # the ring buffer stores fp16
        a_ref = torch.nn.functional.silu(x16 @ wg) * (x16 @ wu)
        for lin, act in ((g, x), (u, x), (dn, a_ref)):
            ctx.observe(lin, act, {"capture": cap})
        g.inner, u.inner = _FakeInner(wg), _FakeInner(wu)
        self.assertTrue(ctx.can_pair(dn.key))
        p = ctx.build_payload(dn)
        self.assertIsNotNone(p)
        self.assertEqual(p["X_ref"].shape, (4, h))
        self.assertEqual(p["X_quant"].shape, (4, h))
        # Ring buffer keeps the last 4 rows -> X_ref must equal the tail of a_ref.
        self.assertTrue(torch.allclose(p["X_ref"], a_ref[-4:].half().float(), atol=1e-3))
        self.assertTrue(torch.allclose(p["X_quant"], a_ref[-4:], atol=1e-3))

    def test_capture_resets_between_modules(self):
        from exl3_v5.exl3_v5_patch import _QEPContext
        ctx = _QEPContext(rows=2)
        g = _FakeLinear("L0.gate_proj", "L0.gu", 4, 3)
        cap1 = {"L0.gu": {}}
        ctx.observe(g, torch.randn(3, 4), {"capture": cap1})
        self.assertIn("L0.gate_proj", ctx.captures)
        cap2 = {"L0.gu": {}}
        ctx.observe(g, torch.randn(3, 4), {"capture": cap2})
        # Same key but a new capture dict -> old ring reset, pos counted from 0 again.
        self.assertEqual(ctx.captures["L0.gate_proj"]["pos"], 3)

    def test_wrap_quantize_same_batch_orders_gu_before_down(self):
        import exl3_v5.exl3_v5_patch as patch_mod

        torch.manual_seed(11)
        d, h, rows = 16, 8, 6
        ctx = patch_mod._QEPContext(rows=4, alpha=0.5, reg=0.025)
        cap = {"L0.gu": {}, "L0.down": {}}
        g = _FakeLinear("L0.gate_proj", "L0.gu", d, h)
        u = _FakeLinear("L0.up_proj", "L0.gu", d, h)
        dn = _FakeLinear("L0.down_proj", "L0.down", h, d)
        x = torch.randn(rows, d)
        wg = torch.randn(d, h)
        wu = torch.randn(d, h)
        a_ref = torch.nn.functional.silu(x.half().float() @ wg) * (x.half().float() @ wu)
        for lin, act in ((g, x), (u, x), (dn, a_ref)):
            ctx.observe(lin, act, {"capture": cap})

        calls = []
        taken = []

        def fake_orig(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=None):
            calls.append([l.key for l in linears])
            for l in linears:
                if l.key == g.key:
                    l.inner = _FakeInner(wg)
                elif l.key == u.key:
                    l.inner = _FakeInner(wu)
                elif l.key == dn.key:
                    taken.append(ctx.take({"key": dn.key}))
                    l.inner = _FakeInner(torch.zeros(h, d))

        wrapped = patch_mod._qep_wrap_quantize(fake_orig)
        prev_ctx = patch_mod._QEP_CTX
        patch_mod._QEP_CTX = ctx
        try:
            wrapped(None, [g, u, dn], None, None, 0, None, None, None, None)
        finally:
            patch_mod._QEP_CTX = prev_ctx

        self.assertEqual(calls, [[g.key, u.key], [dn.key]])
        self.assertEqual(len(taken), 1)
        self.assertIsNotNone(taken[0])
        self.assertEqual(taken[0]["X_ref"].shape, (4, h))
        self.assertEqual(taken[0]["X_quant"].shape, (4, h))

    def test_adjust_weight_from_stats_matches_direct(self):
        torch.manual_seed(17)
        d, h, rows = 12, 8, 64
        x_r = torch.randn(rows, h)
        x_q = x_r + 0.1 * torch.randn(rows, h)
        w = torch.randn(d, h)
        h_qq = (x_q.T @ x_q) / float(rows)
        cross = (x_q.T @ (x_q - x_r)) / float(rows)
        expected = qep_adjust_weight(w, h_qq, x_r, x_q, alpha=0.5, reg=0.025, H_is_mean=True)
        got = qep_adjust_weight_from_stats(w, h_qq, cross, alpha=0.5, reg=0.025)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_min_oversample_guard_skips_under_sampled_layers(self):
        from exl3_v5.exl3_v5_patch import _QEPContext

        torch.manual_seed(19)
        d, h = 16, 8
        ctx = _QEPContext(rows=512, min_oversample=24.0)
        cap = {"L0.gu": {}, "L0.down": {}}
        g = _FakeLinear("L0.gate_proj", "L0.gu", d, h)
        u = _FakeLinear("L0.up_proj", "L0.gu", d, h)
        dn = _FakeLinear("L0.down_proj", "L0.down", h, d)
        wg = torch.randn(d, h)
        wu = torch.randn(d, h)
        g.inner, u.inner = _FakeInner(wg), _FakeInner(wu)

        # 64 < 24 * 8 = 192 -> skipped cleanly
        x_small = torch.randn(64, d)
        a_small = torch.nn.functional.silu(x_small @ wg) * (x_small @ wu)
        for lin, act in ((g, x_small), (u, x_small), (dn, a_small)):
            ctx.observe(lin, act, {"capture": cap})
        self.assertIsNone(ctx.build_payload(dn))

        # Add 192 more rows -> 256 >= 192 -> returns H_qq/cross payload
        x_more = torch.randn(192, d)
        a_more = torch.nn.functional.silu(x_more @ wg) * (x_more @ wu)
        for lin, act in ((g, x_more), (u, x_more), (dn, a_more)):
            ctx.observe(lin, act, {"capture": cap})
        p = ctx.build_payload(dn)
        self.assertIsNotNone(p)
        self.assertEqual(p["rows"], 256)
        self.assertEqual(tuple(p["H_qq"].shape), (h, h))
        self.assertEqual(tuple(p["cross"].shape), (h, h))

    def test_up_proj_capture_is_deduplicated(self):
        from exl3_v5.exl3_v5_patch import _QEPContext

        d, h, rows = 16, 8, 12
        ctx = _QEPContext(rows=32)
        cap = {"L0.gu": {}, "L0.down": {}}
        g = _FakeLinear("L0.gate_proj", "L0.gu", d, h)
        u = _FakeLinear("L0.up_proj", "L0.gu", d, h)
        dn = _FakeLinear("L0.down_proj", "L0.down", h, d)
        x = torch.randn(rows, d)
        wg = torch.randn(d, h)
        wu = torch.randn(d, h)
        a = torch.nn.functional.silu(x @ wg) * (x @ wu)
        for lin, act in ((g, x), (u, x), (dn, a)):
            ctx.observe(lin, act, {"capture": cap})
        self.assertIn(g.key, ctx.captures)
        self.assertNotIn(u.key, ctx.captures)
        self.assertIn(u.key, ctx.linears)
        g.inner, u.inner = _FakeInner(wg), _FakeInner(wu)
        p = ctx.build_payload(dn)
        self.assertIsNotNone(p)
        self.assertEqual(p["rows"], rows)

    def test_min_rel_err_gate_skips_high_precision_layers(self):
        from exl3_v5.exl3_v5_patch import _QEPContext

        torch.manual_seed(23)
        d, h, rows = 16, 8, 256
        ctx = _QEPContext(rows=512, min_oversample=24.0, min_rel_err=0.08)
        cap = {"L0.gu": {}, "L0.down": {}}
        g = _FakeLinear("L0.gate_proj", "L0.gu", d, h)
        u = _FakeLinear("L0.up_proj", "L0.gu", d, h)
        dn = _FakeLinear("L0.down_proj", "L0.down", h, d)
        wg = torch.randn(d, h)
        wu = torch.randn(d, h)
        x = torch.randn(rows, d)
        a_ref = torch.nn.functional.silu(x @ wg) * (x @ wu)
        for lin, act in ((g, x), (u, x), (dn, a_ref)):
            ctx.observe(lin, act, {"capture": cap})

        # Near-exact quantized gate/up (rel_err < 0.08) -> skipped
        g.inner = _FakeInner(wg + 0.005 * torch.randn_like(wg))
        u.inner = _FakeInner(wu + 0.005 * torch.randn_like(wu))
        self.assertIsNone(ctx.build_payload(dn))
        self.assertIsNotNone(ctx.last_rel_err)
        self.assertLess(ctx.last_rel_err, 0.08)
        self.assertEqual(ctx.skipped, 1)

        # Coarsely quantized gate/up (rel_err >= 0.08) -> returns payload with rel_err
        g.inner = _FakeInner(wg + 0.5 * torch.randn_like(wg))
        u.inner = _FakeInner(wu + 0.5 * torch.randn_like(wu))
        p = ctx.build_payload(dn)
        self.assertIsNotNone(p)
        self.assertGreaterEqual(p["rel_err"], 0.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)

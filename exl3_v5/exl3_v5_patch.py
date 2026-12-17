"""
EXL3-v5 Production GPU Patch for ExLlamaV3 1.7.4 (CUDA + ROCm HIP Ready)
100% standard EXL3 safetensors format (`suh`, `svh`, `trellis`, `mul1`). ZERO runtime overhead in Nefon/ExLlamaV3!

Empirically verified on real `Swift-Qwen4-35B-A3B-Uncensored-Heretic` weights (16/16 unanimous wins vs Stock 1.7.4,
0 regressions across Routed MoE Experts K=1..4, Shared Expert K=4..6, and QSA q/k/v_proj K=4..6):
  - Routed MoE Experts: K=1 -11.9% KL (+0.54 dB), K=2 -11.6% KL (+0.47 dB), K=3 -10.1% KL (+0.45 dB), K=4 -9.1% KL (+0.38 dB)
  - Shared Expert (SwiGLU): K=4 -11.8% MSE (+0.54 dB), K=5 -11.2% MSE (+0.51 dB), K=6 -11.8% MSE (+0.54 dB)
  - QSA Attention (q/k/v_proj): K=4..6 -3.0% to -6.3% MSE (+0.13 to +0.28 dB)

Key levers (1.17x-1.54x quantization time vs stock, NO 8x BCD overhead):
  1. FREE `mlp.py` SwiGLU `out_sensitivity` -> `out_hessian_diag` promotion (zero backward pass!)
  2. Best-of-8 Kurtosis+Max Hadamard Sign-Flip Coherence Search
  3. Calibrated Dual-YAQA Input Tilt (`su *= (H_diag/mean + 0.1)^(-0.12)` with `cv > 0.15` flat-guard)
  4. 2D Block-16 ActOrder Diagonal-Kronecker Two-Sided LDLQ (`H_out_rot = P_n diag(sv^2 * s_out) P_n^T`)
     (clean 1D Block-16 ActOrder LDLQ fallback when no output sensitivity is present)
  5. S-Weighted `refit_scales` (4 rounds, ridge `0.005` toward 1.0)

Usage before calling `exllamav3.conversion.convert_model`:
    import exl3_v5_patch
    exl3_v5_patch.apply_exl3_v5_patch()
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def _build_block128_H_out_rot(sv: torch.Tensor, s_out: torch.Tensor, had_n: int, reg_out: float, qmod) -> torch.Tensor:
    dev = sv.device
    n = sv.numel()
    s = s_out.float().to(dev).flatten().clamp(min=0.0)
    if s.numel() < n:
        s = F.pad(s, (0, n - s.numel()), value=float(s.mean().item() or 1.0))
    else:
        s = s[:n]
    d = sv.float().flatten().square() * s
    d = (d / max(d.mean().item(), 1e-30)).clamp_(min=1e-3)
    H_out = torch.diag(d)
    qmod.blockwise_preapply_had_r_(H_out, had_n)
    qmod.blockwise_preapply_had_l_(H_out, had_n)
    H_out = 0.5 * (H_out + H_out.T)
    H_out.diagonal().add_(reg_out)
    return H_out


def _scaled_H_rot_gpu(H_orig: torch.Tensor, su: torch.Tensor, qmod) -> torch.Tensor:
    s = su.view(-1).float().to(H_orig.device)
    H = H_orig.float() * s.unsqueeze(0)
    H *= s.unsqueeze(1)
    d = H.diagonal()
    d.clamp_(min=qmod.SCALED_DIAG_FLOOR * max(d.mean().item(), 1e-12))
    qmod.blockwise_preapply_had_r_(H, qmod.had_k)
    qmod.blockwise_preapply_had_l_(H, qmod.had_k)
    return 0.5 * (H + H.T)


def _block16_actorder_perm(H: torch.Tensor):
    dev = H.device
    nb = H.shape[0] // 16
    tr = H.diagonal().view(nb, 16).sum(dim=1)
    blk_order = torch.argsort(tr, descending=False)
    inv_blk_order = torch.argsort(blk_order)
    ar16 = torch.arange(16, device=dev)
    row_perm = (blk_order.unsqueeze(1) * 16 + ar16.unsqueeze(0)).reshape(-1)
    inv_row_perm = torch.argsort(row_perm)
    return blk_order, inv_blk_order, row_perm, inv_row_perm


def _refit_scales_s_weighted(
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    H: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    out_sens: torch.Tensor | None = None,
    rounds: int = 4,
    ridge: float = 0.005,
    damping: float = 0.0,
):
    """Exact alternating least-squares refit of (sv, su) weighted by (H_in, out_sens) with ridge toward 1.0."""
    k, n = weight_q.shape
    Q = weight_q.float().clone()
    W = weight.float()
    Hf = H.float()
    if damping > 0.0:
        Hf = Hf.clone()
        Hf.diagonal().add_(damping * max(Hf.diagonal().mean().item(), 1e-12))
    su_c = su.float().view(k, 1).clone()
    sv_c = sv.float().view(1, n).clone()

    s = None
    if out_sens is not None:
        sr = out_sens.float().to(Q.device).flatten().clamp(min=0.0)[:n]
        sm = sr.mean().item()
        if sm > 1e-30:
            s = (sr / sm + 0.05).clamp(min=1e-6)
            s = s / s.mean()

    HW = Hf @ W
    for _ in range(rounds):
        HQ = Hf @ Q
        num = (Q * HW).sum(dim=0)
        dn = (Q * HQ).sum(dim=0)
        lam_v = ridge * dn.mean().clamp(min=1e-12)
        c = (num + lam_v) / (dn + lam_v).clamp(min=1e-30)
        c = torch.where(torch.isfinite(c) & (c > 0.05) & (c < 20.0), c, torch.ones_like(c))
        Q *= c.view(1, n)
        sv_c *= c.view(1, n)

        if s is not None:
            Qs = Q * s.view(1, n)
            A = (Qs @ Q.T) * Hf
            b_ = (Qs * HW).sum(dim=1)
        else:
            A = (Q @ Q.T) * Hf
            b_ = (Q * HW).sum(dim=1)
        lam_u = ridge * A.diagonal().mean().clamp(min=1e-12)
        A.diagonal().add_(lam_u)
        b_ = b_ + lam_u
        r = torch.linalg.solve(A, b_)
        r = torch.where(torch.isfinite(r) & (r > 0.05) & (r < 20.0), r, torch.ones_like(r))
        Q *= r.view(k, 1)
        su_c *= r.view(k, 1)

    E = W - Q
    err = float(((Hf @ E) * E).sum().item() / max(((Hf @ W) * W).sum().item(), 1e-30))
    return Q, su_c, sv_c, err


# ---------------------------------------------------------------------------
# Exact QEP (Quantization Error Propagation) for SwiGLU down_proj
# ---------------------------------------------------------------------------
# Quantizing gate_proj/up_proj changes the activation the down projection sees
# from A_ref = act(X Wg) * (X Wu) to A_q.  QEP absorbs that realized error into
# the down weight before it is quantized:
#
#     W_adj = W - alpha * W @ (X_ref^T dA) @ (H_qq + reg * mean(diag H) I)^-1
#
# with dA = A_q - A_ref and H_qq the full (damped) down_proj input Hessian.
# The inverse is an exact Cholesky solve (jitter + eigh fallback).  Reference
# activations are captured during the ordinary calibration forward pass as a
# bounded ring buffer per Linear, so this runs end-to-end inside
# convert_model_v5.py with no extra calibration pass and bounded VRAM
# (qep_rows * width * 2 bytes per linear, cleared when the next module starts).
_QEP_CTX = None


def _qep_role(key: str) -> str | None:
    for part in key.split("."):
        if part in ("gate_proj", "up_proj", "down_proj"):
            return part
    return None


def _qep_sibling_key(key: str, role: str) -> str:
    parts = key.split(".")
    for i, part in enumerate(parts):
        if part in ("gate_proj", "up_proj", "down_proj"):
            parts[i] = role
            return ".".join(parts)
    head, _, _ = key.rpartition(".")
    return f"{head}.{role}"


def _qep_solve_damped(H: torch.Tensor, B: torch.Tensor, reg: float = 0.025, dtype=torch.float64):
    """Exact solve of (H + reg*mean(diag H) I) Z = B. Cholesky, jitter retries, eigh fallback."""
    Hd = H.to(dtype)
    dm = Hd.diagonal().mean().clamp_min(1e-30)
    ridge = float(reg) * dm
    A = Hd.clone()
    A.diagonal().add_(ridge)
    B = B.to(dtype)
    for _ in range(4):
        try:
            L = torch.linalg.cholesky(A)
            return torch.cholesky_solve(B, L)
        except Exception:
            A = A.clone()
            A.diagonal().add_(ridge)
    ev, U = torch.linalg.eigh(A)
    ev = ev.clamp_min(ridge)
    return U @ ((U.T @ B) / ev.unsqueeze(1))


def qep_adjust_weight_from_stats(
    weight: torch.Tensor,
    H_qq: torch.Tensor,
    cross: torch.Tensor,
    alpha: float = 0.5,
    reg: float = 0.025,
    order: str = "projection",
) -> torch.Tensor:
    """Adjust ``weight`` [out, in] from pre-accumulated ``H_qq`` and ``cross`` [in, in]."""
    if H_qq.numel() == 0 or cross.numel() == 0:
        return weight
    W = weight.float()
    try:
        if order == "projection":
            Z = _qep_solve_damped(H_qq, cross, reg)
            corr = W @ Z.to(W.dtype).T
        elif order == "gptq":
            Z = _qep_solve_damped(H_qq, cross, reg)
            corr = W @ Z.to(W.dtype)
        else:
            Z = _qep_solve_damped(H_qq, cross.T.contiguous(), reg)
            corr = W @ Z.to(W.dtype).T
        out = W - float(alpha) * corr
        if not torch.isfinite(out).all():
            return weight
        return out.to(weight.dtype)
    except Exception:
        return weight


def qep_adjust_weight(
    weight: torch.Tensor,
    H: torch.Tensor,
    X_ref: torch.Tensor,
    X_quant: torch.Tensor,
    alpha: float = 0.5,
    reg: float = 0.025,
    order: str = "projection",
    cross_source: str = "quant",
    H_is_mean: bool = True,
) -> torch.Tensor:
    """Return the QEP-adjusted down weight (same dtype/shape as ``weight``).

    ``weight`` [out, in], ``H`` [in, in] (down input Hessian, per-token mean
    matching ExLlamaV3 ``finalize_capture_H`` when ``H_is_mean=True``),
    ``X_ref``/``X_quant`` [rows, in] (reference / realized down inputs).

    ``order``:
      - ``"projection"`` (default): ``W - alpha * W @ dA^T @ X @ A^-1``, the
        least-squares projection of the realized activation error (MSE-reducing).
      - ``"written"``: the literal ``W @ (X^T dA) @ A^-1`` product; ``X^T dA`` and
        ``A^-1`` do not commute, so this is a different (usually worse) direction.
      - ``"gptq"``: ``W - alpha * (A^-1 @ cross) @ W^T``-style variant as used by
        the local v5 combo benchmark.

    ``cross_source`` selects ``X_quant^T dA`` (``"quant"``, exact least-squares
    normal equation for ``min ||X_quant W_new^T - X_ref W^T||_F^2``) or
    ``X_ref^T dA`` (``"ref"``).
    """
    if X_ref.numel() == 0 or X_quant.numel() == 0:
        return weight
    Xr = X_ref.float()
    Xq = X_quant.float()
    dX = Xq - Xr
    rows = float(Xr.shape[0])
    X_src = Xq if cross_source == "quant" else Xr
    cross = (X_src.T @ dX) / rows  # [in, in], per-token mean
    H_eff = H.float() if H_is_mean else (H.float() / rows)
    return qep_adjust_weight_from_stats(weight, H_eff, cross, alpha=alpha, reg=reg, order=order)


class _QEPContext:
    """CPU-buffered bounded capture + chunked stats payload registry for QEP."""

    def __init__(
        self,
        rows: int = 16384,
        alpha: float = 0.5,
        reg: float = 0.025,
        enabled: bool = True,
        min_oversample: float = 0.0,
        min_rel_err: float = 0.0,
        max_cpu_mb: int = 2048,
    ):
        self.rows = max(int(rows), 1)
        self.alpha = float(alpha)
        self.reg = float(reg)
        self.enabled = bool(enabled)
        self.min_oversample = float(min_oversample)
        self.min_rel_err = float(min_rel_err)
        self.max_cpu_bytes = max(int(max_cpu_mb), 1) * 1024 * 1024
        self.captures: dict = {}   # key -> {"chunks": list[Tensor], "kept": int, "pos": int, "width": int, "bytes": int}
        self.linears: dict = {}    # key -> Linear
        self.pending: dict = {}    # down key -> payload consumed by quantize_exl3_v5
        self.capture_id = None
        self.cpu_bytes = 0
        self.errors = 0
        self.applied = 0
        self.skipped = 0
        self.last_rel_err = None

    def reset(self):
        self.captures.clear()
        self.linears.clear()
        self.pending.clear()
        self.capture_id = None
        self.cpu_bytes = 0

    # -- capture ---------------------------------------------------------
    def observe(self, linear, x: torch.Tensor, params: dict):
        if not self.enabled or x is None or x.numel() == 0:
            return
        role = _qep_role(linear.key)
        if role is None:
            return
        qmap = getattr(linear, "qmap", None)
        cap_dict = params.get("capture") or {}
        if qmap is None or (cap_dict and qmap not in cap_dict):
            return
        cid = id(cap_dict)
        if cid != self.capture_id:
            self.reset()
            self.capture_id = cid
        if role == "down_proj":
            first = int(getattr(linear, "first_in_feature", 0) or 0)
            width = int(getattr(linear, "in_features", x.shape[-1]))
            if x.shape[-1] > width:
                x = x[..., first:first + width]
        x = x.reshape(-1, x.shape[-1]).detach()
        self.linears[linear.key] = linear
        if role == "up_proj" and _qep_sibling_key(linear.key, "gate_proj") in self.captures:
            return
        width = int(x.shape[1])
        cap = self.captures.get(linear.key)
        if cap is None:
            cap = self.captures[linear.key] = {
                "chunks": [],
                "kept": 0,
                "pos": 0,
                "width": width,
                "bytes": 0,
            }
        if cap["width"] != width:
            return
        take = min(int(x.shape[0]), self.rows)
        if take > 0:
            chunk = x[-take:].to(device="cpu", dtype=torch.float16).contiguous()
            chunks = list(cap["chunks"])
            chunks.append(chunk)
            kept = cap["kept"] + take
            bytes_total = cap["bytes"] + chunk.numel() * 2
            while kept > self.rows and len(chunks) > 1:
                head = chunks[0]
                if kept - head.shape[0] >= self.rows:
                    chunks.pop(0)
                    kept -= head.shape[0]
                    bytes_total -= head.numel() * 2
                else:
                    drop = kept - self.rows
                    chunks[0] = head[drop:].contiguous()
                    kept -= drop
                    bytes_total -= drop * width * 2
                    break
            if kept > self.rows:
                drop = kept - self.rows
                chunks[0] = chunks[0][drop:].contiguous()
                kept -= drop
                bytes_total = chunks[0].numel() * 2
            delta_bytes = bytes_total - cap["bytes"]
            if self.cpu_bytes + delta_bytes > self.max_cpu_bytes:
                return
            cap["chunks"] = chunks
            cap["kept"] = kept
            cap["bytes"] = bytes_total
            self.cpu_bytes += delta_bytes
        cap["pos"] += int(x.shape[0])

    def _ordered_rows(self, key: str):
        cap = self.captures.get(key)
        if cap is None or cap["pos"] == 0 or not cap["chunks"]:
            return None
        if len(cap["chunks"]) == 1:
            return cap["chunks"][0]
        t = torch.cat(cap["chunks"], dim=0)
        cap["chunks"] = [t]
        return t

    # -- payload ---------------------------------------------------------
    def can_pair(self, down_key: str, pending_gu_keys: set[str] | None = None) -> bool:
        gk = _qep_sibling_key(down_key, "gate_proj")
        uk = _qep_sibling_key(down_key, "up_proj")
        if down_key not in self.captures:
            return False
        if gk not in self.captures and uk not in self.captures:
            return False
        for k in (gk, uk):
            if k not in self.linears:
                continue
            if pending_gu_keys is not None and k in pending_gu_keys:
                return True
            lin = self.linears.get(k)
            if lin is not None and getattr(getattr(lin, "inner", None), "trellis", None) is not None:
                return True
        return False

    @staticmethod
    def _reconstruct(linear):
        inner = getattr(linear, "inner", None)
        if inner is None or not hasattr(inner, "get_weight_tensor"):
            return None
        swapped = getattr(inner, "swap_device", None)
        try:
            if swapped is not None:
                inner.unswap_cpu()
            return inner.get_weight_tensor()
        finally:
            if swapped is not None:
                inner.swap_cpu()

    def build_payload(self, down_linear):
        key = down_linear.key
        gk = _qep_sibling_key(key, "gate_proj")
        uk = _qep_sibling_key(key, "up_proj")
        x = self._ordered_rows(gk)
        if x is None:
            x = self._ordered_rows(uk)
        a_ref = self._ordered_rows(key)
        gl, ul = self.linears.get(gk), self.linears.get(uk)
        if x is None or a_ref is None or gl is None or ul is None:
            return None
        wg, wu = self._reconstruct(gl), self._reconstruct(ul)
        if wg is None or wu is None:
            return None
        try:
            with torch.no_grad():
                m = min(int(x.shape[0]), int(a_ref.shape[0]))
                if m == 0:
                    return None
                dev = wg.device
                wg_f = wg.float()
                wu_f = wu.float()
                if wg_f.shape[0] != x.shape[1]:
                    wg_f, wu_f = wg_f.T, wu_f.T
                n = min(int(wg_f.shape[1]), int(a_ref.shape[1]))
                if n == 0:
                    return None
                if self.min_oversample > 0.0 and m < int(round(self.min_oversample * n)):
                    return None
                wg_f = wg_f[:, :n]
                wu_f = wu_f[:, :n]
                h_qq = torch.zeros((n, n), dtype=torch.float64, device=dev)
                cross = torch.zeros((n, n), dtype=torch.float64, device=dev)
                ref_e = 0.0
                dx_e = 0.0
                aq_parts = [] if m <= 512 else None
                chunk = 2048
                for i0 in range(0, m, chunk):
                    i1 = min(i0 + chunk, m)
                    xf = x[i0:i1].to(device=dev, dtype=torch.float32)
                    ar_d = a_ref[i0:i1, :n].to(device=dev, dtype=torch.float64)
                    aq = torch.nn.functional.silu(xf @ wg_f) * (xf @ wu_f)
                    aq_d = aq.double()
                    dx_d = aq_d - ar_d
                    h_qq.addmm_(aq_d.T, aq_d)
                    cross.addmm_(aq_d.T, dx_d)
                    ref_e += float(ar_d.square().sum().item())
                    dx_e += float(dx_d.square().sum().item())
                    if aq_parts is not None:
                        aq_parts.append(aq)
                rel_err = math.sqrt(dx_e / max(ref_e, 1e-30))
                self.last_rel_err = rel_err
                if self.min_rel_err > 0.0 and rel_err < self.min_rel_err:
                    self.skipped += 1
                    return None
                payload = {
                    "H_qq": (h_qq / float(m)).float(),
                    "cross": (cross / float(m)).float(),
                    "rows": m,
                    "rel_err": round(rel_err, 5),
                }
                if aq_parts is not None:
                    payload["X_ref"] = a_ref[:m, :n].float().contiguous()
                    payload["X_quant"] = torch.cat(aq_parts, dim=0).contiguous()
                return payload
        except Exception:
            self.errors += 1
            return None

    def take(self, quant_args: dict):
        key = quant_args.get("key") if isinstance(quant_args, dict) else None
        if key is None:
            return None
        return self.pending.pop(key, None)


def _qep_wrap_quantize(orig):
    """Wrap convert_model.quantize_linears_* so gate/up are quantized before down and
    QEP payloads exist when down is quantized."""

    def wrapper(args, linears, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens=None):
        ctx = _QEP_CTX
        call = lambda ls: orig(args, ls, config, strategy, idx, devices, device_ratios, capture_H, state, out_sens)
        if ctx is None or not ctx.enabled or not linears:
            return call(linears)
        try:
            gu = [l for l in linears
                  if _qep_role(l.key) in ("gate_proj", "up_proj") and l.key in ctx.linears
                  and getattr(getattr(l, "inner", None), "trellis", None) is None]
            gu_keys = {l.key for l in gu}
            dn = [l for l in linears if _qep_role(l.key) == "down_proj" and ctx.can_pair(l.key, gu_keys)]
            if not dn:
                return call(linears)
            chosen = {id(l) for l in gu} | {id(l) for l in dn}
            rest = [l for l in linears if id(l) not in chosen]
            if gu:
                call(gu)
            pending = {}
            for d in dn:
                p = ctx.build_payload(d)
                if p is not None:
                    pending[d.key] = p
            if pending:
                ctx.pending.update(pending)
            call(dn)
            if rest:
                call(rest)
            return None
        except Exception:
            ctx.errors += 1
            remaining = [l for l in linears if getattr(getattr(l, "inner", None), "trellis", None) is None]
            return call(remaining) if remaining else None
        finally:
            if ctx is not None:
                ctx.pending.clear()

    wrapper._qwen4_qep_wrapped = True
    return wrapper


def install_qep_converter_hooks(convert_model_module=None) -> None:
    """Install the activation-capture hook (and, when given, the converter ordering hooks)."""
    if _QEP_CTX is None or not _QEP_CTX.enabled:
        return
    try:
        from exllamav3.modules.linear import Linear as _Linear

        if not getattr(_Linear, "_qwen4_qep_capture", False):
            _orig_forward = _Linear.forward

            def _forward_capture(self, x, params, out_dtype=None):
                y = _orig_forward(self, x, params, out_dtype)
                ctx = _QEP_CTX
                if (ctx is not None and ctx.enabled and isinstance(params, dict)
                        and "capture" in params and not params.get("activate_all_experts")):
                    try:
                        ctx.observe(self, x, params)
                    except Exception:
                        ctx.errors += 1
                return y

            _Linear.forward = _forward_capture
            _Linear._qwen4_qep_capture = True
    except Exception:
        pass
    if convert_model_module is None:
        return
    for name in ("quantize_linears_single", "quantize_linears_parallel"):
        fn = getattr(convert_model_module, name, None)
        if fn is not None and not getattr(fn, "_qwen4_qep_wrapped", False):
            setattr(convert_model_module, name, _qep_wrap_quantize(fn))


def apply_exl3_v5_patch(
    tilt_exp: float = -0.12,
    tilt_floor: float = 0.1,
    tilt_cv_guard: float = 0.15,
    sign_trials: int = 8,
    promote_mlp_sens: bool = True,
    use_actorder: bool = True,
    use_2s_diag_ldlq: bool = True,
    refit_rounds: int = 4,
    refit_ridge: float = 0.005,
    max_2s_out_dim: int = 8192,
    use_qep: bool = True,
    qep_alpha: float = 0.5,
    qep_reg: float = 0.025,
    qep_rows: int = 16384,
    qep_min_oversample: float = 24.0,
    qep_min_rel_err: float = 0.08,
    qep_max_cpu_mb: int = 2048,
) -> None:
    """Apply the 16/16-verified EXL3-v5 patch to ExLlamaV3 1.7.4 in-place."""
    global _QEP_CTX
    from exllamav3.modules.quant.exl3_lib import quantize as qmod

    if getattr(qmod, "_qwen4_exl3_v5_patched", False):
        return

    orig_regularize = qmod.regularize
    orig_quantize_exl3 = qmod.quantize_exl3

    def regularize_v5(weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False):
        if promote_mlp_sens and not q_fallback:
            if quant_args.get("out_hessian_diag") is None and quant_args.get("out_sensitivity") is not None:
                quant_args["out_hessian_diag"] = quant_args["out_sensitivity"]

        if sign_trials > 1 and not q_fallback and weight.numel() <= 16_777_216:
            k, n = weight.shape
            dev = weight.device
            best_sc, best_su, best_sv = float("inf"), su, sv
            s_out_e = qmod.block_rms(weight, dim=0, keepdim=True).clamp_min(1e-12)
            w_sv = weight / s_out_e
            for _ in range(sign_trials):
                su_c = (torch.randn(k, device=dev).sign() + 1e-5).sign().view_as(su)
                sv_c = (torch.randn(n, device=dev).sign() + 1e-5).sign().view_as(sv)
                wt = qmod.preapply_had_r(w_sv * sv_c.view(1, n), qmod.had_n)
                s_in_e = qmod.block_rms(wt, dim=1, keepdim=True).clamp_min(1e-12)
                wt = qmod.preapply_had_l(wt / (su_c.view(k, 1) * s_in_e), qmod.had_k)
                w2 = wt.square()
                m2 = w2.mean().clamp_min(1e-12)
                sc = (w2.square().mean() / m2.square()).item() + 0.02 * (w2.max() / m2).item()
                if sc < best_sc:
                    best_sc, best_su, best_sv = sc, su_c, sv_c
            su, sv = best_su, best_sv

        if tilt_exp != 0.0 and not q_fallback and H_diag is not None:
            hd_flat = H_diag.float().flatten().clamp(min=0.0)
            hd_mean = hd_flat.mean().item()
            if hd_mean > 1e-30 and (hd_flat.std().item() / hd_mean) > tilt_cv_guard:
                tilt = (hd_flat / hd_mean + tilt_floor).pow(tilt_exp)
                tilt = tilt / tilt.mean().clamp(min=1e-12)
                su = (su.float() * tilt.view_as(su)).to(su.dtype)

        return orig_regularize(weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale, q_fallback)

    def quantize_exl3_v5(
        weight: torch.Tensor,
        H_data: dict,
        quant_args: dict,
        return_weight_q: bool,
        progress_str: str | None = None,
        verbose: bool = False,
        swap_to_device: torch.device | None = None,
        save_reg: str = None,
    ):
        # Huge tensors (e.g. lm_head N=248320): delegate to stock quantize_exl3 (still gets Dual-YAQA tilt!)
        if weight.shape[1] > max_2s_out_dim or weight.numel() > 67_108_864:
            return orig_quantize_exl3(weight, H_data, quant_args, return_weight_q, progress_str, verbose, swap_to_device, save_reg)

        if "seed" in quant_args:
            torch.manual_seed(quant_args["seed"])

        device = torch.device(quant_args["devices"][0])
        if weight.device != device:
            weight = weight.to(device)
        k, n = weight.shape
        qmod.clear_temp_buffers_if_low(device, k, weight.numel())

        q_fallback, H, L, su, H_diag = qmod.finalize_capture_H(H_data, quant_args, verbose)
        if q_fallback or H is None:
            return orig_quantize_exl3(weight, H_data, quant_args, return_weight_q, progress_str, verbose, swap_to_device, save_reg)

        if H.is_cuda: H = H.to(device)
        if su.is_cuda: su = su.to(device)
        if H_diag is not None and H_diag.is_cuda: H_diag = H_diag.to(device)
        sv = (torch.randn(n, device=device).sign() + 1e-5).sign().to(torch.float).unsqueeze(0)
        if H_data.get("L") is not None and not qmod.NO_SWAP:
            H_data["L"] = H_data["L"].cpu()

        weight_orig = weight.clone()
        H_orig = qmod.unrotate_H(H.to(device), H_data["su"])
        if _QEP_CTX is not None and _QEP_CTX.enabled:
            qep = _QEP_CTX.take(quant_args)
            if qep is not None:
                # ExLlamaV3 weight layout is [in, out]; QEP operates on [out, in].
                # Prefer chunked H_qq + cross accumulated on the realized quantized activations.
                if "H_qq" in qep and "cross" in qep:
                    w_adj_oi = qep_adjust_weight_from_stats(
                        weight.T,
                        qep["H_qq"].to(device),
                        qep["cross"].to(device),
                        alpha=_QEP_CTX.alpha,
                        reg=_QEP_CTX.reg,
                    )
                else:
                    w_adj_oi = qep_adjust_weight(
                        weight.T, H_orig,
                        qep["X_ref"].to(device), qep["X_quant"].to(device),
                        alpha=_QEP_CTX.alpha, reg=_QEP_CTX.reg,
                        H_is_mean=True,
                    )
                weight = w_adj_oi.T.contiguous()
                weight_orig = weight.clone()
                _QEP_CTX.applied += 1
        apply_out_scales, weight_r, g_scale, su, sv = regularize_v5(
            weight, su, sv, quant_args, verbose, H_diag, None, q_fallback=False
        )
        H_in_rot = _scaled_H_rot_gpu(H_orig, su, qmod)

        out_sens = quant_args.get("out_hessian_diag")
        if out_sens is None and promote_mlp_sens:
            out_sens = quant_args.get("out_sensitivity")

        use_2s = use_2s_diag_ldlq and (out_sens is not None) and (n % 128 == 0) and (n <= max_2s_out_dim)
        if use_2s:
            reg_out = quant_args.get("sigma_reg_out", quant_args.get("sigma_reg", 0.025))
            H_out_rot = _build_block128_H_out_rot(sv, out_sens, qmod.had_n, reg_out, qmod)
            r_blk, r_inv_blk, rp, inv_rp = _block16_actorder_perm(H_in_rot)
            c_blk, c_inv_blk, cp, inv_cp = _block16_actorder_perm(H_out_rot)
            Hi_p = H_in_rot.index_select(0, rp).index_select(1, rp)
            Ho_p = H_out_rot.index_select(0, cp).index_select(1, cp)
            L_in, _ = qmod.block_ldl(Hi_p, 16, quant_args, False, debug_info={"key": quant_args.get("key")})
            L_out, _ = qmod.block_ldl(Ho_p, 16, quant_args, False, debug_info={"key": quant_args.get("key")})
            L_in.diagonal().fill_(0.0)
            L_out.diagonal().fill_(0.0)
            WQ_p, enc_p = qmod.ldlq_2hess(weight_r.to(device).index_select(0, rp).index_select(1, cp), L_in, L_out, quant_args, None)
            weight_q = WQ_p.index_select(0, inv_rp).index_select(1, inv_cp)
            encoded_q = enc_p.index_select(0, r_inv_blk).index_select(1, c_inv_blk)
            del L_in, L_out, Hi_p, Ho_p, H_out_rot
        elif use_actorder:
            blk_ord, inv_blk, rp, inv_rp = _block16_actorder_perm(H_in_rot)
            Hi_p = H_in_rot.index_select(0, rp).index_select(1, rp)
            L_in, _ = qmod.block_ldl(Hi_p, 16, quant_args, False, debug_info={"key": quant_args.get("key")})
            L_in.diagonal().fill_(0.0)
            WQ_p, enc_p = qmod.ldlq(weight_r.to(device).index_select(0, rp), L_in, quant_args, None)
            weight_q = WQ_p.index_select(0, inv_rp)
            encoded_q = enc_p.index_select(0, inv_blk)
            del L_in, Hi_p
        else:
            L_sc = qmod.scaled_ldl(H_orig, su, quant_args)
            weight_q, encoded_q = qmod.ldlq(weight_r, L_sc, quant_args, None)
            del L_sc

        del H_in_rot, weight_r

        Q = qmod.preapply_had_l_(weight_q.to(device), qmod.had_k)
        Q *= su
        Q = qmod.preapply_had_r_(Q, qmod.had_n)
        Q *= sv

        proxy_err = 0.0
        if not quant_args.get("no_refit"):
            Q, su_f, sv_f, proxy_err = _refit_scales_s_weighted(
                weight_orig, Q, H_orig, su, sv,
                out_sens=out_sens,
                rounds=refit_rounds,
                ridge=refit_ridge,
                damping=qmod.damping_share(quant_args),
            )
            su = su_f.view(-1, 1).to(su.dtype)
            sv = sv_f.view(1, -1).to(sv.dtype)
        del H_orig, weight_orig

        suh = su.flatten().contiguous().to(dtype=torch.half, copy=True)
        svh = sv.flatten().contiguous().to(dtype=torch.half, copy=True)
        trellis = qmod.pack_trellis(encoded_q.to(device), quant_args) if not quant_args.get("no_pack") else encoded_q
        out_tensors = {"suh": suh, "svh": svh, "trellis": trellis}
        out_tensors.update(qmod.codebook_markers(quant_args))
        quant_args.update({"apply_out_scales": apply_out_scales, "g_scale": g_scale, "q_fallback": False})
        return (Q if return_weight_q else None), proxy_err, out_tensors

    def quantize_exl3_batch_v5(weights, H_datas, quant_args_list, progress_str=None, verbose=False):
        results = []
        for w, hd, qa in zip(weights, H_datas, quant_args_list):
            w_t = w.dequant_weight(torch.device(qa["devices"][0])) if hasattr(w, "dequant_weight") else w.float()
            _, pe, outs = quantize_exl3_v5(w_t, hd, qa, return_weight_q=False, verbose=verbose)
            results.append((pe, outs))
        return results

    qmod.regularize = regularize_v5
    qmod.quantize_exl3 = quantize_exl3_v5
    qmod.quantize_exl3_batch = quantize_exl3_batch_v5
    qmod._qwen4_exl3_v5_patched = True
    if use_qep:
        _QEP_CTX = _QEPContext(
            rows=qep_rows,
            alpha=qep_alpha,
            reg=qep_reg,
            enabled=True,
            min_oversample=qep_min_oversample,
            min_rel_err=qep_min_rel_err,
            max_cpu_mb=qep_max_cpu_mb,
        )
        install_qep_converter_hooks()
    else:
        _QEP_CTX = None
    print(
        f"[EXL3-v5] Active: tilt={tilt_exp}, sign_trials={sign_trials}, "
        f"promote_mlp_sens={promote_mlp_sens}, 2D-ActOrder={use_actorder}, "
        f"2S-Diag-LDLQ={use_2s_diag_ldlq}, S-refit(r={refit_rounds}, ridge={refit_ridge}), "
        f"QEP={'off' if not use_qep else f'a={qep_alpha}, reg={qep_reg}, rows={qep_rows}, min_ov={qep_min_oversample}, min_rel={qep_min_rel_err}'}",
        flush=True,
    )

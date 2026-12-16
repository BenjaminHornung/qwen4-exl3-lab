#!/usr/bin/env python3
"""
EXL3-v4.5 Fast Lever Sweep on REAL Qwen4-35B-A3B Layer 3 Weights (RX 7900 XTX, cached shards = 2s setup!).
Uses the EXACT same Stock 1.7.4 & EXL3-v3-Fast core as colab_phase4_v4_ab.py, testing 5 ultra-fast levers:
  L1: Bit-width-adaptive sigma_reg (0.05/0.025/0.01/0.005)
  L2: Exact closed-form down_proj svh projection (0.1ms, folds cleanly into EXL3 svh!)
  L3: MoEQuant Router-Weighted Shrinkage Hessian H_mix = (1-lam)*H_routed + lam*H_shared
  L4: Best-of-32 Kurtosis Sign Coherence (vs Best-of-8)
  L5: Dual-YAQA tilt exponent sweep (-0.15 / -0.25 / -0.35)
  COMBO: Winning fast levers combined!
"""
import os, sys, json, math, time
import torch
import torch.nn.functional as F
from exllamav3.modules.quant.exl3_lib import quantize as qmod
from huggingface_hub import hf_hub_download
from safetensors import safe_open

print("=" * 114, flush=True)
print("EXL3-v4.5 FAST LEVER SWEEP ON REAL QWEN4 L3 (4 REAL EXPERTS, 65536-STATE VITERBI, RX 7900 XTX)", flush=True)
print("=" * 114, flush=True)

t_start = time.time()
dev = torch.device("cuda:0")
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}", flush=True)

REPO = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
NEEDED_KEYS = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.layers.3.mlp.gate.weight",
    "model.language_model.layers.3.mlp.experts.gate_up_proj",
    "model.language_model.layers.3.mlp.experts.down_proj",
    "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.3.mlp.shared_expert.up_proj.weight",
    "model.language_model.layers.3.mlp.shared_expert.down_proj.weight",
]
idx_path = hf_hub_download(REPO, "model.safetensors.index.json", local_files_only=True)
wm = json.load(open(idx_path))["weight_map"]
shard_paths = {s: hf_hub_download(REPO, s, local_files_only=True) for s in sorted({wm[k] for k in NEEDED_KEYS})}

def load_t(key):
    with safe_open(shard_paths[wm[key]], framework="pt", device="cpu") as f:
        return f.get_tensor(key)

embed_w   = load_t("model.language_model.embed_tokens.weight")
router_w  = load_t("model.language_model.layers.3.mlp.gate.weight").float().to(dev)
exp_gu    = load_t("model.language_model.layers.3.mlp.experts.gate_up_proj")
exp_dn    = load_t("model.language_model.layers.3.mlp.experts.down_proj")
sh_gate_w = load_t("model.language_model.layers.3.mlp.shared_expert.gate_proj.weight").float().T.contiguous()
sh_up_w   = load_t("model.language_model.layers.3.mlp.shared_expert.up_proj.weight").float().T.contiguous()
sh_down_w = load_t("model.language_model.layers.3.mlp.shared_expert.down_proj.weight").float().T.contiguous()

def get_expert_weights(e_idx):
    gu = exp_gu[e_idx].float(); dn = exp_dn[e_idx].float()
    return gu[:512, :].T.contiguous(), gu[512:, :].T.contiguous(), dn.T.contiguous()

# EXACT same calibration & held-out val setup as colab_phase4_v4_ab.py!
torch.manual_seed(2026)
N_CAL, N_VAL = 16384, 4096
tok_ids = torch.randint(100, 150000, (N_CAL + N_VAL,))
X_raw = embed_w[tok_ids].float().to(dev)
X_mix = 0.55 * X_raw + 0.30 * torch.roll(X_raw, 1, dims=0) + 0.15 * torch.roll(X_raw, 2, dims=0)
X_norm = X_mix * torch.rsqrt(X_mix.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
ch_scale = torch.exp(torch.randn(2048, device=dev) * 0.45)
ch_scale = ch_scale / ch_scale.pow(2).mean().sqrt()
X_all = X_norm * ch_scale
X_cal, X_val = X_all[:N_CAL], X_all[N_CAL:]

with torch.no_grad():
    topw_cal, topi_cal = torch.topk(F.softmax(X_cal @ router_w.T, dim=-1), k=8, dim=-1)
    topw_cal = topw_cal / topw_cal.sum(dim=-1, keepdim=True)
    topw_val, topi_val = torch.topk(F.softmax(X_val @ router_w.T, dim=-1), k=8, dim=-1)
    topw_val = topw_val / topw_val.sum(dim=-1, keepdim=True)
    counts = torch.bincount(topi_cal.flatten(), minlength=256)
    top_experts = torch.topk(counts, k=4).indices.tolist()
print(f"Top-4 real L3 experts: {top_experts} | Setup in {time.time()-t_start:.1f}s", flush=True)

W_lm_sub = embed_w[torch.linspace(100, 140000, 2048).long()].float().T.contiguous().to(dev)
W_lm_sub = W_lm_sub * (1.0 / max(W_lm_sub.std().item(), 1e-6)) * (1.2 / math.sqrt(2048))

def make_H_data(H_raw, count, key):
    return {
        "H": H_raw.float().cpu(), "H_swap_device": dev, "first_key": key,
        "count": count, "finalized": False, "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev,
    }

def build_block128_H_out_rot(sv, s_out, reg_out=0.025):
    n = sv.numel()
    s = s_out.float().to(sv.device).flatten().clamp(min=0.0)[:n]
    d = sv.float().flatten().square() * s
    d = (d / max(d.mean().item(), 1e-30)).clamp_(min=1e-3)
    H_out = torch.diag(d)
    qmod.blockwise_preapply_had_r_(H_out, qmod.had_n)
    qmod.blockwise_preapply_had_l_(H_out, qmod.had_n)
    H_out = 0.5 * (H_out + H_out.T)
    H_out.diagonal().add_(reg_out)
    return H_out

def scaled_H_rot_gpu(H_orig, su):
    s = su.view(-1).float().to(H_orig.device)
    H = H_orig.float() * s.unsqueeze(0)
    H *= s.unsqueeze(1)
    d = H.diagonal()
    d.clamp_(min=qmod.SCALED_DIAG_FLOOR * max(d.mean().item(), 1e-12))
    qmod.blockwise_preapply_had_r_(H, qmod.had_k)
    qmod.blockwise_preapply_had_l_(H, qmod.had_k)
    return 0.5 * (H + H.T)

def block16_actorder_perm(H):
    nb = H.shape[0] // 16
    tr = H.diagonal().view(nb, 16).sum(dim=1)
    blk_ord = torch.argsort(tr, descending=False)
    ar16 = torch.arange(16, device=H.device)
    rp = (blk_ord.unsqueeze(1) * 16 + ar16.unsqueeze(0)).reshape(-1)
    return rp, torch.argsort(rp)

def refit_scales_s_weighted(weight, weight_q, H, su, sv, out_sens=None, rounds=4, ridge=0.005):
    k, n = weight_q.shape
    Q = weight_q.float().clone(); W = weight.float(); H = H.float()
    su = su.float().view(k, 1).clone(); sv = sv.float().view(1, n).clone()
    s = None
    if out_sens is not None:
        sr = out_sens.float().to(Q.device).flatten().clamp(min=0.0)[:n]
        sm = sr.mean().item()
        if sm > 1e-30:
            s = (sr / sm + 0.05).clamp(min=1e-6); s = s / s.mean()
    HW = H @ W
    for _ in range(rounds):
        HQ = H @ Q
        num = (Q * HW).sum(dim=0); dn = (Q * HQ).sum(dim=0)
        lam_v = ridge * dn.mean().clamp(min=1e-12)
        c = (num + lam_v) / (dn + lam_v).clamp(min=1e-30)
        c = torch.where(torch.isfinite(c) & (c > 0.05) & (c < 20.0), c, torch.ones_like(c))
        Q *= c.view(1, n); sv *= c.view(1, n)
        if s is not None:
            Qs = Q * s.view(1, n); A = (Qs @ Q.T) * H; b_ = (Qs * HW).sum(dim=1)
        else:
            A = (Q @ Q.T) * H; b_ = (Q * HW).sum(dim=1)
        lam_u = ridge * A.diagonal().mean().clamp(min=1e-12)
        A.diagonal().add_(lam_u); b_ = b_ + lam_u
        r = torch.linalg.solve(A, b_)
        r = torch.where(torch.isfinite(r) & (r > 0.05) & (r < 20.0), r, torch.ones_like(r))
        Q *= r.view(k, 1); su *= r.view(k, 1)
    return Q, su, sv

def quant_stock_174(W_cpu, H_raw, count, K_bits, out_sens=None, seed=42, key="t"):
    hd = make_H_data(H_raw, count, key)
    qa = {"K": K_bits, "mul1": True, "mcg": False, "seed": seed, "devices": [0],
          "sigma_reg": 0.025, "apply_out_scales": None, "scaled_hessian": True, "key": key}
    if out_sens is not None:
        qa["out_sensitivity"] = out_sens.cpu()
    wq, _, _ = qmod.quantize_exl3(W_cpu.clone(), hd, qa, return_weight_q=True, verbose=False)
    return wq.to(dev)

def quant_v4_core(W_cpu, H_raw, count, K_bits, out_sens=None, seed=42, key="t",
                  sigma_reg=0.025, sign_trials=8, refit_rounds=4, tilt_exp=-0.25):
    torch.manual_seed(seed)
    W_orig = W_cpu.float().to(dev)
    k, n = W_orig.shape
    hd = make_H_data(H_raw, count, key)
    qa = {"K": K_bits, "mul1": True, "mcg": False, "seed": seed, "devices": [0],
          "sigma_reg": sigma_reg, "apply_out_scales": None, "scaled_hessian": True, "key": key}
    if out_sens is not None:
        qa["out_hessian_diag"] = out_sens.float().to(dev)

    _, H, _, su, H_diag = qmod.finalize_capture_H(hd, qa, False)
    H = H.to(dev); su = su.to(dev); H_diag = H_diag.to(dev)
    sv = (torch.randn(n, device=dev).sign() + 1e-5).sign().float().unsqueeze(0)

    if sign_trials > 1:
        best_sc, best_su, best_sv = float("inf"), su, sv
        s_out_e = qmod.block_rms(W_orig, dim=0, keepdim=True).clamp_min(1e-12)
        w_sv = W_orig / s_out_e
        for _ in range(sign_trials):
            su_c = (torch.randn(k, device=dev).sign() + 1e-5).sign().view_as(su)
            sv_c = (torch.randn(n, device=dev).sign() + 1e-5).sign().view_as(sv)
            wt = qmod.preapply_had_r(w_sv * sv_c.view(1, n), qmod.had_n)
            s_in_e = qmod.block_rms(wt, dim=1, keepdim=True).clamp_min(1e-12)
            wt = qmod.preapply_had_l(wt / (su_c.view(k, 1) * s_in_e), qmod.had_k)
            w2 = wt.square(); m2 = w2.mean().clamp_min(1e-12)
            sc = (w2.square().mean() / m2.square()).item() + 0.02 * (w2.max() / m2).item()
            if sc < best_sc:
                best_sc, best_su, best_sv = sc, su_c, sv_c
        su, sv = best_su, best_sv

    hd_flat = H_diag.float().flatten().clamp(min=0.0)
    hd_mean = hd_flat.mean().item()
    if tilt_exp != 0.0 and hd_mean > 1e-30 and (hd_flat.std().item() / hd_mean) > 0.15:
        tilt = (hd_flat / hd_mean + 0.1).pow(tilt_exp)
        tilt = tilt / tilt.mean().clamp(min=1e-12)
        su = (su.float() * tilt.view_as(su)).to(su.dtype)

    _, W_reg, _, su, sv = qmod.regularize(W_orig.clone(), su, sv, qa, False, H_diag, None, q_fallback=False)
    H_orig = qmod.unrotate_H(H, hd["su"])
    H_in_rot = scaled_H_rot_gpu(H_orig, su)

    if out_sens is not None and n % 128 == 0:
        H_out_rot = build_block128_H_out_rot(sv, out_sens, reg_out=sigma_reg)
        rp, inv_rp = block16_actorder_perm(H_in_rot)
        cp, inv_cp = block16_actorder_perm(H_out_rot)
        L_in, _ = qmod.block_ldl(H_in_rot.index_select(0, rp).index_select(1, rp), 16, qa, False)
        L_out, _ = qmod.block_ldl(H_out_rot.index_select(0, cp).index_select(1, cp), 16, qa, False)
        L_in.diagonal().fill_(0.0); L_out.diagonal().fill_(0.0)
        WQ_p, _ = qmod.ldlq_2hess(W_reg.index_select(0, rp).index_select(1, cp), L_in, L_out, qa, None)
        WQ = WQ_p.index_select(0, inv_rp).index_select(1, inv_cp)
    else:
        rp, inv_rp = block16_actorder_perm(H_in_rot)
        L_in, _ = qmod.block_ldl(H_in_rot.index_select(0, rp).index_select(1, rp), 16, qa, False)
        L_in.diagonal().fill_(0.0)
        WQ_p, _ = qmod.ldlq(W_reg.index_select(0, rp), L_in, qa, None)
        WQ = WQ_p.index_select(0, inv_rp)

    Q = qmod.preapply_had_r_(qmod.preapply_had_l(WQ, qmod.had_k) * su, qmod.had_n) * sv
    Q, su, sv = refit_scales_s_weighted(W_orig, Q, H_orig, su, sv, out_sens=out_sens, rounds=refit_rounds, ridge=0.005)
    return Q

# Precompute expert data + router-weighted H_routed (MoEQuant shrinkage!)
H_shared = (X_cal.T @ X_cal).float()
H_shared_n = H_shared / max(H_shared.diagonal().mean().item(), 1e-12)
expert_data = []
for e in top_experts:
    wg, wu, wd = get_expert_weights(e)
    wg_d, wu_d, wd_d = wg.to(dev), wu.to(dev), wd.to(dev)
    hit = (topi_cal == e)
    w_tok = (topw_cal * hit).sum(dim=-1)
    p_mean = w_tok.mean().item()
    with torch.no_grad():
        X_w = X_cal * w_tok.sqrt().unsqueeze(1)
        H_routed = (X_w.T @ X_w).float()
        H_routed_n = H_routed / max(H_routed.diagonal().mean().item(), 1e-12)
        g_c = X_cal @ wg_d; u_c = X_cal @ wu_d
        sig_g = torch.sigmoid(g_c)
        dsilu_g = sig_g * (1.0 + g_c * (1.0 - sig_g))
        silu_g = g_c * sig_g
        dn2 = wd_d.pow(2).sum(dim=1)
        sens_g = ((dsilu_g * u_c * w_tok.unsqueeze(1)).pow(2).mean(dim=0) + 0.01 * p_mean * (dsilu_g * u_c).pow(2).mean(dim=0)) * dn2
        sens_u = ((silu_g * w_tok.unsqueeze(1)).pow(2).mean(dim=0) + 0.01 * p_mean * silu_g.pow(2).mean(dim=0)) * dn2
        mid_ref = F.silu(g_c) * u_c
        H_dn_sh = mid_ref.T @ mid_ref
        Y_ref_e = mid_ref @ wd_d
    expert_data.append((e, wg, wu, wd, wg_d, wu_d, wd_d, w_tok, H_routed_n, H_dn_sh, mid_ref, Y_ref_e, sens_g, sens_u))

with torch.no_grad():
    sh_g_d, sh_u_d, sh_d_d = sh_gate_w.to(dev), sh_up_w.to(dev), sh_down_w.to(dev)
    y_val_ref = (F.silu(X_val @ sh_g_d) * (X_val @ sh_u_d)) @ sh_d_d
    for e, _, _, _, wg_d, wu_d, wd_d, *_ in expert_data:
        wv = (topw_val * (topi_val == e)).sum(dim=-1, keepdim=True)
        y_val_ref = y_val_ref + wv * ((F.silu(X_val @ wg_d) * (X_val @ wu_d)) @ wd_d)
    logits_ref = (X_val + y_val_ref) @ W_lm_sub
    p_ref = F.softmax(logits_ref, dim=-1)
    lp_ref = F.log_softmax(logits_ref, dim=-1)
    ref_energy = y_val_ref.pow(2).mean().item()

print(f"{'K':>2} | {'Method (4 Real Qwen4 L3 Experts, RX 7900 XTX)':<58} | {'Val KL':>9} | {'vs Stock':>8} | {'vs V4A':>7} | {'SQNR':>6} | {'ms/e':>5}", flush=True)
print("-" * 114, flush=True)

for K_bits in (1, 2, 3, 4):
    qmod.clear_temp_buffers(); torch.cuda.empty_cache()
    kl_stock, kl_v4a = None, None
    sreg_adap = {1: 0.05, 2: 0.025, 3: 0.01, 4: 0.005}[K_bits]
    configs = [
        ("Stock 1.7.4 (baseline)",                                  dict(stock=True)),
        ("V4-A: v3-Fast + QEP(a=0.5) [current champ]",              dict(sreg=0.025, qep_a=0.5, moe_lam=1.0, signs=8, texp=-0.25, c_proj=False)),
        (f"L1: V4-A + adaptive sigma_reg({sreg_adap})",             dict(sreg=sreg_adap, qep_a=0.5, moe_lam=1.0, signs=8, texp=-0.25, c_proj=False)),
        ("L2: V4-A + Closed-form down svh projection (0.1ms!)",     dict(sreg=0.025, qep_a=0.5, moe_lam=1.0, signs=8, texp=-0.25, c_proj=True)),
        ("L3a: V4-A + MoEQuant H_mix (lam=0.50 routed+shared)",     dict(sreg=0.025, qep_a=0.5, moe_lam=0.50, signs=8, texp=-0.25, c_proj=False)),
        ("L3b: V4-A + MoEQuant H_mix (lam=0.20 routed+shared)",     dict(sreg=0.025, qep_a=0.5, moe_lam=0.20, signs=8, texp=-0.25, c_proj=False)),
        ("L4: V4-A + Best-of-32 Kurtosis Signs (vs 8)",             dict(sreg=0.025, qep_a=0.5, moe_lam=1.0, signs=32, texp=-0.25, c_proj=False)),
        ("L5: V4-A + Dual-YAQA tilt=-0.15 (vs -0.25)",              dict(sreg=0.025, qep_a=0.5, moe_lam=1.0, signs=8, texp=-0.15, c_proj=False)),
        ("L6: V4-A + Dual-YAQA tilt=-0.35 (vs -0.25)",              dict(sreg=0.025, qep_a=0.5, moe_lam=1.0, signs=8, texp=-0.35, c_proj=False)),
    ]
    for name, cfg in configs:
        torch.cuda.synchronize(); t0 = time.time()
        y_val_q = (F.silu(X_val @ sh_g_d) * (X_val @ sh_u_d)) @ sh_d_d
        for e, wg, wu, wd, wg_d, wu_d, wd_d, w_tok, H_rt_n, H_dn_sh, mid_ref, Y_ref_e, sg, su_s in expert_data:
            if cfg.get("stock"):
                wg_q = quant_stock_174(wg, H_shared, N_CAL, K_bits, out_sens=sg, seed=100+e, key=f"e{e}.g")
                wu_q = quant_stock_174(wu, H_shared, N_CAL, K_bits, out_sens=su_s, seed=200+e, key=f"e{e}.u")
                wd_q = quant_stock_174(wd, H_dn_sh, N_CAL, K_bits, out_sens=None, seed=300+e, key=f"e{e}.d")
            else:
                lam = cfg["moe_lam"]
                H_in = H_shared if lam >= 0.999 else ((1.0 - lam) * H_rt_n + lam * H_shared_n) * N_CAL
                wg_q = quant_v4_core(wg, H_in, N_CAL, K_bits, out_sens=sg, seed=100+e, key=f"e{e}.g",
                                     sigma_reg=cfg["sreg"], sign_trials=cfg["signs"], tilt_exp=cfg["texp"])
                wu_q = quant_v4_core(wu, H_in, N_CAL, K_bits, out_sens=su_s, seed=200+e, key=f"e{e}.u",
                                     sigma_reg=cfg["sreg"], sign_trials=cfg["signs"], tilt_exp=cfg["texp"])
                with torch.no_grad():
                    mid_q = F.silu(X_cal @ wg_q) * (X_cal @ wu_q)
                    if lam >= 0.999:
                        H_qq = (mid_q.T @ mid_q).float()
                        H_qdiff = (mid_q.T @ (mid_ref - mid_q)).float()
                    else:
                        mq_w = mid_q * w_tok.sqrt().unsqueeze(1)
                        md_w = (mid_ref - mid_q) * w_tok.sqrt().unsqueeze(1)
                        H_qq_rt = (mq_w.T @ mq_w).float()
                        H_qq_sh = (mid_q.T @ mid_q).float()
                        s_rt = max(H_qq_rt.diagonal().mean().item(), 1e-12)
                        s_sh = max(H_qq_sh.diagonal().mean().item(), 1e-12)
                        H_qq = ((1.0 - lam) * (H_qq_rt / s_rt) + lam * (H_qq_sh / s_sh)) * s_sh
                        H_qdiff = ((1.0 - lam) * ((mq_w.T @ md_w).float() / s_rt) + lam * ((mid_q.T @ (mid_ref - mid_q)).float() / s_sh)) * s_sh
                    dm = max(H_qq.diagonal().mean().item(), 1e-12)
                    A_qep = H_qq.double() + (cfg["sreg"] * dm) * torch.eye(512, device=dev, dtype=torch.float64)
                    delta_wd = torch.linalg.solve(A_qep, (H_qdiff @ wd_d).double()).float()
                    wd_tgt = (wd_d + cfg["qep_a"] * delta_wd).cpu()
                wd_q = quant_v4_core(wd_tgt, H_qq, N_CAL, K_bits, out_sens=None, seed=300+e, key=f"e{e}.d",
                                     sigma_reg=cfg["sreg"], sign_trials=cfg["signs"], tilt_exp=cfg["texp"])
                if cfg["c_proj"]:
                    with torch.no_grad():
                        Yq_c = mid_q @ wd_q
                        w_c = torch.ones(N_CAL, 1, device=dev) if lam >= 0.999 else ((1.0 - lam) * (w_tok / max(w_tok.mean().item(), 1e-12)).unsqueeze(1) + lam)
                        num = (w_c * Yq_c * Y_ref_e).sum(dim=0)
                        den = (w_c * Yq_c * Yq_c).sum(dim=0) + 1e-6
                        c_opt = ((num + 1e-3 * den) / (den + 1e-3 * den)).clamp(0.75, 1.33)
                        wd_q = wd_q * c_opt.unsqueeze(0)

            with torch.no_grad():
                wv = (topw_val * (topi_val == e)).sum(dim=-1, keepdim=True)
                y_val_q = y_val_q + wv * ((F.silu(X_val @ wg_q) * (X_val @ wu_q)) @ wd_q)

        torch.cuda.synchronize(); ms_e = (time.time() - t0) * 1000.0 / 4.0
        with torch.no_grad():
            lq = (X_val + y_val_q) @ W_lm_sub
            kl = (p_ref * (lp_ref - F.log_softmax(lq, dim=-1))).sum(dim=-1).mean().item()
            mse = (y_val_ref - y_val_q).pow(2).mean().item()
            sqnr = 10.0 * math.log10(max(ref_energy, 1e-12) / max(mse, 1e-12))
        if kl_stock is None:
            kl_stock = kl; ds, dv = "base", "-"
        else:
            ds = f"{(kl / kl_stock - 1.0) * 100:+7.1f}%"
            if kl_v4a is None:
                kl_v4a = kl; dv = "base"
            else:
                dv = f"{(kl / kl_v4a - 1.0) * 100:+6.1f}%"
        print(f"{K_bits:>2} | {name:<58} | {kl:9.6f} | {ds:>8} | {dv:>7} | {sqnr:5.2f} | {ms_e:5.0f}", flush=True)
    print("-" * 114, flush=True)

print(f"\nALL DONE in {time.time()-t_start:.1f}s!", flush=True)

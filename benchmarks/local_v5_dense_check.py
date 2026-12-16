#!/usr/bin/env python3
"""
Verify EXL3-v5 (tilt=-0.12, signs=8, reg=0.025, QEP=0.5 on SwiGLU) on REAL Qwen4 L3:
  1. Shared Expert (SwiGLU, K=4, 5, 6)
  2. QSA Attention (q_proj, k_proj, v_proj, o_proj, K=4, 5, 6)
Ensures ZERO regressions on dense/attention/shared projections before full 40-layer runs!
"""
import os, sys, json, math, time
import torch
import torch.nn.functional as F
from exllamav3.modules.quant.exl3_lib import quantize as qmod
from huggingface_hub import hf_hub_download
from safetensors import safe_open

t0 = time.time()
dev = torch.device("cuda:0")
REPO = "OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic"
idx_path = hf_hub_download(REPO, "model.safetensors.index.json", local_files_only=True)
wm = json.load(open(idx_path))["weight_map"]

KEYS = [
    "model.language_model.embed_tokens.weight",
    "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.3.mlp.shared_expert.up_proj.weight",
    "model.language_model.layers.3.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.k_proj.weight",
    "model.language_model.layers.3.self_attn.v_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
]
# Check which shards are already cached locally
shard_paths = {}
for k in KEYS:
    s = wm[k]
    if s not in shard_paths:
        try:
            shard_paths[s] = hf_hub_download(REPO, s, local_files_only=True)
        except Exception:
            shard_paths[s] = None

avail_keys = [k for k in KEYS if shard_paths[wm[k]] is not None]
print(f"Locally cached L3 keys ({len(avail_keys)}/{len(KEYS)}): {[k.split('layers.3.')[1] if 'layers.3.' in k else k for k in avail_keys]}", flush=True)

def load_t(k):
    with safe_open(shard_paths[wm[k]], framework="pt", device="cpu") as f:
        return f.get_tensor(k)

embed_w = load_t("model.language_model.embed_tokens.weight")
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
H_x = (X_cal.T @ X_cal).float()

def make_H_data(H_raw, count, key):
    return {"H": H_raw.float().cpu(), "H_swap_device": dev, "first_key": key, "count": count,
            "finalized": False, "num_total": 0, "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev}

def build_block128_H_out_rot(sv, s_out, reg_out=0.025):
    n = sv.numel()
    s = s_out.float().to(sv.device).flatten().clamp(min=0.0)[:n]
    d = sv.float().flatten().square() * s
    d = (d / max(d.mean().item(), 1e-30)).clamp_(min=1e-3)
    H_out = torch.diag(d)
    qmod.blockwise_preapply_had_r_(H_out, qmod.had_n)
    qmod.blockwise_preapply_had_l_(H_out, qmod.had_n)
    H_out = 0.5 * (H_out + H_out.T); H_out.diagonal().add_(reg_out)
    return H_out

def scaled_H_rot_gpu(H_orig, su):
    s = su.view(-1).float().to(H_orig.device)
    H = H_orig.float() * s.unsqueeze(0); H *= s.unsqueeze(1)
    d = H.diagonal(); d.clamp_(min=qmod.SCALED_DIAG_FLOOR * max(d.mean().item(), 1e-12))
    qmod.blockwise_preapply_had_r_(H, qmod.had_k); qmod.blockwise_preapply_had_l_(H, qmod.had_k)
    return 0.5 * (H + H.T)

def block16_actorder_perm(H):
    nb = H.shape[0] // 16
    tr = H.diagonal().view(nb, 16).sum(dim=1)
    blk_ord = torch.argsort(tr, descending=False)
    rp = (blk_ord.unsqueeze(1) * 16 + torch.arange(16, device=H.device).unsqueeze(0)).reshape(-1)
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

def quant_stock(W_cpu, H_raw, count, K_bits, out_sens=None, seed=42, key="t"):
    hd = make_H_data(H_raw, count, key)
    qa = {"K": K_bits, "mul1": True, "mcg": False, "seed": seed, "devices": [0],
          "sigma_reg": 0.025, "apply_out_scales": None, "scaled_hessian": True, "key": key}
    if out_sens is not None: qa["out_sensitivity"] = out_sens.cpu()
    wq, _, _ = qmod.quantize_exl3(W_cpu.clone(), hd, qa, return_weight_q=True, verbose=False)
    return wq.to(dev)

def quant_v5(W_cpu, H_raw, count, K_bits, out_sens=None, seed=42, key="t", tilt_exp=-0.12):
    torch.manual_seed(seed)
    W_orig = W_cpu.float().to(dev); k, n = W_orig.shape
    hd = make_H_data(H_raw, count, key)
    qa = {"K": K_bits, "mul1": True, "mcg": False, "seed": seed, "devices": [0],
          "sigma_reg": 0.025, "apply_out_scales": None, "scaled_hessian": True, "key": key}
    if out_sens is not None: qa["out_hessian_diag"] = out_sens.float().to(dev)
    _, H, _, su, H_diag = qmod.finalize_capture_H(hd, qa, False)
    H = H.to(dev); su = su.to(dev); H_diag = H_diag.to(dev)
    sv = (torch.randn(n, device=dev).sign() + 1e-5).sign().float().unsqueeze(0)
    best_sc, best_su, best_sv = float("inf"), su, sv
    s_out_e = qmod.block_rms(W_orig, dim=0, keepdim=True).clamp_min(1e-12)
    w_sv = W_orig / s_out_e
    for _ in range(8):
        su_c = (torch.randn(k, device=dev).sign() + 1e-5).sign().view_as(su)
        sv_c = (torch.randn(n, device=dev).sign() + 1e-5).sign().view_as(sv)
        wt = qmod.preapply_had_r(w_sv * sv_c.view(1, n), qmod.had_n)
        s_in_e = qmod.block_rms(wt, dim=1, keepdim=True).clamp_min(1e-12)
        wt = qmod.preapply_had_l(wt / (su_c.view(k, 1) * s_in_e), qmod.had_k)
        w2 = wt.square(); m2 = w2.mean().clamp_min(1e-12)
        sc = (w2.square().mean() / m2.square()).item() + 0.02 * (w2.max() / m2).item()
        if sc < best_sc: best_sc, best_su, best_sv = sc, su_c, sv_c
    su, sv = best_su, best_sv
    hd_flat = H_diag.float().flatten().clamp(min=0.0); hd_mean = hd_flat.mean().item()
    if tilt_exp != 0.0 and hd_mean > 1e-30 and (hd_flat.std().item() / hd_mean) > 0.15:
        tilt = (hd_flat / hd_mean + 0.1).pow(tilt_exp)
        tilt = tilt / tilt.mean().clamp(min=1e-12)
        su = (su.float() * tilt.view_as(su)).to(su.dtype)
    _, W_reg, _, su, sv = qmod.regularize(W_orig.clone(), su, sv, qa, False, H_diag, None, q_fallback=False)
    H_orig = qmod.unrotate_H(H, hd["su"])
    H_in_rot = scaled_H_rot_gpu(H_orig, su)
    if out_sens is not None and n % 128 == 0:
        H_out_rot = build_block128_H_out_rot(sv, out_sens, reg_out=0.025)
        rp, inv_rp = block16_actorder_perm(H_in_rot); cp, inv_cp = block16_actorder_perm(H_out_rot)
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
    Q, su, sv = refit_scales_s_weighted(W_orig, Q, H_orig, su, sv, out_sens=out_sens, rounds=4, ridge=0.005)
    return Q

# 1. Shared Expert SwiGLU test at K=4, 5, 6
sh_g = load_t("model.language_model.layers.3.mlp.shared_expert.gate_proj.weight").float().T.contiguous()
sh_u = load_t("model.language_model.layers.3.mlp.shared_expert.up_proj.weight").float().T.contiguous()
sh_d = load_t("model.language_model.layers.3.mlp.shared_expert.down_proj.weight").float().T.contiguous()
with torch.no_grad():
    sh_gd, sh_ud, sh_dd = sh_g.to(dev), sh_u.to(dev), sh_d.to(dev)
    gc = X_cal @ sh_gd; uc = X_cal @ sh_ud
    sg = torch.sigmoid(gc); dsg = sg * (1.0 + gc * (1.0 - sg)); silug = gc * sg
    dn2 = sh_dd.pow(2).sum(dim=1)
    sens_g = (dsg * uc).pow(2).mean(dim=0) * dn2
    sens_u = silug.pow(2).mean(dim=0) * dn2
    mid_ref = F.silu(gc) * uc
    H_dn = mid_ref.T @ mid_ref
    Y_val_ref = (F.silu(X_val @ sh_gd) * (X_val @ sh_ud)) @ sh_dd
    ref_e = Y_val_ref.pow(2).mean().item()

print("\n=== SHARED EXPERT (SwiGLU, K=4, 5, 6) ===", flush=True)
for K in (4, 5, 6):
    qmod.clear_temp_buffers()
    gq0 = quant_stock(sh_g, H_x, N_CAL, K, out_sens=sens_g, seed=11, key="sh.g")
    uq0 = quant_stock(sh_u, H_x, N_CAL, K, out_sens=sens_u, seed=22, key="sh.u")
    dq0 = quant_stock(sh_d, H_dn, N_CAL, K, out_sens=None, seed=33, key="sh.d")
    mse0 = (Y_val_ref - (F.silu(X_val @ gq0) * (X_val @ uq0)) @ dq0).pow(2).mean().item()
    sqnr0 = 10.0 * math.log10(ref_e / mse0)

    gq1 = quant_v5(sh_g, H_x, N_CAL, K, out_sens=sens_g, seed=11, key="sh.g", tilt_exp=-0.12)
    uq1 = quant_v5(sh_u, H_x, N_CAL, K, out_sens=sens_u, seed=22, key="sh.u", tilt_exp=-0.12)
    with torch.no_grad():
        mid_q = F.silu(X_cal @ gq1) * (X_cal @ uq1)
        H_qq = (mid_q.T @ mid_q).float()
        H_qd = (mid_q.T @ (mid_ref - mid_q)).float()
        dm = max(H_qq.diagonal().mean().item(), 1e-12)
        dwd = torch.linalg.solve(H_qq.double() + 0.025*dm*torch.eye(512, device=dev, dtype=torch.float64), (H_qd @ sh_dd).double()).float()
        wd_tgt = (sh_dd + 0.5 * dwd).cpu()
    dq1 = quant_v5(wd_tgt, H_qq, N_CAL, K, out_sens=None, seed=33, key="sh.d", tilt_exp=-0.12)
    mse1 = (Y_val_ref - (F.silu(X_val @ gq1) * (X_val @ uq1)) @ dq1).pow(2).mean().item()
    sqnr1 = 10.0 * math.log10(ref_e / mse1)
    print(f"  K={K} | Stock MSE={mse0:.3e} ({sqnr0:.2f} dB) | EXL3-v5 MSE={mse1:.3e} ({sqnr1:.2f} dB) | delta={(mse1/mse0-1)*100:+.1f}% ({sqnr1-sqnr0:+.2f} dB)", flush=True)

# 2. QSA Linear Projections (q/k/v_proj) if cached
print("\n=== QSA LINEAR PROJECTIONS (K=4, 5, 6) ===", flush=True)
for proj in ["q_proj", "k_proj", "v_proj"]:
    key = f"model.language_model.layers.3.self_attn.{proj}.weight"
    if key not in avail_keys:
        continue
    W = load_t(key).float().T.contiguous()
    Wd = W.to(dev)
    Y_ref = X_val @ Wd
    re_e = Y_ref.pow(2).mean().item()
    for K in (4, 5, 6):
        qmod.clear_temp_buffers()
        Q0 = quant_stock(W, H_x, N_CAL, K, out_sens=None, seed=42, key=proj)
        Q1 = quant_v5(W, H_x, N_CAL, K, out_sens=None, seed=42, key=proj, tilt_exp=-0.12)
        m0 = (Y_ref - X_val @ Q0).pow(2).mean().item(); s0 = 10.0 * math.log10(re_e / m0)
        m1 = (Y_ref - X_val @ Q1).pow(2).mean().item(); s1 = 10.0 * math.log10(re_e / m1)
        print(f"  {proj:6s} K={K} | Stock={s0:.2f} dB | EXL3-v5={s1:.2f} dB | MSE delta={(m1/m0-1)*100:+.1f}% ({s1-s0:+.2f} dB)", flush=True)

print(f"\nDONE in {time.time()-t0:.1f}s!", flush=True)

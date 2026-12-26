"""Final Nature Communications Verification Suite for CoAct.

Runs on AMD Radeon 8060S GPU:
  1. Matched-Weight CF-KL Controls (3 seeds: 101, 202, 303):
       aug_025, aug_050, cf_025, cf_050
  2. Unified 5-Seed Resilience / Zero-Return Threshold Curves (seeds: 101..505):
       sft_only, sft_cf, coact_stage1, coact_full
     -> EXACT single source of truth shared by Abstract, Table 1, and Fig. 3!
  3. Direct Title-Proving Predictive Correlation Study:
       Collects ALL independent training runs across architectures, losses, and seeds
       (n >= 32 independent runs — one checkpoint per run, zero leakage!).
       Computes exact decomposition:
         E_CF = (sqrt(A) - sqrt(B))^2 + 2*sqrt(A*B)*(1 - r)
       and Spearman rho + Pearson r predicting 50% free-rider return & threshold p*
       from (val_ce, cf_cos, r_uncentered).
  4. LODO Few-Shot Transfer including SFT-CF (sft_only, sft_cf, coact_full).
  5. Paired two-sided Wilcoxon test on BDG2-200 (CoAct Full vs SFT-Only).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr, wilcoxon

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import DOMAIN_NAMES, NUM_ACTIONS, make_env, selfish_baseline_probs, random_rule_action
from src.models import build_model
from src.exp.train_and_eval import load_npz, set_seed
from src.exp.run_phase2_evals import few_shot_adapt


def _loss_custom(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    kl_w: float,
    shift_w: float,
    stage2: bool,
    device: torch.device,
) -> torch.Tensor:
    tokens = batch["tokens"].to(device)
    cont = batch["cont"].to(device)
    amask = batch["agent_mask"].to(device)
    act_mask = batch["action_mask"].to(device)
    pidx = batch["peer_idx"].to(device)
    y_act = batch["action_target"].to(device)
    y_next = batch["next_action_target"].to(device)
    y_soft = batch["soft_probs"].to(device)
    adv = batch["team_adv"].to(device)

    out = model(tokens, cont, amask, pidx, action_mask=act_mask)
    logits = out["action_logits"]
    logp = F.log_softmax(logits, dim=-1)
    p_base = F.softmax(logits, dim=-1)
    am_f = amask.float()
    denom = am_f.sum().clamp_min(1.0)

    ce_per = F.cross_entropy(logits.reshape(-1, NUM_ACTIONS), y_act.reshape(-1), reduction="none").reshape_as(am_f)
    soft_kl = (y_soft * (torch.log(y_soft.clamp_min(1e-8)) - logp)).sum(dim=-1)

    if stage2:
        awr_w = torch.exp(torch.clamp(adv, -2.0, 2.0) * 0.35).unsqueeze(-1)
        awr_w = awr_w / awr_w.mean().clamp_min(1e-6)
        base_loss = ((0.55 * ce_per + 0.45 * soft_kl) * awr_w * am_f).sum() / denom
    else:
        base_loss = ((0.55 * ce_per + 0.45 * soft_kl) * am_f).sum() / denom

    total = base_loss
    if kl_w > 0.0 or shift_w > 0.0:
        cf_tok = batch["cf_tokens"].to(device)
        cf_cont = batch["cf_cont"].to(device)
        cf_mask = batch["cf_mask"].to(device)
        cf_pb = batch["cf_base_probs"].to(device)
        cf_pt = batch["cf_target_probs"].to(device)
        out_cf = model(cf_tok, cf_cont, amask, pidx, action_mask=cf_mask)
        cf_logp = F.log_softmax(out_cf["action_logits"], dim=-1)
        cf_kl = ((cf_pt * (torch.log(cf_pt.clamp_min(1e-8)) - cf_logp)).sum(dim=-1) * am_f).sum() / denom
        p_cf = F.softmax(out_cf["action_logits"], dim=-1)
        cf_mse = (((p_cf - p_base) - (cf_pt - cf_pb)) ** 2).sum(dim=-1).mul(am_f).sum() / denom
        total = total + kl_w * cf_kl + shift_w * cf_mse

    if stage2:
        map_mask = (torch.rand_like(am_f) < 0.20) & amask
        if map_mask.any():
            out_map = model(tokens, cont, amask, pidx, action_mask=act_mask, map_mask=map_mask)
            map_ce = F.cross_entropy(out_map["action_logits"].reshape(-1, NUM_ACTIONS), y_act.reshape(-1), reduction="none").reshape_as(am_f)
            total = total + 0.25 * (map_ce * map_mask.float()).sum() / map_mask.float().sum().clamp_min(1.0)
        B, N, K = pidx.shape
        peer_next = torch.gather(y_next, dim=1, index=pidx.reshape(B, N * K)).reshape(B, N, K)
        peer_next_oh = F.one_hot(peer_next, num_classes=NUM_ACTIONS).float().mean(dim=2)
        pap_logp = F.log_softmax(out["tom_logits"], dim=-1)
        total = total + 0.25 * (-(peer_next_oh * pap_logp).sum(dim=-1) * am_f).sum() / denom
        group_p = (p_base * am_f.unsqueeze(-1)).sum(dim=1) / am_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        total = total + 0.12 * ((group_p ** 2).sum(dim=-1)).mean()

    return total


def train_custom(
    model_name: str,
    train_data: Dict[str, torch.Tensor],
    kl_w: float,
    shift_w: float,
    stage2: bool,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 101,
) -> nn.Module:
    set_seed(seed)
    model = build_model(model_name, d_model=192, n_layers=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_samples = train_data["domain_id"].shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        for s in range(0, n_samples, batch_size):
            b_idx = perm[s : s + batch_size]
            batch = {k: v[b_idx] for k, v in train_data.items()}
            opt.zero_grad(set_to_none=True)
            loss = _loss_custom(model, batch, kl_w=kl_w, shift_w=shift_w, stage2=stage2, device=device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def eval_exact_decomp(model: nn.Module, data: Dict[str, torch.Tensor], device: torch.device, domain_filter: Optional[int] = None) -> Dict[str, float]:
    """Exact decomposition: E_CF = (sqrt(A) - sqrt(B))^2 + 2*sqrt(A*B)*(1 - r)."""
    model.eval()
    idx = torch.arange(data["domain_id"].shape[0])
    if domain_filter is not None:
        idx = idx[data["domain_id"] == domain_filter]
    bs = 256
    a_sum = b_sum = cr_sum = mse_sum = cos_sum = ce_sum = tok = 0.0
    for s in range(0, len(idx), bs):
        b = idx[s : s + bs]
        t0, c0 = data["tokens"][b].to(device), data["cont"][b].to(device)
        am, m0, pi = data["agent_mask"][b].to(device), data["action_mask"][b].to(device), data["peer_idx"][b].to(device)
        ya = data["action_target"][b].to(device)
        t1, c1, m1 = data["cf_tokens"][b].to(device), data["cf_cont"][b].to(device), data["cf_mask"][b].to(device)
        pb, pt = data["cf_base_probs"][b].to(device), data["cf_target_probs"][b].to(device)
        o0 = model(t0, c0, am, pi, action_mask=m0)["action_logits"]
        o1 = model(t1, c1, am, pi, action_mask=m1)["action_logits"]
        p0, p1 = F.softmax(o0, dim=-1), F.softmax(o1, dim=-1)
        am_f = am.float()
        e0, e1 = p0 - pb, p1 - pt
        a_sum += float(((e0 ** 2).sum(-1) * am_f).sum().item())
        b_sum += float(((e1 ** 2).sum(-1) * am_f).sum().item())
        cr_sum += float(((e0 * e1).sum(-1) * am_f).sum().item())
        mse_sum += float((((p1 - p0) - (pt - pb)) ** 2).sum(-1).mul(am_f).sum().item())
        cos_sum += float((F.cosine_similarity(p1 - p0, pt - pb, dim=-1, eps=1e-6) * am_f).sum().item())
        ce_sum += float((F.cross_entropy(o0.reshape(-1, NUM_ACTIONS), ya.reshape(-1), reduction="none").reshape_as(am_f) * am_f).sum().item())
        tok += float(am_f.sum().item())
    n = max(1.0, tok)
    A, B, CR = a_sum / n, b_sum / n, cr_sum / n
    sqA, sqB = math.sqrt(max(0.0, A)), math.sqrt(max(0.0, B))
    r = CR / max(1e-12, sqA * sqB)
    mag_term = (sqA - sqB) ** 2
    dir_term = 2.0 * sqA * sqB * (1.0 - r)
    return {
        "val_ce": ce_sum / n,
        "A_e_base_sq": A,
        "B_e_cf_sq": B,
        "cross_inner": CR,
        "r_uncentered": r,
        "mag_term": mag_term,
        "dir_term": dir_term,
        "cf_mse_formula": mag_term + dir_term,
        "cf_mse": mse_sum / n,
        "cf_cos": cos_sum / n,
    }


@torch.no_grad()
def eval_p_curve(model: nn.Module, device: torch.device, p_grid: List[float], n_eps: int = 20, seed_base: int = 4200) -> Dict:
    """Evaluate exact CommonsShare team return across p in p_grid + linear zero-return threshold p*."""
    model.eval()
    curve = []
    for p_self in p_grid:
        rets = []
        for ep in range(n_eps):
            rng = np.random.default_rng(seed_base + ep)
            env = make_env("CommonsShare", n_agents=16, horizon=28)
            obs = env.reset(seed=seed_base + ep)
            n_s = int(round(p_self * env.n_agents))
            smask = np.zeros(env.n_agents, dtype=bool)
            smask[:n_s] = True
            ep_r = 0.0
            for _ in range(env.horizon):
                tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                probs = F.softmax(model(tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].cpu().numpy()
                if n_s > 0:
                    probs[smask] = selfish_baseline_probs(obs, temp=0.75)[smask]
                obs, r, _, done, _ = env.step(random_rule_action(obs, rng, probs))
                ep_r += r
                if done:
                    break
            rets.append(ep_r)
        curve.append(float(np.mean(rets)))

    # Linear interpolation for zero-return threshold p*
    p_star = 0.0
    for i in range(len(p_grid) - 1):
        if curve[i] >= 0.0 and curve[i + 1] < 0.0:
            frac = curve[i] / max(1e-8, curve[i] - curve[i + 1])
            p_star = float(p_grid[i] + frac * (p_grid[i + 1] - p_grid[i]))
            break
    return {"curve": curve, "ret_p05": curve[p_grid.index(0.5)], "p_star": p_star}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data" / "processed"
    tr = load_npz(proc / "corpus_train.npz")
    va = load_npz(proc / "corpus_val.npz")
    p_grid = [round(0.1 * i, 1) for i in range(11)]

    # 1. Unified 5-seed study + Matched-KL controls + Correlation Pool (32+ independent runs!)
    specs = [
        ("sft_only",     "sft_transformer", 0.00, 0.0, False, [101, 202, 303, 404, 505]),
        ("aug_025",      "sft_transformer", 0.25, 0.0, False, [101, 202, 303]),
        ("aug_050",      "sft_transformer", 0.50, 0.0, False, [101, 202, 303]),
        ("cf_025",       "sft_transformer", 0.25, 1.2, False, [101, 202, 303, 404, 505]),
        ("cf_050",       "sft_transformer", 0.50, 1.2, False, [101, 202, 303]),
        ("mf_only",      "mf_only",         0.00, 0.0, False, [101, 202, 303]),
        ("coact_stage1", "coact_slm",       0.25, 1.2, False, [101, 202, 303, 404, 505]),
        ("coact_full",   "coact_slm",       0.25, 1.2, True,  [101, 202, 303, 404, 505]),
    ]

    all_runs: List[Dict] = []
    by_variant: Dict[str, Dict] = {}

    for v, mname, kl_w, sh_w, st2, s_list in specs:
        v_runs = []
        for s in s_list:
            m = train_custom(mname, tr, kl_w=kl_w, shift_w=sh_w, stage2=st2, device=device, epochs=12, seed=s)
            ed = eval_exact_decomp(m, va, device)
            # Single unified eval source for BOTH Table 1 and Fig. 3!
            pc = eval_p_curve(m, device, p_grid, n_eps=20, seed_base=4200)
            rec = {"variant": v, "seed": s, **ed, **pc}
            v_runs.append(rec)
            all_runs.append(rec)
        curves = np.array([r["curve"] for r in v_runs])
        by_variant[v] = {
            "n_seeds": len(s_list),
            "val_ce_mean": float(np.mean([r["val_ce"] for r in v_runs])),
            "val_ce_sd": float(np.std([r["val_ce"] for r in v_runs])),
            "cf_cos_mean": float(np.mean([r["cf_cos"] for r in v_runs])),
            "cf_cos_sd": float(np.std([r["cf_cos"] for r in v_runs])),
            "cf_mse_mean": float(np.mean([r["cf_mse"] for r in v_runs])),
            "A_mean": float(np.mean([r["A_e_base_sq"] for r in v_runs])),
            "B_mean": float(np.mean([r["B_e_cf_sq"] for r in v_runs])),
            "cross_mean": float(np.mean([r["cross_inner"] for r in v_runs])),
            "r_mean": float(np.mean([r["r_uncentered"] for r in v_runs])),
            "mag_term_mean": float(np.mean([r["mag_term"] for r in v_runs])),
            "dir_term_mean": float(np.mean([r["dir_term"] for r in v_runs])),
            "ret_p05_mean": float(np.mean([r["ret_p05"] for r in v_runs])),
            "ret_p05_sd": float(np.std([r["ret_p05"] for r in v_runs])),
            "p_star_mean": float(np.mean([r["p_star"] for r in v_runs])),
            "p_star_sd": float(np.std([r["p_star"] for r in v_runs])),
            "curve_mean": curves.mean(axis=0).tolist(),
            "curve_sd": curves.std(axis=0).tolist(),
        }
        sm = by_variant[v]
        print(f"[{v:13s} n={len(s_list)}] CE={sm['val_ce_mean']:.4f} | CF_cos={sm['cf_cos_mean']:.4f}±{sm['cf_cos_sd']:.4f} | r={sm['r_mean']:.3f} | p0.5={sm['ret_p05_mean']:+.2f}±{sm['ret_p05_sd']:.2f} | p*={sm['p_star_mean']:.3f}±{sm['p_star_sd']:.3f}")

    # 2. Direct Predictive Correlation Study across all n=32 independent runs!
    def _corr(xs, ys):
        rho, sp_p = spearmanr(xs, ys)
        pr, pe_p = pearsonr(xs, ys)
        return {"spearman_rho": float(rho), "spearman_p": float(sp_p), "pearson_r": float(pr), "pearson_p": float(pe_p)}

    arr_ce = np.array([r["val_ce"] for r in all_runs])
    arr_cf = np.array([r["cf_cos"] for r in all_runs])
    arr_rr = np.array([r["r_uncentered"] for r in all_runs])
    arr_p05 = np.array([r["ret_p05"] for r in all_runs])
    arr_pstar = np.array([r["p_star"] for r in all_runs])

    corr_summary = {
        "n_independent_runs": len(all_runs),
        "val_ce_vs_ret_p05": _corr(arr_ce, arr_p05),
        "cf_cos_vs_ret_p05": _corr(arr_cf, arr_p05),
        "r_uncentered_vs_ret_p05": _corr(arr_rr, arr_p05),
        "val_ce_vs_p_star": _corr(arr_ce, arr_pstar),
        "cf_cos_vs_p_star": _corr(arr_cf, arr_pstar),
        "r_uncentered_vs_p_star": _corr(arr_rr, arr_pstar),
    }
    print("\n=== PREDICTIVE CORRELATION (n=%d independent runs) ===" % len(all_runs))
    for k, v in corr_summary.items():
        if isinstance(v, dict):
            print(f"  {k:26s}: rho={v['spearman_rho']:+.3f} (p={v['spearman_p']:.2e}) | r={v['pearson_r']:+.3f}")

    # 3. LODO Few-Shot Transfer INCLUDING SFT-CF!
    lodo_out: Dict = {"shots": [0, 5, 20, 60], "domains": {}}
    for held_id, held_name in enumerate(DOMAIN_NAMES):
        tr_src = load_npz(proc / "corpus_train.npz", exclude_domain=held_id)
        lodo_out["domains"][held_name] = {}
        for v, mname, kl_w, sh_w, st2 in [
            ("sft_only", "sft_transformer", 0.0, 0.0, False),
            ("sft_cf", "sft_transformer", 0.25, 1.2, False),
            ("coact_full", "coact_slm", 0.25, 1.2, True),
        ]:
            base_m = train_custom(mname, tr_src, kl_w=kl_w, shift_w=sh_w, stage2=st2, device=device, epochs=10, seed=202 + held_id)
            adapt_var = "sft_transformer" if v == "sft_only" else ("coact_stage1" if v == "sft_cf" else "coact_full")
            curve = []
            for k in [0, 5, 20, 60]:
                m_ad = few_shot_adapt(base_m, held_id, k, adapt_var, device, tr, seed=500 + k)
                ed = eval_exact_decomp(m_ad, va, device, domain_filter=held_id)
                curve.append({"shots": k, "cf_cos": ed["cf_cos"], "val_ce": ed["val_ce"]})
            lodo_out["domains"][held_name][v] = curve
            print(f"[LODO {held_name:12s} {v:11s}] K=0:{curve[0]['cf_cos']:+.3f} | K=5:{curve[1]['cf_cos']:.3f} | K=20:{curve[2]['cf_cos']:.3f} | K=60:{curve[3]['cf_cos']:.3f}")

    # 4. Paired Wilcoxon test on BDG2-200 (CoAct Full vs SFT-Only)
    df = pd.read_csv(ROOT / "data" / "raw" / "bdg2_electricity_slice.csv")
    num_df = df.drop(columns=["timestamp"])
    good_cols = [c for c in num_df.columns if num_df[c].notna().mean() > 0.98 and num_df[c].std() > 1e-3]
    rng = np.random.default_rng(2026)
    chosen = list(rng.choice(good_cols, size=200, replace=False))
    x_24, x_36 = np.linspace(0, 1, 24), np.linspace(0, 1, 36)
    curves_b = []
    for col in chosen:
        vals = num_df[col].interpolate().bfill().ffill().to_numpy(dtype=np.float32)
        ds = int(rng.integers(0, max(1, (len(vals) // 24) - 1))) * 24
        seg = vals[ds : ds + 24]
        lo, hi = float(seg.min()), float(seg.max())
        curves_b.append((0.24 + 0.64 * np.interp(x_36, x_24, (seg - lo) / max(1e-4, hi - lo))).astype(np.float32))

    m_sft = train_custom("sft_transformer", tr, 0.0, 0.0, False, device, epochs=12, seed=101)
    m_coa = train_custom("coact_slm", tr, 0.25, 1.2, True, device, epochs=12, seed=101)
    r_sft_b, r_coa_b = [], []
    for idx, curve in enumerate(curves_b):
        for model_b, store in [(m_sft, r_sft_b), (m_coa, r_coa_b)]:
            rng_ep = np.random.default_rng(8800 + idx)
            env = make_env("GridCoord", n_agents=20, horizon=36)
            env.reset(seed=8800 + idx, shock_mode="none")
            env.base_load = float(curve[0])
            env.price = float(np.clip(0.20 + 0.85 * max(0.0, env.base_load - 0.25) - 0.30 * env.solar, 0.05, 1.0))
            obs = env._get_obs()
            ep_r = 0.0
            for t in range(env.horizon):
                tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                probs = F.softmax(model_b(tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].detach().cpu().numpy()
                obs, r, _, done, _ = env.step(random_rule_action(obs, rng_ep, probs))
                ep_r += r
                if t + 1 < env.horizon:
                    env.base_load = float(curve[t + 1])
                    env.price = float(np.clip(0.20 + 0.85 * max(0.0, env.base_load - 0.25) - 0.30 * env.solar, 0.05, 1.0))
                    obs = env._get_obs()
                if done:
                    break
            store.append(ep_r)
    diff_b = np.array(r_coa_b) - np.array(r_sft_b)
    _, p_bdg2 = wilcoxon(diff_b, alternative="two-sided")
    bdg2_stat = {"mean_diff": float(diff_b.mean()), "wins": int((diff_b > 0).sum()), "n": 200, "p_two_sided": float(p_bdg2)}
    print(f"\n[BDG2-200 Paired Wilcoxon] CoAct-SFT = {diff_b.mean():+.3f} | wins={(diff_b>0).sum()}/200 | p={p_bdg2:.2e}")

    out_path = ROOT / "results" / "coact_final_nc_suite.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "p_grid": p_grid,
                "by_variant": by_variant,
                "all_runs": all_runs,
                "predictive_correlations": corr_summary,
                "lodo_with_sft_cf": lodo_out,
                "bdg2_200_paired_stat": bdg2_stat,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Final NC Suite results to {out_path}")


if __name__ == "__main__":
    main()

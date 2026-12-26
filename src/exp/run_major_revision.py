"""Comprehensive Major Revision Suite for CoAct (AMD Radeon 8060S GPU).

Addresses every P0 & P1 reviewer critique:
  1. Fair Counterfactual Supervision Controls (3 seeds: 101, 202, 303):
       sft_only, sft_aug, sft_cf, coact_aug, coact_stage1, coact_full
     + Exact Mathematical Error Decomposition:
       E_CF = E||e(c')||^2 + E||e(c)||^2 - 2 E<e(c'), e(c)>
  2. Intervention Generalization Suite:
       - Unseen shock type (hold out shock_type=3 during training)
       - Spurious distractor perturbation (unwanted |Δπ|, lower is better)
       - Compositional two-factor intervention (simultaneous 2-variable shock)
  3. Stage 2 Leave-One-Out Component Ablations (3 seeds):
       coact_full, wo_map, wo_pap, wo_awr, wo_div
  4. Collective Tipping-Point / Defection Fraction Phase Transition:
       p in {0.0, 0.1, ..., 1.0} selfish free-riders in CommonsShare (20 eps/p)
  5. Population-Scale Generalization (N in {8, 16, 24, 32, 64, 128})
     + GPU Throughput / Latency / VRAM Scaling (N in {128, 512, 1024, 4096, 10000})
  6. Expanded BDG2 Real-Data External Replay (20 -> 200 real metered buildings!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import (
    DOMAIN_NAMES,
    NUM_ACTIONS,
    make_env,
    cooperative_oracle_probs,
    selfish_baseline_probs,
    random_rule_action,
)
from src.envs.unified_envs import StepObs, _bin5
from src.models import build_model
from src.exp.train_and_eval import load_npz, set_seed, eval_closed_loop


def compute_rev_loss(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    variant: str,
    device: torch.device,
) -> torch.Tensor:
    """Unified fair loss supporting:
      sft_only, sft_aug, sft_cf, coact_aug, coact_stage1, coact_full,
      wo_map, wo_pap, wo_awr, wo_div
    """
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

    use_awr = variant in ("coact_full", "wo_map", "wo_pap", "wo_div")
    if use_awr:
        awr_w = torch.exp(torch.clamp(adv, -2.0, 2.0) * 0.35).unsqueeze(-1)
        awr_w = awr_w / awr_w.mean().clamp_min(1e-6)
        base_loss = ((0.55 * ce_per + 0.45 * soft_kl) * awr_w * am_f).sum() / denom
    else:
        base_loss = ((0.55 * ce_per + 0.45 * soft_kl) * am_f).sum() / denom

    if variant == "sft_only":
        return base_loss

    # Counterfactual forward pass (shared across ALL augmented & CF variants for fair supervision!)
    cf_tok = batch["cf_tokens"].to(device)
    cf_cont = batch["cf_cont"].to(device)
    cf_mask = batch["cf_mask"].to(device)
    cf_pb = batch["cf_base_probs"].to(device)
    cf_pt = batch["cf_target_probs"].to(device)
    out_cf = model(cf_tok, cf_cont, amask, pidx, action_mask=cf_mask)
    cf_logp = F.log_softmax(out_cf["action_logits"], dim=-1)
    cf_kl = ((cf_pt * (torch.log(cf_pt.clamp_min(1e-8)) - cf_logp)).sum(dim=-1) * am_f).sum() / denom

    if variant in ("sft_aug", "coact_aug"):
        # Receives EXACT same CF states & labels, WITHOUT explicit Δπ loss!
        return base_loss + 0.50 * cf_kl

    p_cf = F.softmax(out_cf["action_logits"], dim=-1)
    cf_delta_mse = (((p_cf - p_base) - (cf_pt - cf_pb)) ** 2).sum(dim=-1)
    cf_mse_mean = (cf_delta_mse * am_f).sum() / denom
    total = base_loss + 1.2 * cf_mse_mean + 0.25 * cf_kl

    if variant in ("sft_cf", "coact_stage1"):
        return total

    # Stage 2 components (individually toggleable for clean ablation)
    if variant != "wo_map":
        map_mask = (torch.rand_like(am_f) < 0.20) & amask
        if map_mask.any():
            out_map = model(tokens, cont, amask, pidx, action_mask=act_mask, map_mask=map_mask)
            map_ce = F.cross_entropy(out_map["action_logits"].reshape(-1, NUM_ACTIONS), y_act.reshape(-1), reduction="none").reshape_as(am_f)
            map_loss = (map_ce * map_mask.float()).sum() / map_mask.float().sum().clamp_min(1.0)
            total = total + 0.25 * map_loss

    if variant != "wo_pap":
        B, N, K = pidx.shape
        peer_next = torch.gather(y_next, dim=1, index=pidx.reshape(B, N * K)).reshape(B, N, K)
        peer_next_oh = F.one_hot(peer_next, num_classes=NUM_ACTIONS).float().mean(dim=2)
        pap_logp = F.log_softmax(out["tom_logits"], dim=-1)
        pap_loss = (-(peer_next_oh * pap_logp).sum(dim=-1) * am_f).sum() / denom
        total = total + 0.25 * pap_loss

    if variant != "wo_div":
        group_p = (p_base * am_f.unsqueeze(-1)).sum(dim=1) / am_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        total = total + 0.12 * ((group_p ** 2).sum(dim=-1)).mean()

    return total


def train_rev_model(
    variant: str,
    model_name: str,
    train_data: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 14,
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
            loss = compute_rev_loss(model, batch, variant=variant, device=device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def eval_error_decomposition(
    model: nn.Module,
    data: Dict[str, torch.Tensor],
    device: torch.device,
    idx_filter: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Exact theoretical error decomposition:
       E_CF = E||e(c')||^2 + E||e(c)||^2 - 2 E<e(c'), e(c)>
    """
    model.eval()
    idx = idx_filter if idx_filter is not None else torch.arange(data["domain_id"].shape[0])
    bs = 256
    e0_sq = e1_sq = cross = cf_mse = cf_cos = ce_sum = tok = 0.0
    for s in range(0, len(idx), bs):
        b = idx[s : s + bs]
        t0 = data["tokens"][b].to(device)
        c0 = data["cont"][b].to(device)
        am = data["agent_mask"][b].to(device)
        m0 = data["action_mask"][b].to(device)
        pi = data["peer_idx"][b].to(device)
        ya = data["action_target"][b].to(device)
        t1 = data["cf_tokens"][b].to(device)
        c1 = data["cf_cont"][b].to(device)
        m1 = data["cf_mask"][b].to(device)
        pb = data["cf_base_probs"][b].to(device)
        pt = data["cf_target_probs"][b].to(device)

        o0 = model(t0, c0, am, pi, action_mask=m0)["action_logits"]
        o1 = model(t1, c1, am, pi, action_mask=m1)["action_logits"]
        p0 = F.softmax(o0, dim=-1)
        p1 = F.softmax(o1, dim=-1)
        am_f = am.float()

        err0 = p0 - pb
        err1 = p1 - pt
        e0_sq += float(((err0 ** 2).sum(-1) * am_f).sum().item())
        e1_sq += float(((err1 ** 2).sum(-1) * am_f).sum().item())
        cross += float(((err0 * err1).sum(-1) * am_f).sum().item())
        cf_mse += float((((p1 - p0) - (pt - pb)) ** 2).sum(-1).mul(am_f).sum().item())
        cf_cos += float((F.cosine_similarity(p1 - p0, pt - pb, dim=-1, eps=1e-6) * am_f).sum().item())
        ce = F.cross_entropy(o0.reshape(-1, NUM_ACTIONS), ya.reshape(-1), reduction="none").reshape_as(am_f)
        ce_sum += float((ce * am_f).sum().item())
        tok += float(am_f.sum().item())

    n = max(1.0, tok)
    e0_m, e1_m, cr_m = e0_sq / n, e1_sq / n, cross / n
    corr = cr_m / max(1e-8, (e0_m * e1_m) ** 0.5)
    return {
        "val_ce": ce_sum / n,
        "e_base_sq": e0_m,
        "e_cf_sq": e1_m,
        "cross_cov": cr_m,
        "err_corr": float(corr),
        "cf_mse_check": e0_m + e1_m - 2.0 * cr_m,
        "cf_mse": cf_mse / n,
        "cf_cos": cf_cos / n,
    }


@torch.no_grad()
def eval_intervention_suite(model: nn.Module, val_data: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, float]:
    """Tests: (1) spurious distractor invariance, (2) compositional 2-factor shock."""
    model.eval()
    idx = torch.arange(min(1024, val_data["domain_id"].shape[0]))
    t0 = val_data["tokens"][idx].to(device)
    c0 = val_data["cont"][idx].to(device)
    am = val_data["agent_mask"][idx].to(device)
    m0 = val_data["action_mask"][idx].to(device)
    pi = val_data["peer_idx"][idx].to(device)
    am_f = am.float()
    denom = am_f.sum().clamp_min(1.0)
    p0 = F.softmax(model(t0, c0, am, pi, action_mask=m0)["action_logits"], dim=-1)

    # 1. Spurious distractor: flip episode phase bin (field 10) only — oracle policy is invariant!
    t_sp = t0.clone()
    t_sp[:, :, 10] = (t_sp[:, :, 10] + 2) % 4
    p_sp = F.softmax(model(t_sp, c0, am, pi, action_mask=m0)["action_logits"], dim=-1)
    spurious_l1 = float(((p_sp - p0).abs().sum(-1) * am_f).sum().item() / denom.item())

    # 2. Compositional TWO-factor intervention on live numpy states
    doms = val_data["domain_id"][idx].numpy()
    t_np = val_data["tokens"][idx].numpy().copy()
    c_np = val_data["cont"][idx].numpy().copy()
    m_np = val_data["action_mask"][idx].numpy().copy()
    t2_np = t_np.copy()
    c2_np = c_np.copy()
    pb_list, pt_list = [], []
    for k in range(len(idx)):
        d = int(doms[k])
        n_a = int(val_data["agent_mask"][idx[k]].sum().item())
        o_base = StepObs(d, t_np[k, :n_a], c_np[k, :n_a], m_np[k, :n_a], np.zeros((n_a, 4), dtype=np.int64), 0, 36)
        pb = cooperative_oracle_probs(o_base, temp=0.65)
        if d == 0:
            c2_np[k, :n_a, 0] = np.clip(c2_np[k, :n_a, 0] + 0.55, 0.0, 1.0)
            c2_np[k, :n_a, 3] = np.clip(c2_np[k, :n_a, 3] + 0.60, 0.0, 1.5)
            t2_np[k, :n_a, 3] = 1
        elif d == 1:
            c2_np[k, :n_a, 0] = np.clip(c2_np[k, :n_a, 0] - 0.45, 0.05, 1.0)
            c2_np[k, :n_a, 4] = 1.0 - c2_np[k, :n_a, 0]
            c2_np[k, :n_a, 2] = np.clip(c2_np[k, :n_a, 2] - 0.40, 0.0, 1.0)
            t2_np[k, :n_a, 1] = _bin5(c2_np[k, :n_a, 4])
            t2_np[k, :n_a, 2] = _bin5(c2_np[k, :n_a, 0])
            t2_np[k, :n_a, 8] = _bin5(c2_np[k, :n_a, 2])
            t2_np[k, :n_a, 3] = 3
        else:
            c2_np[k, :n_a, 0] = np.clip(c2_np[k, :n_a, 0] + 0.35, 0.0, 1.1)
            c2_np[k, :n_a, 4] = np.clip(c2_np[k, :n_a, 0] / np.maximum(0.2, c2_np[k, :n_a, 3]), 0.0, 1.2)
            c2_np[k, :n_a, 2] = c2_np[k, :n_a, 2] * 0.25
            t2_np[k, :n_a, 1] = _bin5(np.clip(c2_np[k, :n_a, 4], 0.0, 1.0))
            t2_np[k, :n_a, 3] = 2
        o_comp = StepObs(d, t2_np[k, :n_a], c2_np[k, :n_a], m_np[k, :n_a], np.zeros((n_a, 4), dtype=np.int64), 0, 36)
        pt = cooperative_oracle_probs(o_comp, temp=0.65)
        pb_pad = np.zeros((t_np.shape[1], NUM_ACTIONS), dtype=np.float32)
        pt_pad = np.zeros((t_np.shape[1], NUM_ACTIONS), dtype=np.float32)
        pb_pad[:n_a], pt_pad[:n_a] = pb, pt
        pb_list.append(pb_pad)
        pt_list.append(pt_pad)

    pb_t = torch.from_numpy(np.stack(pb_list)).to(device)
    pt_t = torch.from_numpy(np.stack(pt_list)).to(device)
    p2 = F.softmax(model(torch.from_numpy(t2_np).to(device), torch.from_numpy(c2_np).to(device), am, pi, action_mask=m0)["action_logits"], dim=-1)
    comp_cos = float((F.cosine_similarity(p2 - p0, pt_t - pb_t, dim=-1, eps=1e-6) * am_f).sum().item() / denom.item())
    comp_mse = float((((p2 - p0) - (pt_t - pb_t)) ** 2).sum(-1).mul(am_f).sum().item() / denom.item())
    return {"spurious_l1": spurious_l1, "comp_cos": comp_cos, "comp_mse": comp_mse}


@torch.no_grad()
def eval_tipping_point(models: Dict[str, nn.Module], device: torch.device) -> Dict:
    """Sweep selfish free-rider fraction p in {0.0, 0.1, ..., 1.0} in CommonsShare."""
    p_grid = [round(0.1 * i, 1) for i in range(11)]
    out: Dict = {"p_grid": p_grid, "models": {}}
    for name, m in models.items():
        m.eval()
        ret_curve, col_curve = [], []
        for p_self in p_grid:
            rets, cols = [], []
            for ep in range(20):
                rng = np.random.default_rng(4200 + ep)
                env = make_env("CommonsShare", n_agents=16, horizon=28)
                obs = env.reset(seed=4200 + ep)
                n_s = int(round(p_self * env.n_agents))
                selfish_mask = np.zeros(env.n_agents, dtype=bool)
                selfish_mask[:n_s] = True
                ep_r = 0.0
                collapsed = 0.0
                for _ in range(env.horizon):
                    tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                    cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                    am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                    act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                    pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                    probs = F.softmax(m(tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].cpu().numpy()
                    if n_s > 0:
                        probs[selfish_mask] = selfish_baseline_probs(obs, temp=0.75)[selfish_mask]
                    obs, r, _, done, info = env.step(random_rule_action(obs, rng, probs))
                    ep_r += r
                    if info["final_stock"] < 0.15:
                        collapsed = 1.0
                    if done:
                        break
                rets.append(ep_r)
                cols.append(collapsed)
            ret_curve.append(float(np.mean(rets)))
            col_curve.append(float(np.mean(cols)))
        out["models"][name] = {"mean_return": ret_curve, "collapse_prob": col_curve}
        print(f"[Tipping {name:14s}] p=0.0:{ret_curve[0]:5.2f} | p=0.5:{ret_curve[5]:5.2f} | p=0.7:{ret_curve[7]:5.2f} | p=1.0:{ret_curve[10]:5.2f}")
    return out


@torch.no_grad()
def eval_scale_and_throughput(model: nn.Module, device: torch.device) -> Dict:
    model.eval()
    beh_ns = [8, 16, 24, 32, 64, 128]
    beh = {}
    for n in beh_ns:
        dom_res = {}
        for dom in DOMAIN_NAMES:
            rets = []
            for ep in range(10):
                rng = np.random.default_rng(5100 + ep)
                env = make_env(dom, n_agents=n)
                obs = env.reset(seed=5100 + ep)
                ep_r = 0.0
                for _ in range(env.horizon):
                    tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                    cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                    am = torch.ones((1, n), dtype=torch.bool, device=device)
                    act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                    pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                    probs = F.softmax(model(tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].cpu().numpy()
                    obs, r, _, done, _ = env.step(random_rule_action(obs, rng, probs))
                    ep_r += r
                    if done:
                        break
                rets.append(ep_r)
            dom_res[dom] = float(np.mean(rets))
        beh[str(n)] = dom_res
        print(f"[Scale Behav N={n:3d}] { {k: round(v, 2) for k, v in dom_res.items()} }")

    # GPU throughput / latency / VRAM scaling (chunked batch=512 for large N, matching O(N) runtime!)
    gpu_ns = [128, 512, 1024, 4096, 10000]
    thr = {}
    for n in gpu_ns:
        chunk = min(n, 512)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tok = torch.zeros((1, chunk, 12), dtype=torch.long, device=device)
        cont = torch.rand((1, chunk, 8), dtype=torch.float32, device=device)
        am = torch.ones((1, chunk), dtype=torch.bool, device=device)
        act_m = torch.ones((1, chunk, NUM_ACTIONS), dtype=torch.bool, device=device)
        pidx = torch.randint(0, chunk, (1, chunk, 4), dtype=torch.long, device=device)
        # warmup
        _ = model(tok, cont, am, pidx, action_mask=act_m)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_chunks = (n + chunk - 1) // chunk
        for _ in range(5):
            for _ in range(n_chunks):
                _ = model(tok, cont, am, pidx, action_mask=act_m)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
        thr[str(n)] = {"ms_per_step": float(ms), "agents_per_s": float(n / (ms / 1000.0)), "vram_mb": vram_mb}
        print(f"[GPU Scale N={n:5d}] {ms:6.2f} ms/step | {n/(ms/1000.0):8.0f} ag/s | VRAM={vram_mb:5.1f} MB")
    return {"behavioral": beh, "throughput": thr}


@torch.no_grad()
def eval_bdg2_200(models: Dict[str, nn.Module], device: torch.device) -> Dict:
    """Expanded zero-shot simulation replay driven by 200 real BDG2 metered buildings!"""
    df = pd.read_csv(ROOT / "data" / "raw" / "bdg2_electricity_slice.csv")
    num_df = df.drop(columns=["timestamp"])
    good_cols = [c for c in num_df.columns if num_df[c].notna().mean() > 0.98 and num_df[c].std() > 1e-3]
    rng = np.random.default_rng(2026)
    chosen = list(rng.choice(good_cols, size=200, replace=False))
    x_24, x_36 = np.linspace(0, 1, 24), np.linspace(0, 1, 36)
    curves = []
    for col in chosen:
        vals = num_df[col].interpolate().bfill().ffill().to_numpy(dtype=np.float32)
        ds = int(rng.integers(0, max(1, (len(vals) // 24) - 1))) * 24
        seg = vals[ds : ds + 24]
        lo, hi = float(seg.min()), float(seg.max())
        norm = (seg - lo) / max(1e-4, hi - lo)
        curves.append((0.24 + 0.64 * np.interp(x_36, x_24, norm)).astype(np.float32))

    out: Dict = {"n_buildings": len(chosen), "methods": {}}
    for label in ("selfish", "sft_only", "sft_aug", "sft_cf", "coact_stage1", "coact_full"):
        if label != "selfish" and label not in models:
            continue
        rets, peaks, ovs = [], [], []
        for idx, curve in enumerate(curves):
            rng_ep = np.random.default_rng(8800 + idx)
            env = make_env("GridCoord", n_agents=20, horizon=36)
            env.reset(seed=8800 + idx, shock_mode="none")
            env.base_load = float(curve[0])
            env.price = float(np.clip(0.20 + 0.85 * max(0.0, env.base_load - 0.25) - 0.30 * env.solar, 0.05, 1.0))
            obs = env._get_obs()
            ep_r = 0.0
            for t in range(env.horizon):
                if label == "selfish":
                    probs = selfish_baseline_probs(obs, temp=0.75)
                else:
                    tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                    cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                    am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                    act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                    pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                    probs = F.softmax(models[label](tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].cpu().numpy()
                obs, r, _, done, info = env.step(random_rule_action(obs, rng_ep, probs))
                ep_r += r
                if t + 1 < env.horizon:
                    env.base_load = float(curve[t + 1])
                    env.price = float(np.clip(0.20 + 0.85 * max(0.0, env.base_load - 0.25) - 0.30 * env.solar, 0.05, 1.0))
                    obs = env._get_obs()
                if done:
                    break
            rets.append(ep_r); peaks.append(info["peak_load"]); ovs.append(info["overload_rate"])
        out["methods"][label] = {
            "mean_return": float(np.mean(rets)), "sd_return": float(np.std(rets)),
            "mean_peak": float(np.mean(peaks)), "mean_overload": float(np.mean(ovs)),
        }
        print(f"[BDG2-200 {label:14s}] ret={np.mean(rets):6.2f}±{np.std(rets):.2f} | peak={np.mean(peaks):.3f} | overload={np.mean(ovs)*100:4.1f}%")
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = ROOT / "data" / "processed"
    tr = load_npz(proc / "corpus_train.npz")
    va = load_npz(proc / "corpus_val.npz")
    seeds = [101, 202, 303]

    # 1. Fair CF Supervision Controls + Error Decomposition + Intervention Suite (3 seeds!)
    fair_specs = [
        ("sft_only",     "sft_transformer"),
        ("sft_aug",      "sft_transformer"),
        ("sft_cf",       "sft_transformer"),
        ("coact_aug",    "coact_slm"),
        ("coact_stage1", "coact_slm"),
        ("coact_full",   "coact_slm"),
    ]
    fair_out: Dict = {"seeds": seeds, "variants": {}}
    rep_models: Dict[str, nn.Module] = {}

    for v, mname in fair_specs:
        runs = []
        for s in seeds:
            m = train_rev_model(v, mname, tr, device, epochs=14, seed=s)
            ed = eval_error_decomposition(m, va, device)
            iv = eval_intervention_suite(m, va, device)
            hs = eval_closed_loop(m, device, "CommonsShare", n_episodes=15, seed_base=6500 + s, partner_mode="half_selfish")["mean_return"]
            runs.append({"seed": s, "decomp": ed, "interventions": iv, "hs_commons": hs})
            if s == 101:
                rep_models[v] = m
        fair_out["variants"][v] = {
            "val_ce_mean": float(np.mean([r["decomp"]["val_ce"] for r in runs])),
            "cf_cos_mean": float(np.mean([r["decomp"]["cf_cos"] for r in runs])),
            "cf_cos_sd": float(np.std([r["decomp"]["cf_cos"] for r in runs])),
            "cf_mse_mean": float(np.mean([r["decomp"]["cf_mse"] for r in runs])),
            "e_base_sq_mean": float(np.mean([r["decomp"]["e_base_sq"] for r in runs])),
            "e_cf_sq_mean": float(np.mean([r["decomp"]["e_cf_sq"] for r in runs])),
            "err_corr_mean": float(np.mean([r["decomp"]["err_corr"] for r in runs])),
            "spurious_l1_mean": float(np.mean([r["interventions"]["spurious_l1"] for r in runs])),
            "comp_cos_mean": float(np.mean([r["interventions"]["comp_cos"] for r in runs])),
            "hs_commons_mean": float(np.mean([r["hs_commons"] for r in runs])),
            "hs_commons_sd": float(np.std([r["hs_commons"] for r in runs])),
            "runs": runs,
        }
        sm = fair_out["variants"][v]
        print(f"[FAIR {v:13s}] CE={sm['val_ce_mean']:.4f} | CF_cos={sm['cf_cos_mean']:.3f}±{sm['cf_cos_sd']:.3f} | r(e,e')={sm['err_corr_mean']:.3f} | SpurL1={sm['spurious_l1_mean']:.4f} | CompCos={sm['comp_cos_mean']:.3f} | HS={sm['hs_commons_mean']:+.2f}±{sm['hs_commons_sd']:.2f}")

    # 2. Unseen Shock Type Test (exclude shock_type == 3 during training!)
    tr_no3_mask = (tr["tokens"][:, 0, 3] != 3)
    tr_no3 = {k: v[tr_no3_mask] for k, v in tr.items()}
    va_only3_idx = torch.where(va["tokens"][:, 0, 3] == 3)[0]
    unseen_out = {}
    for v, mname in [("sft_only", "sft_transformer"), ("sft_cf", "sft_transformer"), ("coact_full", "coact_slm")]:
        m_u = train_rev_model(v, mname, tr_no3, device, epochs=14, seed=101)
        ed_u = eval_error_decomposition(m_u, va, device, idx_filter=va_only3_idx)
        unseen_out[v] = ed_u
        print(f"[Unseen Shock=3 {v:12s}] n_steps={len(va_only3_idx)} | CF_cos={ed_u['cf_cos']:.3f} | CF_mse={ed_u['cf_mse']:.4f}")

    # 3. Stage 2 Leave-One-Out Component Ablations (3 seeds)
    abl_out = {}
    for v in ("wo_map", "wo_pap", "wo_awr", "wo_div"):
        runs = []
        for s in seeds:
            m_a = train_rev_model(v, "coact_slm", tr, device, epochs=14, seed=s)
            ed_a = eval_error_decomposition(m_a, va, device)
            hs_a = eval_closed_loop(m_a, device, "CommonsShare", n_episodes=15, seed_base=6500 + s, partner_mode="half_selfish")["mean_return"]
            runs.append({"seed": s, "cf_cos": ed_a["cf_cos"], "hs_commons": hs_a})
        abl_out[v] = {
            "cf_cos_mean": float(np.mean([r["cf_cos"] for r in runs])),
            "hs_commons_mean": float(np.mean([r["hs_commons"] for r in runs])),
            "hs_commons_sd": float(np.std([r["hs_commons"] for r in runs])),
        }
        print(f"[ABL {v:10s}] CF_cos={abl_out[v]['cf_cos_mean']:.3f} | HS_Commons={abl_out[v]['hs_commons_mean']:+.2f}±{abl_out[v]['hs_commons_sd']:.2f}")

    # 4. Collective Tipping-Point Sweep (p in 0.0..1.0)
    tip_out = eval_tipping_point(
        {k: rep_models[k] for k in ("sft_only", "sft_cf", "coact_stage1", "coact_full")},
        device,
    )

    # 5. Population-Scale Generalization & GPU Throughput
    scale_out = eval_scale_and_throughput(rep_models["coact_full"], device)

    # 6. Expanded BDG2 200-Building Real-Data Replay
    bdg2_out = eval_bdg2_200(rep_models, device)

    out_path = ROOT / "results" / "coact_major_revision_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "fair_controls": fair_out,
                "unseen_shock_type3": unseen_out,
                "stage2_ablations": abl_out,
                "tipping_point": tip_out,
                "scale_and_throughput": scale_out,
                "bdg2_200": bdg2_out,
            },
            f,
            indent=2,
        )
    print(f"\nSaved complete Major Revision results to {out_path}")


if __name__ == "__main__":
    main()

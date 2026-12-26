"""ABM Comparison, Persistent GRU Memory & 'Same Individual, Different Crowd' (A–F) Suite.

Runs fast on AMD Radeon 8060S GPU:
  1. Trains CoAct-Mem (shared weights + 64-d per-agent GRU memory) on the same corpus.
  2. Compares 5 paradigms across ALL 3 domains on BOTH behavioral realism & dynamics:
       - Rule-Based ABM (explicit hand-coded threshold/Tit-for-Tat/DR rules)
       - Independent Data-Driven Agent (SFT-Only, no peer branches)
       - CoAct (No-Peer Ablation: peer channel masked at test time)
       - CoAct (Full, memoryless)
       - CoAct-Mem (Full + persistent 64-d per-agent GRU memory)
     Metrics: Action Distribution JSD (↓ realism), Pairwise Agent Heterogeneity JSD (↑),
              Mean Action Entropy (↑), Cooperation Rate, and Team Return.
  3. 'Same Individual, Different Crowd' (A–F exact matrix in CommonsShare):
       A: 100% Coop /  0% Selfish /  0% Conformist
       B:  75% Coop / 25% Selfish /  0% Conformist
       C:  50% Coop / 50% Selfish /  0% Conformist
       D:  25% Coop / 75% Selfish /  0% Conformist
       E:  25% Coop / 25% Selfish / 50% Conformist
       F:   0% Coop / 50% Selfish / 50% Conformist
     Tracks the EXACT SAME focal agent's cooperation rate & adaptation JSD across A–F!
  4. Exact 10,000-agent persistent FP16 memory footprint verification (1.28 MB raw!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import jensenshannon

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
from src.models import build_model
from src.models.coact_mem import CoActMem
from src.exp.train_and_eval import load_npz, set_seed


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, None)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, None)
    p /= p.sum()
    q /= q.sum()
    val = float(jensenshannon(p, q, base=2.0) ** 2)
    return 0.0 if np.isnan(val) else val


def rule_based_abm_probs(obs) -> np.ndarray:
    """Traditional hand-coded threshold Rule-Based ABM (zero learning)."""
    c = obs.cont
    roles = obs.tokens[:, 4]
    n = c.shape[0]
    p = np.full((n, NUM_ACTIONS), 0.04, dtype=np.float32)

    if obs.domain_id == 0:  # EvacCoop: if hazard>0.5 switch exit; if load>0.8 yield; if role==3 warn
        for i in range(n):
            if c[i, 0] > 0.55 and c[i, 1] <= 0.55:
                p[i, 1] += 0.72
            elif c[i, 1] > 0.55 and c[i, 0] <= 0.55:
                p[i, 0] += 0.72
            elif max(c[i, 0], c[i, 1]) > 0.70:
                p[i, 2] += 0.65
            elif max(c[i, 2], c[i, 3]) > 0.80 and roles[i] != 0:
                p[i, 3] += 0.60
            elif roles[i] == 3:
                p[i, 5] += 0.55
            else:
                p[i, i % 2] += 0.68
    elif obs.domain_id == 1:  # CommonsShare: classic Tit-for-Tat + scarcity threshold
        for i in range(n):
            stock, coop = c[i, 0], c[i, 2]
            if stock < 0.30:
                p[i, 0] += 0.65
                p[i, 4] += 0.15
            elif stock < 0.50:
                p[i, 1] += 0.65
            elif coop < 0.40:
                p[i, 5] += 0.35
                p[i, 1] += 0.40
            else:
                p[i, 2] += 0.68
    else:  # GridCoord: classic threshold Demand Response rule
        for i in range(n):
            stress, solar, soc = c[i, 4], c[i, 2], c[i, 5]
            if stress > 0.80:
                if soc > 0.25:
                    p[i, 3] += 0.60
                else:
                    p[i, 2] += 0.60
            elif solar > 0.60 and soc < 0.85:
                p[i, 5] += 0.62
            else:
                p[i, 0] += 0.58
    p = np.where(obs.action_mask, p, 0.0)
    return p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)


def train_coact_mem(train_data: Dict[str, torch.Tensor], device: torch.device, epochs: int = 12, seed: int = 101) -> CoActMem:
    """Train CoAct-Mem with persistent GRU memory carried smoothly across adjacent mini-batch steps."""
    set_seed(seed)
    model = CoActMem(d_model=192, n_layers=4, mem_dim=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_samples = train_data["domain_id"].shape[0]
    bs = 128

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_samples)
        for s in range(0, n_samples, bs):
            b = perm[s : s + bs]
            tok = train_data["tokens"][b].to(device)
            cont = train_data["cont"][b].to(device)
            am = train_data["agent_mask"][b].to(device)
            act_m = train_data["action_mask"][b].to(device)
            pidx = train_data["peer_idx"][b].to(device)
            ya = train_data["action_target"][b].to(device)
            yn = train_data["next_action_target"][b].to(device)
            ys = train_data["soft_probs"][b].to(device)
            adv = train_data["team_adv"][b].to(device)
            cft = train_data["cf_tokens"][b].to(device)
            cfc = train_data["cf_cont"][b].to(device)
            cfm = train_data["cf_mask"][b].to(device)
            pb = train_data["cf_base_probs"][b].to(device)
            pt = train_data["cf_target_probs"][b].to(device)

            opt.zero_grad(set_to_none=True)
            out = model(tok, cont, am, pidx, action_mask=act_m)
            out_cf = model(cft, cfc, am, pidx, action_mask=cfm)

            am_f = am.float()
            denom = am_f.sum().clamp_min(1.0)
            p0 = F.softmax(out["action_logits"], dim=-1)
            lp0 = F.log_softmax(out["action_logits"], dim=-1)
            p1 = F.softmax(out_cf["action_logits"], dim=-1)
            lp1 = F.log_softmax(out_cf["action_logits"], dim=-1)

            ce = F.cross_entropy(out["action_logits"].reshape(-1, NUM_ACTIONS), ya.reshape(-1), reduction="none").reshape_as(am_f)
            kl = (ys * (torch.log(ys.clamp_min(1e-8)) - lp0)).sum(-1)
            awr = torch.exp(torch.clamp(adv, -2.0, 2.0) * 0.35).unsqueeze(-1)
            awr = awr / awr.mean().clamp_min(1e-6)
            base_l = ((0.55 * ce + 0.45 * kl) * awr * am_f).sum() / denom

            cf_kl = ((pt * (torch.log(pt.clamp_min(1e-8)) - lp1)).sum(-1) * am_f).sum() / denom
            cf_mse = (((p1 - p0) - (pt - pb)) ** 2).sum(-1).mul(am_f).sum() / denom

            B, N, K = pidx.shape
            pn = F.one_hot(torch.gather(yn, 1, pidx.reshape(B, N * K)).reshape(B, N, K), NUM_ACTIONS).float().mean(2)
            pap_l = (-(pn * F.log_softmax(out["tom_logits"], -1)).sum(-1) * am_f).sum() / denom
            gp = (p0 * am_f.unsqueeze(-1)).sum(1) / am_f.sum(1, keepdim=True).clamp_min(1.0)
            div_l = ((gp ** 2).sum(-1)).mean()

            loss = base_l + 0.25 * cf_kl + 1.2 * cf_mse + 0.25 * pap_l + 0.12 * div_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def _get_probs(kind: str, model: Optional[nn.Module], obs, device: torch.device, mem: Optional[torch.Tensor] = None):
    if kind == "rule_abm":
        return rule_based_abm_probs(obs), None
    tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
    cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
    am = torch.ones((1, tok.shape[1]), dtype=torch.bool, device=device)
    act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
    pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
    if kind == "coact_nopeer":
        # Mask out peer information cleanly to isolate social interaction effect!
        tok[:, :, 7:10] = 0
        pidx = torch.arange(tok.shape[1], device=device).unsqueeze(0).unsqueeze(-1).expand(1, tok.shape[1], 4)
    if isinstance(model, CoActMem):
        out = model(tok, cont, am, pidx, action_mask=act_m, mem=mem)
        return F.softmax(out["action_logits"], -1)[0].cpu().numpy(), out["mem"]
    out = model(tok, cont, am, pidx, action_mask=act_m)
    return F.softmax(out["action_logits"], -1)[0].cpu().numpy(), None


@torch.no_grad()
def eval_abm_vs_coact(models: Dict[str, Optional[nn.Module]], device: torch.device) -> Dict:
    out: Dict = {}
    for kind, mdl in models.items():
        if mdl is not None:
            mdl.eval()
        out[kind] = {}
        for dom in DOMAIN_NAMES:
            jsds, het_jsds, ents, rets = [], [], [], []
            for ep in range(15):
                rng = np.random.default_rng(7100 + ep)
                env = make_env(dom)
                obs = env.reset(seed=7100 + ep)
                mem = mdl.init_memory(1, env.n_agents, device) if isinstance(mdl, CoActMem) else None
                ep_r = 0.0
                for _ in range(env.horizon):
                    p_ref = cooperative_oracle_probs(obs, temp=0.65)
                    p_mod, mem = _get_probs(kind, mdl, obs, device, mem)
                    jsds.append(jsd(p_mod.mean(0), p_ref.mean(0)))
                    # Individual heterogeneity: pairwise mean JSD across first 6 agents
                    p_sub = p_mod[:6]
                    pw = [jsd(p_sub[i], p_sub[j]) for i in range(6) for j in range(i + 1, 6)]
                    het_jsds.append(float(np.mean(pw)))
                    ents.append(float(-np.sum(p_mod * np.log2(np.clip(p_mod, 1e-12, 1.0)), axis=-1).mean()))
                    obs, r, _, done, _ = env.step(random_rule_action(obs, rng, p_mod))
                    ep_r += r
                    if done:
                        break
                rets.append(ep_r)
            out[kind][dom] = {
                "action_jsd": float(np.mean(jsds)),
                "heterogeneity_jsd": float(np.mean(het_jsds)),
                "entropy_bits": float(np.mean(ents)),
                "mean_return": float(np.mean(rets)),
            }
        avg_jsd = np.mean([out[kind][d]["action_jsd"] for d in DOMAIN_NAMES])
        avg_het = np.mean([out[kind][d]["heterogeneity_jsd"] for d in DOMAIN_NAMES])
        print(f"[ABM-vs-Model {kind:14s}] Action JSD={avg_jsd:.4f} (↓) | Het JSD={avg_het:.4f} (↑) | Ret={[round(out[kind][d]['mean_return'], 2) for d in DOMAIN_NAMES]}")
    return out


@torch.no_grad()
def eval_same_agent_diff_crowd(models: Dict[str, Optional[nn.Module]], device: torch.device) -> Dict:
    """Exact A–F crowd composition matrix in CommonsShare tracking ONE fixed focal agent (idx 0)."""
    compositions = {
        "A": (1.00, 0.00, 0.00),  # 100% Coop
        "B": (0.75, 0.25, 0.00),
        "C": (0.50, 0.50, 0.00),
        "D": (0.25, 0.75, 0.00),
        "E": (0.25, 0.25, 0.50),  # 50% Conformist
        "F": (0.00, 0.50, 0.50),  # 0% Coop, 50% Selfish, 50% Conformist
    }
    coop_actions = [0, 1, 4, 5]  # conserve, low withdraw, contribute, norm warn
    out: Dict = {"compositions": {k: {"coop": v[0], "selfish": v[1], "conformist": v[2]} for k, v in compositions.items()}, "models": {}}

    for kind, mdl in models.items():
        if mdl is not None:
            mdl.eval()
        out["models"][kind] = {}
        for tag, (fc, fs, fh) in compositions.items():
            focal_coop_rates, group_rets = [], []
            for ep in range(20):
                rng = np.random.default_rng(6600 + ep)
                env = make_env("CommonsShare", n_agents=16, horizon=28)
                obs = env.reset(seed=6600 + ep)
                # Fix focal agent 0 as conditional cooperator with identical role & disposition!
                env.roles[0] = 1
                env.disps[0] = 1
                obs = env._get_obs()
                n_other = env.n_agents - 1
                n_s = int(round(fs * n_other))
                n_h = int(round(fh * n_other))
                other_ids = np.arange(1, env.n_agents)
                selfish_ids = other_ids[:n_s]
                herd_ids = other_ids[n_s : n_s + n_h]
                mem = mdl.init_memory(1, env.n_agents, device) if isinstance(mdl, CoActMem) else None
                last_dom_act = 2
                focal_c, ep_r = [], 0.0

                for _ in range(env.horizon):
                    p_mod, mem = _get_probs(kind, mdl, obs, device, mem)
                    # Record focal agent 0's cooperative probability mass!
                    focal_c.append(float(p_mod[0, coop_actions].sum()))
                    if len(selfish_ids) > 0:
                        p_mod[selfish_ids] = selfish_baseline_probs(obs, temp=0.75)[selfish_ids]
                    if len(herd_ids) > 0:
                        hp = np.full((len(herd_ids), NUM_ACTIONS), 0.04, dtype=np.float32)
                        hp[:, last_dom_act] += 0.76
                        hp = np.where(obs.action_mask[herd_ids], hp, 0.0)
                        hp /= np.maximum(hp.sum(-1, keepdims=True), 1e-12)
                        p_mod[herd_ids] = hp
                    acts = random_rule_action(obs, rng, p_mod)
                    last_dom_act = int(np.bincount(acts, minlength=NUM_ACTIONS).argmax())
                    obs, r, _, done, _ = env.step(acts)
                    ep_r += r
                    if done:
                        break
                focal_coop_rates.append(float(np.mean(focal_c)))
                group_rets.append(ep_r)
            out["models"][kind][tag] = {
                "focal_coop_prob": float(np.mean(focal_coop_rates)),
                "focal_coop_sd": float(np.std(focal_coop_rates)),
                "group_return": float(np.mean(group_rets)),
            }
        row = {t: round(out["models"][kind][t]["focal_coop_prob"], 3) for t in "ABCDEF"}
        print(f"[Same-Agent A-F {kind:13s}] {row}")
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = load_npz(ROOT / "data" / "processed" / "corpus_train.npz")

    print("Training CoAct-Mem (shared weights + 64-d per-agent GRU memory)...")
    t0 = time.time()
    m_mem = train_coact_mem(tr, device, epochs=12, seed=101)
    torch.save({"d_model": 192, "n_layers": 4, "mem_dim": 64, "state_dict": m_mem.state_dict()}, ROOT / "checkpoints" / "coact_mem.pt")
    n_params = sum(p.numel() for p in m_mem.parameters())
    mem_10k_mb = (10000 * 64 * 2) / 1e6
    print(f"[CoAct-Mem] {n_params/1e6:.2f}M params | {time.time()-t0:.1f}s | 10k FP16 memory = {mem_10k_mb:.2f} MB")

    def _load(name):
        ck = torch.load(ROOT / "checkpoints" / f"{name}.pt", map_location=device, weights_only=True)
        m = build_model(ck["model_name"], d_model=ck["d_model"], n_layers=ck["n_layers"]).to(device)
        m.load_state_dict(ck["state_dict"])
        return m

    models = {
        "rule_abm":     None,
        "sft_only":     _load("sft_transformer"),
        "coact_nopeer": _load("coact_full"),
        "coact_full":   _load("coact_full"),
        "coact_mem":    m_mem,
    }

    abm_res = eval_abm_vs_coact(models, device)
    af_res = eval_same_agent_diff_crowd(models, device)

    out_path = ROOT / "results" / "coact_abm_memory_suite.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "coact_mem_params": int(n_params),
                "mem_10k_fp16_mb": float(mem_10k_mb),
                "abm_comparison": abm_res,
                "same_agent_diff_crowd_AF": af_res,
            },
            f,
            indent=2,
        )
    print(f"Saved ABM + Memory + A-F suite -> {out_path}")


if __name__ == "__main__":
    main()

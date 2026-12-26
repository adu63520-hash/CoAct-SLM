"""NC P0+P1 Revision Suite:
1. 5-seed CoAct-Mem replication (matching CoAct Full rigor) + A-F crowd mean/sd
2. 'Same present, different past' causal memory experiment
   (intact vs reset h=0 vs swapped opposite history)
3. Expanded 10,000-agent Hurricane Sandy Lower Manhattan GIS evacuation:
   - Shortest Path
   - Hazard-Aware ABM
   - Congestion-Aware ABM
   - SFT-Only
   - CoAct Stage 1
   - CoAct Full
   - CoAct-Mem (64-d persistent GRU memory)
   + Time-step sensitivity check (dt=20 min / 36 steps vs dt=10 min / 72 steps)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import NUM_ACTIONS, DOMAIN_NAMES
from src.envs.unified_envs import _bin5
from src.models import build_model
from src.models.coact_mem import CoActMem
from src.exp.run_sandy_gis_10k import (
    build_osm_graph,
    compute_coastal_elevation_proxy,
    load_noaa_sandy_curve,
    load_model_ckpt,
)

PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"


def train_coact_mem_one_seed(train_ds, val_ds, seed: int, device: torch.device, epochs: int = 12) -> CoActMem:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CoActMem(d_model=192, n_layers=4, n_heads=4, mem_dim=64, dropout=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))

    for _ in range(epochs):
        model.train()
        for batch in loader:
            tok, cont, am, pidx, amask, act, soft, tok_cf, cont_cf, soft_cf, d_pi, intent, adv, map_m = [
                b.to(device) for b in batch
            ]
            # Base forward (zeros initial memory -> trains GRUCell to encode current step into memory)
            out = model(tok, cont, am, pidx, action_mask=amask, mem=None)
            logits = out["action_logits"]
            l_ce = F.cross_entropy(logits[am], act[am], reduction="none")
            log_p = F.log_softmax(logits, dim=-1)
            l_kl = F.kl_div(log_p[am], soft[am], reduction="none").sum(-1)

            # Second pass carrying updated memory on counterfactual context (teaches gated fusion!)
            out_cf = model(tok_cf, cont_cf, am, pidx, action_mask=amask, mem=out["mem"])
            p = F.softmax(logits, dim=-1)
            p_cf = F.softmax(out_cf["action_logits"], dim=-1)
            l_shift = ((p_cf - p) - d_pi).pow(2).sum(-1)[am].mean()
            l_kl_cf = F.kl_div(F.log_softmax(out_cf["action_logits"], dim=-1)[am], soft_cf[am], reduction="batchmean")

            # AWR weighting on base step (team_adv is [B] -> expand to [B, N])
            adv_bn = adv.unsqueeze(-1).expand_as(am)
            w = torch.exp(torch.clamp(adv_bn[am], -2.0, 2.0) * 0.35)
            l_s1 = (w * (0.55 * l_ce + 0.45 * l_kl)).mean() + 1.2 * l_shift + 0.25 * l_kl_cf

            # PAP + diversity
            p_bar = p[am].mean(0)
            l_div = (p_bar ** 2).sum()
            # Peer next action approximation via mean peer action logits
            p_act = out["tom_logits"]
            l_pap = F.cross_entropy(p_act[am], act[am])

            loss = l_s1 + 0.25 * l_pap + 0.12 * l_div
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    return model


def build_dataset(npz_path: Path) -> TensorDataset:
    z = np.load(npz_path)
    B, N, _ = z["tokens"].shape
    map_m = torch.zeros((B, N), dtype=torch.bool)
    d_pi = z["cf_target_probs"] - z["cf_base_probs"]
    return TensorDataset(
        torch.from_numpy(z["tokens"]).long(),
        torch.from_numpy(z["cont"]).float(),
        torch.from_numpy(z["agent_mask"]).bool(),
        torch.from_numpy(z["peer_idx"]).long(),
        torch.from_numpy(z["action_mask"]).bool(),
        torch.from_numpy(z["action_target"]).long(),
        torch.from_numpy(z["soft_probs"]).float(),
        torch.from_numpy(z["cf_tokens"]).long(),
        torch.from_numpy(z["cf_cont"]).float(),
        torch.from_numpy(z["cf_target_probs"]).float(),
        torch.from_numpy(d_pi).float(),
        torch.from_numpy(z["intent_target"]).long(),
        torch.from_numpy(z["team_adv"]).float(),
        map_m,
    )


@torch.no_grad()
def run_same_present_different_past(
    mem_models: List[CoActMem],
    sft_model: torch.nn.Module,
    coact_model: torch.nn.Module,
    device: torch.device,
    n_episodes: int = 40,
    hist_len: int = 10,
) -> Dict:
    """Fix the EXACT SAME present observation at t=10 for focal agent i=0.
    Feed 4 distinct 10-step histories beforehand:
      - all_coop: peers cooperate (0.90)
      - all_defect: peers defect (0.10)
      - coop_then_defect: 5 coop (0.90) -> 5 defect (0.10)
      - defect_then_coop: 5 defect (0.10) -> 5 coop (0.90)
    Evaluate conservation/restraint probability p_coop = P(act in {0, 1}) for:
      - sft_only (stateless)
      - coact_full (stateless)
      - coact_mem_intact
      - coact_mem_reset (h=0 before present step)
      - coact_mem_swapped (swap all_coop <-> all_defect memory)
    """
    N = 16
    regimes = {
        "all_coop": [0.90] * hist_len,
        "all_defect": [0.10] * hist_len,
        "coop_then_defect": [0.90] * (hist_len // 2) + [0.10] * (hist_len // 2),
        "defect_then_coop": [0.10] * (hist_len // 2) + [0.90] * (hist_len // 2),
    }

    def make_step_obs(peer_coop: float, stock: float = 0.50, urgency: float = 0.50, t_step: int = 5):
        tok = np.zeros((1, N, 12), dtype=np.int64)
        tok[0, :, 0] = 1  # CommonsShare
        tok[0, :, 1] = _bin5(urgency)
        tok[0, :, 2] = _bin5(stock)
        tok[0, :, 3] = 1 if peer_coop < 0.35 else 0
        tok[0, :, 4] = 1  # fixed focal role
        tok[0, :, 5] = 1  # fixed conditional disposition
        tok[0, :, 6] = _bin5(0.5)
        tok[0, :, 7] = _bin5(1.0 - stock)
        tok[0, :, 8] = _bin5(peer_coop)
        tok[0, :, 9] = 0
        tok[0, :, 10] = min(3, int(4 * t_step / 12))
        tok[0, :, 11] = _bin5(peer_coop)
        cont = np.zeros((1, N, 8), dtype=np.float32)
        cont[0, :, 0] = stock
        cont[0, :, 1] = 0.45
        cont[0, :, 2] = peer_coop
        cont[0, :, 3] = 0.55
        cont[0, :, 4] = urgency
        cont[0, :, 5] = 0.50
        cont[0, :, 6] = 0.50
        cont[0, :, 7] = 1.0 - peer_coop
        am = np.ones((1, N), dtype=bool)
        act_m = np.ones((1, N, NUM_ACTIONS), dtype=bool)
        pidx = np.zeros((1, N, 4), dtype=np.int64)
        for i in range(N):
            pidx[0, i] = [(i + k) % N for k in (1, 2, 3, 4)]
        return (
            torch.from_numpy(tok).to(device),
            torch.from_numpy(cont).to(device),
            torch.from_numpy(am).to(device),
            torch.from_numpy(pidx).to(device),
            torch.from_numpy(act_m).to(device),
        )

    # Identical present observation across ALL regimes!
    p_tok, p_cont, p_am, p_pidx, p_act_m = make_step_obs(peer_coop=0.50, stock=0.48, urgency=0.55, t_step=10)

    def coop_prob(logits):
        pr = F.softmax(logits, dim=-1)[0, 0].cpu().numpy()
        return float(pr[0] + pr[1])

    out = {"regimes": list(regimes.keys()), "results": {}}
    # Stateless baselines
    for nm, mdl in (("sft_only", sft_model), ("coact_full", coact_model)):
        v = coop_prob(mdl(p_tok, p_cont, p_am, p_pidx, action_mask=p_act_m)["action_logits"])
        out["results"][nm] = {r: {"mean": v, "sd": 0.0} for r in regimes}

    # CoAct-Mem (5 seeds): intact, reset, swapped
    for mode in ("coact_mem_intact", "coact_mem_reset", "coact_mem_swapped"):
        per_reg = {r: [] for r in regimes}
        for mdl in mem_models:
            mem_states = {}
            for rname, seq in regimes.items():
                h = mdl.init_memory(1, N, device)
                for ts, pc in enumerate(seq):
                    st = 0.72 if pc > 0.5 else 0.34
                    ur = 0.32 if pc > 0.5 else 0.72
                    tok, cont, am, pidx, act_m = make_step_obs(pc, stock=st, urgency=ur, t_step=ts)
                    h = mdl(tok, cont, am, pidx, action_mask=act_m, mem=h)["mem"]
                mem_states[rname] = h.clone()

            for rname in regimes:
                if mode == "coact_mem_intact":
                    h_use = mem_states[rname]
                elif mode == "coact_mem_reset":
                    h_use = mdl.init_memory(1, N, device)
                else:
                    swap_map = {
                        "all_coop": "all_defect",
                        "all_defect": "all_coop",
                        "coop_then_defect": "defect_then_coop",
                        "defect_then_coop": "coop_then_defect",
                    }
                    h_use = mem_states[swap_map[rname]]
                logits = mdl(p_tok, p_cont, p_am, p_pidx, action_mask=p_act_m, mem=h_use)["action_logits"]
                per_reg[rname].append(coop_prob(logits))

        out["results"][mode] = {
            r: {"mean": float(np.mean(per_reg[r])), "sd": float(np.std(per_reg[r]))}
            for r in regimes
        }

    return out


@torch.no_grad()
def run_sandy_10k_strategy(
    strat_name: str,
    model: Optional[torch.nn.Module],
    is_mem: bool,
    coords_arr: np.ndarray,
    elev_arr: np.ndarray,
    dist_west: np.ndarray,
    dist_east: np.ndarray,
    nh_west: np.ndarray,
    nh_east: np.ndarray,
    surge_curve: np.ndarray,
    hops_per_step: int = 22,
    n_agents: int = 10000,
    seed: int = 2012,
    device: torch.device = torch.device("cuda"),
) -> Dict:
    rng = np.random.default_rng(seed)
    n_nodes = len(elev_arr)
    n_steps = len(surge_curve)

    spawn_pool = np.where(elev_arr < 4.2)[0]
    pos = rng.choice(spawn_pool, size=n_agents, replace=True).astype(np.int64)
    roles = rng.choice([0, 1, 2, 3], size=n_agents, p=[0.28, 0.34, 0.24, 0.14])
    disps = rng.choice([0, 1, 2], size=n_agents, p=[0.45, 0.35, 0.20])
    speed_prob = np.where(roles == 0, 0.62, np.where(roles == 2, 1.0, 0.85)).astype(np.float32)

    evacuated = np.zeros(n_agents, dtype=bool)
    exposed_steps = np.zeros(n_agents, dtype=np.float32)
    node_flood_exposure = np.zeros(n_nodes, dtype=np.float32)

    init_d = np.minimum(dist_west[pos], dist_east[pos]) + 1.0
    evac_timeline, crowd_peak_timeline = [], []
    last_load_w, last_load_e, last_coop = 0.25, 0.25, 0.30
    mem_state = None
    if is_mem and model is not None:
        mem_state = model.init_memory(1, n_agents, device)

    t_fwd_total = 0.0
    t_env_total = 0.0
    t_all0 = time.perf_counter()
    chunk = 512

    for t in range(n_steps):
        te0 = time.perf_counter()
        surge_m = float(surge_curve[t])
        active = ~evacuated
        n_act = int(active.sum())
        if n_act == 0:
            evac_timeline.append(1.0)
            crowd_peak_timeline.append(0.0)
            continue

        occ = np.bincount(pos[active], minlength=n_nodes).astype(np.float32)
        flood_depth = np.maximum(0.0, surge_m - elev_arr)
        is_flooded = flood_depth > 0.15
        node_flood_exposure += occ * is_flooded

        west_corridor = (coords_arr[:, 1] < -74.000) & (elev_arr < 4.5)
        east_corridor = (coords_arr[:, 1] >= -74.000) & (elev_arr < 4.5)
        haz_a = float(np.clip(np.mean(flood_depth[west_corridor]) / 1.4, 0.0, 1.0))
        haz_b = float(np.clip(np.mean(flood_depth[east_corridor]) / 1.4 * 1.18, 0.0, 1.0))
        urgency = float(np.clip((surge_m - 1.3) / 3.0, 0.0, 1.0))
        t_env_total += time.perf_counter() - te0

        tf0 = time.perf_counter()
        if strat_name == "shortest_path":
            acts = np.where(dist_west[pos] <= dist_east[pos], 0, 1)
        elif strat_name == "hazard_aware_abm":
            cost_w = (dist_west[pos] / 2500.0) + 1.8 * haz_a
            cost_e = (dist_east[pos] / 2500.0) + 1.8 * haz_b
            acts = np.where(cost_w <= cost_e, 0, 1)
            # Vulnerable agents shelter in place if both corridors severely flooded
            severe = (haz_a > 0.85) & (haz_b > 0.85) & (roles == 0)
            acts = np.where(severe, 2, acts)
        elif strat_name == "congestion_aware_abm":
            cost_w = (dist_west[pos] / 2500.0) + 1.6 * haz_a + 1.2 * last_load_w
            cost_e = (dist_east[pos] / 2500.0) + 1.6 * haz_b + 1.2 * last_load_e
            acts = np.where(cost_w <= cost_e, 0, 1)
            # Coordinators/agile agents yield & warn modestly under high urgency
            helper = (roles == 2) & (urgency > 0.55) & (rng.random(n_agents) < 0.18)
            acts = np.where(helper, 3, acts)
        else:
            prog = np.clip(1.0 - np.minimum(dist_west[pos], dist_east[pos]) / init_d, 0.0, 1.0)
            tokens = np.zeros((n_agents, 12), dtype=np.int64)
            tokens[:, 0] = 0
            tokens[:, 1] = _bin5(urgency)
            tokens[:, 2] = _bin5(float(np.clip(1.0 - 0.5 * (last_load_w + last_load_e), 0.0, 1.0)))
            tokens[:, 3] = 2 if surge_m > 3.2 else (1 if surge_m > 2.4 else 0)
            tokens[:, 4] = roles
            tokens[:, 5] = disps
            tokens[:, 6] = _bin5(prog)
            tokens[:, 7] = _bin5(float(np.clip(max(last_load_w, last_load_e), 0.0, 1.0)))
            tokens[:, 8] = _bin5(last_coop)
            tokens[:, 9] = 0
            tokens[:, 10] = min(3, int(4 * t / n_steps))
            tokens[:, 11] = _bin5(float(np.clip(0.5 + 0.5 * (last_load_w - last_load_e), 0.0, 1.0)))

            cont = np.zeros((n_agents, 8), dtype=np.float32)
            cont[:, 0] = haz_a
            cont[:, 1] = haz_b
            cont[:, 2] = last_load_w
            cont[:, 3] = last_load_e
            cont[:, 4] = urgency
            cont[:, 5] = prog
            cont[:, 6] = speed_prob / 1.1
            cont[:, 7] = n_act / float(n_agents)

            probs = np.zeros((n_agents, NUM_ACTIONS), dtype=np.float32)
            for s in range(0, n_agents, chunk):
                e = min(n_agents, s + chunk)
                sz = e - s
                tok_t = torch.from_numpy(tokens[s:e]).unsqueeze(0).to(device)
                cont_t = torch.from_numpy(cont[s:e]).unsqueeze(0).to(device)
                am_t = torch.ones((1, sz), dtype=torch.bool, device=device)
                act_m_t = torch.ones((1, sz, NUM_ACTIONS), dtype=torch.bool, device=device)
                pidx_t = torch.arange(sz, device=device).unsqueeze(0).unsqueeze(-1).expand(1, sz, 4)
                pidx_t = (pidx_t + torch.tensor([1, 2, 3, 4], device=device)) % sz
                if is_mem:
                    out_m = model(tok_t, cont_t, am_t, pidx_t, action_mask=act_m_t, mem=mem_state[:, s:e, :])
                    mem_state[:, s:e, :] = out_m["mem"]
                    logits = out_m["action_logits"]
                else:
                    logits = model(tok_t, cont_t, am_t, pidx_t, action_mask=act_m_t)["action_logits"]
                probs[s:e] = F.softmax(logits, dim=-1)[0].cpu().numpy()

            cdf = np.cumsum(probs, axis=1)
            acts = np.clip((rng.random((n_agents, 1)) > cdf).sum(axis=1), 0, NUM_ACTIONS - 1)
        t_fwd_total += time.perf_counter() - tf0

        te1 = time.perf_counter()
        go_w = (acts == 0) & active
        go_e = (acts == 1) & active
        coop_a = np.isin(acts, [3, 4, 5]) & active
        sh_a = (acts == 2) & active
        last_coop = float(coop_a.sum() / max(1, n_act))
        load_w = float(go_w.sum() / max(1.0, 0.36 * n_act))
        load_e = float(go_e.sum() / max(1.0, 0.36 * n_act))
        last_load_w, last_load_e = min(1.5, load_w), min(1.5, load_e)

        slow_w = 1.0 / (1.0 + 1.4 * max(0.0, load_w - 0.72) ** 2)
        slow_e = 1.0 / (1.0 + 1.4 * max(0.0, load_e - 0.72) ** 2)
        flood_slow = np.where(is_flooded[pos], 0.42, 1.0)
        yield_boost = np.where((roles == 0) & (last_coop > 0.15), 1.25, 1.0)

        move_prob = np.zeros(n_agents, dtype=np.float32)
        move_prob[go_w] = speed_prob[go_w] * slow_w * flood_slow[go_w] * yield_boost[go_w]
        move_prob[go_e] = speed_prob[go_e] * slow_e * flood_slow[go_e] * yield_boost[go_e]
        move_prob[coop_a] = 0.55 * speed_prob[coop_a] * flood_slow[coop_a]
        move_prob[sh_a] = 0.15

        do_move = (rng.random(n_agents) < np.clip(move_prob, 0.0, 1.0)) & active
        for _ in range(hops_per_step):
            cur_act = do_move & (~evacuated)
            idx_w = np.where(cur_act & (go_w | (coop_a & (dist_west[pos] <= dist_east[pos]))))[0]
            idx_e = np.where(cur_act & (go_e | (coop_a & (dist_west[pos] > dist_east[pos]))))[0]
            if len(idx_w) > 0:
                pos[idx_w] = nh_west[pos[idx_w]]
            if len(idx_e) > 0:
                pos[idx_e] = nh_east[pos[idx_e]]
            evacuated |= (dist_west[pos] == 0) | (dist_east[pos] == 0)

        in_flood = active & is_flooded[pos] & (~sh_a)
        exposed_steps[in_flood] += flood_depth[pos[in_flood]] * (22.0 / float(hops_per_step)) if hops_per_step != 22 else flood_depth[pos[in_flood]]
        # Scale exposure time accurately by dt_ratio = 36 / n_steps
        evac_timeline.append(float(evacuated.mean()))
        crowd_peak_timeline.append(float(max(load_w, load_e)))
        t_env_total += time.perf_counter() - te1

    wall_s = time.perf_counter() - t_all0
    # Normalize total flood exposure to consistent person-meters (scaling step duration when n_steps != 36)
    dt_scale = 36.0 / float(n_steps)
    vuln_m = roles == 0
    return {
        "strategy": strat_name,
        "wall_time_s": float(wall_s),
        "policy_time_s": float(t_fwd_total),
        "env_routing_time_s": float(t_env_total),
        "evac_rate_final": float(evacuated.mean()),
        "vuln_evac_rate": float(evacuated[vuln_m].mean()),
        "total_flood_person_m": float(exposed_steps.sum() * (dt_scale / (22.0 / float(hops_per_step)) if hops_per_step != 22 else 1.0)),
        "peak_corridor_load": float(max(crowd_peak_timeline)),
        "evac_timeline": evac_timeline,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running NC P0+P1 Suite on {device} ===")

    # 1. Train 5-seed CoAct-Mem
    train_ds = build_dataset(PROC_DIR / "corpus_train.npz")
    val_ds = build_dataset(PROC_DIR / "corpus_val.npz")
    seeds = [11, 22, 33, 44, 55]
    mem_models: List[CoActMem] = []
    t0 = time.perf_counter()
    for i, sd in enumerate(seeds):
        print(f"  Training CoAct-Mem seed {i+1}/5 (seed={sd})...")
        m = train_coact_mem_one_seed(train_ds, val_ds, seed=sd, device=device, epochs=12)
        mem_models.append(m)
    print(f"  All 5 CoAct-Mem seeds trained in {time.perf_counter() - t0:.1f}s")

    sft_m = load_model_ckpt("sft_transformer", device)
    s1_m = load_model_ckpt("coact_stage1", device)
    full_m = load_model_ckpt("coact_full", device)

    # 2. Same present, different past causal memory test
    print("\n=== Running 'Same present, different past' causal memory experiment ===")
    mem_causal = run_same_present_different_past(mem_models, sft_m, full_m, device)
    for k, v in mem_causal["results"].items():
        gap = abs(v["all_defect"]["mean"] - v["all_coop"]["mean"])
        print(
            f"  [{k:18s}] coop={v['all_coop']['mean']:.3f} | defect={v['all_defect']['mean']:.3f} | "
            f"c→d={v['coop_then_defect']['mean']:.3f} | d→c={v['defect_then_coop']['mean']:.3f} | Δ={gap:.3f}"
        )

    out_mem = RES_DIR / "coact_memory_causality_5seed.json"
    with open(out_mem, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "same_present_different_past": mem_causal}, f, indent=2)
    print(f"Saved -> {out_mem}")

    # 3. Expanded Lower Manhattan Hurricane Sandy 10,000-agent simulation
    print("\n=== Running Lower Manhattan 10,000-agent Hurricane Sandy (ABM + CoAct-Mem) ===")
    G, coords, shelters = build_osm_graph()
    node_list = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    coords_arr = np.array([coords[n] for n in node_list], dtype=np.float32)
    elev_dict = compute_coastal_elevation_proxy(node_list, coords)
    elev_arr = np.array([elev_dict[n] for n in node_list], dtype=np.float32)

    def _build_hop_table(targets):
        dmap = nx.multi_source_dijkstra_path_length(G, targets, weight="length")
        dist = np.full(len(node_list), 1e6, dtype=np.float32)
        nhop = np.arange(len(node_list), dtype=np.int64)
        for u in node_list:
            ui = node_to_idx[u]
            du = dmap.get(u, 1e6)
            dist[ui] = du
            if du == 0:
                continue
            best_n, best_d = ui, du
            for v in G.neighbors(u):
                dv = dmap.get(v, 1e6)
                if dv < best_d:
                    best_d = dv
                    best_n = node_to_idx[v]
            nhop[ui] = best_n
        return dist, nhop

    dist_west, nh_west = _build_hop_table([shelters[0][0], shelters[1][0]])
    dist_east, nh_east = _build_hop_table([shelters[2][0], shelters[3][0]])

    sandy_out = {"n_agents": 10000, "dt_20min_36steps": {}, "dt_10min_72steps": {}}
    strats = [
        ("shortest_path", None, False),
        ("hazard_aware_abm", None, False),
        ("congestion_aware_abm", None, False),
        ("sft_only", sft_m, False),
        ("coact_stage1", s1_m, False),
        ("coact_full", full_m, False),
        ("coact_mem", mem_models[0], True),
    ]

    surge36, _ = load_noaa_sandy_curve(n_steps=36)
    print("  --- Primary: dt = 20 min (36 steps, 22 hops/step) ---")
    for name, mdl, is_m in strats:
        r = run_sandy_10k_strategy(
            name, mdl, is_m, coords_arr, elev_arr, dist_west, dist_east, nh_west, nh_east,
            surge36, hops_per_step=22, n_agents=10000, seed=2012, device=device,
        )
        sandy_out["dt_20min_36steps"][name] = r
        print(
            f"    [{name:21s}] {r['wall_time_s']:5.2f}s (pol={r['policy_time_s']:.2f}s) | "
            f"evac={r['evac_rate_final']*100:5.1f}% | vuln={r['vuln_evac_rate']*100:5.1f}% | "
            f"flood={r['total_flood_person_m']:6.1f} p·m | peak={r['peak_corridor_load']:.2f}"
        )

    surge72, _ = load_noaa_sandy_curve(n_steps=72)
    print("  --- Sensitivity: dt = 10 min (72 steps, 11 hops/step) ---")
    for name, mdl, is_m in [s for s in strats if s[0] != "coact_stage1"]:
        r = run_sandy_10k_strategy(
            name, mdl, is_m, coords_arr, elev_arr, dist_west, dist_east, nh_west, nh_east,
            surge72, hops_per_step=11, n_agents=10000, seed=2012, device=device,
        )
        sandy_out["dt_10min_72steps"][name] = r
        print(
            f"    [{name:21s}] {r['wall_time_s']:5.2f}s | "
            f"evac={r['evac_rate_final']*100:5.1f}% | vuln={r['vuln_evac_rate']*100:5.1f}% | "
            f"flood={r['total_flood_person_m']:6.1f} p·m | peak={r['peak_corridor_load']:.2f}"
        )

    out_sandy = RES_DIR / "sandy_gis_10k_abm_mem.json"
    with open(out_sandy, "w", encoding="utf-8") as f:
        json.dump(sandy_out, f, indent=2)
    print(f"Saved -> {out_sandy}")


if __name__ == "__main__":
    main()

"""NC Final Credibility Suite on Real Lower Manhattan 10,000-Agent Hurricane Sandy GIS:
1. Fair Stochastic ABM + Heterogeneous Utility ABM (random utility softmax routing)
   to eliminate deterministic corridor-lockup bias!
2. Dynamic Spatial Neighbor Search on the road graph (grid-hash sorted local peers, K=4)
   comparing CoAct-Mem (Fixed) vs CoAct-Mem (Dynamic Spatial)
3. Exact same-weight 10k Memory Interventions:
   - CoAct-Mem (Intact)
   - CoAct-Mem (Reset h=0 every step)
   - CoAct-Mem (Shuffled h across agents every step)
   - CoAct-Mem (Periodic reset every 6 steps)
4. 5 independent simulation seeds (2012..2016) -> mean ± s.d. for every row!
5. Exports node-level flood heatmaps for Heterogeneous Utility ABM, SFT-Only, CoAct-Mem (Dynamic).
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

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import NUM_ACTIONS
from src.envs.unified_envs import _bin5
from src.models.coact_mem import CoActMem
from src.exp.run_sandy_gis_10k import (
    build_osm_graph,
    compute_coastal_elevation_proxy,
    load_noaa_sandy_curve,
    load_model_ckpt,
)

PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"


def quick_train_coact_mem(device: torch.device, seed: int = 11, epochs: int = 12) -> CoActMem:
    """Train one clean CoAct-Mem model (same recipe as 5-seed suite)."""
    from src.exp.run_nc_p0_p1_suite import build_dataset, train_coact_mem_one_seed
    train_ds = build_dataset(PROC_DIR / "corpus_train.npz")
    val_ds = build_dataset(PROC_DIR / "corpus_val.npz")
    return train_coact_mem_one_seed(train_ds, val_ds, seed=seed, device=device, epochs=epochs)


def compute_spatial_peer_idx(pos: np.ndarray, coords_arr: np.ndarray, n_agents: int, k: int = 4) -> np.ndarray:
    """O(N log N) spatial sorting by quantized (lat, lon) grid cell to find genuine nearby agents."""
    lat = coords_arr[pos, 0]
    lon = coords_arr[pos, 1]
    # Morton-like coarse row-major cell key (~150m grid)
    gx = np.floor((lat - 40.700) / 0.0014).astype(np.int64)
    gy = np.floor((lon - (-74.020)) / 0.0018).astype(np.int64)
    key = gx * 1000 + gy
    order = np.argsort(key, kind="mergesort")
    # Neighbor indices in spatially sorted order
    offs = np.array([-2, -1, 1, 2], dtype=np.int64)
    pos_in_ord = np.arange(n_agents, dtype=np.int64)[:, None] + offs[None, :]
    pos_in_ord = np.clip(pos_in_ord, 0, n_agents - 1)
    peer_sorted = order[pos_in_ord]
    pidx = np.empty((n_agents, k), dtype=np.int64)
    pidx[order] = peer_sorted
    return pidx


@torch.no_grad()
def run_one_sandy(
    mode: str,
    model: Optional[torch.nn.Module],
    is_mem: bool,
    neighbor_mode: str,   # 'fixed' | 'dynamic'
    mem_mode: str,        # 'intact' | 'reset' | 'shuffle' | 'periodic'
    coords_arr: np.ndarray,
    elev_arr: np.ndarray,
    dist_west: np.ndarray,
    dist_east: np.ndarray,
    nh_west: np.ndarray,
    nh_east: np.ndarray,
    surge_curve: np.ndarray,
    seed: int = 2012,
    n_agents: int = 10000,
    save_heat: bool = False,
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

    # Heterogeneous random utility weights for Hetero Utility ABM
    alpha = rng.uniform(0.5, 2.2, size=n_agents).astype(np.float32)  # distance weight
    beta  = rng.uniform(0.8, 3.0, size=n_agents).astype(np.float32)  # congestion weight
    gamma = rng.uniform(0.8, 3.2, size=n_agents).astype(np.float32)  # flood risk weight

    evacuated = np.zeros(n_agents, dtype=bool)
    exposed_steps = np.zeros(n_agents, dtype=np.float32)
    node_flood_exposure = np.zeros(n_nodes, dtype=np.float32) if save_heat else None

    init_d = np.minimum(dist_west[pos], dist_east[pos]) + 1.0
    evac_timeline, crowd_peak_timeline = [], []
    last_load_w, last_load_e, last_coop = 0.25, 0.25, 0.30
    mem_state = model.init_memory(1, n_agents, device) if (is_mem and model is not None) else None

    t0 = time.perf_counter()
    chunk = 512

    for t in range(n_steps):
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
        if save_heat:
            node_flood_exposure += occ * is_flooded

        west_corridor = (coords_arr[:, 1] < -74.000) & (elev_arr < 4.5)
        east_corridor = (coords_arr[:, 1] >= -74.000) & (elev_arr < 4.5)
        haz_a = float(np.clip(np.mean(flood_depth[west_corridor]) / 1.4, 0.0, 1.0))
        haz_b = float(np.clip(np.mean(flood_depth[east_corridor]) / 1.4 * 1.18, 0.0, 1.0))
        urgency = float(np.clip((surge_m - 1.3) / 3.0, 0.0, 1.0))

        # Decision step
        if mode == "stochastic_abm":
            dw = dist_west[pos] / 2500.0
            de = dist_east[pos] / 2500.0
            uw = -1.2 * dw - 1.4 * last_load_w - 1.6 * haz_a
            ue = -1.2 * de - 1.4 * last_load_e - 1.6 * haz_b
            us = np.full(n_agents, -0.9 - 0.5 * (1.0 - urgency), dtype=np.float32)
            uc = np.full(n_agents, -0.6 - 0.8 * (1.0 - urgency), dtype=np.float32)
            U = np.stack([uw, ue, us, uc], axis=1) / 0.85  # calibrated softmax temp tau=0.85
            U -= U.max(axis=1, keepdims=True)
            P = np.exp(U)
            P /= P.sum(axis=1, keepdims=True)
            cdf = np.cumsum(P, axis=1)
            acts = np.clip((rng.random((n_agents, 1)) > cdf).sum(axis=1), 0, 3)
        elif mode == "hetero_utility_abm":
            dw = dist_west[pos] / 2500.0
            de = dist_east[pos] / 2500.0
            uw = -alpha * dw - beta * last_load_w - gamma * haz_a
            ue = -alpha * de - beta * last_load_e - gamma * haz_b
            us = -1.0 * (roles != 0) - 0.4 * urgency
            uc = -0.5 * (roles == 2) - 1.3 * (roles != 2)
            U = np.stack([uw, ue, us, uc], axis=1) / 0.70
            U -= U.max(axis=1, keepdims=True)
            P = np.exp(U)
            P /= P.sum(axis=1, keepdims=True)
            cdf = np.cumsum(P, axis=1)
            acts = np.clip((rng.random((n_agents, 1)) > cdf).sum(axis=1), 0, 3)
        else:
            # Memory intervention BEFORE step t
            if is_mem and mem_state is not None:
                if mem_mode == "reset":
                    mem_state.zero_()
                elif mem_mode == "periodic" and (t > 0 and t % 6 == 0):
                    mem_state.zero_()
                elif mem_mode == "shuffle" and t > 0:
                    perm = torch.from_numpy(rng.permutation(n_agents)).to(device)
                    mem_state = mem_state[:, perm, :]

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

            # Dynamic spatial neighbor ordering vs fixed chunk index
            if neighbor_mode == "dynamic":
                # Re-order agents spatially by quantized OSM (lat, lon) cell so chunk attention sees REAL spatial neighbors!
                lat = coords_arr[pos, 0]
                lon = coords_arr[pos, 1]
                cell = np.floor((lat - 40.700) / 0.0014).astype(np.int64) * 1000 + np.floor((lon - (-74.020)) / 0.0018).astype(np.int64)
                ord_idx = np.argsort(cell, kind="mergesort")
                tok_o = tokens[ord_idx]
                cont_o = cont[ord_idx]
                mem_o = mem_state[:, torch.from_numpy(ord_idx).to(device), :] if (is_mem and mem_state is not None) else None
                probs_o = np.zeros((n_agents, NUM_ACTIONS), dtype=np.float32)
                for s in range(0, n_agents, chunk):
                    e = min(n_agents, s + chunk)
                    sz = e - s
                    tok_t = torch.from_numpy(tok_o[s:e]).unsqueeze(0).to(device)
                    cont_t = torch.from_numpy(cont_o[s:e]).unsqueeze(0).to(device)
                    am_t = torch.ones((1, sz), dtype=torch.bool, device=device)
                    act_m_t = torch.ones((1, sz, NUM_ACTIONS), dtype=torch.bool, device=device)
                    pidx_t = torch.arange(sz, device=device).unsqueeze(0).unsqueeze(-1).expand(1, sz, 4)
                    pidx_t = (pidx_t + torch.tensor([-2, -1, 1, 2], device=device)) % sz
                    if is_mem:
                        out_m = model(tok_t, cont_t, am_t, pidx_t, action_mask=act_m_t, mem=mem_o[:, s:e, :])
                        mem_o[:, s:e, :] = out_m["mem"]
                        logits = out_m["action_logits"]
                    else:
                        logits = model(tok_t, cont_t, am_t, pidx_t, action_mask=act_m_t)["action_logits"]
                    probs_o[s:e] = F.softmax(logits, dim=-1)[0].cpu().numpy()
                probs = np.empty_like(probs_o)
                probs[ord_idx] = probs_o
                if is_mem and mem_state is not None:
                    inv = np.argsort(ord_idx)
                    mem_state = mem_o[:, torch.from_numpy(inv).to(device), :]
            else:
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

        # Shared environment & congestion physics
        go_w = (acts == 0) & active
        go_e = (acts == 1) & active
        sh_a = (acts == 2) & active
        coop_a = np.isin(acts, [3, 4, 5]) & active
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
        for _ in range(22):
            cur_act = do_move & (~evacuated)
            idx_w = np.where(cur_act & (go_w | (coop_a & (dist_west[pos] <= dist_east[pos]))))[0]
            idx_e = np.where(cur_act & (go_e | (coop_a & (dist_west[pos] > dist_east[pos]))))[0]
            if len(idx_w) > 0:
                pos[idx_w] = nh_west[pos[idx_w]]
            if len(idx_e) > 0:
                pos[idx_e] = nh_east[pos[idx_e]]
            evacuated |= (dist_west[pos] == 0) | (dist_east[pos] == 0)

        in_flood = active & is_flooded[pos] & (~sh_a)
        exposed_steps[in_flood] += flood_depth[pos[in_flood]]
        evac_timeline.append(float(evacuated.mean()))
        crowd_peak_timeline.append(float(max(load_w, load_e)))

    wall_s = time.perf_counter() - t0
    vuln_m = roles == 0
    res = {
        "wall_time_s": float(wall_s),
        "evac_rate": float(evacuated.mean()),
        "vuln_evac_rate": float(evacuated[vuln_m].mean()),
        "flood_person_m": float(exposed_steps.sum()),
        "peak_load": float(max(crowd_peak_timeline)),
        "evac_timeline": evac_timeline,
    }
    if save_heat:
        res["node_flood_exposure"] = node_flood_exposure.tolist()
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running NC Final Credibility Suite on {device} ===")

    G, coords, shelters = build_osm_graph()
    node_list = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    coords_arr = np.array([coords[n] for n in node_list], dtype=np.float32)
    elev_dict = compute_coastal_elevation_proxy(node_list, coords)
    elev_arr = np.array([elev_dict[n] for n in node_list], dtype=np.float32)

    def _build_hop(targets):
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

    dist_west, nh_west = _build_hop([shelters[0][0], shelters[1][0]])
    dist_east, nh_east = _build_hop([shelters[2][0], shelters[3][0]])
    surge36, _ = load_noaa_sandy_curve(n_steps=36)

    sft_m = load_model_ckpt("sft_transformer", device)
    full_m = load_model_ckpt("coact_full", device)
    print("Training 1 CoAct-Mem checkpoint (seed=11)...")
    mem_m = quick_train_coact_mem(device=device, seed=11, epochs=12)

    configs = [
        ("stochastic_abm",          "stochastic_abm",     None,   False, "fixed",   "intact"),
        ("hetero_utility_abm",      "hetero_utility_abm", None,   False, "fixed",   "intact"),
        ("sft_only",                "neural",             sft_m,  False, "fixed",   "intact"),
        ("coact_full",              "neural",             full_m, False, "fixed",   "intact"),
        ("coact_mem_fixed",         "neural",             mem_m,  True,  "fixed",   "intact"),
        ("coact_mem_dynamic",       "neural",             mem_m,  True,  "dynamic", "intact"),
        ("coact_mem_reset",         "neural",             mem_m,  True,  "dynamic", "reset"),
        ("coact_mem_shuffle",       "neural",             mem_m,  True,  "dynamic", "shuffle"),
        ("coact_mem_periodic",      "neural",             mem_m,  True,  "dynamic", "periodic"),
    ]
    seeds = [2012, 2013, 2014, 2015, 2016]
    summary = {}
    heatmaps = {}

    for label, mode, mdl, is_m, nmode, mmode in configs:
        runs = []
        for si, sd in enumerate(seeds):
            do_heat = (si == 0) and (label in ("hetero_utility_abm", "sft_only", "coact_mem_dynamic"))
            r = run_one_sandy(
                mode, mdl, is_m, nmode, mmode, coords_arr, elev_arr,
                dist_west, dist_east, nh_west, nh_east, surge36,
                seed=sd, n_agents=10000, save_heat=do_heat, device=device,
            )
            if do_heat:
                heatmaps[label] = r.pop("node_flood_exposure")
            runs.append(r)

        def _ms(k):
            arr = np.array([x[k] for x in runs], dtype=float)
            return float(arr.mean()), float(arr.std())

        em, es = _ms("evac_rate")
        vm, vs = _ms("vuln_evac_rate")
        fm, fs = _ms("flood_person_m")
        pm, ps = _ms("peak_load")
        tm, ts = _ms("wall_time_s")
        tl_mean = np.mean([x["evac_timeline"] for x in runs], axis=0).tolist()

        summary[label] = {
            "evac_mean": em, "evac_sd": es,
            "vuln_mean": vm, "vuln_sd": vs,
            "flood_mean": fm, "flood_sd": fs,
            "peak_mean": pm, "peak_sd": ps,
            "time_mean": tm, "time_sd": ts,
            "evac_timeline_mean": tl_mean,
        }
        print(
            f"[{label:20s}] evac={em*100:5.2f}±{es*100:.2f}% | vuln={vm*100:5.2f}±{vs*100:.2f}% | "
            f"flood={fm:7.1f}±{fs:5.1f} p·m | peak={pm:.2f} | t={tm:.2f}s"
        )

    out_sum = RES_DIR / "sandy_credibility_5seed.json"
    with open(out_sum, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "summary": summary}, f, indent=2)
    out_ht = RES_DIR / "sandy_heatmaps_final.json"
    with open(out_ht, "w", encoding="utf-8") as f:
        json.dump(heatmaps, f)
    print(f"Saved -> {out_sum} & {out_ht}")


if __name__ == "__main__":
    main()

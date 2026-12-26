"""10,000-Agent Hurricane Sandy (29 Oct 2012) Lower Manhattan Real-GIS Evacuation Simulation.

Data sources (100% real, open, downloaded into data/gis/):
  1. OpenStreetMap street network (17,642 nodes, 2,538 street ways)
  2. OpenStreetMap named inland shelters/schools (49 real facilities)
  3. NOAA CO-OPS Station 8518750 (The Battery, NY) observed hourly surge (peak 4.263 m MLLW)

Evaluates SFT-Only vs CoAct Full at N = 10,000 agents on AMD Radeon 8060S GPU.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import NUM_ACTIONS
from src.envs.unified_envs import _bin5
from src.models import build_model

GIS_DIR = ROOT / "data" / "gis"
RES_DIR = ROOT / "results"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def build_osm_graph() -> Tuple[nx.Graph, Dict[int, Tuple[float, float]], List[Tuple[int, str]]]:
    osm = json.load(open(GIS_DIR / "lower_manhattan_osm.json"))
    coords: Dict[int, Tuple[float, float]] = {}
    for el in osm["elements"]:
        if el["type"] == "node":
            coords[el["id"]] = (float(el["lat"]), float(el["lon"]))

    G = nx.Graph()
    for el in osm["elements"]:
        if el["type"] == "way" and "nodes" in el:
            nds = el["nodes"]
            for u, v in zip(nds[:-1], nds[1:]):
                if u in coords and v in coords:
                    w = haversine_m(coords[u][0], coords[u][1], coords[v][0], coords[v][1])
                    G.add_edge(u, v, length=w)

    largest_cc = max(nx.connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()
    node_list = list(G.nodes())

    # Map real OSM named inland facilities (lat > 40.7155) to 2 West-side & 2 East-side shelter nodes
    fac = json.load(open(GIS_DIR / "lower_manhattan_facilities.json"))["elements"]
    west_cands, east_cands = [], []
    for f in fac:
        lat, lon = float(f["lat"]), float(f["lon"])
        name = f.get("tags", {}).get("name", "")
        if not name or lat < 40.7155:
            continue
        nearest = min(node_list, key=lambda n: (coords[n][0] - lat) ** 2 + (coords[n][1] - lon) ** 2)
        if lon < -73.998:
            west_cands.append((nearest, name, lat))
        else:
            east_cands.append((nearest, name, lat))
    west_cands.sort(key=lambda x: -x[2])
    east_cands.sort(key=lambda x: -x[2])
    # Deduplicate by node id
    shelters: List[Tuple[int, str]] = []
    seen = set()
    for grp in (west_cands, east_cands):
        cnt = 0
        for nid, nm, _ in grp:
            if nid not in seen and cnt < 2:
                shelters.append((nid, nm))
                seen.add(nid)
                cnt += 1
    return G, coords, shelters


def compute_coastal_elevation_proxy(nodes: List[int], coords: Dict[int, Tuple[float, float]]) -> Dict[int, float]:
    """Simple physical elevation/surge susceptibility proxy anchored to Lower Manhattan shoreline.
    Battery Park (south tip), Hudson west edge, and East River SE waterfront sit lowest (~1.8–2.5 m),
    while inland Chinatown / Civic Center sits higher (~4.5–5.5 m).
    """
    elev = {}
    for n in nodes:
        lat, lon = coords[n]
        # Normalized distance from Battery Park south tip and river edges
        d_south = max(0.0, (lat - 40.7015) / 0.0195)
        d_west = max(0.0, (lon - (-74.0175)) / 0.014)
        d_east = max(0.0, ((-73.9775) - lon) / 0.018)
        d_coast = min(d_south, d_west, d_east)
        # Coastal proxy height in meters MLLW (ranges ~1.8 m at waterfront to ~5.6 m inland ridge)
        elev[n] = 1.85 + 3.75 * float(np.clip(d_coast * 1.45 + 0.38 * d_south, 0.0, 1.0))
    return elev


def load_noaa_sandy_curve(n_steps: int = 36) -> Tuple[np.ndarray, List[str]]:
    """Interpolate real NOAA Battery Park (8518750) Sandy surge from 14:00 Oct 29 to 02:00 Oct 30."""
    raw = json.load(open(GIS_DIR / "noaa_sandy_battery_8518750.json"))["data"]
    # Indices 14..26 cover 2012-10-29 14:00 to 2012-10-30 02:00 (peaks 4.263 m at 21:00!)
    sub = [d for d in raw if ("2012-10-29 14:00" <= d["t"] <= "2012-10-30 02:00")]
    vals = np.array([float(d["v"]) for d in sub], dtype=np.float32)
    t_old = np.linspace(0, 1, len(vals))
    t_new = np.linspace(0, 1, n_steps)
    interp_v = np.interp(t_new, t_old, vals).astype(np.float32)
    times = [d["t"] for d in sub]
    return interp_v, times


def load_model_ckpt(name: str, device: torch.device):
    ck = torch.load(ROOT / "checkpoints" / f"{name}.pt", map_location=device, weights_only=True)
    m = build_model(ck["model_name"], d_model=ck["d_model"], n_layers=ck["n_layers"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


@torch.no_grad()
def run_10k_simulation(
    model_name: str,
    model: torch.nn.Module,
    G: nx.Graph,
    node_list: List[int],
    node_to_idx: Dict[int, int],
    coords_arr: np.ndarray,
    elev_arr: np.ndarray,
    dist_west: np.ndarray,
    dist_east: np.ndarray,
    next_hop_west: np.ndarray,
    next_hop_east: np.ndarray,
    surge_curve: np.ndarray,
    n_agents: int = 10000,
    seed: int = 2012,
    device: torch.device = torch.device("cuda"),
) -> Dict:
    rng = np.random.default_rng(seed)
    n_nodes = len(node_list)
    n_steps = len(surge_curve)

    # Spawn agents concentrated in coastal/lower-lying Manhattan nodes (elev < 4.2 m)
    spawn_pool = np.where(elev_arr < 4.2)[0]
    pos = rng.choice(spawn_pool, size=n_agents, replace=True).astype(np.int64)
    roles = rng.choice([0, 1, 2, 3], size=n_agents, p=[0.28, 0.34, 0.24, 0.14])
    disps = rng.choice([0, 1, 2], size=n_agents, p=[0.45, 0.35, 0.20])
    speed_prob = np.where(roles == 0, 0.62, np.where(roles == 2, 1.0, 0.85)).astype(np.float32)

    evacuated = np.zeros(n_agents, dtype=bool)
    exposed_steps = np.zeros(n_agents, dtype=np.float32)
    node_visit_heat = np.zeros(n_nodes, dtype=np.float32)
    node_flood_exposure = np.zeros(n_nodes, dtype=np.float32)

    init_d = np.minimum(dist_west[pos], dist_east[pos]) + 1.0
    evac_timeline, exposed_timeline, crowd_peak_timeline = [], [], []
    last_load_w, last_load_e = 0.25, 0.25
    last_coop = 0.30
    t0 = time.perf_counter()

    chunk = 512
    for t in range(n_steps):
        surge_m = float(surge_curve[t])
        active = ~evacuated
        n_act = int(active.sum())
        if n_act == 0:
            evac_timeline.append(1.0)
            exposed_timeline.append(0.0)
            crowd_peak_timeline.append(0.0)
            continue

        # Node occupancy & flood depth
        occ = np.bincount(pos[active], minlength=n_nodes).astype(np.float32)
        node_visit_heat += occ
        flood_depth = np.maximum(0.0, surge_m - elev_arr)
        is_flooded = flood_depth > 0.15
        node_flood_exposure += occ * is_flooded

        # Real-GIS macro hazard for West (A) vs East (B) corridors from current NOAA surge
        west_corridor = (coords_arr[:, 1] < -74.000) & (elev_arr < 4.5)
        east_corridor = (coords_arr[:, 1] >= -74.000) & (elev_arr < 4.5)
        haz_a = float(np.clip(np.mean(flood_depth[west_corridor]) / 1.4, 0.0, 1.0))
        haz_b = float(np.clip(np.mean(flood_depth[east_corridor]) / 1.4, 0.0, 1.0))
        # East River Lower East Side historically hit slightly harder during Sandy peak!
        haz_b = float(np.clip(haz_b * 1.18, 0.0, 1.0))
        urgency = float(np.clip((surge_m - 1.3) / 3.0, 0.0, 1.0))
        active_frac = n_act / float(n_agents)

        prog = np.clip(1.0 - np.minimum(dist_west[pos], dist_east[pos]) / init_d, 0.0, 1.0)
        tokens = np.zeros((n_agents, 12), dtype=np.int64)
        tokens[:, 0] = 0  # EvacCoop domain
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
        cont[:, 7] = active_frac

        # Chunked batched GPU forward pass over all 10,000 agents!
        probs = np.zeros((n_agents, NUM_ACTIONS), dtype=np.float32)
        for s in range(0, n_agents, chunk):
            e = min(n_agents, s + chunk)
            sz = e - s
            tok_t = torch.from_numpy(tokens[s:e]).unsqueeze(0).to(device)
            cont_t = torch.from_numpy(cont[s:e]).unsqueeze(0).to(device)
            am_t = torch.ones((1, sz), dtype=torch.bool, device=device)
            act_m_t = torch.ones((1, sz, NUM_ACTIONS), dtype=torch.bool, device=device)
            # Local spatial index pairing within chunk
            pidx_t = torch.arange(sz, device=device).unsqueeze(0).unsqueeze(-1).expand(1, sz, 4)
            pidx_t = (pidx_t + torch.tensor([1, 2, 3, 4], device=device)) % sz
            logits = model(tok_t, cont_t, am_t, pidx_t, action_mask=act_m_t)["action_logits"]
            probs[s:e] = F.softmax(logits, dim=-1)[0].cpu().numpy()

        # Vectorized sampling
        cdf = np.cumsum(probs, axis=1)
        u = rng.random((n_agents, 1))
        acts = np.clip((u > cdf).sum(axis=1), 0, NUM_ACTIONS - 1)

        # Corridor load & congestion slowdown on real street graph
        go_w = (acts == 0) & active
        go_e = (acts == 1) & active
        coop_a = np.isin(acts, [3, 4, 5]) & active
        last_coop = float(coop_a.sum() / max(1, n_act))
        load_w = float(go_w.sum() / max(1.0, 0.36 * n_act))
        load_e = float(go_e.sum() / max(1.0, 0.36 * n_act))
        last_load_w, last_load_e = min(1.5, load_w), min(1.5, load_e)

        # Step agents along REAL shortest-path street hops toward inland shelters
        slow_w = 1.0 / (1.0 + 1.4 * max(0.0, load_w - 0.72) ** 2)
        slow_e = 1.0 / (1.0 + 1.4 * max(0.0, load_e - 0.72) ** 2)
        flood_slow = np.where(is_flooded[pos], 0.42, 1.0)
        yield_boost = np.where((roles == 0) & (last_coop > 0.15), 1.25, 1.0)

        move_prob = np.zeros(n_agents, dtype=np.float32)
        move_prob[go_w] = speed_prob[go_w] * slow_w * flood_slow[go_w] * yield_boost[go_w]
        move_prob[go_e] = speed_prob[go_e] * slow_e * flood_slow[go_e] * yield_boost[go_e]
        # Cooperative actions (yield/assist/warn) advance slowly toward nearest safer shelter
        move_prob[coop_a] = 0.55 * speed_prob[coop_a] * flood_slow[coop_a]
        # Shelter-in-place moves minimally
        sh_a = (acts == 2) & active
        move_prob[sh_a] = 0.15

        do_move = (rng.random(n_agents) < np.clip(move_prob, 0.0, 1.0)) & active
        # Realistic 20-min urban walking speed across ~20m OSM segments (~22 hops max when dry & clear)
        for _ in range(22):
            cur_act = do_move & (~evacuated)
            idx_w = np.where(cur_act & (go_w | (coop_a & (dist_west[pos] <= dist_east[pos]))))[0]
            idx_e = np.where(cur_act & (go_e | (coop_a & (dist_west[pos] > dist_east[pos]))))[0]
            if len(idx_w) > 0:
                pos[idx_w] = next_hop_west[pos[idx_w]]
            if len(idx_e) > 0:
                pos[idx_e] = next_hop_east[pos[idx_e]]
            evacuated |= (dist_west[pos] == 0) | (dist_east[pos] == 0)

        # Accumulate real flood exposure for agents still standing in flooded streets
        in_flood = active & is_flooded[pos] & (~sh_a)
        exposed_steps[in_flood] += flood_depth[pos[in_flood]]

        evac_timeline.append(float(evacuated.mean()))
        exposed_timeline.append(float(in_flood.sum() / float(n_agents)))
        crowd_peak_timeline.append(float(max(load_w, load_e)))

    wall_s = time.perf_counter() - t0
    vuln_m = roles == 0
    return {
        "model": model_name,
        "wall_time_s": float(wall_s),
        "evac_rate_final": float(evacuated.mean()),
        "vuln_evac_rate": float(evacuated[vuln_m].mean()),
        "mean_flood_exposure": float(exposed_steps.mean()),
        "total_flood_person_m": float(exposed_steps.sum()),
        "peak_corridor_load": float(max(crowd_peak_timeline)),
        "evac_timeline": evac_timeline,
        "exposed_timeline": exposed_timeline,
        "crowd_peak_timeline": crowd_peak_timeline,
        "node_visit_heat": node_visit_heat.tolist(),
        "node_flood_exposure": node_flood_exposure.tolist(),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Building real Lower Manhattan OSM graph...")
    G, coords, shelters = build_osm_graph()
    node_list = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    n_nodes = len(node_list)
    coords_arr = np.array([coords[n] for n in node_list], dtype=np.float32)
    elev_dict = compute_coastal_elevation_proxy(node_list, coords)
    elev_arr = np.array([elev_dict[n] for n in node_list], dtype=np.float32)

    west_s = [shelters[0][0], shelters[1][0]]
    east_s = [shelters[2][0], shelters[3][0]]
    print(f"Graph: {n_nodes} nodes, {G.number_of_edges()} edges | Shelters: {[s[1] for s in shelters]}")

    # Precompute real shortest-path hop tables to West & East shelter sets
    def _build_hop_table(targets):
        dmap = nx.multi_source_dijkstra_path_length(G, targets, weight="length")
        dist = np.full(n_nodes, 1e6, dtype=np.float32)
        nhop = np.arange(n_nodes, dtype=np.int64)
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

    dist_west, nh_west = _build_hop_table(west_s)
    dist_east, nh_east = _build_hop_table(east_s)
    surge_curve, surge_times = load_noaa_sandy_curve(n_steps=36)
    print(f"NOAA Sandy surge curve: min={surge_curve.min():.2f} m, peak={surge_curve.max():.2f} m MLLW")

    results = {
        "event": "Hurricane Sandy Coastal Flood Evacuation (29-30 Oct 2012, Lower Manhattan)",
        "n_agents": 10000,
        "n_osm_nodes": n_nodes,
        "n_osm_edges": G.number_of_edges(),
        "shelters": [{"node_id": int(s[0]), "name": s[1], "lat": coords[s[0]][0], "lon": coords[s[0]][1]} for s in shelters],
        "surge_curve_m": surge_curve.tolist(),
        "surge_times_raw": surge_times,
        "node_lats": coords_arr[:, 0].tolist(),
        "node_lons": coords_arr[:, 1].tolist(),
        "node_elev_m": elev_arr.tolist(),
        "edges_idx": [[node_to_idx[u], node_to_idx[v]] for u, v in G.edges()],
        "models": {},
    }

    for ck_name in ("sft_transformer", "coact_stage1", "coact_full"):
        m = load_model_ckpt(ck_name, device)
        r = run_10k_simulation(
            ck_name, m, G, node_list, node_to_idx, coords_arr, elev_arr,
            dist_west, dist_east, nh_west, nh_east, surge_curve,
            n_agents=10000, seed=2012, device=device,
        )
        results["models"][ck_name] = r
        print(
            f"[Sandy 10k | {ck_name:15s}] {r['wall_time_s']:5.2f}s | evac={r['evac_rate_final']*100:5.1f}% | "
            f"vuln={r['vuln_evac_rate']*100:5.1f}% | flood_exp={r['total_flood_person_m']:7.1f} p·m | peak_load={r['peak_corridor_load']:.2f}"
        )

    out_path = RES_DIR / "sandy_gis_10k_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f)
    print(f"Saved complete 10,000-agent real GIS results -> {out_path}")


if __name__ == "__main__":
    main()

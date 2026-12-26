"""Phase 3 Scientific Rigor Suite for CoAct-SLM:
  A. 3-seed training replication (seeds=[101, 202, 303]) across 4 variants
  B. Live Google Gemma 3 (gemma3:12b) mixed-team verification + 20-ep EvacCoop smoothing
  C. Real Open Data External Validation using Building Data Genome Project 2 (BDG2)
     hourly electricity meter curves across 20 real building-days driving GridCoord zero-shot
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import DOMAIN_NAMES, make_env, selfish_baseline_probs, random_rule_action
from src.models import build_model
from src.exp.train_and_eval import load_npz, train_variant, eval_offline, eval_closed_loop
from src.exp.run_phase2_evals import query_gemma3_action


def run_3seed_replication(device: torch.device) -> Dict:
    proc = ROOT / "data" / "processed"
    train_all = load_npz(proc / "corpus_train.npz")
    val_all = load_npz(proc / "corpus_val.npz")
    seeds = [101, 202, 303]
    specs = [
        ("sft_transformer", "sft_transformer"),
        ("mf_only", "mf_only"),
        ("coact_stage1", "coact_slm"),
        ("coact_full", "coact_slm"),
    ]
    out: Dict = {"seeds": seeds, "variants": {}}
    for variant, mname in specs:
        runs = []
        for s in seeds:
            model, _ = train_variant(
                variant=variant,
                model_name=mname,
                train_data=train_all,
                val_data=val_all,
                device=device,
                epochs=14,
                seed=s,
            )
            off = eval_offline(model, val_all, device)
            cl = {d: eval_closed_loop(model, device, d, n_episodes=15, seed_base=6000 + s)["mean_return"] for d in DOMAIN_NAMES}
            hs = {d: eval_closed_loop(model, device, d, n_episodes=15, seed_base=6500 + s, partner_mode="half_selfish")["mean_return"] for d in DOMAIN_NAMES}
            runs.append({"seed": s, "offline": off, "closed_loop": cl, "half_selfish": hs})
        summary = {
            "val_ce_mean": float(np.mean([r["offline"]["val_ce"] for r in runs])),
            "val_ce_sd": float(np.std([r["offline"]["val_ce"] for r in runs])),
            "cf_cos_mean": float(np.mean([r["offline"]["cf_delta_cos"] for r in runs])),
            "cf_cos_sd": float(np.std([r["offline"]["cf_delta_cos"] for r in runs])),
            "cf_mse_mean": float(np.mean([r["offline"]["cf_delta_mse"] for r in runs])),
            "cf_mse_sd": float(np.std([r["offline"]["cf_delta_mse"] for r in runs])),
            "half_selfish_mean": {d: float(np.mean([r["half_selfish"][d] for r in runs])) for d in DOMAIN_NAMES},
            "half_selfish_sd": {d: float(np.std([r["half_selfish"][d] for r in runs])) for d in DOMAIN_NAMES},
            "closed_loop_mean": {d: float(np.mean([r["closed_loop"][d] for r in runs])) for d in DOMAIN_NAMES},
            "closed_loop_sd": {d: float(np.std([r["closed_loop"][d] for r in runs])) for d in DOMAIN_NAMES},
            "runs": runs,
        }
        out["variants"][variant] = summary
        print(
            f"[3-seed {variant:15s}] CE={summary['val_ce_mean']:.4f}±{summary['val_ce_sd']:.4f} | "
            f"CF_cos={summary['cf_cos_mean']:.3f}±{summary['cf_cos_sd']:.3f} | "
            f"HS_Commons={summary['half_selfish_mean']['CommonsShare']:.2f}±{summary['half_selfish_sd']['CommonsShare']:.2f}"
        )
    return out


@torch.no_grad()
def run_gemma12b_mixed_team(device: torch.device) -> Dict:
    ckpt_dir = ROOT / "checkpoints"
    models: Dict[str, nn.Module] = {}
    for name in ("sft_transformer", "coact_full"):
        ck = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=True)
        m = build_model(ck["model_name"], d_model=ck["d_model"], n_layers=ck["n_layers"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[name] = m

    out: Dict = {"llm_model": "gemma3:12b", "domains": {}, "evac_pure_coact_20ep": {}}

    # First smooth out Pure CoAct-SLM on EvacCoop (N=8, horizon=10, 20 paired seeds)
    evac_rets = []
    for ep in range(20):
        rng = np.random.default_rng(9200 + ep)
        env = make_env("EvacCoop", n_agents=8, horizon=10)
        obs = env.reset(seed=9200 + ep)
        ep_r = 0.0
        for _ in range(env.horizon):
            tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
            cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
            am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
            act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
            pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
            probs = F.softmax(models["coact_full"](tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].cpu().numpy()
            obs, r, _, done, _ = env.step(random_rule_action(obs, rng, probs))
            ep_r += r
            if done:
                break
        evac_rets.append(float(ep_r))
    out["evac_pure_coact_20ep"] = {
        "mean": float(np.mean(evac_rets)),
        "se": float(np.std(evac_rets) / np.sqrt(len(evac_rets))),
        "returns": evac_rets,
    }
    print(f"[EvacCoop N=8, 20-ep] Pure CoAct-SLM = {np.mean(evac_rets):.2f} ± {np.std(evac_rets)/np.sqrt(20):.2f} SE")

    # Live Google Gemma 3 (12B) mixed-team evaluation
    lat_12b: List[float] = []
    for dom in DOMAIN_NAMES:
        print(f"\n[Live gemma3:12b Mixed-Team] Domain: {dom}")
        out["domains"][dom] = {}
        for mode in ("pure_gemma12b", "mixed_sft", "mixed_coact", "pure_coact"):
            rets = []
            n_eps = 2 if mode != "pure_coact" else 10
            for ep in range(n_eps):
                rng = np.random.default_rng(9500 + ep)
                env = make_env(dom, n_agents=6, horizon=8)
                obs = env.reset(seed=9500 + ep)
                ep_r = 0.0
                for _ in range(env.horizon):
                    acts = np.zeros(env.n_agents, dtype=np.int64)
                    if mode in ("mixed_sft", "mixed_coact", "pure_coact"):
                        m = models["sft_transformer"] if mode == "mixed_sft" else models["coact_full"]
                        tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                        cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                        am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                        act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                        pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                        probs = F.softmax(m(tok, cont, am, pidx, action_mask=act_m)["action_logits"], dim=-1)[0].cpu().numpy()
                        m_acts = random_rule_action(obs, rng, probs)
                    for i in range(env.n_agents):
                        use_llm = (mode == "pure_gemma12b") or (mode in ("mixed_sft", "mixed_coact") and i % 2 == 0)
                        if use_llm:
                            a, ms = query_gemma3_action(dom, obs.cont[i], int(obs.tokens[i, 4]), obs.action_mask[i], model="gemma3:12b")
                            acts[i] = a
                            lat_12b.append(ms)
                        else:
                            acts[i] = m_acts[i]
                    obs, r, _, done, _ = env.step(acts)
                    ep_r += r
                    if done:
                        break
                rets.append(float(ep_r))
            out["domains"][dom][mode] = {"mean_return": float(np.mean(rets)), "returns": rets}
            print(f"  {mode:14s} | mean_return={np.mean(rets):6.2f}")
    out["gemma12b_per_agent_ms"] = float(np.mean(lat_12b)) if lat_12b else 0.0
    return out


@torch.no_grad()
def run_bdg2_external_validation(device: torch.device) -> Dict:
    """Zero-shot external validation driving GridCoord with REAL BDG2 metered electricity curves."""
    csv_path = ROOT / "data" / "raw" / "bdg2_electricity_slice.csv"
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    num_df = df.drop(columns=["timestamp"])
    good_cols = [c for c in num_df.columns if num_df[c].notna().mean() > 0.98 and num_df[c].std() > 1e-3]

    # Build 20 distinct real 24-hour building load curves (interpolated to 36 steps)
    rng = np.random.default_rng(2026)
    chosen_cols = list(rng.choice(good_cols, size=20, replace=False))
    curves: List[np.ndarray] = []
    curve_names: List[str] = []
    x_24 = np.linspace(0, 1, 24)
    x_36 = np.linspace(0, 1, 36)
    for col in chosen_cols:
        vals = num_df[col].interpolate().bfill().ffill().to_numpy(dtype=np.float32)
        day_start = int(rng.integers(0, max(1, (len(vals) // 24) - 1))) * 24
        seg = vals[day_start : day_start + 24]
        lo, hi = float(seg.min()), float(seg.max())
        norm = (seg - lo) / max(1e-4, hi - lo)
        # Scale to realistic district base-load range [0.24, 0.88]
        scaled = 0.24 + 0.64 * np.interp(x_36, x_24, norm)
        curves.append(scaled.astype(np.float32))
        curve_names.append(col)

    ckpt_dir = ROOT / "checkpoints"
    models: Dict[str, nn.Module] = {}
    for name in ("sft_transformer", "mf_only", "coact_stage1", "coact_full"):
        ck = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=True)
        m = build_model(ck["model_name"], d_model=ck["d_model"], n_layers=ck["n_layers"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[name] = m

    out: Dict = {
        "dataset": "Building Data Genome Project 2 (BDG2, Miller et al., Scientific Data 2020)",
        "n_real_buildings": len(chosen_cols),
        "sample_buildings": curve_names[:6],
        "methods": {},
        "example_curves": {"base_load": curves[0].tolist(), "building": curve_names[0], "total_loads": {}},
    }

    for label in ("selfish", "sft_transformer", "mf_only", "coact_stage1", "coact_full"):
        rets, peaks, ovs = [], [], []
        for idx, curve in enumerate(curves):
            rng_ep = np.random.default_rng(7700 + idx)
            env = make_env("GridCoord", n_agents=20, horizon=36)
            obs = env.reset(seed=7700 + idx, shock_mode="none")
            # Override exogenous base_load with real BDG2 metered curve
            env.base_load = float(curve[0])
            env.price = float(np.clip(0.20 + 0.85 * max(0.0, env.base_load - 0.25) - 0.30 * env.solar, 0.05, 1.0))
            obs = env._get_obs()
            ep_r = 0.0
            traj_load = []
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
                acts = random_rule_action(obs, rng_ep, probs)
                obs, r, _, done, info = env.step(acts)
                traj_load.append(float(env.last_load))
                ep_r += r
                if t + 1 < env.horizon:
                    env.base_load = float(curve[t + 1])
                    env.price = float(np.clip(0.20 + 0.85 * max(0.0, env.base_load - 0.25) - 0.30 * env.solar, 0.05, 1.0))
                    obs = env._get_obs()
                if done:
                    break
            rets.append(float(ep_r))
            peaks.append(float(info["peak_load"]))
            ovs.append(float(info["overload_rate"]))
            if idx == 0:
                out["example_curves"]["total_loads"][label] = traj_load

        out["methods"][label] = {
            "mean_return": float(np.mean(rets)),
            "std_return": float(np.std(rets)),
            "mean_peak_load": float(np.mean(peaks)),
            "mean_overload_rate": float(np.mean(ovs)),
        }
        print(f"[BDG2 Real-Data {label:15s}] ret={np.mean(rets):6.2f} | peak={np.mean(peaks):.3f} | overload={np.mean(ovs)*100:4.1f}%")
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_3s = run_3seed_replication(device)
    res_12b = run_gemma12b_mixed_team(device)
    res_bdg2 = run_bdg2_external_validation(device)

    out_path = ROOT / "results" / "coact_phase3_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"replication_3seed": res_3s, "gemma12b_mixed_team": res_12b, "bdg2_real_validation": res_bdg2}, f, indent=2)
    print(f"\nSaved Phase 3 results to {out_path}")


if __name__ == "__main__":
    main()

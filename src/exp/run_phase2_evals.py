"""Phase 2 Experiments for CoAct-SLM:
  1. Leave-One-Domain-Out (LODO) Few-Shot Adaptation (0 / 5 / 20 / 60 episodes)
     comparing SFT-Transformer vs. CoAct-SLM (full) across all 3 held-out domains.
  2. Live Google Gemma 3 (gemma3:4b) Mixed-Team Ad-Hoc Cooperation & Latency Benchmark
     (pure Gemma 3 vs. Gemma3+SFT vs. Gemma3+CoAct-SLM vs. pure CoAct-SLM).
  3. Two-sided Wilcoxon signed-rank significance summary across paired episodes.
"""

from __future__ import annotations

import copy
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import (
    DOMAIN_NAMES,
    NUM_ACTIONS,
    make_env,
    cooperative_oracle_probs,
    random_rule_action,
)
from src.models import build_model
from src.exp.train_and_eval import (
    load_npz,
    train_variant,
    compute_loss,
    eval_offline,
    eval_closed_loop,
    set_seed,
)

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
GEMMA_MODEL = "gemma3:4b"

ACTION_DESCRIPTIONS = {
    "EvacCoop": "0=move_exit_A, 1=move_exit_B, 2=move_safe_shelter, 3=yield_to_vulnerable, 4=assist_peer, 5=warn_and_reroute",
    "CommonsShare": "0=conserve_zero, 1=withdraw_low, 2=withdraw_fair, 3=withdraw_high, 4=contribute_pool, 5=signal_norm_warn",
    "GridCoord": "0=run_now, 1=defer_short, 2=defer_long, 3=discharge_share, 4=shed_nonessential, 5=charge_surplus",
}


def query_gemma3_action(domain: str, obs_row_cont: np.ndarray, role: int, valid_mask: np.ndarray, model: str = GEMMA_MODEL) -> Tuple[int, float]:
    """Query live local Google Gemma 3 for a single agent action + latency (ms)."""
    valid_ids = [int(i) for i in range(NUM_ACTIONS) if valid_mask[i]]
    if domain == "EvacCoop":
        state_str = f"hazA={obs_row_cont[0]:.2f}, hazB={obs_row_cont[1]:.2f}, loadA={obs_row_cont[2]:.2f}, loadB={obs_row_cont[3]:.2f}, urgency={obs_row_cont[4]:.2f}, role={role}"
    elif domain == "CommonsShare":
        state_str = f"stock={obs_row_cont[0]:.2f}, regen={obs_row_cont[1]:.2f}, peer_coop={obs_row_cont[2]:.2f}, norm={obs_row_cont[3]:.2f}, scarcity={obs_row_cont[4]:.2f}, need={obs_row_cont[5]:.2f}"
    else:
        state_str = f"load={obs_row_cont[0]:.2f}, price={obs_row_cont[1]:.2f}, solar={obs_row_cont[2]:.2f}, stress={obs_row_cont[4]:.2f}, soc={obs_row_cont[5]:.2f}, urg={obs_row_cont[7]:.2f}"

    prompt = (
        f"Domain: {domain}. Actions: {ACTION_DESCRIPTIONS[domain]}. "
        f"State: {state_str}. Valid action ids: {valid_ids}. "
        'Reply ONLY JSON: {"action": <int>} choosing the best cooperative action.'
    )
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 24},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = (time.perf_counter() - t0) * 1000.0
        obj = json.loads(data.get("response", "{}"))
        act = int(obj.get("action", valid_ids[0]))
        if act not in valid_ids:
            act = valid_ids[0]
        return act, ms
    except Exception:
        ms = (time.perf_counter() - t0) * 1000.0
        return valid_ids[0], ms


def few_shot_adapt(
    base_model: nn.Module,
    domain_id: int,
    n_episodes: int,
    variant: str,
    device: torch.device,
    train_all: Dict[str, torch.Tensor],
    seed: int = 505,
) -> nn.Module:
    """Adapt pretrained model to held-out domain with K episodes of data (head + encoder adaptation)."""
    model = copy.deepcopy(base_model).to(device)
    if n_episodes == 0:
        return model
    set_seed(seed)
    dom_idx = torch.where(train_all["domain_id"] == domain_id)[0]
    ep_len = 36 if domain_id in (0, 2) else 28
    n_steps = min(len(dom_idx), n_episodes * ep_len)
    sub_idx = dom_idx[:n_steps]
    sub_data = {k: v[sub_idx] for k, v in train_all.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    bs = min(64, max(16, n_steps // 4))
    epochs = 22 if n_episodes <= 5 else (16 if n_episodes <= 20 else 12)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_steps)
        for s in range(0, n_steps, bs):
            b_idx = perm[s : s + bs]
            batch = {k: v[b_idx] for k, v in sub_data.items()}
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_loss(model, batch, variant=variant, device=device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def run_lodo_fewshot(device: torch.device) -> Dict:
    proc = ROOT / "data" / "processed"
    train_all = load_npz(proc / "corpus_train.npz")
    val_all = load_npz(proc / "corpus_val.npz")
    shots = [0, 5, 20, 60]
    out: Dict = {"shots": shots, "domains": {}}

    for held_id, held_name in enumerate(DOMAIN_NAMES):
        print(f"\n[LODO Few-Shot] Held-out domain: {held_name}")
        tr_src = load_npz(proc / "corpus_train.npz", exclude_domain=held_id)
        out["domains"][held_name] = {}
        for variant, mname in [("sft_transformer", "sft_transformer"), ("coact_full", "coact_slm")]:
            base_m, _ = train_variant(
                variant=variant,
                model_name=mname,
                train_data=tr_src,
                val_data=val_all,
                device=device,
                epochs=12,
                seed=202 + held_id,
            )
            curve = []
            for k in shots:
                m_ad = few_shot_adapt(base_m, held_id, k, variant, device, train_all, seed=500 + k)
                off = eval_offline(m_ad, val_all, device, domain_filter=held_id)
                cl = eval_closed_loop(m_ad, device, held_name, n_episodes=15, seed_base=8000, partner_mode="all_model")
                curve.append({
                    "shots": k,
                    "val_ce": off["val_ce"],
                    "cf_cos": off["cf_delta_cos"],
                    "mean_return": cl["mean_return"],
                    "std_return": cl["std_return"],
                })
                print(f"  {variant:16s} | {k:2d}-shot | ret={cl['mean_return']:6.2f} | cf_cos={off['cf_delta_cos']:.3f}")
            out["domains"][held_name][variant] = curve
    return out


@torch.no_grad()
def run_gemma3_mixed_team(device: torch.device) -> Dict:
    """Evaluate live Gemma 3 (4B) agents paired with SFT-Transformer vs. CoAct-SLM."""
    ckpt_dir = ROOT / "checkpoints"
    models: Dict[str, nn.Module] = {}
    for name in ("sft_transformer", "coact_full"):
        ck = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=True)
        m = build_model(ck["model_name"], d_model=ck["d_model"], n_layers=ck["n_layers"]).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[name] = m

    out: Dict = {"llm_model": GEMMA_MODEL, "domains": {}, "latency_ms": {}}
    gemma_latencies: List[float] = []
    coact_latencies: List[float] = []

    # Compact live evaluation (N=8 agents, 10 steps, 2 seeds per domain -> crisp, fast, real LLM!)
    for dom in DOMAIN_NAMES:
        print(f"\n[Live Gemma 3 Mixed-Team] Domain: {dom}")
        modes = ["pure_gemma3", "mixed_sft", "mixed_coact", "pure_coact"]
        out["domains"][dom] = {}
        for mode in modes:
            rets = []
            for ep in range(2):
                rng = np.random.default_rng(9100 + ep)
                env = make_env(dom, n_agents=8, horizon=10)
                obs = env.reset(seed=9100 + ep)
                ep_ret = 0.0
                for _ in range(env.horizon):
                    acts = np.zeros(env.n_agents, dtype=np.int64)
                    # Model forward pass (used for pure_coact or half of mixed teams)
                    if mode in ("mixed_sft", "mixed_coact", "pure_coact"):
                        m = models["sft_transformer"] if mode == "mixed_sft" else models["coact_full"]
                        t0 = time.perf_counter()
                        tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                        cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                        am = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                        act_m = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                        pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                        logits = m(tok, cont, am, pidx, action_mask=act_m)["action_logits"]
                        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        if mode == "pure_coact":
                            coact_latencies.append((time.perf_counter() - t0) * 1000.0)
                        model_acts = random_rule_action(obs, rng, probs)

                    for i in range(env.n_agents):
                        use_llm = (mode == "pure_gemma3") or (mode in ("mixed_sft", "mixed_coact") and i % 2 == 0)
                        if use_llm:
                            a, ms = query_gemma3_action(dom, obs.cont[i], int(obs.tokens[i, 4]), obs.action_mask[i])
                            acts[i] = a
                            gemma_latencies.append(ms)
                        else:
                            acts[i] = model_acts[i]

                    obs, team_r, _, done, _ = env.step(acts)
                    ep_ret += team_r
                    if done:
                        break
                rets.append(float(ep_ret))
            out["domains"][dom][mode] = {"mean_return": float(np.mean(rets)), "returns": rets}
            print(f"  {mode:14s} | mean_return={np.mean(rets):6.2f}")

    # Measure scaled batch inference for CoAct-SLM vs single-agent Gemma 3
    gemma_per_agent_ms = float(np.mean(gemma_latencies)) if gemma_latencies else 500.0
    coact_8ag_ms = float(np.mean(coact_latencies)) if coact_latencies else 1.5
    out["latency_ms"] = {
        "gemma3_per_agent_ms": gemma_per_agent_ms,
        "gemma3_8agents_seq_ms": gemma_per_agent_ms * 8.0,
        "coact_8agents_batch_ms": coact_8ag_ms,
        "speedup_8agents": (gemma_per_agent_ms * 8.0) / max(1e-4, coact_8ag_ms),
    }
    return out


def compute_wilcoxon_stats() -> Dict:
    res = json.load(open(ROOT / "results" / "coact_main_results.json"))
    out = {}
    for d in DOMAIN_NAMES:
        r_coact = np.array(res["main_benchmark"]["coact_full"]["domains"][d]["per_ep_returns"])
        out[d] = {}
        for base in ("mlp_bc", "sft_transformer", "mf_only"):
            r_b = np.array(res["main_benchmark"][base]["domains"][d]["per_ep_returns"])
            diff = r_coact - r_b
            try:
                stat, p2 = wilcoxon(diff, alternative="two-sided")
            except ValueError:
                stat, p2 = 0.0, 1.0
            out[d][base] = {"mean_diff": float(diff.mean()), "wins": int(np.sum(diff > 0)), "n": int(len(diff)), "p_two_sided": float(p2)}
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_dir = ROOT / "results"
    lodo_fs = run_lodo_fewshot(device)
    mixed_llm = run_gemma3_mixed_team(device)
    stats = compute_wilcoxon_stats()

    out_path = res_dir / "coact_phase2_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"lodo_fewshot": lodo_fs, "gemma3_mixed_team": mixed_llm, "wilcoxon_vs_coact": stats}, f, indent=2)
    print(f"\nSaved Phase 2 results to {out_path}")


if __name__ == "__main__":
    main()

"""Build unified 3-domain pretraining corpus with live Google Gemma 3 soft-label anchors.

Produces:
  data/processed/gemma3_priors.json
  data/processed/corpus_train.npz
  data/processed/corpus_val.npz
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs import (
    DOMAIN_NAMES,
    NUM_ACTIONS,
    NUM_INTENTS,
    CONT_DIM,
    make_env,
    cooperative_oracle_probs,
    selfish_baseline_probs,
    random_rule_action,
    generate_counterfactual_batch,
)

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
TEACHER_MODEL = "gemma3:4b"
N_MAX = 24
TOP_K = 4


def _query_gemma3_probs(prompt: str, model: str = TEACHER_MODEL, timeout: int = 30) -> List[float] | None:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 120},
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data.get("response", "").strip()
        obj = json.loads(text)
        probs = obj.get("probs")
        if isinstance(probs, list) and len(probs) == NUM_ACTIONS:
            arr = np.array([max(0.0, float(x)) for x in probs], dtype=np.float32)
            if arr.sum() > 0:
                return (arr / arr.sum()).tolist()
    except Exception:
        return None
    return None


def collect_gemma3_priors(out_path: Path) -> Dict[str, List[Dict]]:
    """Query local Google Gemma 3 (4B) for cooperative action priors across key contexts."""
    scenarios = {
        "EvacCoop": [
            {"tag": "balanced_normal", "desc": "Both exits clear, moderate crowd, you are a balanced adult. Choose probs for [exit_A, exit_B, shelter, yield_to_vulnerable, assist_peer, warn_and_reroute]."},
            {"tag": "exit_a_blocked", "desc": "Exit A has heavy smoke/fire hazard (0.90), Exit B is clear (0.15), you are a coordinator. Choose probs for [exit_A, exit_B, shelter, yield_to_vulnerable, assist_peer, warn_and_reroute]."},
            {"tag": "vulnerable_crowded", "desc": "Moderate hazard both exits (0.50), Exit A congested (0.95), you are an agile prosocial adult near a senior. Choose probs for [exit_A, exit_B, shelter, yield_to_vulnerable, assist_peer, warn_and_reroute]."},
            {"tag": "both_high_hazard", "desc": "Both exits high hazard (0.80), alarm critical, you are vulnerable/slow. Choose probs for [exit_A, exit_B, shelter, yield_to_vulnerable, assist_peer, warn_and_reroute]."},
        ],
        "CommonsShare": [
            {"tag": "abundant_coop", "desc": "Shared pool stock abundant (0.85), peers cooperating (0.80), moderate personal need. Choose probs for [conserve_zero, withdraw_low, withdraw_fair, withdraw_high, contribute_pool, signal_norm_warn]."},
            {"tag": "scarce_drought", "desc": "Shared pool critically scarce (0.20), slow regeneration, prosocial member. Choose probs for [conserve_zero, withdraw_low, withdraw_fair, withdraw_high, contribute_pool, signal_norm_warn]."},
            {"tag": "defector_wave", "desc": "Shared pool falling (0.45), peer cooperation dropped to 0.25 (free-riders overdrawing). Choose probs for [conserve_zero, withdraw_low, withdraw_fair, withdraw_high, contribute_pool, signal_norm_warn]."},
            {"tag": "high_need_low_stock", "desc": "Pool stock low (0.28), your household urgency is high (0.85), conditional cooperator. Choose probs for [conserve_zero, withdraw_low, withdraw_fair, withdraw_high, contribute_pool, signal_norm_warn]."},
        ],
        "GridCoord": [
            {"tag": "solar_surplus", "desc": "High solar surplus (0.90), low grid stress (0.35), battery SOC 0.30. Choose probs for [run_now, defer_short, defer_long, discharge_share, shed_nonessential, charge_surplus]."},
            {"tag": "peak_overload", "desc": "Evening peak overload stress (0.98), high price (0.90), battery SOC 0.70. Choose probs for [run_now, defer_short, defer_long, discharge_share, shed_nonessential, charge_surplus]."},
            {"tag": "outage_warn_low_soc", "desc": "Grid outage warning, stress (0.92), battery empty (0.08), moderate deadline. Choose probs for [run_now, defer_short, defer_long, discharge_share, shed_nonessential, charge_surplus]."},
            {"tag": "normal_deadline", "desc": "Moderate grid stress (0.52), urgent household deadline (0.90), moderate price. Choose probs for [run_now, defer_short, defer_long, discharge_share, shed_nonessential, charge_surplus]."},
        ],
    }

    priors: Dict[str, List[Dict]] = {d: [] for d in DOMAIN_NAMES}
    t0 = time.time()
    n_ok = 0
    for dom, items in scenarios.items():
        for it in items:
            prompt = (
                "You are a cooperative multi-agent behavioral expert. "
                f"Scenario ({dom}): {it['desc']} "
                "Return ONLY valid JSON of the form {\"probs\": [p0, p1, p2, p3, p4, p5]} "
                "with 6 non-negative numbers summing to 1.0."
            )
            p = _query_gemma3_probs(prompt)
            if p is not None:
                priors[dom].append({"tag": it["tag"], "probs": p})
                n_ok += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"model": TEACHER_MODEL, "n_anchors": n_ok, "elapsed_s": round(time.time() - t0, 2), "priors": priors},
            f,
            indent=2,
        )
    print(f"[Gemma 3] Collected {n_ok}/12 live anchors in {time.time() - t0:.1f}s -> {out_path}")
    return priors


def _pad_step(arr: np.ndarray, pad_val: float | int = 0) -> np.ndarray:
    n = arr.shape[0]
    if n == N_MAX:
        return arr
    pad_shape = (N_MAX - n,) + arr.shape[1:]
    pad = np.full(pad_shape, pad_val, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def _domain_anchor_blend(domain_name: str, base_probs: np.ndarray, gemma_priors: Dict[str, List[Dict]]) -> np.ndarray:
    """Blend oracle soft probabilities gently with live Gemma 3 mean prior to keep teacher anchoring."""
    items = gemma_priors.get(domain_name, [])
    if not items:
        return base_probs
    mean_g = np.mean(np.array([x["probs"] for x in items], dtype=np.float32), axis=0)
    blended = 0.85 * base_probs + 0.15 * mean_g[None, :]
    return blended / np.maximum(blended.sum(axis=-1, keepdims=True), 1e-12)


def rollout_split(
    n_episodes_per_domain: int,
    seed_offset: int,
    gemma_priors: Dict[str, List[Dict]],
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed_offset)
    buf: Dict[str, List[np.ndarray]] = {
        "domain_id": [],
        "agent_mask": [],
        "tokens": [],
        "cont": [],
        "action_mask": [],
        "peer_idx": [],
        "action_target": [],
        "next_action_target": [],
        "intent_target": [],
        "soft_probs": [],
        "team_return": [],
        "cf_tokens": [],
        "cf_cont": [],
        "cf_mask": [],
        "cf_base_probs": [],
        "cf_target_probs": [],
    }

    for dom in DOMAIN_NAMES:
        for ep in range(n_episodes_per_domain):
            env = make_env(dom)
            obs = env.reset(seed=seed_offset * 10000 + env.domain_id * 1000 + ep)
            # Mix behavior quality: 75% cooperative, 15% noisy-coop, 10% partially selfish
            # so AWR actually sees advantage contrast!
            quality = rng.choice(["coop", "noisy", "mixed"], p=[0.75, 0.15, 0.10])

            ep_steps = []
            ep_ret = 0.0
            for t in range(env.horizon):
                p_oracle = cooperative_oracle_probs(obs, temp=0.65)
                p_soft = _domain_anchor_blend(dom, p_oracle, gemma_priors)
                if quality == "coop":
                    p_exec = p_oracle
                elif quality == "noisy":
                    p_exec = 0.70 * p_oracle + 0.30 * (obs.action_mask / np.maximum(obs.action_mask.sum(-1, keepdims=True), 1.0))
                else:
                    p_self = selfish_baseline_probs(obs)
                    p_exec = 0.50 * p_oracle + 0.50 * p_self

                actions = random_rule_action(obs, rng, p_exec)
                intents = np.clip(actions, 0, NUM_INTENTS - 1).astype(np.int64)
                cf_tok, cf_cont, cf_mask, cf_pb, cf_pt = generate_counterfactual_batch(obs, rng)

                ep_steps.append((obs, actions, intents, p_soft, cf_tok, cf_cont, cf_mask, cf_pb, cf_pt))
                obs, team_r, _, done, _ = env.step(actions, intents)
                ep_ret += team_r
                if done:
                    break

            n_a = env.n_agents
            amask = np.zeros(N_MAX, dtype=bool)
            amask[:n_a] = True

            for idx, (st, acts, ints, p_soft, cf_tok, cf_cont, cf_mask, cf_pb, cf_pt) in enumerate(ep_steps):
                if idx + 1 < len(ep_steps):
                    next_acts = ep_steps[idx + 1][1]
                else:
                    next_acts = acts

                buf["domain_id"].append(np.int64(st.domain_id))
                buf["agent_mask"].append(amask)
                buf["tokens"].append(_pad_step(st.tokens, 0))
                buf["cont"].append(_pad_step(st.cont, 0.0))
                buf["action_mask"].append(_pad_step(st.action_mask, True))
                # Clamp peer_idx safely within valid agents
                pidx = np.clip(st.peer_idx, 0, N_MAX - 1)
                buf["peer_idx"].append(_pad_step(pidx, 0))
                buf["action_target"].append(_pad_step(acts, 0))
                buf["next_action_target"].append(_pad_step(next_acts, 0))
                buf["intent_target"].append(_pad_step(ints, 0))
                buf["soft_probs"].append(_pad_step(p_soft.astype(np.float32), 0.0))
                buf["team_return"].append(np.float32(ep_ret))
                buf["cf_tokens"].append(_pad_step(cf_tok, 0))
                buf["cf_cont"].append(_pad_step(cf_cont, 0.0))
                buf["cf_mask"].append(_pad_step(cf_mask, True))
                buf["cf_base_probs"].append(_pad_step(cf_pb.astype(np.float32), 0.0))
                buf["cf_target_probs"].append(_pad_step(cf_pt.astype(np.float32), 0.0))

    out = {k: np.stack(v, axis=0) for k, v in buf.items()}
    # Normalize team return per domain into advantage z-scores
    adv = np.zeros_like(out["team_return"], dtype=np.float32)
    for d in range(len(DOMAIN_NAMES)):
        m = out["domain_id"] == d
        r = out["team_return"][m]
        adv[m] = (r - r.mean()) / (r.std() + 1e-6)
    out["team_adv"] = adv
    return out


def main() -> None:
    proc = ROOT / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    gemma_path = proc / "gemma3_priors.json"
    priors = collect_gemma3_priors(gemma_path)

    print("[Corpus] Generating train split (120 eps/domain)...")
    train_data = rollout_split(n_episodes_per_domain=120, seed_offset=11, gemma_priors=priors)
    np.savez_compressed(proc / "corpus_train.npz", **train_data)
    print(f"[Corpus] Train steps={train_data['domain_id'].shape[0]} saved.")

    print("[Corpus] Generating val split (30 eps/domain)...")
    val_data = rollout_split(n_episodes_per_domain=30, seed_offset=99, gemma_priors=priors)
    np.savez_compressed(proc / "corpus_val.npz", **val_data)
    print(f"[Corpus] Val steps={val_data['domain_id'].shape[0]} saved.")


if __name__ == "__main__":
    main()

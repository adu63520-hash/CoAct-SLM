"""Unified pretraining & evaluation pipeline for CoAct-SLM on AMD Radeon GPU.

Trains and compares:
  - Published baselines: mlp_bc, sft_transformer, mf_only
  - Ablations / Ours: coact_stage1 (CF reaction), coact_full (Stage 1 + MAP + ToM + AWR + Comp)
  - Leave-One-Domain-Out (LODO) zero-shot transfer: hold out each of the 3 domains
  - Ad-hoc teamwork robustness: 50% unseen selfish/noisy partners
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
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
from src.models import build_model


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz(path: Path, exclude_domain: Optional[int] = None) -> Dict[str, torch.Tensor]:
    raw = np.load(path)
    idx = np.arange(raw["domain_id"].shape[0])
    if exclude_domain is not None:
        idx = idx[raw["domain_id"] != exclude_domain]
    return {k: torch.from_numpy(raw[k][idx]) for k in raw.files}


def compute_loss(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    variant: str,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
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
    am_f = amask.float()
    denom = am_f.sum().clamp_min(1.0)

    # Hard Cross-Entropy
    ce_per = F.cross_entropy(logits.reshape(-1, NUM_ACTIONS), y_act.reshape(-1), reduction="none").reshape_as(am_f)
    # Soft KL distillation (anchored to Gemma 3 + oracle)
    soft_kl = (y_soft * (torch.log(y_soft.clamp_min(1e-8)) - logp)).sum(dim=-1)

    if variant in ("mlp_bc", "sft_transformer"):
        loss = (ce_per * am_f).sum() / denom
        return loss, {"ce": float(loss.item())}

    if variant == "mf_only":
        loss = ((0.6 * ce_per + 0.4 * soft_kl) * am_f).sum() / denom
        return loss, {"ce": float(((ce_per * am_f).sum() / denom).item())}

    # Stage 1+: Advantage-Weighted Regression weight (mild clipping for stability)
    if variant == "coact_full":
        awr_w = torch.exp(torch.clamp(adv, -2.0, 2.0) * 0.35).unsqueeze(-1)
        awr_w = awr_w / awr_w.mean().clamp_min(1e-6)
        base_loss = ((0.55 * ce_per + 0.45 * soft_kl) * awr_w * am_f).sum() / denom
    else:
        base_loss = ((0.55 * ce_per + 0.45 * soft_kl) * am_f).sum() / denom

    # Counterfactual Reaction Loss (match directional shift Δπ under single-variable shock)
    cf_tok = batch["cf_tokens"].to(device)
    cf_cont = batch["cf_cont"].to(device)
    cf_mask = batch["cf_mask"].to(device)
    cf_pb = batch["cf_base_probs"].to(device)
    cf_pt = batch["cf_target_probs"].to(device)
    out_cf = model(cf_tok, cf_cont, amask, pidx, action_mask=cf_mask)
    p_base = F.softmax(logits, dim=-1)
    p_cf = F.softmax(out_cf["action_logits"], dim=-1)
    pred_delta = p_cf - p_base
    tgt_delta = cf_pt - cf_pb
    cf_loss = (((pred_delta - tgt_delta) ** 2).sum(dim=-1) * am_f).sum() / denom
    # Also supervise cf distribution directly via KL
    cf_logp = F.log_softmax(out_cf["action_logits"], dim=-1)
    cf_kl = ((cf_pt * (torch.log(cf_pt.clamp_min(1e-8)) - cf_logp)).sum(dim=-1) * am_f).sum() / denom

    total = base_loss + 1.2 * cf_loss + 0.25 * cf_kl
    stats = {"ce": float(((ce_per * am_f).sum() / denom).item()), "cf": float(cf_loss.item())}

    if variant == "coact_full":
        # Masked Agent Prediction (MAP): mask 20% of active agents, predict their action from peers+team
        map_rand = torch.rand_like(am_f) < 0.20
        map_mask = map_rand & amask
        if map_mask.any():
            out_map = model(tokens, cont, amask, pidx, action_mask=act_mask, map_mask=map_mask)
            map_ce = F.cross_entropy(
                out_map["action_logits"].reshape(-1, NUM_ACTIONS),
                y_act.reshape(-1),
                reduction="none",
            ).reshape_as(am_f)
            map_loss = (map_ce * map_mask.float()).sum() / map_mask.float().sum().clamp_min(1.0)
        else:
            map_loss = torch.tensor(0.0, device=device)

        # Teammate Belief / Theory-of-Mind (ToM) Loss: predict mean next action of top-K peers
        B, N, K = pidx.shape
        peer_next = torch.gather(y_next, dim=1, index=pidx.reshape(B, N * K)).reshape(B, N, K)
        peer_next_oh = F.one_hot(peer_next, num_classes=NUM_ACTIONS).float().mean(dim=2)  # [B, N, 6]
        tom_logp = F.log_softmax(out["tom_logits"], dim=-1)
        tom_loss = (-(peer_next_oh * tom_logp).sum(dim=-1) * am_f).sum() / denom

        # Anti-herding / complementarity regularization: encourage entropy diversity of group mean action
        group_p = (p_base * am_f.unsqueeze(-1)).sum(dim=1) / am_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        herding_pen = ((group_p ** 2).sum(dim=-1)).mean()

        total = total + 0.25 * map_loss + 0.25 * tom_loss + 0.12 * herding_pen
        stats["map"] = float(map_loss.item())
        stats["tom"] = float(tom_loss.item())

    return total, stats


@torch.no_grad()
def eval_offline(model: nn.Module, data: Dict[str, torch.Tensor], device: torch.device, domain_filter: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    idx = torch.arange(data["domain_id"].shape[0])
    if domain_filter is not None:
        idx = idx[data["domain_id"] == domain_filter]
    bs = 256
    ce_sum, cf_mse_sum, cf_cos_sum, corr_sum, tok_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    for s in range(0, len(idx), bs):
        b_idx = idx[s : s + bs]
        tokens = data["tokens"][b_idx].to(device)
        cont = data["cont"][b_idx].to(device)
        amask = data["agent_mask"][b_idx].to(device)
        act_mask = data["action_mask"][b_idx].to(device)
        pidx = data["peer_idx"][b_idx].to(device)
        y_act = data["action_target"][b_idx].to(device)
        cf_tok = data["cf_tokens"][b_idx].to(device)
        cf_cont = data["cf_cont"][b_idx].to(device)
        cf_mask = data["cf_mask"][b_idx].to(device)
        cf_pb = data["cf_base_probs"][b_idx].to(device)
        cf_pt = data["cf_target_probs"][b_idx].to(device)

        out = model(tokens, cont, amask, pidx, action_mask=act_mask)
        out_cf = model(cf_tok, cf_cont, amask, pidx, action_mask=cf_mask)
        am_f = amask.float()
        ce = F.cross_entropy(out["action_logits"].reshape(-1, NUM_ACTIONS), y_act.reshape(-1), reduction="none").reshape_as(am_f)
        pred = out["action_logits"].argmax(dim=-1)
        p_b = F.softmax(out["action_logits"], dim=-1)
        p_c = F.softmax(out_cf["action_logits"], dim=-1)
        dp_pred = p_c - p_b
        dp_tgt = cf_pt - cf_pb
        mse = ((dp_pred - dp_tgt) ** 2).sum(dim=-1)
        cos = F.cosine_similarity(dp_pred, dp_tgt, dim=-1, eps=1e-6)

        ce_sum += float((ce * am_f).sum().item())
        cf_mse_sum += float((mse * am_f).sum().item())
        cf_cos_sum += float((cos * am_f).sum().item())
        corr_sum += float(((pred == y_act).float() * am_f).sum().item())
        tok_sum += float(am_f.sum().item())

    n = max(1.0, tok_sum)
    return {
        "val_ce": ce_sum / n,
        "val_acc": corr_sum / n,
        "cf_delta_mse": cf_mse_sum / n,
        "cf_delta_cos": cf_cos_sum / n,
    }


@torch.no_grad()
def eval_closed_loop(
    model: Optional[nn.Module],
    device: torch.device,
    domain: str,
    n_episodes: int = 20,
    seed_base: int = 7000,
    partner_mode: str = "all_model",
) -> Dict[str, float]:
    """Closed-loop multi-agent rollout evaluation.

    partner_mode:
      - 'all_model': all agents use model (or oracle/selfish when model is None)
      - 'half_selfish': 50% of agents replaced by unseen selfish free-riders
      - 'half_noisy': 50% of agents act with high noise
    """
    if model is not None:
        model.eval()
    rets = []
    infos: List[Dict[str, float]] = []
    for ep in range(n_episodes):
        rng = np.random.default_rng(seed_base + ep)
        env = make_env(domain)
        obs = env.reset(seed=seed_base + ep)
        ep_ret = 0.0
        for _ in range(env.horizon):
            if model is not None:
                tok = torch.from_numpy(obs.tokens).unsqueeze(0).to(device)
                cont = torch.from_numpy(obs.cont).unsqueeze(0).to(device)
                amask = torch.ones((1, env.n_agents), dtype=torch.bool, device=device)
                act_mask = torch.from_numpy(obs.action_mask).unsqueeze(0).to(device)
                pidx = torch.from_numpy(obs.peer_idx).unsqueeze(0).to(device)
                out = model(tok, cont, amask, pidx, action_mask=act_mask)
                probs = F.softmax(out["action_logits"], dim=-1)[0].cpu().numpy()
                intents = out["intent_logits"].argmax(dim=-1)[0].cpu().numpy()
            else:
                if partner_mode == "oracle":
                    probs = cooperative_oracle_probs(obs, temp=0.65)
                else:
                    probs = selfish_baseline_probs(obs, temp=0.75)
                intents = None

            if partner_mode == "half_selfish":
                ps = selfish_baseline_probs(obs, temp=0.75)
                half = np.arange(env.n_agents) % 2 == 1
                probs[half] = ps[half]
            elif partner_mode == "half_noisy":
                uni = obs.action_mask.astype(np.float32)
                uni /= np.maximum(uni.sum(axis=-1, keepdims=True), 1.0)
                half = np.arange(env.n_agents) % 2 == 1
                probs[half] = 0.25 * probs[half] + 0.75 * uni[half]

            acts = random_rule_action(obs, rng, probs)
            obs, team_r, _, done, info = env.step(acts, intents=intents)
            ep_ret += team_r
            if done:
                break
        rets.append(ep_ret)
        infos.append(info)

    summary = {
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "per_ep_returns": [float(x) for x in rets],
    }
    for k in infos[0]:
        summary[k] = float(np.mean([x[k] for x in infos]))
    return summary


def train_variant(
    variant: str,
    model_name: str,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 101,
    d_model: int = 192,
    n_layers: int = 4,
    save_ckpt: Optional[Path] = None,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    set_seed(seed)
    model = build_model(model_name, d_model=d_model, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_samples = train_data["domain_id"].shape[0]
    hist = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        n_b = 0
        for s in range(0, n_samples, batch_size):
            b_idx = perm[s : s + batch_size]
            batch = {k: v[b_idx] for k, v in train_data.items()}
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_loss(model, batch, variant=variant, device=device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep in (1, 4, 8, 12, epochs):
            ev = eval_offline(model, val_data, device)
            hist.append({"epoch": ep, "train_loss": ep_loss / max(1, n_b), **ev})

    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{variant:16s}] params={n_params/1e6:.2f}M | {elapsed:5.1f}s | val_ce={hist[-1]['val_ce']:.4f} | cf_cos={hist[-1]['cf_delta_cos']:.3f}")
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_name": model_name, "variant": variant, "d_model": d_model, "n_layers": n_layers, "state_dict": model.state_dict()}, save_ckpt)
    return model, hist


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    proc = ROOT / "data" / "processed"
    ckpt_dir = ROOT / "checkpoints"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    train_all = load_npz(proc / "corpus_train.npz")
    val_all = load_npz(proc / "corpus_val.npz")

    results: Dict = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "reference": {},
        "main_benchmark": {},
        "lodo_transfer": {},
        "adhoc_robustness": {},
        "learning_curves": {},
        "scaling_model_size": {},
    }

    # Reference policies (oracle upper anchor & selfish lower anchor)
    for ref in ("oracle", "selfish"):
        results["reference"][ref] = {
            d: eval_closed_loop(None, device, d, n_episodes=20, partner_mode=ref)
            for d in DOMAIN_NAMES
        }

    # 1. Main Benchmark: 5 variants trained on all 3 domains
    specs = [
        ("mlp_bc", "mlp_bc"),
        ("sft_transformer", "sft_transformer"),
        ("mf_only", "mf_only"),
        ("coact_stage1", "coact_slm"),
        ("coact_full", "coact_slm"),
    ]
    trained_models: Dict[str, nn.Module] = {}
    for variant, mname in specs:
        model, hist = train_variant(
            variant=variant,
            model_name=mname,
            train_data=train_all,
            val_data=val_all,
            device=device,
            epochs=16,
            seed=101,
            save_ckpt=ckpt_dir / f"{variant}.pt",
        )
        trained_models[variant] = model
        results["learning_curves"][variant] = hist
        off_all = eval_offline(model, val_all, device)
        dom_eval = {d: eval_closed_loop(model, device, d, n_episodes=20, partner_mode="all_model") for d in DOMAIN_NAMES}
        results["main_benchmark"][variant] = {"offline": off_all, "domains": dom_eval, "n_params": int(sum(p.numel() for p in model.parameters()))}

        # Ad-hoc partner robustness
        results["adhoc_robustness"][variant] = {
            "half_selfish": {d: eval_closed_loop(model, device, d, n_episodes=15, partner_mode="half_selfish") for d in DOMAIN_NAMES},
            "half_noisy": {d: eval_closed_loop(model, device, d, n_episodes=15, partner_mode="half_noisy") for d in DOMAIN_NAMES},
        }

    # 2. Leave-One-Domain-Out (LODO) zero-shot cross-domain transfer
    for held_id, held_name in enumerate(DOMAIN_NAMES):
        tr_lodo = load_npz(proc / "corpus_train.npz", exclude_domain=held_id)
        results["lodo_transfer"][held_name] = {}
        for variant, mname in [("sft_transformer", "sft_transformer"), ("coact_full", "coact_slm")]:
            m_lodo, _ = train_variant(
                variant=variant,
                model_name=mname,
                train_data=tr_lodo,
                val_data=val_all,
                device=device,
                epochs=12,
                seed=202 + held_id,
            )
            off_held = eval_offline(m_lodo, val_all, device, domain_filter=held_id)
            cl_held = eval_closed_loop(m_lodo, device, held_name, n_episodes=15, partner_mode="all_model")
            results["lodo_transfer"][held_name][variant] = {"offline": off_held, "closed_loop": cl_held}

    # 3. Model Capacity Scaling Law (4 model scales)
    for label, dm, nl in [("XS", 64, 2), ("S", 128, 3), ("M", 192, 4), ("L", 288, 6)]:
        m_sc, _ = train_variant(
            variant="coact_full",
            model_name="coact_slm",
            train_data=train_all,
            val_data=val_all,
            device=device,
            epochs=14,
            seed=303,
            d_model=dm,
            n_layers=nl,
        )
        off_sc = eval_offline(m_sc, val_all, device)
        cl_means = {d: eval_closed_loop(m_sc, device, d, n_episodes=12)["mean_return"] for d in DOMAIN_NAMES}
        results["scaling_model_size"][label] = {
            "d_model": dm,
            "n_layers": nl,
            "n_params": int(sum(p.numel() for p in m_sc.parameters())),
            "offline": off_sc,
            "mean_returns": cl_means,
        }

    out_json = res_dir / "coact_main_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete results to {out_json}")


if __name__ == "__main__":
    main()

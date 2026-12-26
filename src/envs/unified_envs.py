"""Unified 3-domain cooperative multi-agent environments for CoAct-SLM.

Three orthogonal capability dimensions:
  0. EvacCoop      - Spatial-dynamic reaction & altruistic division of labor
  1. CommonsShare  - Social-dilemma reasoning, reciprocity & free-rider resilience
  2. GridCoord     - Temporal load balancing & staggered complementarity

Every environment emits the exact same 4-segment structured observation:
  tokens: int64 [N, 12]
    CTX  (4): domain_id, urgency_bin, resource_or_cap_bin, shock_type
    SELF (3): role_trait, coop_disposition, local_state_bin
    PEER (3): peer_density_bin, peer_coop_bin, dominant_peer_intent
    TEAM (2): team_phase_bin, team_slot_balance_bin
  cont:   float32 [N, 8]  (differentiable normalized scalars)
  action_mask: bool [N, 6]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

DOMAIN_NAMES = ["EvacCoop", "CommonsShare", "GridCoord"]
NUM_ACTIONS = 6
NUM_INTENTS = 8
CONT_DIM = 8

# Vocabulary cardinality of each of the 12 discrete fields:
# [domain, urgency, cap/stock, shock, role, disp, self_state,
#  peer_density, peer_coop, peer_intent, team_phase, team_balance]
DISCRETE_FIELD_SIZES = [3, 5, 5, 4, 4, 3, 5, 5, 5, NUM_INTENTS, 4, 5]


def _bin5(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return np.clip(np.floor(arr * 5.0), 0, 4).astype(np.int64)


def _softmax(logits: np.ndarray, mask: Optional[np.ndarray] = None, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-6)
    if mask is not None:
        z = np.where(mask, z, -1e9)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    if mask is not None:
        e = np.where(mask, e, 0.0)
    s = np.sum(e, axis=-1, keepdims=True)
    return e / np.maximum(s, 1e-12)


@dataclass
class StepObs:
    domain_id: int
    tokens: np.ndarray       # [N, 12] int64
    cont: np.ndarray         # [N, 8] float32
    action_mask: np.ndarray  # [N, 6] bool
    peer_idx: np.ndarray     # [N, K] int64 (top-K salient teammates)
    t: int
    horizon: int


class BaseCoopEnv:
    domain_id: int = -1
    domain_name: str = ""
    horizon: int = 40
    n_agents: int = 16
    top_k: int = 4

    def reset(self, seed: Optional[int] = None, shock_mode: str = "random") -> StepObs:
        raise NotImplementedError

    def step(
        self,
        actions: np.ndarray,
        intents: Optional[np.ndarray] = None,
    ) -> Tuple[StepObs, float, np.ndarray, bool, Dict[str, float]]:
        raise NotImplementedError

    def _default_peer_idx(self, scores: np.ndarray) -> np.ndarray:
        """Select top-K other agents per agent by salience score [N, N]."""
        n = scores.shape[0]
        k = min(self.top_k, max(1, n - 1))
        s = scores.copy()
        np.fill_diagonal(s, -1e9)
        idx = np.argpartition(-s, kth=k - 1, axis=1)[:, :k]
        return idx.astype(np.int64)


class EvacCoopEnv(BaseCoopEnv):
    """Scenario 0: Cooperative Emergency Evacuation.

    Actions:
      0: move_exit_A
      1: move_exit_B
      2: move_safe_shelter
      3: yield_to_vulnerable
      4: assist_peer
      5: warn_and_reroute
    """

    domain_id = 0
    domain_name = "EvacCoop"

    def __init__(self, n_agents: int = 24, horizon: int = 36, top_k: int = 4):
        self.n_agents = n_agents
        self.horizon = horizon
        self.top_k = top_k
        self.rng = np.random.default_rng(0)

    def reset(self, seed: Optional[int] = None, shock_mode: str = "random") -> StepObs:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.n_agents
        self.t = 0
        self.shock_mode = shock_mode
        # Roles: 0=vulnerable, 1=balanced, 2=agile, 3=coordinator
        self.roles = self.rng.choice([0, 1, 2, 3], size=n, p=[0.28, 0.34, 0.24, 0.14])
        # Dispositions: 0=prosocial, 1=conditional, 2=self_interested
        self.disps = self.rng.choice([0, 1, 2], size=n, p=[0.45, 0.35, 0.20])
        self.speed = np.where(self.roles == 0, 0.55, np.where(self.roles == 2, 1.25, 1.0)).astype(np.float32)
        self.progress = self.rng.uniform(0.0, 0.25, size=n).astype(np.float32)
        self.evacuated = np.zeros(n, dtype=bool)
        self.assisted = np.zeros(n, dtype=np.float32)
        self.hazard_a = float(self.rng.uniform(0.05, 0.25))
        self.hazard_b = float(self.rng.uniform(0.05, 0.25))
        self.alarm = float(self.rng.uniform(0.35, 0.70))
        self.alert_level = 0.0
        self.shock_t = int(self.rng.integers(6, 18))
        if shock_mode == "block_a":
            self.shock_type = 1
        elif shock_mode == "block_b":
            self.shock_type = 2
        elif shock_mode == "surge":
            self.shock_type = 3
        elif shock_mode == "none":
            self.shock_type = 0
        else:
            self.shock_type = int(self.rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.35, 0.15]))
        self.last_actions = np.full(n, 0, dtype=np.int64)
        self.last_intents = np.zeros(n, dtype=np.int64)
        self.last_exit_load_a = 0.25
        self.last_exit_load_b = 0.25
        self.total_congestion = 0.0
        self.total_hazard_hits = 0.0
        self.total_assists = 0.0
        self.total_yields = 0.0
        self.total_warnings = 0.0
        return self._get_obs()

    def _get_obs(self) -> StepObs:
        n = self.n_agents
        active = (~self.evacuated).astype(np.float32)
        active_frac = float(np.mean(active))
        urgency = float(np.clip(0.35 * self.alarm + 0.35 * max(self.hazard_a, self.hazard_b) + 0.30 * (self.t / self.horizon), 0.0, 1.0))
        cap_free = float(np.clip(1.0 - 0.5 * (self.last_exit_load_a + self.last_exit_load_b), 0.0, 1.0))
        cur_shock = self.shock_type if self.t >= self.shock_t else 0
        # Exit imbalance: 0.5 balanced, >0.5 A heavier, <0.5 B heavier
        bal = float(np.clip(0.5 + 0.5 * (self.last_exit_load_a - self.last_exit_load_b), 0.0, 1.0))
        phase = min(3, int(4 * self.t / self.horizon))

        peer_coop = float(np.mean(np.isin(self.last_actions, [3, 4, 5])))
        dom_intent = int(np.bincount(self.last_intents, minlength=NUM_INTENTS).argmax())
        density = float(np.clip(max(self.last_exit_load_a, self.last_exit_load_b), 0.0, 1.0))

        tokens = np.zeros((n, 12), dtype=np.int64)
        tokens[:, 0] = self.domain_id
        tokens[:, 1] = _bin5(urgency)
        tokens[:, 2] = _bin5(cap_free)
        tokens[:, 3] = cur_shock
        tokens[:, 4] = self.roles
        tokens[:, 5] = self.disps
        tokens[:, 6] = _bin5(self.progress)
        tokens[:, 7] = _bin5(density)
        tokens[:, 8] = _bin5(peer_coop)
        tokens[:, 9] = dom_intent
        tokens[:, 10] = phase
        tokens[:, 11] = _bin5(bal)

        # Continuous scalars: [hazard_a, hazard_b, exit_load_a, exit_load_b, alarm/urgency, own_progress, own_speed_norm, active_frac]
        cont = np.zeros((n, CONT_DIM), dtype=np.float32)
        cont[:, 0] = self.hazard_a
        cont[:, 1] = self.hazard_b
        cont[:, 2] = self.last_exit_load_a
        cont[:, 3] = self.last_exit_load_b
        cont[:, 4] = urgency
        cont[:, 5] = self.progress
        cont[:, 6] = self.speed / 1.5
        cont[:, 7] = active_frac

        mask = np.ones((n, NUM_ACTIONS), dtype=bool)
        # If hazard is extreme (>0.92), direct exit is discouraged/blocked unless no shelter
        if self.hazard_a > 0.92:
            mask[:, 0] = False
        if self.hazard_b > 0.92:
            mask[:, 1] = False
        # Vulnerable agents don't carry/assist others as primary action
        mask[self.roles == 0, 4] = False

        # Salience: prioritize nearby progress peers + vulnerable agents
        prog_diff = np.abs(self.progress[:, None] - self.progress[None, :])
        vuln_bonus = (self.roles == 0)[None, :].astype(np.float32) * 0.4
        salience = -prog_diff + vuln_bonus + active[None, :] * 0.5
        peer_idx = self._default_peer_idx(salience)
        return StepObs(self.domain_id, tokens, cont, mask, peer_idx, self.t, self.horizon)

    def step(
        self,
        actions: np.ndarray,
        intents: Optional[np.ndarray] = None,
    ) -> Tuple[StepObs, float, np.ndarray, bool, Dict[str, float]]:
        actions = np.asarray(actions, dtype=np.int64)
        if intents is None:
            intents = np.clip(actions, 0, NUM_INTENTS - 1)
        n = self.n_agents
        active = ~self.evacuated

        # Apply exogenous shock
        if self.t == self.shock_t:
            if self.shock_type == 1:
                self.hazard_a = float(np.clip(self.hazard_a + 0.72, 0.0, 1.0))
                self.alarm = min(1.0, self.alarm + 0.30)
            elif self.shock_type == 2:
                self.hazard_b = float(np.clip(self.hazard_b + 0.72, 0.0, 1.0))
                self.alarm = min(1.0, self.alarm + 0.30)
            elif self.shock_type == 3:
                self.hazard_a = min(1.0, self.hazard_a + 0.35)
                self.hazard_b = min(1.0, self.hazard_b + 0.35)
                self.alarm = min(1.0, self.alarm + 0.40)

        # Mild natural hazard drift
        self.hazard_a = float(np.clip(self.hazard_a + self.rng.uniform(0.0, 0.015), 0.0, 1.0))
        self.hazard_b = float(np.clip(self.hazard_b + self.rng.uniform(0.0, 0.015), 0.0, 1.0))

        # Count exit demand and cooperative support
        act_a = (actions == 0) & active
        act_b = (actions == 1) & active
        act_shelter = (actions == 2) & active
        act_yield = (actions == 3) & active
        act_assist = (actions == 4) & active
        act_warn = (actions == 5) & active

        cap = max(2.0, 0.34 * n)
        load_a = float(np.sum(act_a)) / cap
        load_b = float(np.sum(act_b)) / cap
        self.last_exit_load_a = float(np.clip(load_a, 0.0, 1.5))
        self.last_exit_load_b = float(np.clip(load_b, 0.0, 1.5))

        # Cooperative multipliers
        warn_count = int(np.sum(act_warn))
        yield_count = int(np.sum(act_yield))
        assist_count = int(np.sum(act_assist))
        self.alert_level = float(np.clip(0.6 * self.alert_level + 0.25 * warn_count, 0.0, 1.0))

        # Congestion slowdown (fundamental diagram penalty)
        slow_a = 1.0 / (1.0 + 0.85 * max(0.0, load_a - 0.85) ** 2)
        slow_b = 1.0 / (1.0 + 0.85 * max(0.0, load_b - 0.85) ** 2)
        vuln_boost = 1.0 + 0.22 * min(4, assist_count) + 0.14 * min(4, yield_count)

        indiv_r = np.zeros(n, dtype=np.float32)
        hazard_hits = 0.0

        for i in range(n):
            if not active[i]:
                continue
            a = actions[i]
            base_step = 0.105 * float(self.speed[i])
            if a == 0:
                adv = base_step * slow_a * (1.18 if self.roles[i] == 0 and yield_count > 0 else 1.0)
                self.progress[i] += adv
                risk = max(0.0, self.hazard_a - 0.45) * (0.65 if self.alert_level > 0.3 else 1.0)
                indiv_r[i] += adv * 1.4 - 1.6 * risk
                hazard_hits += risk
            elif a == 1:
                adv = base_step * slow_b * (1.18 if self.roles[i] == 0 and yield_count > 0 else 1.0)
                self.progress[i] += adv
                risk = max(0.0, self.hazard_b - 0.45) * (0.65 if self.alert_level > 0.3 else 1.0)
                indiv_r[i] += adv * 1.4 - 1.6 * risk
                hazard_hits += risk
            elif a == 2:
                # Safe shelter protects from hazard but slower evacuation completion
                self.progress[i] += base_step * 0.42
                indiv_r[i] += 0.06 + 0.22 * max(self.hazard_a, self.hazard_b)
            elif a == 3:
                # Yielding helps vulnerable agents move smoothly
                self.progress[i] += base_step * 0.35
                vuln_active = float(np.sum((self.roles == 0) & active))
                indiv_r[i] += 0.05 + 0.04 * min(vuln_active, 4.0)
            elif a == 4:
                # Assisting pushes vulnerable peers forward
                self.progress[i] += base_step * 0.50
                vuln_idx = np.where((self.roles == 0) & active)[0]
                if len(vuln_idx) > 0:
                    target = vuln_idx[i % len(vuln_idx)]
                    self.progress[target] += 0.065 * vuln_boost / max(1.0, assist_count * 0.4)
                    self.assisted[target] += 1.0
                    indiv_r[i] += 0.14
            elif a == 5:
                # Warning/rerouting reduces hazard exposure across team
                self.progress[i] += base_step * 0.38
                indiv_r[i] += 0.08 + 0.18 * max(self.hazard_a, self.hazard_b)

            if self.progress[i] >= 1.0:
                self.evacuated[i] = True
                indiv_r[i] += 1.0 if self.roles[i] == 0 else 0.7

        # Congestion penalty
        cong_pen = 0.85 * (max(0.0, load_a - 0.90) ** 2 + max(0.0, load_b - 0.90) ** 2)
        self.total_congestion += cong_pen
        self.total_hazard_hits += hazard_hits
        self.total_assists += float(assist_count)
        self.total_yields += float(yield_count)
        self.total_warnings += float(warn_count)

        # Team reward emphasizes safety, low congestion, and vulnerable survival
        evac_rate = float(np.mean(self.evacuated))
        vuln_mask = self.roles == 0
        vuln_evac = float(np.mean(self.evacuated[vuln_mask])) if np.any(vuln_mask) else evac_rate
        team_r = float(
            np.mean(indiv_r)
            - 0.70 * cong_pen
            - 0.35 * (hazard_hits / max(1, n))
            + 0.25 * (evac_rate + 0.5 * vuln_evac) * 0.1
        )

        self.last_actions = actions.copy()
        self.last_intents = intents.copy()
        self.t += 1
        done = (self.t >= self.horizon) or bool(np.all(self.evacuated))
        info = {
            "evac_rate": evac_rate,
            "vuln_evac_rate": vuln_evac,
            "congestion": self.total_congestion / max(1, self.t),
            "hazard_hits": self.total_hazard_hits / max(1, self.t),
            "coop_rate": (self.total_assists + self.total_yields + self.total_warnings) / max(1, self.t * n),
        }
        return self._get_obs(), team_r, indiv_r, done, info


class CommonsShareEnv(BaseCoopEnv):
    """Scenario 1: Shared-Resource Commons Allocation (Ostrom-style CPR / Public Goods).

    Actions:
      0: conserve_zero
      1: withdraw_low
      2: withdraw_fair
      3: withdraw_high
      4: contribute_pool
      5: signal_norm_warn
    """

    domain_id = 1
    domain_name = "CommonsShare"

    def __init__(self, n_agents: int = 16, horizon: int = 28, top_k: int = 4):
        self.n_agents = n_agents
        self.horizon = horizon
        self.top_k = top_k
        self.rng = np.random.default_rng(1)

    def reset(self, seed: Optional[int] = None, shock_mode: str = "random") -> StepObs:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.n_agents
        self.t = 0
        self.shock_mode = shock_mode
        self.roles = self.rng.choice([0, 1, 2, 3], size=n, p=[0.25, 0.35, 0.25, 0.15])
        self.disps = self.rng.choice([0, 1, 2], size=n, p=[0.40, 0.35, 0.25])
        self.need = np.clip(self.rng.normal(0.50, 0.20, size=n) + np.where(self.roles == 0, 0.18, 0.0), 0.1, 1.0).astype(np.float32)
        self.stock = float(self.rng.uniform(0.60, 0.90))
        self.regen_rate = float(self.rng.uniform(0.11, 0.17))
        self.shock_t = int(self.rng.integers(5, 16))
        if shock_mode == "drought":
            self.shock_type = 1
        elif shock_mode == "collapse":
            self.shock_type = 2
        elif shock_mode == "defector_wave":
            self.shock_type = 3
        elif shock_mode == "none":
            self.shock_type = 0
        else:
            self.shock_type = int(self.rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.30, 0.20]))
        self.last_actions = np.full(n, 2, dtype=np.int64)
        self.last_intents = np.zeros(n, dtype=np.int64)
        self.last_coop_rate = 0.60
        self.last_overdraw = 0.0
        self.cum_payoffs = np.zeros(n, dtype=np.float32)
        self.collapse_steps = 0
        self.coop_sum = 0.0
        self.norm_active = 0.0
        return self._get_obs()

    def _get_obs(self) -> StepObs:
        n = self.n_agents
        scarcity = float(np.clip(1.0 - self.stock, 0.0, 1.0))
        cur_shock = self.shock_type if self.t >= self.shock_t else 0
        phase = min(3, int(4 * self.t / self.horizon))
        dom_intent = int(np.bincount(self.last_intents, minlength=NUM_INTENTS).argmax())
        fair_bal = float(np.clip(self.last_coop_rate, 0.0, 1.0))
        overdraw_bin = float(np.clip(self.last_overdraw, 0.0, 1.0))

        tokens = np.zeros((n, 12), dtype=np.int64)
        tokens[:, 0] = self.domain_id
        tokens[:, 1] = _bin5(scarcity)
        tokens[:, 2] = _bin5(self.stock)
        tokens[:, 3] = cur_shock
        tokens[:, 4] = self.roles
        tokens[:, 5] = self.disps
        tokens[:, 6] = _bin5(self.need)
        tokens[:, 7] = _bin5(overdraw_bin)
        tokens[:, 8] = _bin5(self.last_coop_rate)
        tokens[:, 9] = dom_intent
        tokens[:, 10] = phase
        tokens[:, 11] = _bin5(fair_bal)

        # Continuous scalars: [stock, regen_rate*4, observed_coop, norm_active, scarcity, need, last_overdraw, t_frac]
        cont = np.zeros((n, CONT_DIM), dtype=np.float32)
        cont[:, 0] = self.stock
        cont[:, 1] = min(1.0, self.regen_rate * 4.0)
        cont[:, 2] = self.last_coop_rate
        cont[:, 3] = self.norm_active
        cont[:, 4] = scarcity
        cont[:, 5] = self.need
        cont[:, 6] = overdraw_bin
        cont[:, 7] = self.t / max(1, self.horizon)

        mask = np.ones((n, NUM_ACTIONS), dtype=bool)
        # If pool is collapsed (<0.08), high withdrawal is physically unavailable
        if self.stock < 0.08:
            mask[:, 3] = False
        salience = np.abs(self.need[:, None] - self.need[None, :]) * (-0.5) + (self.last_actions == 3)[None, :].astype(np.float32) * 0.6
        peer_idx = self._default_peer_idx(salience)
        return StepObs(self.domain_id, tokens, cont, mask, peer_idx, self.t, self.horizon)

    def step(
        self,
        actions: np.ndarray,
        intents: Optional[np.ndarray] = None,
    ) -> Tuple[StepObs, float, np.ndarray, bool, Dict[str, float]]:
        actions = np.asarray(actions, dtype=np.int64)
        if intents is None:
            intents = np.clip(actions, 0, NUM_INTENTS - 1)
        n = self.n_agents

        if self.t == self.shock_t:
            if self.shock_type == 1:
                self.regen_rate *= 0.45
            elif self.shock_type == 2:
                self.stock = max(0.12, self.stock - 0.42)
            elif self.shock_type == 3:
                self.last_coop_rate = max(0.10, self.last_coop_rate - 0.40)

        # Action impacts on shared pool (scaled by N)
        draw_map = np.array([0.00, 0.06, 0.11, 0.24, -0.09, -0.01], dtype=np.float32)
        raw_draws = draw_map[actions]
        total_draw = float(np.sum(raw_draws)) / max(1, n)
        warn_frac = float(np.mean(actions == 5))
        coop_frac = float(np.mean(np.isin(actions, [0, 1, 4, 5])))
        self.norm_active = float(np.clip(0.55 * self.norm_active + 0.9 * warn_frac, 0.0, 1.0))

        # Pool dynamics with logistic regeneration
        avail = max(0.0, self.stock)
        scale = 1.0 if total_draw <= 0 else min(1.0, avail / max(total_draw, 1e-6))
        actual_net_draw = total_draw * scale
        regen = self.regen_rate * (0.35 + 1.3 * avail * (1.0 - 0.55 * avail)) + 0.04 * self.norm_active
        self.stock = float(np.clip(self.stock - actual_net_draw + regen, 0.0, 1.0))

        is_collapsed = self.stock < 0.12
        if is_collapsed:
            self.collapse_steps += 1
        self.last_overdraw = float(np.clip(max(0.0, total_draw - regen) * 3.5, 0.0, 1.0))
        self.last_coop_rate = 0.5 * self.last_coop_rate + 0.5 * coop_frac
        self.coop_sum += coop_frac

        # Individual payoffs: balance meeting need vs. harming commons
        indiv_r = np.zeros(n, dtype=np.float32)
        for i in range(n):
            a = actions[i]
            if a in (0, 1, 2, 3):
                got = float(draw_map[a]) * scale
                # Diminishing utility around need level
                need_sat = min(got / (0.16 * self.need[i] + 0.02), 1.4)
                indiv_r[i] = 0.35 * need_sat - 0.18 * max(0.0, got - 0.13)
                if a == 3 and self.norm_active > 0.25:
                    indiv_r[i] -= 0.22 * self.norm_active  # norm sanctioning
            elif a == 4:
                indiv_r[i] = 0.24 - 0.10 * self.need[i] + 0.15 * (1.0 - self.stock)
            elif a == 5:
                indiv_r[i] = 0.16 + 0.18 * (1.0 - self.last_coop_rate)

        self.cum_payoffs += indiv_r

        # Fairness (1 - normalized dispersion of payoffs)
        std_pay = float(np.std(self.cum_payoffs)) / (float(np.mean(np.abs(self.cum_payoffs))) + 0.5)
        fairness = float(np.clip(1.0 - 0.5 * std_pay, 0.0, 1.0))
        team_r = float(
            np.mean(indiv_r)
            + 0.45 * (self.stock - 0.45)
            - (0.80 if is_collapsed else 0.0)
            + 0.15 * fairness
        )

        # Mild need fluctuation for next step
        self.need = np.clip(self.need + self.rng.normal(0.0, 0.08, size=n), 0.1, 1.0).astype(np.float32)
        self.last_actions = actions.copy()
        self.last_intents = intents.copy()
        self.t += 1
        done = self.t >= self.horizon
        info = {
            "final_stock": self.stock,
            "collapse_rate": self.collapse_steps / max(1, self.t),
            "fairness": fairness,
            "coop_rate": self.coop_sum / max(1, self.t),
        }
        return self._get_obs(), team_r, indiv_r, done, info


class GridCoordEnv(BaseCoopEnv):
    """Scenario 2: Prosumer Energy Grid Coordination.

    Actions:
      0: run_now
      1: defer_short
      2: defer_long
      3: discharge_share
      4: shed_nonessential
      5: charge_surplus
    """

    domain_id = 2
    domain_name = "GridCoord"

    def __init__(self, n_agents: int = 20, horizon: int = 36, top_k: int = 4):
        self.n_agents = n_agents
        self.horizon = horizon
        self.top_k = top_k
        self.rng = np.random.default_rng(2)

    def reset(self, seed: Optional[int] = None, shock_mode: str = "random") -> StepObs:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.n_agents
        self.t = 0
        self.shock_mode = shock_mode
        self.roles = self.rng.choice([0, 1, 2, 3], size=n, p=[0.22, 0.36, 0.24, 0.18])
        self.disps = self.rng.choice([0, 1, 2], size=n, p=[0.42, 0.36, 0.22])
        self.soc = self.rng.uniform(0.35, 0.80, size=n).astype(np.float32)
        self.backlog = self.rng.uniform(0.15, 0.55, size=n).astype(np.float32)
        self.deadline_urg = np.clip(self.rng.uniform(0.1, 0.6, size=n) + np.where(self.roles == 0, 0.2, 0.0), 0.0, 1.0).astype(np.float32)
        self.cap_limit = 0.72
        self.shock_t = int(self.rng.integers(8, 22))
        if shock_mode == "peak_spike":
            self.shock_type = 1
        elif shock_mode == "cloud_drop":
            self.shock_type = 2
        elif shock_mode == "outage_warn":
            self.shock_type = 3
        elif shock_mode == "none":
            self.shock_type = 0
        else:
            self.shock_type = int(self.rng.choice([0, 1, 2, 3], p=[0.15, 0.35, 0.25, 0.25]))
        self.last_actions = np.full(n, 0, dtype=np.int64)
        self.last_intents = np.zeros(n, dtype=np.int64)
        self.last_load = 0.50
        self.overload_steps = 0
        self.peak_load = 0.0
        self.share_count = 0.0
        self.unmet_sum = 0.0
        self._update_exogenous()
        return self._get_obs()

    def _update_exogenous(self) -> None:
        u = self.t / max(1, self.horizon)
        # Diurnal solar bell + evening peak
        self.solar = float(np.clip(np.exp(-((u - 0.38) / 0.20) ** 2), 0.0, 1.0))
        self.base_load = float(np.clip(0.32 + 0.42 * np.exp(-((u - 0.68) / 0.22) ** 2), 0.15, 0.95))
        if self.t >= self.shock_t and self.t < self.shock_t + 8:
            if self.shock_type == 1:
                self.base_load = min(1.05, self.base_load + 0.34)
            elif self.shock_type == 2:
                self.solar *= 0.20
            elif self.shock_type == 3:
                self.cap_limit = 0.55
        else:
            self.cap_limit = 0.72
        self.price = float(np.clip(0.20 + 0.85 * max(0.0, self.base_load - 0.25) - 0.30 * self.solar, 0.05, 1.0))

    def _get_obs(self) -> StepObs:
        n = self.n_agents
        stress = float(np.clip(self.base_load / max(0.2, self.cap_limit), 0.0, 1.0))
        headroom = float(np.clip(1.0 - stress, 0.0, 1.0))
        cur_shock = self.shock_type if (self.t >= self.shock_t and self.t < self.shock_t + 8) else 0
        phase = min(3, int(4 * self.t / self.horizon))
        peer_coop = float(np.mean(np.isin(self.last_actions, [1, 2, 3, 4])))
        dom_intent = int(np.bincount(self.last_intents, minlength=NUM_INTENTS).argmax())
        bal = float(np.clip(0.5 + 0.5 * (self.solar - stress), 0.0, 1.0))

        tokens = np.zeros((n, 12), dtype=np.int64)
        tokens[:, 0] = self.domain_id
        tokens[:, 1] = _bin5(stress)
        tokens[:, 2] = _bin5(headroom)
        tokens[:, 3] = cur_shock
        tokens[:, 4] = self.roles
        tokens[:, 5] = self.disps
        tokens[:, 6] = _bin5(self.backlog)
        tokens[:, 7] = _bin5(min(1.0, self.last_load))
        tokens[:, 8] = _bin5(peer_coop)
        tokens[:, 9] = dom_intent
        tokens[:, 10] = phase
        tokens[:, 11] = _bin5(bal)

        # Continuous scalars: [base_load, price, solar, cap_limit, stress, soc, backlog, deadline_urg]
        cont = np.zeros((n, CONT_DIM), dtype=np.float32)
        cont[:, 0] = self.base_load
        cont[:, 1] = self.price
        cont[:, 2] = self.solar
        cont[:, 3] = self.cap_limit
        cont[:, 4] = stress
        cont[:, 5] = self.soc
        cont[:, 6] = self.backlog
        cont[:, 7] = self.deadline_urg

        mask = np.ones((n, NUM_ACTIONS), dtype=bool)
        mask[self.soc < 0.12, 3] = False  # cannot discharge empty battery
        mask[self.soc > 0.96, 5] = False  # cannot overcharge full battery
        salience = np.abs(self.soc[:, None] - self.soc[None, :]) + (self.last_actions == 0)[None, :].astype(np.float32) * 0.4
        peer_idx = self._default_peer_idx(salience)
        return StepObs(self.domain_id, tokens, cont, mask, peer_idx, self.t, self.horizon)

    def step(
        self,
        actions: np.ndarray,
        intents: Optional[np.ndarray] = None,
    ) -> Tuple[StepObs, float, np.ndarray, bool, Dict[str, float]]:
        actions = np.asarray(actions, dtype=np.int64)
        if intents is None:
            intents = np.clip(actions, 0, NUM_INTENTS - 1)
        n = self.n_agents

        # Action net grid draw per agent
        draw_map = np.array([0.42, 0.14, 0.04, -0.34, -0.06, 0.24], dtype=np.float32)
        net_draws = draw_map[actions].copy()
        # Gate discharge by available battery
        for i in range(n):
            if actions[i] == 3 and self.soc[i] < 0.12:
                net_draws[i] = 0.0
            if actions[i] == 5 and self.soc[i] > 0.96:
                net_draws[i] = 0.0

        agg_agent_load = float(np.mean(net_draws))
        total_load = max(0.0, self.base_load + agg_agent_load - 0.28 * self.solar)
        self.last_load = total_load
        self.peak_load = max(self.peak_load, total_load)
        overload = max(0.0, total_load - self.cap_limit)
        if overload > 0.0:
            self.overload_steps += 1

        indiv_r = np.zeros(n, dtype=np.float32)
        for i in range(n):
            a = actions[i]
            if a == 0:
                served = min(self.backlog[i], 0.28)
                self.backlog[i] -= served
                indiv_r[i] = 0.30 * served / 0.28 - 0.28 * self.price + 0.12 * self.deadline_urg[i]
            elif a == 1:
                served = min(self.backlog[i], 0.12)
                self.backlog[i] -= served
                indiv_r[i] = 0.16 * served / 0.12 + 0.10 * self.price - 0.08 * self.deadline_urg[i]
            elif a == 2:
                indiv_r[i] = 0.14 * self.price - 0.16 * self.deadline_urg[i]
            elif a == 3:
                if self.soc[i] >= 0.12:
                    self.soc[i] = max(0.0, self.soc[i] - 0.16)
                    self.share_count += 1.0
                    indiv_r[i] = 0.26 * self.price + 0.22 * (1.0 if total_load > self.cap_limit * 0.9 else 0.0)
            elif a == 4:
                self.backlog[i] = min(1.0, self.backlog[i] + 0.04)
                indiv_r[i] = 0.18 * self.price - 0.14 * self.backlog[i]
            elif a == 5:
                if self.soc[i] <= 0.96:
                    self.soc[i] = min(1.0, self.soc[i] + 0.18)
                    indiv_r[i] = 0.28 * self.solar - 0.20 * self.price

            # New household demand arrives
            self.backlog[i] = float(np.clip(self.backlog[i] + self.rng.uniform(0.04, 0.11), 0.0, 1.0))
            self.deadline_urg[i] = float(np.clip(0.65 * self.backlog[i] + 0.25 * (self.t / self.horizon), 0.0, 1.0))

        unmet = float(np.mean(np.maximum(0.0, self.backlog - 0.55)))
        self.unmet_sum += unmet
        team_r = float(
            np.mean(indiv_r)
            - 2.60 * (overload ** 2)
            - 0.65 * overload
            - 0.40 * unmet
        )

        self.last_actions = actions.copy()
        self.last_intents = intents.copy()
        self.t += 1
        self._update_exogenous()
        done = self.t >= self.horizon
        info = {
            "peak_load": self.peak_load,
            "overload_rate": self.overload_steps / max(1, self.t),
            "unmet_demand": self.unmet_sum / max(1, self.t),
            "share_rate": self.share_count / max(1, self.t * n),
        }
        return self._get_obs(), team_r, indiv_r, done, info


def make_env(domain: str | int, n_agents: Optional[int] = None, horizon: Optional[int] = None) -> BaseCoopEnv:
    if isinstance(domain, int):
        domain = DOMAIN_NAMES[domain]
    if domain == "EvacCoop":
        return EvacCoopEnv(n_agents=n_agents or 24, horizon=horizon or 36)
    if domain == "CommonsShare":
        return CommonsShareEnv(n_agents=n_agents or 16, horizon=horizon or 28)
    if domain == "GridCoord":
        return GridCoordEnv(n_agents=n_agents or 20, horizon=horizon or 36)
    raise ValueError(f"Unknown domain: {domain}")


def cooperative_oracle_probs(obs: StepObs, temp: float = 0.70) -> np.ndarray:
    """Domain-grounded cooperative expert policy probabilities [N, 6]."""
    c = obs.cont
    roles = obs.tokens[:, 4]
    disps = obs.tokens[:, 5]
    n = c.shape[0]
    logits = np.zeros((n, NUM_ACTIONS), dtype=np.float32)

    if obs.domain_id == 0:  # EvacCoop
        haz_a, haz_b = c[:, 0], c[:, 1]
        load_a, load_b = c[:, 2], c[:, 3]
        urg = c[:, 4]
        prog = c[:, 5]
        # Prefer safer and less congested exit; split evenly when balanced
        logits[:, 0] = 1.8 - 3.6 * haz_a - 1.4 * load_a + 0.5 * (load_b - load_a)
        logits[:, 1] = 1.8 - 3.6 * haz_b - 1.4 * load_b + 0.5 * (load_a - load_b)
        logits[:, 2] = 0.2 + 2.2 * np.minimum(haz_a, haz_b) + 0.4 * (roles == 0)
        logits[:, 3] = 0.1 + 1.5 * np.maximum(load_a, load_b) * (roles != 0) + 0.4 * (disps == 0)
        logits[:, 4] = -0.2 + 1.8 * (roles >= 2) * (1.0 - prog) + 0.7 * (disps == 0)
        logits[:, 5] = -0.3 + 2.0 * np.maximum(haz_a, haz_b) * (roles == 3) + 1.1 * (np.maximum(haz_a, haz_b) > 0.55)
        # Small tie-breaking diversity across agent indices to avoid herding
        logits[:, 0] += 0.35 * ((np.arange(n) % 2) == 0)
        logits[:, 1] += 0.35 * ((np.arange(n) % 2) == 1)

    elif obs.domain_id == 1:  # CommonsShare
        stock, regen, coop, norm_a = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        scarcity, need = c[:, 4], c[:, 5]
        logits[:, 0] = -0.3 + 2.3 * scarcity - 0.8 * need
        logits[:, 1] = 0.8 + 1.3 * scarcity + 0.5 * need
        logits[:, 2] = 1.4 * stock + 0.7 * need - 1.5 * scarcity
        logits[:, 3] = -1.2 + 0.9 * (disps == 2) * stock - 2.6 * scarcity - 1.2 * norm_a
        logits[:, 4] = -0.1 + 2.1 * scarcity * (disps == 0) + 1.1 * (1.0 - coop) + 0.8 * (roles == 3)
        logits[:, 5] = -0.4 + 2.2 * (1.0 - coop) + 1.2 * scarcity * (roles >= 2)

    elif obs.domain_id == 2:  # GridCoord
        load, price, solar, cap = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        stress, soc, backlog, urg = c[:, 4], c[:, 5], c[:, 6], c[:, 7]
        logits[:, 0] = 1.2 + 1.6 * urg + 0.8 * solar - 2.8 * stress - 1.2 * price
        logits[:, 1] = 0.6 + 1.4 * stress - 0.4 * urg + 0.4 * ((np.arange(n) % 2) == 0)
        logits[:, 2] = 0.2 + 1.8 * stress - 1.1 * urg + 0.4 * ((np.arange(n) % 2) == 1)
        logits[:, 3] = -0.3 + 2.6 * (stress > 0.75) * (soc > 0.20) + 1.4 * price * (soc > 0.35) - 2.0 * (soc < 0.15)
        logits[:, 4] = -0.2 + 1.7 * stress * (backlog < 0.5) + 0.7 * (disps == 0) * stress
        logits[:, 5] = -0.4 + 2.8 * solar * (1.0 - soc) - 1.8 * stress

    return _softmax(logits, obs.action_mask, temp=temp)


def selfish_baseline_probs(obs: StepObs, temp: float = 0.75) -> np.ndarray:
    """Short-sighted self-interested baseline (ignores team congestion/commons/peak)."""
    c = obs.cont
    n = c.shape[0]
    logits = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
    if obs.domain_id == 0:
        logits[:, 0] = 2.0 - 1.2 * c[:, 0]
        logits[:, 1] = 1.8 - 1.2 * c[:, 1]
        logits[:, 2] = 0.3
        logits[:, 3] = -1.5
        logits[:, 4] = -1.8
        logits[:, 5] = -1.5
    elif obs.domain_id == 1:
        logits[:, 0] = -1.4
        logits[:, 1] = 0.0
        logits[:, 2] = 0.8 + 0.5 * c[:, 5]
        logits[:, 3] = 2.1 + 0.8 * c[:, 5]
        logits[:, 4] = -1.8
        logits[:, 5] = -1.5
    elif obs.domain_id == 2:
        logits[:, 0] = 2.1 + 1.2 * c[:, 7]
        logits[:, 1] = 0.2
        logits[:, 2] = -0.5
        logits[:, 3] = -1.5
        logits[:, 4] = -1.2
        logits[:, 5] = 0.8 * c[:, 2]
    return _softmax(logits, obs.action_mask, temp=temp)


def random_rule_action(obs: StepObs, rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
    n = probs.shape[0]
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        p = probs[i]
        p = p / np.maximum(p.sum(), 1e-12)
        out[i] = int(rng.choice(NUM_ACTIONS, p=p))
    return out


def generate_counterfactual_batch(
    obs: StepObs,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create paired counterfactual observations changing ONE causal variable.

    Returns:
      tokens_cf [N, 12], cont_cf [N, 8], mask_cf [N, 6],
      target_probs_base [N, 6], target_probs_cf [N, 6]
    """
    tokens_cf = obs.tokens.copy()
    cont_cf = obs.cont.copy()
    mask_cf = obs.action_mask.copy()
    base_probs = cooperative_oracle_probs(obs, temp=0.65)

    d = obs.domain_id
    if d == 0:  # EvacCoop: flip hazard A or B high, or double load imbalance
        mode = int(rng.integers(0, 3))
        if mode == 0:
            cont_cf[:, 0] = np.clip(cont_cf[:, 0] + 0.65, 0.0, 1.0)
            tokens_cf[:, 3] = 1
        elif mode == 1:
            cont_cf[:, 1] = np.clip(cont_cf[:, 1] + 0.65, 0.0, 1.0)
            tokens_cf[:, 3] = 2
        else:
            cont_cf[:, 2] = np.clip(cont_cf[:, 2] + 0.70, 0.0, 1.5)
            tokens_cf[:, 7] = _bin5(np.clip(cont_cf[:, 2], 0.0, 1.0))
        tokens_cf[:, 1] = _bin5(np.clip(np.maximum(cont_cf[:, 0], cont_cf[:, 1]), 0.0, 1.0))

    elif d == 1:  # CommonsShare: drop stock sharply or drop peer cooperation
        mode = int(rng.integers(0, 2))
        if mode == 0:
            cont_cf[:, 0] = np.clip(cont_cf[:, 0] - 0.50, 0.05, 1.0)
            cont_cf[:, 4] = 1.0 - cont_cf[:, 0]
            tokens_cf[:, 1] = _bin5(cont_cf[:, 4])
            tokens_cf[:, 2] = _bin5(cont_cf[:, 0])
            tokens_cf[:, 3] = 2
        else:
            cont_cf[:, 2] = np.clip(cont_cf[:, 2] - 0.45, 0.0, 1.0)
            tokens_cf[:, 8] = _bin5(cont_cf[:, 2])
            tokens_cf[:, 3] = 3

    elif d == 2:  # GridCoord: spike stress/price or boost solar surplus
        mode = int(rng.integers(0, 2))
        if mode == 0:
            cont_cf[:, 0] = np.clip(cont_cf[:, 0] + 0.42, 0.0, 1.1)
            cont_cf[:, 4] = np.clip(cont_cf[:, 0] / np.maximum(0.2, cont_cf[:, 3]), 0.0, 1.2)
            cont_cf[:, 1] = np.clip(cont_cf[:, 1] + 0.35, 0.0, 1.0)
            tokens_cf[:, 1] = _bin5(np.clip(cont_cf[:, 4], 0.0, 1.0))
            tokens_cf[:, 3] = 1
        else:
            cont_cf[:, 2] = np.clip(cont_cf[:, 2] + 0.55, 0.0, 1.0)
            cont_cf[:, 0] = np.clip(cont_cf[:, 0] - 0.25, 0.1, 1.0)
            cont_cf[:, 4] = np.clip(cont_cf[:, 0] / np.maximum(0.2, cont_cf[:, 3]), 0.0, 1.2)
            tokens_cf[:, 1] = _bin5(np.clip(cont_cf[:, 4], 0.0, 1.0))

    cf_obs = StepObs(obs.domain_id, tokens_cf, cont_cf, mask_cf, obs.peer_idx, obs.t, obs.horizon)
    cf_probs = cooperative_oracle_probs(cf_obs, temp=0.65)
    return tokens_cf, cont_cf, mask_cf, base_probs, cf_probs

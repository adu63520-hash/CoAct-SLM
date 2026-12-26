"""Unified three-domain cooperative multi-agent environments."""

from .unified_envs import (
    DOMAIN_NAMES,
    NUM_ACTIONS,
    NUM_INTENTS,
    DISCRETE_FIELD_SIZES,
    CONT_DIM,
    EvacCoopEnv,
    CommonsShareEnv,
    GridCoordEnv,
    make_env,
    cooperative_oracle_probs,
    selfish_baseline_probs,
    random_rule_action,
    generate_counterfactual_batch,
)

__all__ = [
    "DOMAIN_NAMES",
    "NUM_ACTIONS",
    "NUM_INTENTS",
    "DISCRETE_FIELD_SIZES",
    "CONT_DIM",
    "EvacCoopEnv",
    "CommonsShareEnv",
    "GridCoordEnv",
    "make_env",
    "cooperative_oracle_probs",
    "selfish_baseline_probs",
    "random_rule_action",
    "generate_counterfactual_batch",
]

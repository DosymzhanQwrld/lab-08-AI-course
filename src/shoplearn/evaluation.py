"""What ``evaluate`` and ``compare`` report, as plain dicts ready for ``json.dumps``."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .lab08_core import (ShopParams, compare_strategies, greedy_policy, legal_mask,
                         run_value_iteration, score_policy)
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, TrainingState


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of the table: SHA-256 of its little-endian float64 bytes, row by row."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def optimum(params: ShopParams) -> float:
    """Score of the value-iteration policy, computed with our ``bellman_backup``."""
    return run_value_iteration(params, GAMMA, bellman_backup).score


def evaluate(state: TrainingState) -> dict[str, Any]:
    """How good the greedy policy of the saved table is, against the optimum."""
    params = state.settings.params()
    policy = greedy_policy(state.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    best = optimum(params)
    return {
        "days_trained": state.days_trained,
        "fee": state.settings.fee,
        "seed": state.settings.seed,
        "score": score,
        "optimum": best,
        "regret": best - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(state.q),
        "alpha": state.settings.alpha,
        "half_life": "inf" if state.settings.half_life == float("inf") else state.settings.half_life,
        "epsilon": state.settings.epsilon,
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The three routes of Lab 07 on the shop with this fee, seeds ``0 .. n_seeds - 1``."""
    params = ShopParams(order_fixed_cost=fee)
    result = compare_strategies(params, GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update,
                                q_steps=days, seeds=tuple(range(n_seeds)))
    routes = [{"route": row["route"], "runs": row["runs"], "regret_mean": row["regret_mean"],
               "score_mean": row["score_mean"], "score_sd": row["score_sd"]}
              for row in result.rows()]
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": routes}

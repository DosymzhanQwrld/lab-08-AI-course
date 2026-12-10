"""Q-learning on the shop as a state that can stop after any day and continue later.

``lab08_core.run_q_learning`` runs its loop in one go and keeps everything in local variables.
Here the same loop is split in two: ``new_run`` does what happens before the first day, and
``train`` plays days on a ``TrainingState``. Everything the next day depends on lives in that
state, so ``train(s, a)`` followed by ``train(s, b)`` gives the same table, bit for bit, as
``train(s, a + b)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .lab08_core import InventoryEnv, ShopParams, legal_mask
from .learners import epsilon_greedy, q_update

GAMMA = 0.95
"""Discount factor, the same everywhere in the program."""


@dataclass
class Settings:
    """What defines a training run. Fixed for the whole run, over all sessions."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def params(self) -> ShopParams:
        """The shop of this run: the default shop with ``order_fixed_cost = fee``."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything needed to continue a run as if it had never stopped.

    Attributes:
        settings: The run's settings.
        days_trained: Days played over all sessions.
        q: Action values ``(states, actions)``, ``-inf`` where the order does not fit.
        visits: Updates so far of every (state, action) pair; they set the step size.
        env_state: ``InventoryEnv.get_state()``: stock, day of the episode, demand generator.
        agent_rng_state: State of the agent's exploration generator.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any]


def new_run(settings: Settings) -> TrainingState:
    """The state before the first day, set up exactly as ``run_q_learning`` sets it up."""
    params = settings.params()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings, 0, q, np.zeros(mask.shape), env.get_state(),
                         agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Play ``days`` more days of Q-learning on ``state`` and return the new state.

    The loop body is the one of ``run_q_learning``: choose, step, step size from the visit
    count, update, and reset the shop (keeping its demand stream) when the 100-day episode is
    cut off. ``state`` itself is not changed.
    """
    s = state.settings
    params = s.params()
    mask = legal_mask(params)
    q = state.q.copy()
    visits = state.visits.copy()
    env = InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state

    current = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, current, s.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[current, action] / s.half_life)
        visits[current, action] += 1
        q_update(q, current, action, reward, next_state, step, GAMMA, mask)
        current = next_state
        if terminated or truncated:
            current, _ = env.reset()  # seed=None keeps the demand stream going

    return TrainingState(s, state.days_trained + days, q, visits, env.get_state(),
                         agent_rng.bit_generator.state)

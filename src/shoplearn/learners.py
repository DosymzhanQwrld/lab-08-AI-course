"""The three learning functions of Lab 07: one value-iteration backup and two Q-learning steps.

They are plugged into the drivers of ``lab08_core`` (``run_value_iteration``,
``run_q_learning``, ``compare_strategies``) and into the training loop of ``shoplearn.training``.
Illegal (state, action) pairs, where the order does not fit on the shelf, are marked by ``mask``
and are never chosen or updated.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead of value iteration for every (state, action) pair.

    ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table of shape ``(actions, states, states)``.
        reward: Expected rewards of shape ``(states, actions)``.
        mask: Boolean ``(states, actions)``, True where the order fits.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``, ``-inf`` on illegal actions.
    """
    expected_next = (p_next @ v).T  # (actions, states) -> (states, actions)
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the greedy one.

    The generator is used the same way on every call (one ``random()``, plus one ``integers()``
    when exploring), so a seed fixes the whole sequence of choices. Ties in the greedy choice go
    to the smaller order.

    Args:
        q: Action values, shape ``(states, actions)``.
        state: Current stock.
        epsilon: Probability of exploring, in ``[0, 1]``.
        mask: Boolean ``(states, actions)``, True where the order fits.
        rng: The agent's own random generator.

    Returns:
        The order size.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move ``q[state, action]`` a step ``alpha`` towards the Q-learning target, in place.

    The target is ``reward + gamma * max_a2 q[next_state, a2]`` over legal ``a2``. It always
    bootstraps: the shop has no terminal state, an episode end is a truncation.
    """
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])

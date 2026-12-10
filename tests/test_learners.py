"""The three Lab 07 functions, against the checks supplied in lab08_core."""

import numpy as np

from shoplearn.lab08_core import (ShopParams, check_bellman_backup, check_q_learning,
                                  legal_mask, run_value_iteration)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_passes_supplied_check():
    check_bellman_backup(bellman_backup)


def test_bellman_backup_with_delivery_fee():
    check_bellman_backup(bellman_backup, ShopParams(order_fixed_cost=200))


def test_q_learning_functions_pass_supplied_check():
    check_q_learning(epsilon_greedy, q_update)


def test_greedy_ties_go_to_smaller_order():
    mask = legal_mask(ShopParams())
    q = np.where(mask, 1.0, -np.inf)
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 0


def test_never_picks_an_order_that_does_not_fit():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)  # illegal entries hold 0, higher than nothing legal
    q[~mask] = 1e9
    rng = np.random.default_rng(1)
    for eps in (0.0, 0.5, 1.0):
        assert all(mask[10, epsilon_greedy(q, 10, eps, mask, rng)] for _ in range(200))


def test_value_iteration_converges():
    result = run_value_iteration(ShopParams(order_fixed_cost=200), 0.95, bellman_backup)
    assert np.isfinite(result.score)

"""Shared helpers: run the program as a stranger would, and a reference Q table."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from shoplearn.lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA


def run_cli(*args: object) -> subprocess.CompletedProcess[str]:
    """``python -m shoplearn ARGS`` in a fresh interpreter."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          capture_output=True, text=True, timeout=300)


def reference_q(fee: int, days: int, seed: int, alpha: float = 0.5, half_life: float = 50.0,
                epsilon: float = 0.2) -> np.ndarray:
    """The table that ``lab08_core.run_q_learning`` ends with (it does not return it, so the
    update function catches a reference to it)."""
    box: dict[str, np.ndarray] = {}

    def update(q, *rest):
        box["q"] = q
        q_update(q, *rest)

    run_q_learning(ShopParams(order_fixed_cost=fee), GAMMA, days, seed, epsilon_greedy, update,
                   alpha, half_life, epsilon)
    return box["q"]


@pytest.fixture
def cli():
    return run_cli


@pytest.fixture
def trained(tmp_path: Path) -> Path:
    """A checkpoint of 300 days, fee 200, seed 1, made by the program itself."""
    path = tmp_path / "trained.ckpt"
    result = run_cli("train", "--fee", 200, "--days", 300, "--seed", 1, "--out", path)
    assert result.returncode == 0, result.stderr
    return path

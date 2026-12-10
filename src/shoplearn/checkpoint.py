"""Writing a ``TrainingState`` to a JSON checkpoint file.

The file is plain JSON so that a person can open it and see what the run remembers. Floats
are written with ``repr``, which Python reads back to the identical bits, so the table survives
the round trip exactly. JSON has no infinity: ``-inf`` entries of ``q`` (orders that do not fit)
are written as ``null``, and an infinite half-life as the string ``"inf"``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .training import TrainingState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


def _float_out(x: float) -> float | str:
    """A float as JSON: infinities become strings."""
    return "inf" if x == float("inf") else float(x)


def to_dict(state: TrainingState) -> dict[str, Any]:
    """The state as plain JSON values."""
    s = state.settings
    q = [[None if np.isneginf(x) else float(x) for x in row] for row in state.q]
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _float_out(s.half_life), "epsilon": s.epsilon},
        "days_trained": state.days_trained,
        "q": q,
        "visits": state.visits.astype(int).tolist(),
        "env_state": state.env_state,
        "agent_rng_state": state.agent_rng_state,
    }


def save(state: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint atomically.

    The text goes to a temporary file in the same folder, which then replaces ``path`` in one
    step. A crash half-way leaves the old file intact instead of a truncated one.
    """
    target = Path(path)
    text = json.dumps(to_dict(state), allow_nan=False, indent=1)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                               dir=target.parent if str(target.parent) else ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

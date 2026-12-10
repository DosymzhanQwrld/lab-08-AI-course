"""Writing a ``TrainingState`` to a JSON checkpoint file and reading it back.

The file is plain JSON so that a person can open it and see what the run remembers. Floats
are written with ``repr``, which Python reads back to the identical bits, so the table survives
the round trip exactly. JSON has no infinity: ``-inf`` entries of ``q`` (orders that do not fit)
are written as ``null``, and an infinite half-life as the string ``"inf"``.

A checkpoint carries the SHA-256 of its own content (``checksum``), so damage that still parses
as JSON, such as an edited number, is detected as well as a truncated file. ``load`` checks
everything it reads and raises ``CheckpointError`` with a short message; it never returns a
state that could make training crash or silently diverge.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .lab08_core import InventoryEnv, legal_mask
from .training import Settings, TrainingState

FORMAT_NAME = "shoplearn-checkpoint"
FORMAT_VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that cannot be used. The message says why, in one line."""


# --- writing ----------------------------------------------------------------------------------

def _float_out(x: float) -> float | str:
    """A float as JSON: infinities become strings."""
    return "inf" if x == math.inf else float(x)


def _checksum(payload: dict[str, Any]) -> str:
    """SHA-256 of the payload in a canonical spelling (independent of indentation)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def to_dict(state: TrainingState) -> dict[str, Any]:
    """The state as plain JSON values, with its checksum."""
    s = state.settings
    q = [[None if np.isneginf(x) else float(x) for x in row] for row in state.q]
    payload = {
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
    return {**payload, "checksum": _checksum(payload)}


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


# --- reading ----------------------------------------------------------------------------------

def _int(value: Any, what: str, low: int = 0) -> int:
    """``value`` as an integer ``>= low`` (``bool`` and floats are refused)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise CheckpointError(f"{what} must be an integer >= {low}")
    return value


def _float(value: Any, what: str, allow_inf: bool = False) -> float:
    """``value`` as a finite float (or ``inf`` when written as ``"inf"`` and allowed)."""
    if allow_inf and value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CheckpointError(f"{what} must be a number")
    return float(value)


def _settings(raw: Any) -> Settings:
    """The settings block, each value in the range the command line allows."""
    if not isinstance(raw, dict):
        raise CheckpointError("settings are missing")
    s = Settings(fee=_int(raw.get("fee"), "fee"), seed=_int(raw.get("seed"), "seed"),
                 alpha=_float(raw.get("alpha"), "alpha"),
                 half_life=_float(raw.get("half_life"), "half_life", allow_inf=True),
                 epsilon=_float(raw.get("epsilon"), "epsilon"))
    if not 0.0 < s.alpha <= 1.0 or not s.half_life > 0.0 or not 0.0 <= s.epsilon <= 1.0:
        raise CheckpointError("a saved setting is outside its allowed range")
    return s


def _table(raw: Any, mask: np.ndarray) -> np.ndarray:
    """``q``: a number on every legal pair, ``null`` on every illegal one."""
    if (not isinstance(raw, list) or len(raw) != mask.shape[0]
            or any(not isinstance(row, list) or len(row) != mask.shape[1] for row in raw)):
        raise CheckpointError(f"q must be a {mask.shape[0]} x {mask.shape[1]} table")
    q = np.full(mask.shape, -np.inf)
    for (s, a), legal in np.ndenumerate(mask):
        value = raw[s][a]
        if legal:
            q[s, a] = _float(value, f"q[{s}][{a}]")
        elif value is not None:
            raise CheckpointError(f"q[{s}][{a}] is an order that does not fit and must be null")
    return q


def from_dict(data: Any) -> TrainingState:
    """Check a parsed checkpoint and turn it into a ``TrainingState``.

    Raises:
        CheckpointError: If anything is missing, of the wrong kind or inconsistent.
    """
    if not isinstance(data, dict) or data.get("format") != FORMAT_NAME:
        raise CheckpointError("not a shoplearn checkpoint")
    version = data.get("version")
    if version != FORMAT_VERSION:
        raise CheckpointError(
            f"checkpoint format version {version!r} is not supported (this program reads "
            f"version {FORMAT_VERSION})")
    payload = {k: v for k, v in data.items() if k != "checksum"}
    try:
        intact = data.get("checksum") == _checksum(payload)
    except (TypeError, ValueError):
        intact = False
    if not intact:
        raise CheckpointError("checkpoint is damaged (checksum does not match its content)")

    settings = _settings(data.get("settings"))
    params = settings.params()
    mask = legal_mask(params)
    days = _int(data.get("days_trained"), "days_trained")
    q = _table(data.get("q"), mask)

    visits_raw = data.get("visits")
    try:
        visits = np.array(visits_raw, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        raise CheckpointError("visits must be a table of integers") from None
    if (visits.shape != mask.shape or not all(
            isinstance(x, int) and not isinstance(x, bool) for row in visits_raw for x in row)
            or (visits < 0).any() or visits[~mask].any()):
        raise CheckpointError("visits must be a table of non-negative integers on legal orders")
    if int(visits.sum()) != days:
        raise CheckpointError("visits do not add up to days_trained")

    try:
        InventoryEnv(params).set_state(data.get("env_state"))
    except (ValueError, TypeError, AttributeError) as exc:
        raise CheckpointError("the saved shop state is invalid") from exc
    if data["env_state"].get("stock") is None or data["env_state"].get("rng") is None:
        raise CheckpointError("the saved shop state is invalid")

    agent_state = data.get("agent_rng_state")
    try:
        np.random.default_rng(0).bit_generator.state = agent_state
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise CheckpointError("the saved exploration generator state is invalid") from exc

    return TrainingState(settings, days, q, visits.astype(float), data["env_state"], agent_state)


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read and check a checkpoint file.

    Raises:
        CheckpointError: If the file is missing, unreadable, not JSON (a truncated file is not),
            of an unsupported version or damaged.
    """
    if Path(path).is_dir():
        raise CheckpointError(f"checkpoint {str(path)!r} is a folder, not a file")
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {str(path)!r} does not exist") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint {str(path)!r}: {exc}") from None
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise CheckpointError(
            f"checkpoint {str(path)!r} is damaged or truncated (not valid JSON)") from None
    return from_dict(data)


def _reject_constant(name: str) -> Any:
    """``json`` hook: refuse ``NaN`` / ``Infinity``, which the program never writes."""
    raise ValueError(name)


__all__ = ["CheckpointError", "FORMAT_VERSION", "from_dict", "load", "save", "to_dict"]

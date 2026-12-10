"""Reading and writing checkpoints: exact round trip, and every kind of bad file refused."""

import json

import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, new_run, train


@pytest.fixture
def state():
    return train(new_run(Settings(fee=200, seed=2, half_life=float("inf"))), 150)


def test_round_trip_is_exact(tmp_path, state):
    path = tmp_path / "a.ckpt"
    checkpoint.save(state, path)
    back = checkpoint.load(path)
    assert back.q.tobytes() == state.q.tobytes()
    assert back.visits.tobytes() == state.visits.tobytes()
    assert back.settings == state.settings
    assert back.days_trained == state.days_trained
    assert back.env_state == state.env_state
    assert back.agent_rng_state == state.agent_rng_state


def test_file_is_strict_json(tmp_path, state):
    path = tmp_path / "a.ckpt"
    checkpoint.save(state, path)
    json.loads(path.read_text(), parse_constant=lambda name: pytest.fail(name))


def _tampered(state, **changes):
    data = checkpoint.to_dict(state)
    data.update(changes)
    data.pop("checksum")
    return {**data, "checksum": checkpoint._checksum(data)}  # re-signed: only content checks


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        checkpoint.load(tmp_path / "nope.ckpt")


def test_folder_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError, match="folder"):
        checkpoint.load(tmp_path)


@pytest.mark.parametrize("cut", [0, 1, 100, -2])
def test_truncated_file(tmp_path, state, cut):
    path = tmp_path / "a.ckpt"
    checkpoint.save(state, path)
    text = path.read_text()
    path.write_text(text[:cut] if cut >= 0 else text[:cut])
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_edited_number_breaks_checksum(tmp_path, state):
    path = tmp_path / "a.ckpt"
    data = checkpoint.to_dict(state)
    data["q"][0][0] += 1.0
    path.write_text(json.dumps(data))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_unknown_version(state):
    with pytest.raises(CheckpointError, match="version 2"):
        checkpoint.from_dict({**checkpoint.to_dict(state), "version": 2})


def test_not_a_checkpoint():
    for data in ([1, 2], {"format": "other"}, "text", None):
        with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
            checkpoint.from_dict(data)


@pytest.mark.parametrize("field, value, message", [
    ("days_trained", 5, "add up"),
    ("days_trained", -1, "days_trained"),
    ("q", [[0.0] * 11] * 11, "does not fit"),
    ("q", [[0.0] * 11] * 3, "table"),
    ("visits", [[0] * 11] * 11, "add up"),
    ("settings", {"fee": 200, "seed": 2, "alpha": 2.0, "half_life": 50.0, "epsilon": 0.2},
     "range"),
    ("settings", {"fee": -5, "seed": 2, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}, "fee"),
    ("env_state", {"stock": 99, "day": 0, "rng": None}, "shop state"),
    ("agent_rng_state", {"bit_generator": "nonsense"}, "exploration"),
])
def test_inconsistent_content_is_refused(state, field, value, message):
    with pytest.raises(CheckpointError, match=message):
        checkpoint.from_dict(_tampered(state, **{field: value}))


def test_failed_save_leaves_old_file(tmp_path, state, monkeypatch):
    path = tmp_path / "a.ckpt"
    checkpoint.save(state, path)
    before = path.read_bytes()

    def broken_dumps(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.os, "replace", broken_dumps)
    with pytest.raises(OSError):
        checkpoint.save(train(state, 10), path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left behind

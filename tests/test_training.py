"""The part that remembers: training in pieces must equal training in one go, bit for bit."""

import time

import pytest

from shoplearn import checkpoint
from shoplearn.training import Settings, new_run, train

from conftest import reference_q


@pytest.mark.parametrize("fee, days, seed, alpha, half_life, epsilon", [
    (0, 1, 0, 0.5, 50.0, 0.2),
    (200, 100, 3, 0.5, 50.0, 0.2),            # ends exactly at an episode boundary
    (200, 250, 1, 0.3, float("inf"), 0.1),     # constant step size
    (50, 1000, 7, 1.0, 5.0, 1.0),              # pure exploration
])
def test_one_go_equals_run_q_learning(fee, days, seed, alpha, half_life, epsilon):
    ours = train(new_run(Settings(fee, seed, alpha, half_life, epsilon)), days).q
    assert ours.tobytes() == reference_q(fee, days, seed, alpha, half_life, epsilon).tobytes()


@pytest.mark.parametrize("parts", [[1, 1], [99, 1], [100, 100], [37, 63, 200], [1, 299]])
def test_pieces_equal_one_go_in_memory(parts):
    settings = Settings(fee=200, seed=4)
    state = new_run(settings)
    for days in parts:
        state = train(state, days)
    whole = train(new_run(settings), sum(parts))
    assert state.q.tobytes() == whole.q.tobytes()
    assert state.days_trained == sum(parts)


@pytest.mark.parametrize("parts", [[1, 1], [100, 100], [37, 63, 200]])
def test_pieces_equal_one_go_through_files(tmp_path, parts):
    """Each piece reloads the previous one from disk, as a new session would."""
    settings = Settings(fee=200, seed=4, alpha=0.3, half_life=float("inf"), epsilon=0.1)
    path = tmp_path / "run.ckpt"
    checkpoint.save(train(new_run(settings), parts[0]), path)
    for days in parts[1:]:
        checkpoint.save(train(checkpoint.load(path), days), path)
    whole = train(new_run(settings), sum(parts))
    loaded = checkpoint.load(path)
    assert loaded.q.tobytes() == whole.q.tobytes()
    assert loaded.settings == settings


def test_train_does_not_change_its_input():
    state = train(new_run(Settings(fee=0, seed=0)), 50)
    before = state.q.copy()
    train(state, 50)
    assert state.q.tobytes() == before.tobytes() and state.days_trained == 50


def test_resume_does_not_replay_earlier_days():
    """Resuming 10 days after 20000 must be far cheaper than redoing all 20010."""
    long_run = train(new_run(Settings(fee=200, seed=0)), 20_000)
    started = time.perf_counter()
    train(long_run, 10)
    resume_time = time.perf_counter() - started
    started = time.perf_counter()
    train(new_run(Settings(fee=200, seed=0)), 20_010)
    replay_time = time.perf_counter() - started
    assert resume_time < replay_time / 20

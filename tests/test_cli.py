"""The program run as a stranger runs it: ``python -m shoplearn ...`` in a new process."""

import hashlib
import json

import numpy as np
import pytest

from shoplearn import checkpoint

from conftest import reference_q


# --- train / resume ---------------------------------------------------------------------------

def test_train_then_resume_equals_one_go(cli, tmp_path):
    split, whole = tmp_path / "split.ckpt", tmp_path / "whole.ckpt"
    assert cli("train", "--fee", 200, "--days", 120, "--seed", 3, "--out", split).returncode == 0
    r = cli("train", "--fee", 200, "--days", 180, "--seed", 3, "--resume", split, "--out", split)
    assert r.returncode == 0, r.stderr
    assert cli("train", "--fee", 200, "--days", 300, "--seed", 3, "--out", whole).returncode == 0
    assert checkpoint.load(split).q.tobytes() == checkpoint.load(whole).q.tobytes()
    assert checkpoint.load(split).days_trained == 300


def test_resume_keeps_saved_settings(cli, tmp_path):
    path = tmp_path / "a.ckpt"
    cli("train", "--fee", 0, "--days", 50, "--seed", 1, "--alpha", 0.3, "--half-life", "inf",
        "--epsilon", 0.1, "--out", path)
    r = cli("train", "--fee", 0, "--days", 50, "--seed", 1, "--resume", path, "--out", path)
    assert r.returncode == 0, r.stderr
    expected = reference_q(0, 100, 1, 0.3, float("inf"), 0.1)
    assert checkpoint.load(path).q.tobytes() == expected.tobytes()


def test_same_command_same_table(cli, tmp_path):
    a, b = tmp_path / "a.ckpt", tmp_path / "b.ckpt"
    for path in (a, b):
        cli("train", "--fee", 100, "--days", 200, "--seed", 9, "--out", path)
    assert a.read_bytes() == b.read_bytes()


# --- evaluate / compare -----------------------------------------------------------------------

def test_evaluate_prints_one_json_object(cli, trained):
    r = cli("evaluate", trained)
    assert r.returncode == 0 and r.stderr == ""
    assert len(r.stdout.strip().splitlines()) == 1
    out = json.loads(r.stdout)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"):
        assert key in out
    assert (out["days_trained"], out["fee"], out["seed"]) == (300, 200, 1)
    assert out["regret"] == pytest.approx(out["optimum"] - out["score"])
    assert out["regret"] >= -1e-6
    assert len(out["policy"]) == 11 and all(isinstance(a, int) for a in out["policy"])
    assert all(0 <= a <= 10 - s for s, a in enumerate(out["policy"]))


def test_evaluate_hash_matches_run_q_learning(cli, trained):
    out = json.loads(cli("evaluate", trained).stdout)
    q = reference_q(200, 300, 1)
    assert out["q_sha256"] == hashlib.sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def test_compare_prints_three_routes(cli):
    r = cli("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert (out["fee"], out["days"], out["n_seeds"]) == (200, 500, 2)
    assert [route["route"] for route in out["routes"]] == [
        "order-up-to sweep", "value iteration", "Q-learning"]
    for route in out["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= route.keys()
    assert out["routes"][1]["regret_mean"] == 0.0


# --- failures: non-zero exit, short message, no traceback, --out not written ------------------

def _assert_clean_failure(result, out_path=None, *words):
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert 0 < len(result.stderr.strip().splitlines()) <= 3
    for word in words:
        assert word in result.stderr
    if out_path is not None:
        assert not out_path.exists()


@pytest.mark.parametrize("args, word", [
    (["--days", 10, "--seed", 0], "--fee"),
    (["--fee", 0, "--seed", 0], "--days"),
    (["--fee", -1, "--days", 10, "--seed", 0], "--fee"),
    (["--fee", 0, "--days", 0, "--seed", 0], "--days"),
    (["--fee", 0, "--days", "ten", "--seed", 0], "--days"),
    (["--fee", 0, "--days", 10, "--seed", -1], "--seed"),
    (["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0], "--alpha"),
    (["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 1.5], "--alpha"),
    (["--fee", 0, "--days", 10, "--seed", 0, "--half-life", 0], "--half-life"),
    (["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 1.01], "--epsilon"),
    (["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", "nan"], "--epsilon"),
])
def test_bad_arguments(cli, tmp_path, args, word):
    out = tmp_path / "out.ckpt"
    _assert_clean_failure(cli("train", *args, "--out", out), out, word)


@pytest.mark.parametrize("flags, word", [
    (["--fee", 100, "--seed", 1], "--fee"),
    (["--fee", 200, "--seed", 2], "--seed"),
    (["--fee", 200, "--seed", 1, "--alpha", 0.4], "--alpha"),
    (["--fee", 200, "--seed", 1, "--half-life", "inf"], "--half-life"),
    (["--fee", 200, "--seed", 1, "--epsilon", 0.3], "--epsilon"),
])
def test_resume_mismatch(cli, tmp_path, trained, flags, word):
    out = tmp_path / "out.ckpt"
    r = cli("train", *flags, "--days", 5, "--resume", trained, "--out", out)
    _assert_clean_failure(r, out, word, "match")


def test_resume_with_matching_optional_settings_is_fine(cli, tmp_path, trained):
    out = tmp_path / "out.ckpt"
    r = cli("train", "--fee", 200, "--seed", 1, "--alpha", 0.5, "--half-life", 50,
            "--epsilon", 0.2, "--days", 5, "--resume", trained, "--out", out)
    assert r.returncode == 0, r.stderr


def _damaged(tmp_path, trained):
    text = trained.read_text()
    data = json.loads(text)
    edited = dict(data, days_trained=data["days_trained"] + 1)
    files = {
        "truncated": text[: len(text) // 2],
        "empty": "",
        "garbage": "\x00\x01 not json",
        "version": json.dumps({**data, "version": 99}),
        "edited": json.dumps(edited),
    }
    paths = {}
    for name, content in files.items():
        paths[name] = tmp_path / f"{name}.ckpt"
        paths[name].write_text(content)
    paths["missing"] = tmp_path / "missing.ckpt"
    return paths


@pytest.mark.parametrize("kind", ["truncated", "empty", "garbage", "version", "edited",
                                  "missing"])
def test_bad_checkpoint_on_resume(cli, tmp_path, trained, kind):
    path = _damaged(tmp_path, trained)[kind]
    out = tmp_path / "out.ckpt"
    r = cli("train", "--fee", 200, "--seed", 1, "--days", 5, "--resume", path, "--out", out)
    _assert_clean_failure(r, out)


@pytest.mark.parametrize("kind", ["truncated", "empty", "garbage", "version", "edited",
                                  "missing"])
def test_bad_checkpoint_on_evaluate(cli, tmp_path, trained, kind):
    r = cli("evaluate", _damaged(tmp_path, trained)[kind])
    _assert_clean_failure(r)
    assert r.stdout == ""


def test_failed_resume_into_same_file_keeps_it(cli, tmp_path, trained):
    before = trained.read_bytes()
    r = cli("train", "--fee", 999, "--seed", 1, "--days", 5, "--resume", trained, "--out", trained)
    _assert_clean_failure(r, None, "--fee")
    assert trained.read_bytes() == before


def test_out_in_missing_folder(cli, tmp_path):
    out = tmp_path / "no" / "such" / "a.ckpt"
    _assert_clean_failure(cli("train", "--fee", 0, "--days", 1, "--seed", 0, "--out", out), out,
                          "folder")


def test_out_is_a_folder(cli, tmp_path):
    _assert_clean_failure(cli("train", "--fee", 0, "--days", 1, "--seed", 0, "--out", tmp_path),
                          None, "folder")


def test_compare_needs_two_seeds(cli):
    _assert_clean_failure(cli("compare", "--fee", 0, "--days", 10, "--n-seeds", 1), None,
                          "--n-seeds")


def test_no_command(cli):
    _assert_clean_failure(cli())

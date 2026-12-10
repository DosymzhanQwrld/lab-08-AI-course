# shoplearn

[![tests](https://github.com/DosymzhanQwrld/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/DosymzhanQwrld/lab-08-AI-course/actions/workflows/tests.yml)

The Lab 07 Q-learner for the one-product shop, as a program that **remembers what it learned**.
`train` saves a checkpoint and can continue from it in a later session. Training in several
sessions gives exactly the same Q table, bit for bit, as training once, and the earlier days are
not replayed. `evaluate` scores the saved policy against the optimum, and `compare` runs the three
routes of Lab 07.

Lab 08 of the Reinforcement Learning course, Narxoz University. The assignment is in the
[template repository](https://github.com/unreal-kz/lab-08-AI-course). The design decisions are
in [DESIGN.md](DESIGN.md).

## Quick start (from a fresh clone)

You need **git** and **[uv](https://docs.astral.sh/uv/getting-started/installation/)**. uv
installs Python 3.12 and the pinned dependencies from `uv.lock` for you.

```bash
git clone https://github.com/DosymzhanQwrld/lab-08-AI-course.git
cd lab-08-AI-course
uv sync                         # Python 3.12 + numpy 2.3.5 + pytest 8.4.2, exactly as locked
uv run pytest                   # the tests (81 of them, about a minute)
```

Train for 2000 days, then continue for 1000 more in a second session, then evaluate:

```bash
uv run python -m shoplearn train --fee 200 --days 2000 --seed 0 --out shop.ckpt
uv run python -m shoplearn train --fee 200 --days 1000 --seed 0 --resume shop.ckpt --out shop.ckpt
uv run python -m shoplearn evaluate shop.ckpt
```

The last command prints one JSON object (shown here on several lines):

```json
{"days_trained": 3000, "fee": 200, "seed": 0,
 "score": 5432.083278649932, "optimum": 6065.478214693592, "regret": 633.39493604366,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180",
 "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}
```

`train --fee 200 --days 3000 --seed 0` in one session gives the same `q_sha256`.

Compare the three routes of Lab 07:

```bash
uv run python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

<details>
<summary>Without uv: pip</summary>

With Python 3.12 on your PATH:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy==2.3.5 pytest==8.4.2 -e .
python -m shoplearn --help
```
</details>

## Commands

The discount factor is γ = 0.95 everywhere.

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 |
| `--days` | days to train **in this run** | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint to write (may be the same file as `--resume`) | a path in an existing folder |
| `--resume` | checkpoint to continue from | an existing checkpoint |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |

Without `--resume`, the Q table is the one `run_q_learning` from `lab08_core` would end with.
With `--resume`, `--fee` and `--seed` must still be given and must match the checkpoint.
`--alpha`, `--half-life` and `--epsilon` are optional then, and if given they must match too.

### `evaluate FILE`

Prints one JSON object with `days_trained`, `fee`, `seed`, `score` (exact discounted value of the
greedy policy), `optimum` (value iteration), `regret`, `policy` (the order for stock 0 … 10),
`q_sha256` (fingerprint of the table) and the step-size settings.

### `compare --fee F --days N --n-seeds K`

Runs the order-up-to sweep, value iteration and Q-learning (N days) on seeds 0 … K−1 (K ≥ 2).
It prints one JSON object with the optimum and, for each route, `runs`, `regret_mean`,
`score_mean` and `score_sd`.

### Errors

A missing, truncated, damaged or newer-version checkpoint, an argument out of range, a resume
whose settings differ from the checkpoint, or an `--out` that cannot be written: in each case the
program prints **one line** on standard error and exits with code 1 (2 for a bad command line).
It shows no traceback and does not write `--out`.

## Layout

```
src/shoplearn/
  __main__.py     python -m shoplearn
  cli.py          the command line: parsing, checking, error messages
  training.py     the Q-learning loop as a state that can stop and continue
  checkpoint.py   JSON checkpoint: atomic save, checked load (format version, checksum)
  evaluation.py   what evaluate and compare report
  learners.py     my three Lab 07 functions
  lab08_core.py   supplied by the course, unchanged (moved into the package)
tests/            pytest: learners, training/resume, checkpoint files, the CLI end to end
.github/workflows/tests.yml   CI: the tests on Linux, Windows and macOS on every push
```

Checkpoints (`*.ckpt`) are ignored by git.

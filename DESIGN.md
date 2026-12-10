# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11) | Saved (`q`, `null` for orders that do not fit) | It is what was learned. It cannot be recomputed without replaying every day. |
| Visit count of every (state, action) | Saved (`visits`) | It sets the step size `alpha / (1 + n / half_life)` of the next update. Without it the next update would use the wrong step. |
| Stock on the shelf, day of the 100-day episode, demand generator | Saved (`env_state` = `InventoryEnv.get_state()`) | The next day's demand and the episode cut-off depend on them. |
| Agent's exploration generator | Saved (`agent_rng_state`, the PCG64 state) | The next epsilon-greedy choice depends on it. A generator re-seeded from `--seed` would repeat the first session's choices. |
| fee, seed, alpha, half-life, epsilon | Saved (`settings`) | A resume must use the same settings. The saved ones are checked against the command line. |
| Total days trained | Saved (`days_trained`) | `evaluate` reports it. It must also equal the sum of the visit counts, which catches an inconsistent file. |
| Format name, version, checksum | Saved | To refuse a file that is not ours, is from a format version this code does not read, or has been edited or damaged. |
| Shop parameters, legality mask, transition model | Recomputed | They follow from the fee alone (`ShopParams(order_fixed_cost=fee)`). |
| Greedy policy, score, optimum, regret, `q_sha256` | Recomputed by `evaluate` | They are functions of Q and the fee. Saving them would only make the file able to contradict itself. |

**Why not save only fee, seed and days and replay?** The program is deterministic, so replaying
`days_trained` days would rebuild the same table. But:

- **Cost.** Each session would cost all the days so far, not just the new ones. Training in K
  sessions of N days would cost N + 2N + … + KN = O(K²N) days instead of KN. The test
  `test_resume_does_not_replay_earlier_days` checks that resuming 10 days after 20 000 costs much
  less than redoing 20 010.
- **Fragility.** Replay only gives the same table if everything that produced it is still exactly
  the same: numpy's random streams, `lab08_core`, my three functions, the step-size schedule. Any
  bug fix in `learners.py` or a numpy upgrade would silently change a "saved" model. The
  checkpoint stores the result itself, so it stays valid when the code around it changes.
- **The assignment forbids it.** Resuming must not replay the earlier days.

## 2. Tools and storage

- **Checkpoint format: JSON**, one file, with a format version and a SHA-256 checksum of its own
  content. *Alternative:* NumPy `.npz` (or pickle). I chose JSON because a person can open it and
  see what the run remembers. It also reads back safely: unlike pickle, it never runs code from
  the file. And Python writes floats with `repr`, which reads back to the identical bits, so the
  table survives the round trip exactly (`test_round_trip_is_exact`). The generator states from
  `get_state()` are dicts of plain integers and already fit JSON. JSON has no infinity, so `-inf`
  in Q is written as `null` and an infinite half-life as `"inf"`. The file is written to a
  temporary file and then renamed over `--out` (`os.replace`), so a crash never leaves a
  half-written checkpoint.
- **Command line library: `argparse`** (standard library). *Alternative:* Click or Typer. Three
  sub-commands with numeric range checks are well within argparse, and it adds no dependency. The
  range checks are small `type=` functions. I override `ArgumentParser.error` so that a bad
  argument gives one line instead of the usage block.
- **Test tool: pytest.** *Alternative:* `unittest`. pytest's `parametrize` lets one test cover many
  split points, damaged files and bad arguments, and `tmp_path` gives each test its own folder for
  checkpoints. The CLI tests run `python -m shoplearn` in a new process, as the marking script
  will.
- **Dependency pinning: uv** with `pyproject.toml` (`numpy==2.3.5`, dev group `pytest==8.4.2`) and
  a committed `uv.lock`. *Alternative:* `pip` with `requirements.txt`. uv also installs the right
  Python (`.python-version` says 3.12), and the lock file pins every transitive package with
  hashes. `uv sync --locked` in CI fails if the lock and `pyproject.toml` disagree.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`), on every push and pull request, on
  Ubuntu, Windows and macOS with Python 3.12. It runs the test suite and then the README commands
  as a smoke test. *Alternative:* GitLab CI or a pre-commit hook only. The code is on GitHub, so
  Actions needs no extra account, and its results are visible next to each commit.

## 3. Failure behaviour

In every case below the program prints one line on stderr, shows no traceback, exits non-zero
and does not write `--out`.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `checkpoint '…' does not exist`, exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_bad_checkpoint_on_resume[missing]`, `…_on_evaluate[missing]` |
| Checkpoint truncated, empty or not JSON | `… is damaged or truncated (not valid JSON)`, exit 1 | `test_truncated_file`, `test_bad_checkpoint_on_resume[truncated/empty/garbage]` |
| Checkpoint edited (still valid JSON) | `checkpoint is damaged (checksum does not match …)`, exit 1 | `test_edited_number_breaks_checksum`, `test_bad_checkpoint_on_resume[edited]` |
| Unknown format version | `checkpoint format version 99 is not supported …`, exit 1 | `test_unknown_version`, `test_bad_checkpoint_on_resume[version]` |
| Not a shoplearn file / inconsistent content | `not a shoplearn checkpoint`, or which field is wrong, exit 1 | `test_not_a_checkpoint`, `test_inconsistent_content_is_refused` (9 cases) |
| Folder given as checkpoint | `… is a folder, not a file`, exit 1 | `test_folder_instead_of_file` |
| Missing or out-of-range argument (`--fee`, `--days`, `--seed`, `--alpha`, `--half-life`, `--epsilon`, `--n-seeds`, no command) | `argument --X: must be …`, exit 2 | `test_bad_arguments` (11 cases), `test_compare_needs_two_seeds`, `test_no_command` |
| Resume with different fee, seed, alpha, half-life or epsilon | `--X … does not match the checkpoint (…)`, exit 1 | `test_resume_mismatch` (5 cases) |
| Failed resume where `--out` is the `--resume` file | Error, and the old checkpoint is left byte for byte | `test_failed_resume_into_same_file_keeps_it` |
| `--out` in a folder that does not exist, or `--out` is a folder | Checked **before** training, exit 1 | `test_out_in_missing_folder`, `test_out_is_a_folder` |
| Crash while writing | The temporary file is removed and the old checkpoint is kept | `test_failed_save_leaves_old_file` |

**One failure not handled: two programs training into the same checkpoint at the same time.**
Each resumes from the same old state, and whichever renames its file last wins. The other's days
are lost without a message. Handling it would take a lock: create `FILE.lock` exclusively
(`os.open` with `O_CREAT | O_EXCL`) before reading, and remove it after the rename. Or store a
generation counter and refuse to overwrite a file whose counter has changed since it was read.

## 4. AI-use declaration

I used **Claude Code** (Anthropic, model Claude Opus 5.5) as a coding agent in the Claude desktop
app.

- **What I did myself:** created the repository from the template, cloned it, set up the uv
  project (`uv init`, `uv add` with the pinned versions), made the commits and pushed them, and
  reviewed and ran every step.
- **What the AI produced, at my request, step by step:** `src/shoplearn/learners.py` (the three
  Lab 07 functions, written to pass `check_bellman_backup` and `check_q_learning`),
  `training.py`, `checkpoint.py`, `cli.py`, `evaluation.py`, `__main__.py`, all files in
  `tests/`, `.github/workflows/tests.yml`, the pytest section of `pyproject.toml`, and drafts of
  this file and `README.md`. It also proposed moving `lab08_core.py` into the package (unchanged)
  so that it is importable from tests and from any folder.
- **How it was checked:** after each step the agent ran the program and checks against
  `lab08_core.run_q_learning` (the Q table must match bit for bit) and showed me the output. The
  numbers in `README.md` are ones the program printed. I can explain every line and re-run every
  command in the README.

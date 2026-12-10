"""The command line: ``python -m shoplearn train ...``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence

from . import checkpoint, evaluation
from .training import Settings, new_run, train


def _int_at_least(low: int) -> Callable[[str], int]:
    """An argparse type: an integer ``>= low``."""
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be an integer >= {low}, got {value}")
        return value
    return parse


def _float_in(check: Callable[[float], bool], allowed: str,
              allow_inf: bool = False) -> Callable[[str], float]:
    """An argparse type: a float for which ``check`` holds."""
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if math.isnan(value) or (math.isinf(value) and not allow_inf) or not check(value):
            raise argparse.ArgumentTypeError(f"must be {allowed}, got {text}")
        return value
    return parse


ALPHA = _float_in(lambda x: 0.0 < x <= 1.0, "in (0, 1]")
HALF_LIFE = _float_in(lambda x: x > 0.0, "> 0 (or inf)", allow_inf=True)
EPSILON = _float_in(lambda x: 0.0 <= x <= 1.0, "in [0, 1]")


def build_parser() -> argparse.ArgumentParser:
    """The parser with its sub-commands."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 07 shop, with checkpoints that resume exactly.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("train", help="learn and save a checkpoint")
    p.add_argument("--fee", type=_int_at_least(0), required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    p.add_argument("--days", type=_int_at_least(1), required=True,
                   help="days to train in this run, integer >= 1")
    p.add_argument("--seed", type=_int_at_least(0), required=True,
                   help="seed of the run, integer >= 0")
    p.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    p.add_argument("--resume", metavar="FILE", default=None,
                   help="continue from this checkpoint (may be the same file as --out)")
    p.add_argument("--alpha", type=ALPHA, default=None, help="first step size, default 0.5")
    p.add_argument("--half-life", type=HALF_LIFE, default=None,
                   help="step-size half-life in visits, default 50, 'inf' allowed")
    p.add_argument("--epsilon", type=EPSILON, default=None, help="exploration, default 0.2")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint (JSON)")
    p.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("compare", help="run the three routes of Lab 07 (JSON)")
    p.add_argument("--fee", type=_int_at_least(0), required=True,
                   help="delivery fee (order_fixed_cost), integer >= 0")
    p.add_argument("--days", type=_int_at_least(1), required=True,
                   help="days of Q-learning per seed, integer >= 1")
    p.add_argument("--n-seeds", type=_int_at_least(2), required=True,
                   help="seeds 0 .. K-1, integer >= 2")
    p.set_defaults(func=cmd_compare)
    return parser


class UsageError(Exception):
    """A command that cannot be carried out as given. The message says why."""


def _check_matches(args: argparse.Namespace, saved: Settings) -> None:
    """With ``--resume``: every setting given on the command line must equal the saved one."""
    given = {"--fee": (args.fee, saved.fee), "--seed": (args.seed, saved.seed),
             "--alpha": (args.alpha, saved.alpha),
             "--half-life": (args.half_life, saved.half_life),
             "--epsilon": (args.epsilon, saved.epsilon)}
    for flag, (value, stored) in given.items():
        if value is not None and value != stored:
            raise UsageError(f"{flag} {value:g} does not match the checkpoint ({stored:g}); "
                             f"a resumed run keeps the settings it started with")


def cmd_train(args: argparse.Namespace) -> int:
    """``train``: start or resume a run, play ``--days`` days, write ``--out``."""
    if args.resume is not None:
        state = checkpoint.load(args.resume)
        _check_matches(args, state.settings)
    else:
        settings = Settings(args.fee, args.seed)
        if args.alpha is not None:
            settings.alpha = args.alpha
        if args.half_life is not None:
            settings.half_life = args.half_life
        if args.epsilon is not None:
            settings.epsilon = args.epsilon
        state = new_run(settings)
    state = train(state, args.days)
    try:
        checkpoint.save(state, args.out)
    except OSError as exc:
        raise UsageError(f"cannot write {args.out!r}: {exc.strerror or exc}") from None
    print(f"trained {args.days} days (total {state.days_trained}), wrote {args.out}",
          file=sys.stderr)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """``evaluate``: one JSON object on standard output."""
    print(json.dumps(evaluation.evaluate(checkpoint.load(args.file))))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """``compare``: one JSON object on standard output."""
    print(json.dumps(evaluation.compare(args.fee, args.days, args.n_seeds)))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the exit code: 0 on success, 1 on an error, 2 on bad arguments.

    Expected failures (a bad checkpoint, a mismatch, an unwritable file) end with one line on
    standard error and no traceback.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (checkpoint.CheckpointError, UsageError) as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1

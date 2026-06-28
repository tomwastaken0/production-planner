"""Command-line interface.

    python -m planner --smoothing 120 --plot

Builds the sample capacitated lot-sizing instance (or one with a different
random seed), solves it to optimality, prints the schedule, and optionally
writes a chart.
"""

from __future__ import annotations

import argparse
import sys

from .data import sample_instance
from .lotsizing import solve
from .report import format_plan, plot_plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="planner", description=__doc__)
    p.add_argument("--seed", type=int, default=0, help="instance random seed")
    p.add_argument(
        "--smoothing",
        type=float,
        default=None,
        help="cap on period-to-period production change per product",
    )
    p.add_argument("--time-limit", type=float, default=None, help="solver seconds")
    p.add_argument("--plot", action="store_true", help="write a PNG chart")
    p.add_argument("--outdir", default="output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    data = sample_instance(seed=args.seed)
    if args.smoothing is not None:
        data.max_change = [args.smoothing] * data.n_products

    print(
        f"Instance: {data.n_products} products x {data.n_periods} periods"
        f"  (smoothing={'off' if args.smoothing is None else args.smoothing})"
    )
    plan = solve(data, time_limit=args.time_limit)
    print()
    print(format_plan(plan))

    if args.plot:
        from pathlib import Path

        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        png = plot_plan(plan, outdir / "production_plan.png")
        print(f"\nChart written: {png}")

    return 0 if plan.optimal else 1


if __name__ == "__main__":
    sys.exit(main())

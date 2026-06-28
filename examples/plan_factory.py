"""Solve the sample factory instance with and without production smoothing, and
show what the smoothing constraint costs you.

    python examples/plan_factory.py

Writes a chart of the optimal plan to ``output/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planner import sample_instance, solve  # noqa: E402
from planner.report import format_plan, plot_plan  # noqa: E402


def main() -> None:
    data = sample_instance(seed=0)

    print("=== Unconstrained optimal plan ===\n")
    base = solve(data)
    print(format_plan(base))

    # Now forbid swinging production by more than 100 units period to period.
    data.max_change = [100.0] * data.n_products
    smoothed = solve(data)

    print("\n=== With production smoothing (max change 100 units/period) ===")
    if smoothed.optimal:
        extra = smoothed.total_cost - base.total_cost
        print(
            f"Total cost {smoothed.total_cost:,.0f} "
            f"(+{extra:,.0f} vs unconstrained - the price of a smoother line)\n"
        )
        print(format_plan(smoothed))
    else:
        print(f"infeasible under this smoothing cap: {smoothed.status}")

    outdir = Path("output")
    outdir.mkdir(exist_ok=True)
    png = plot_plan(base, outdir / "production_plan.png")
    print(f"\nChart: {png.resolve()}")


if __name__ == "__main__":
    main()

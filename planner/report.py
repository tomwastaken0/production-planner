"""Human-readable output for a solved :class:`~planner.lotsizing.Plan`:
a console table and a stacked production-vs-demand / inventory chart.
"""

from __future__ import annotations

from pathlib import Path

from .lotsizing import Plan


def format_plan(plan: Plan) -> str:
    """Return a printable, per-product schedule with a cost summary."""
    d = plan.data
    lines: list[str] = []
    status = "OPTIMAL" if plan.optimal else f"NOT OPTIMAL ({plan.status})"
    lines.append(f"Status: {status}")
    lines.append(f"Total cost: {plan.total_cost:,.0f}")
    bd = plan.cost_breakdown
    lines.append(
        "  production {production:,.0f} | holding {holding:,.0f} | "
        "setup {setup:,.0f}".format(**bd)
    )
    lines.append("")

    header = "        " + "".join(f"{name:>8}" for name in d.periods)
    for p, prod in enumerate(d.products):
        lines.append(f"== {prod} ==")
        lines.append(header)
        rows = [
            ("demand", [d.demand[p][t] for t in range(d.n_periods)]),
            ("produce", plan.production[p]),
            ("invent.", plan.inventory[p]),
            ("setup", plan.setups[p]),
        ]
        for label, values in rows:
            # Snap tiny solver residuals (e.g. -1e-13) to 0 so we don't print "-0".
            cells = "".join(f"{(0.0 if abs(v) < 1e-6 else v):>8.0f}" for v in values)
            lines.append(f"{label:>7} {cells}")
        lines.append("")

    # Capacity utilisation per period.
    lines.append("Capacity utilisation:")
    lines.append(header)
    used_row, util_row = [], []
    for t in range(d.n_periods):
        used = sum(
            d.unit_time[p] * plan.production[p][t]
            + d.setup_time[p] * plan.setups[p][t]
            for p in range(d.n_products)
        )
        used_row.append(used)
        util_row.append(100.0 * used / d.capacity[t] if d.capacity[t] else 0.0)
    lines.append("   used " + "".join(f"{v:>8.0f}" for v in used_row))
    lines.append("  util% " + "".join(f"{v:>8.1f}" for v in util_row))
    return "\n".join(lines)


def plot_plan(plan: Plan, path: str | Path) -> Path:
    """Stacked bar chart of production by product, with demand and inventory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = plan.data
    T = d.n_periods
    x = list(range(T))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )

    bottom = [0.0] * T
    for p, name in enumerate(d.products):
        vals = plan.production[p]
        ax1.bar(x, vals, bottom=bottom, label=name, alpha=0.85)
        bottom = [b + v for b, v in zip(bottom, vals)]
    total_demand = [sum(d.demand[p][t] for p in range(d.n_products)) for t in x]
    ax1.plot(x, total_demand, "k--o", lw=1.5, label="total demand")
    ax1.set_ylabel("units produced")
    ax1.set_title("Optimal production plan")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3, axis="y")

    for p, name in enumerate(d.products):
        ax2.plot(x, plan.inventory[p], marker="s", label=name)
    ax2.set_ylabel("inventory held")
    ax2.set_xlabel("period")
    ax2.set_xticks(x)
    ax2.set_xticklabels(d.periods)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = Path(path)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out

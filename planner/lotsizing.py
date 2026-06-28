"""The capacitated lot-sizing model (CLSP).

Decide, for each product ``p`` and period ``t``:

* ``x[p,t]``  — how many units to **produce** (continuous, >= 0),
* ``I[p,t]``  — units carried as **inventory** into the next period (>= 0),
* ``y[p,t]``  — a **binary setup** flag: 1 if the line runs at all that period.

subject to

* **inventory balance** — what you had, plus what you make, minus demand, is
  what you carry forward:  ``I[p,t] = I[p,t-1] + x[p,t] - demand[p,t]``;
* **capacity** — production time plus setup time fits the period budget:
  ``sum_p (unit_time[p]*x[p,t] + setup_time[p]*y[p,t]) <= capacity[t]``;
* **setup linking** — you can only produce if you paid the setup:
  ``x[p,t] <= M[p,t] * y[p,t]``  (tight big-M = remaining demand);
* optional **production smoothing** — period-to-period change capped at
  ``max_change[p]``.

The objective minimises production + holding + setup cost. The binary setup
variables and the linking constraint are what make this a genuine *mixed-integer*
program rather than a plain LP — the fixed changeover cost creates the classic
"produce in big batches vs. hold inventory" trade-off.

This is the same family of model behind matching wafer starts to demand under
capacity and smoothing constraints.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import ProblemData
from .model import Model, Solution


@dataclass
class Plan:
    """Decoded solution: production / inventory / setup tables, plus cost split."""

    data: ProblemData
    production: list[list[float]]   # [p][t]
    inventory: list[list[float]]   # [p][t]
    setups: list[list[int]]        # [p][t] in {0,1}
    total_cost: float
    cost_breakdown: dict[str, float]
    optimal: bool
    status: str


def _v(kind: str, p: int, t: int) -> str:
    return f"{kind}[{p},{t}]"


def build_model(data: ProblemData) -> Model:
    """Construct the CLSP as a :class:`~planner.model.Model`."""
    P, T = data.n_products, data.n_periods
    m = Model("clsp")

    for p in range(P):
        for t in range(T):
            m.add_var(_v("x", p, t), lb=0.0, cost=data.production_cost[p])
            m.add_var(_v("I", p, t), lb=0.0, cost=data.holding_cost[p])
            m.add_var(_v("y", p, t), binary=True, cost=data.setup_cost[p])

    # Inventory balance.
    for p in range(P):
        for t in range(T):
            prev = data.initial_inventory[p] if t == 0 else None
            if t == 0:
                # I[p,0] - x[p,0] = initial - demand
                m.add_eq(
                    {_v("I", p, 0): 1.0, _v("x", p, 0): -1.0},
                    rhs=prev - data.demand[p][0],
                    name=f"balance[{p},0]",
                )
            else:
                # I[p,t] - I[p,t-1] - x[p,t] = -demand
                m.add_eq(
                    {
                        _v("I", p, t): 1.0,
                        _v("I", p, t - 1): -1.0,
                        _v("x", p, t): -1.0,
                    },
                    rhs=-data.demand[p][t],
                    name=f"balance[{p},{t}]",
                )

    # Capacity per period.
    for t in range(T):
        coeffs: dict[str, float] = {}
        for p in range(P):
            coeffs[_v("x", p, t)] = data.unit_time[p]
            coeffs[_v("y", p, t)] = data.setup_time[p]
        m.add_le(coeffs, rhs=data.capacity[t], name=f"capacity[{t}]")

    # Setup linking with a tight big-M (can't usefully make more than the
    # demand still to come for that product).
    for p in range(P):
        for t in range(T):
            big_m = data.total_demand(p, from_t=t)
            m.add_le(
                {_v("x", p, t): 1.0, _v("y", p, t): -big_m},
                rhs=0.0,
                name=f"link[{p},{t}]",
            )

    # Optional production smoothing: |x[p,t] - x[p,t-1]| <= max_change[p].
    if data.max_change is not None:
        for p in range(P):
            cap = data.max_change[p]
            for t in range(1, T):
                m.add_le(
                    {_v("x", p, t): 1.0, _v("x", p, t - 1): -1.0},
                    rhs=cap,
                    name=f"smooth+[{p},{t}]",
                )
                m.add_le(
                    {_v("x", p, t): -1.0, _v("x", p, t - 1): 1.0},
                    rhs=cap,
                    name=f"smooth-[{p},{t}]",
                )

    return m


def _decode(data: ProblemData, sol: Solution) -> Plan:
    P, T = data.n_products, data.n_periods
    production = [[sol[_v("x", p, t)] for t in range(T)] for p in range(P)]
    inventory = [[sol[_v("I", p, t)] for t in range(T)] for p in range(P)]
    setups = [[int(round(sol[_v("y", p, t)])) for t in range(T)] for p in range(P)]

    prod_cost = sum(
        data.production_cost[p] * production[p][t] for p in range(P) for t in range(T)
    )
    hold_cost = sum(
        data.holding_cost[p] * inventory[p][t] for p in range(P) for t in range(T)
    )
    setup_cost = sum(
        data.setup_cost[p] * setups[p][t] for p in range(P) for t in range(T)
    )

    return Plan(
        data=data,
        production=production,
        inventory=inventory,
        setups=setups,
        total_cost=sol.objective,
        cost_breakdown={
            "production": prod_cost,
            "holding": hold_cost,
            "setup": setup_cost,
        },
        optimal=sol.optimal,
        status=sol.status,
    )


def solve(data: ProblemData, time_limit: float | None = None) -> Plan:
    """Build, solve, and decode the CLSP for ``data``."""
    model = build_model(data)
    sol = model.solve(time_limit=time_limit)
    return _decode(data, sol)

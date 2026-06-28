"""Problem data for the multi-period production-planning model.

``ProblemData`` is a plain, validated container; ``sample_instance`` builds a
small, reproducible, *feasible* instance so the demo and tests run with no
external input.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ProblemData:
    """A capacitated multi-product, multi-period lot-sizing instance.

    Indexing convention: ``demand[p][t]`` is product ``p`` in period ``t``.
    All cost/time/quantity values are per unit unless noted.
    """

    products: list[str]
    periods: list[str]
    demand: list[list[float]]            # [p][t] units required
    capacity: list[float]               # [t] units of machine-time available
    unit_time: list[float]              # [p] machine-time consumed per unit made
    setup_time: list[float]             # [p] machine-time consumed to start a run
    production_cost: list[float]        # [p] cost per unit produced
    holding_cost: list[float]           # [p] cost per unit held one period
    setup_cost: list[float]             # [p] fixed cost to produce p in a period
    initial_inventory: list[float] = field(default_factory=list)
    max_change: list[float] | None = None  # [p] optional smoothing cap per period

    def __post_init__(self) -> None:
        P, T = len(self.products), len(self.periods)
        if len(self.demand) != P or any(len(row) != T for row in self.demand):
            raise ValueError("demand must be shape [products][periods]")
        for name, arr, k in [
            ("capacity", self.capacity, T),
            ("unit_time", self.unit_time, P),
            ("setup_time", self.setup_time, P),
            ("production_cost", self.production_cost, P),
            ("holding_cost", self.holding_cost, P),
            ("setup_cost", self.setup_cost, P),
        ]:
            if len(arr) != k:
                raise ValueError(f"{name} must have length {k}, got {len(arr)}")
        if not self.initial_inventory:
            self.initial_inventory = [0.0] * P
        if len(self.initial_inventory) != P:
            raise ValueError("initial_inventory must have length = #products")
        if self.max_change is not None and len(self.max_change) != P:
            raise ValueError("max_change must have length = #products")

    @property
    def n_products(self) -> int:
        return len(self.products)

    @property
    def n_periods(self) -> int:
        return len(self.periods)

    def total_demand(self, p: int, from_t: int = 0) -> float:
        return float(sum(self.demand[p][from_t:]))


def sample_instance(seed: int = 0) -> ProblemData:
    """A 3-product, 6-period instance loosely modelled on capacity planning.

    Think wafer-start planning: a few product lines, a monthly horizon, a
    machine-time budget per month, holding costs for finished inventory, and a
    fixed changeover cost each time a line is run in a month. Sized so the
    optimal plan is non-trivial but comfortably feasible.
    """
    rng = np.random.default_rng(seed)
    products = ["Line-A", "Line-B", "Line-C"]
    periods = [f"M{t + 1}" for t in range(6)]

    # Lumpy demand so building ahead (and paying holding cost) can pay off.
    demand = [
        [120, 80, 200, 90, 160, 110],
        [60, 140, 70, 150, 90, 130],
        [200, 180, 90, 110, 210, 100],
    ]

    unit_time = [1.0, 1.2, 0.8]
    setup_time = [20.0, 25.0, 15.0]
    # Capacity is loose enough that any single period is feasible on its own,
    # so the interesting decision is the setup-cost-vs-holding-cost trade-off:
    # batch several periods' demand into one production run (paying to hold the
    # inventory) versus running — and paying the fixed setup — every period.
    peak_load = max(
        sum(unit_time[p] * demand[p][t] for p in range(3)) for t in range(6)
    )
    capacity = [float(round(peak_load * 1.3))] * 6

    production_cost = [10.0, 12.0, 9.0]
    holding_cost = [0.8, 1.0, 0.6]
    setup_cost = [400.0, 500.0, 350.0]

    return ProblemData(
        products=products,
        periods=periods,
        demand=demand,
        capacity=capacity,
        unit_time=unit_time,
        setup_time=setup_time,
        production_cost=production_cost,
        holding_cost=holding_cost,
        setup_cost=setup_cost,
        initial_inventory=[0.0, 0.0, 0.0],
    )

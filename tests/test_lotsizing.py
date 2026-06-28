"""Tests for the lot-sizing model: feasibility, demand satisfaction, capacity,
setup linking, and that the cost breakdown reconciles with the objective."""

import pytest

from planner import sample_instance, solve
from planner.data import ProblemData


def test_sample_solves_to_optimal():
    plan = solve(sample_instance(seed=0))
    assert plan.optimal


def test_all_demand_is_met():
    data = sample_instance(seed=1)
    plan = solve(data)
    # Inventory balance must hold every period: end = start + produce - demand.
    for p in range(data.n_products):
        inv = data.initial_inventory[p]
        for t in range(data.n_periods):
            inv = inv + plan.production[p][t] - data.demand[p][t]
            assert plan.inventory[p][t] >= -1e-6           # never short
            assert abs(plan.inventory[p][t] - inv) < 1e-4  # balance holds


def test_capacity_never_exceeded():
    data = sample_instance(seed=2)
    plan = solve(data)
    for t in range(data.n_periods):
        used = sum(
            data.unit_time[p] * plan.production[p][t]
            + data.setup_time[p] * plan.setups[p][t]
            for p in range(data.n_products)
        )
        assert used <= data.capacity[t] + 1e-4


def test_setup_flag_consistent_with_production():
    data = sample_instance(seed=3)
    plan = solve(data)
    for p in range(data.n_products):
        for t in range(data.n_periods):
            if plan.production[p][t] > 1e-6:
                assert plan.setups[p][t] == 1  # producing implies setup paid


def test_cost_breakdown_matches_objective():
    plan = solve(sample_instance(seed=4))
    assert abs(sum(plan.cost_breakdown.values()) - plan.total_cost) < 1e-3


def test_smoothing_caps_production_changes():
    data = sample_instance(seed=0)
    cap = 100.0
    data.max_change = [cap] * data.n_products
    plan = solve(data)
    assert plan.optimal
    for p in range(data.n_products):
        for t in range(1, data.n_periods):
            change = abs(plan.production[p][t] - plan.production[p][t - 1])
            assert change <= cap + 1e-4


def test_smoothing_costs_at_least_as_much():
    # A tighter feasible plan can never be cheaper than the unconstrained one.
    data = sample_instance(seed=0)
    base = solve(data)
    data.max_change = [150.0] * data.n_products
    smoothed = solve(data)
    if smoothed.optimal:
        assert smoothed.total_cost >= base.total_cost - 1e-3


def test_rejects_malformed_data():
    with pytest.raises(ValueError):
        ProblemData(
            products=["A"],
            periods=["M1", "M2"],
            demand=[[10]],  # wrong width
            capacity=[100, 100],
            unit_time=[1.0],
            setup_time=[1.0],
            production_cost=[1.0],
            holding_cost=[1.0],
            setup_cost=[1.0],
        )

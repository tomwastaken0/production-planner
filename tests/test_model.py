"""Tests for the modelling layer against tiny problems solvable by hand."""

import math

import pytest

from planner.model import Model


def test_trivial_lp_minimum():
    # minimise 2a + 3b  s.t. a + b >= 10, a,b >= 0  -> a=10, b=0, obj=20
    m = Model()
    m.add_var("a", cost=2.0)
    m.add_var("b", cost=3.0)
    m.add_ge({"a": 1.0, "b": 1.0}, rhs=10.0)
    sol = m.solve()
    assert sol.optimal
    assert abs(sol.objective - 20.0) < 1e-6
    assert abs(sol["a"] - 10.0) < 1e-6
    assert abs(sol["b"] - 0.0) < 1e-6


def test_binary_and_bigm_linking():
    # Want x>0 but x only allowed if y=1, and y costs 5. Producing 4 units at
    # cost 1 each plus the fixed 5 is cheaper than the >=4 demand alternative.
    m = Model()
    m.add_var("x", cost=1.0)
    m.add_var("y", binary=True, cost=5.0)
    m.add_ge({"x": 1.0}, rhs=4.0)          # must make at least 4
    m.add_le({"x": 1.0, "y": -100.0}, rhs=0.0)  # x <= 100*y
    sol = m.solve()
    assert sol.optimal
    assert sol["y"] == 1.0                  # forced on
    assert abs(sol["x"] - 4.0) < 1e-6
    assert abs(sol.objective - 9.0) < 1e-6  # 4*1 + 5


def test_equality_constraint():
    m = Model()
    m.add_var("a", cost=1.0)
    m.add_var("b", cost=1.0)
    m.add_eq({"a": 1.0, "b": 1.0}, rhs=7.0)
    sol = m.solve()
    assert abs(sol["a"] + sol["b"] - 7.0) < 1e-6


def test_infeasible_returns_non_optimal():
    m = Model()
    m.add_var("a", lb=0.0, ub=1.0, cost=1.0)
    m.add_ge({"a": 1.0}, rhs=5.0)  # impossible: a <= 1 but must be >= 5
    sol = m.solve()
    assert not sol.optimal
    assert math.isnan(sol.objective) or sol.values == {}


def test_duplicate_var_rejected():
    m = Model()
    m.add_var("a")
    with pytest.raises(ValueError):
        m.add_var("a")


def test_unknown_var_in_constraint_rejected():
    m = Model()
    m.add_var("a")
    with pytest.raises(KeyError):
        m.add_le({"ghost": 1.0}, rhs=1.0)

"""A thin modelling layer over ``scipy.optimize.milp``.

Writing a mixed-integer program directly against scipy means hand-assembling a
cost vector, a bounds object, an integrality mask and a stack of constraint
rows — all by *column index*. That is fiddly and easy to get wrong. This module
hides the indices behind names: you add named variables and add constraints as
``{var_name: coefficient}`` dicts, and the model assembles the matrices and
calls the HiGHS solver bundled with SciPy.

It is deliberately small (a few hundred lines, no third-party solver) but
supports everything the lot-sizing model needs: continuous / integer / binary
variables, per-variable cost and bounds, and ``>=`` / ``<=`` / ``==``
constraints expressed as a single ``LinearConstraint`` with lower and upper
bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

INF = math.inf


@dataclass
class _Var:
    index: int
    name: str
    lb: float
    ub: float
    cost: float
    integer: bool


@dataclass
class _Constraint:
    coeffs: dict[str, float]
    lb: float
    ub: float
    name: str


@dataclass
class Solution:
    """The result of solving a :class:`Model`."""

    status: str
    optimal: bool
    objective: float
    values: dict[str, float]

    def __getitem__(self, name: str) -> float:
        return self.values[name]


class Model:
    """A minimise-cost MILP built from named variables and constraints."""

    def __init__(self, name: str = "model"):
        self.name = name
        self._vars: dict[str, _Var] = {}
        self._constraints: list[_Constraint] = []

    # ----- variables ---------------------------------------------------
    def add_var(
        self,
        name: str,
        lb: float = 0.0,
        ub: float = INF,
        cost: float = 0.0,
        integer: bool = False,
        binary: bool = False,
    ) -> str:
        """Register a decision variable and return its name (used as a handle)."""
        if name in self._vars:
            raise ValueError(f"duplicate variable {name!r}")
        if binary:
            lb, ub, integer = 0.0, 1.0, True
        self._vars[name] = _Var(len(self._vars), name, lb, ub, cost, integer)
        return name

    # ----- constraints -------------------------------------------------
    def add_constraint(
        self,
        coeffs: dict[str, float],
        lb: float = -INF,
        ub: float = INF,
        name: str = "",
    ) -> None:
        """Add ``lb <= sum(coeff * var) <= ub``.

        For equality use ``lb == ub``; the helpers below are usually clearer.
        """
        unknown = set(coeffs) - set(self._vars)
        if unknown:
            raise KeyError(f"constraint {name!r} references unknown vars: {unknown}")
        self._constraints.append(_Constraint(dict(coeffs), lb, ub, name))

    def add_eq(self, coeffs: dict[str, float], rhs: float, name: str = "") -> None:
        self.add_constraint(coeffs, lb=rhs, ub=rhs, name=name)

    def add_le(self, coeffs: dict[str, float], rhs: float, name: str = "") -> None:
        self.add_constraint(coeffs, ub=rhs, name=name)

    def add_ge(self, coeffs: dict[str, float], rhs: float, name: str = "") -> None:
        self.add_constraint(coeffs, lb=rhs, name=name)

    # ----- solve -------------------------------------------------------
    @property
    def num_vars(self) -> int:
        return len(self._vars)

    @property
    def num_constraints(self) -> int:
        return len(self._constraints)

    def solve(self, time_limit: float | None = None) -> Solution:
        n = len(self._vars)
        if n == 0:
            raise ValueError("model has no variables")
        ordered = sorted(self._vars.values(), key=lambda v: v.index)

        c = np.array([v.cost for v in ordered], dtype=float)
        lb = np.array([v.lb for v in ordered], dtype=float)
        ub = np.array([v.ub for v in ordered], dtype=float)
        integrality = np.array([1 if v.integer else 0 for v in ordered])

        constraints = []
        if self._constraints:
            A = np.zeros((len(self._constraints), n), dtype=float)
            clb = np.empty(len(self._constraints))
            cub = np.empty(len(self._constraints))
            for i, con in enumerate(self._constraints):
                for vname, coef in con.coeffs.items():
                    A[i, self._vars[vname].index] = coef
                clb[i] = con.lb
                cub[i] = con.ub
            constraints = [LinearConstraint(A, clb, cub)]

        options = {}
        if time_limit is not None:
            options["time_limit"] = time_limit

        res = milp(
            c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=constraints,
            options=options or None,
        )

        if res.x is None:
            return Solution(
                status=res.message, optimal=False, objective=math.nan, values={}
            )

        values = {v.name: float(res.x[v.index]) for v in ordered}
        # Round integer variables that the solver returns as 0.9999999, etc.
        for v in ordered:
            if v.integer:
                values[v.name] = float(round(values[v.name]))
        return Solution(
            status=res.message,
            optimal=bool(res.success),
            objective=float(res.fun),
            values=values,
        )

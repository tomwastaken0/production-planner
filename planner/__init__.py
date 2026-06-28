"""production-planner — a mixed-integer optimisation model for multi-period,
multi-product production planning (the capacitated lot-sizing problem), built on
a small modelling layer over SciPy's HiGHS solver.

Public API:
    from planner import ProblemData, sample_instance, Model, solve, Plan
"""

from .data import ProblemData, sample_instance
from .lotsizing import Plan, build_model, solve
from .model import Model, Solution

__version__ = "0.1.0"

__all__ = [
    "ProblemData",
    "sample_instance",
    "Model",
    "Solution",
    "build_model",
    "solve",
    "Plan",
]

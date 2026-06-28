# production-planner

A **mixed-integer optimisation** model for multi-period, multi-product
production planning — the textbook **capacitated lot-sizing problem (CLSP)** —
built on a small modelling layer over the **HiGHS solver that ships inside
SciPy**. No commercial solver, no third-party modelling framework: just NumPy +
SciPy.

It decides a production schedule that meets demand at minimum total cost, trading
off the three costs that pull against each other:

- **production cost** — making units,
- **holding cost** — carrying finished inventory between periods,
- **setup cost** — a fixed charge each time a line is run in a period.

The setup cost is what makes this *mixed-integer* rather than a plain LP: a
binary "did we run this line this period?" variable, linked to production by a
big-M constraint. That fixed cost creates the central tension — **batch several
periods' demand into one big run (and pay to hold the inventory) versus produce
every period (and pay the setup each time)**.

> This is the same family of model behind matching wafer starts to demand under
> capacity and smoothing constraints — production planning as a constrained
> optimisation problem.

## The model

For each product `p` and period `t`, decide `x[p,t]` (units produced), `I[p,t]`
(inventory carried forward), and `y[p,t]` ∈ {0,1} (setup flag):

```
minimise   Σ  production_cost·x  +  holding_cost·I  +  setup_cost·y

subject to
  I[p,t] = I[p,t-1] + x[p,t] − demand[p,t]                 (inventory balance)
  Σ_p ( unit_time·x[p,t] + setup_time·y[p,t] ) ≤ cap[t]    (capacity per period)
  x[p,t] ≤ M[p,t]·y[p,t]                                   (no run without setup)
  |x[p,t] − x[p,t-1]| ≤ max_change[p]                      (optional smoothing)
  x, I ≥ 0,   y ∈ {0,1}
```

The big-M is set tight — to the demand still remaining for that product — which
keeps the LP relaxation strong and the solver fast.

## Quick start

```bash
pip install -r requirements.txt        # numpy, scipy, matplotlib
python -m planner --plot
```

Sample run (3 lines × 6 months):

```
Status: OPTIMAL
Total cost: 27,952
  production 23,290 | holding 912 | setup 3,750

== Line-A ==
              M1      M2      M3      M4      M5      M6
 demand      120      80     200      90     160     110
produce      200       0     290       0     270       0
invent.       80       0      90       0     110       0
  setup        1       0       1       0       1       0
```

Notice Line-A produces **200 in M1 to cover both M1 and M2**, then sits idle in
M2 — paying to hold 80 units of inventory is cheaper than paying a second setup.
That single decision *is* the lot-sizing trade-off, found automatically.

![optimal plan](docs/images/production_plan.png)

### Production smoothing

Add a cap on how much production can change period-to-period (a common real-world
requirement — you can't swing a line's output wildly):

```bash
python -m planner --smoothing 100
python examples/plan_factory.py     # solves with and without, and prices the difference
```

On the sample instance, forcing a smoother schedule costs **+2,481** — the model
quantifies exactly what the operational constraint is worth.

## CLI reference

```
python -m planner [options]
  --seed N            choose a (reproducible) random instance
  --smoothing C       cap on period-to-period production change per product
  --time-limit S      solver time limit in seconds
  --plot              write a PNG chart to --outdir
  --outdir DIR        output directory (default: output)
```

## Using it as a library

```python
from planner import ProblemData, solve

data = ProblemData(
    products=["A", "B"],
    periods=["W1", "W2", "W3"],
    demand=[[30, 50, 20], [40, 10, 60]],
    capacity=[120, 120, 120],
    unit_time=[1.0, 1.0],
    setup_time=[10, 10],
    production_cost=[5, 6],
    holding_cost=[1, 1],
    setup_cost=[100, 100],
)
plan = solve(data)
print(plan.total_cost, plan.cost_breakdown)
```

The modelling layer (`planner/model.py`) is reusable on its own — add named
variables and `{var: coeff}` constraints, call `.solve()`, and it assembles the
matrices and runs HiGHS for you:

```python
from planner import Model
m = Model()
m.add_var("a", cost=2.0); m.add_var("b", cost=3.0)
m.add_ge({"a": 1, "b": 1}, rhs=10)       # a + b >= 10
print(m.solve().values)                   # {'a': 10.0, 'b': 0.0}
```

## Project layout

```
planner/
  model.py       named-variable MILP layer over scipy.optimize.milp (HiGHS)
  data.py        ProblemData container + a feasible sample instance
  lotsizing.py   builds the CLSP and decodes the solution into a Plan
  report.py      console schedule table + matplotlib chart
  cli.py         argparse entry point
examples/
  plan_factory.py
tests/           pytest: model layer + lot-sizing invariants
```

## Tests

```bash
pytest -q     # 14 tests
```

They check the solver layer against hand-solvable LPs/MIPs, and verify the
lot-sizing invariants that actually matter: **all demand met**, **capacity never
exceeded**, **production implies a paid setup**, the **cost breakdown reconciles
with the objective**, and **smoothing is respected and never cheaper** than the
unconstrained plan.

## Roadmap / things I'd add next

- Backlogging (allow late delivery at a penalty) as an alternative to hard demand satisfaction.
- Multi-stage / bill-of-materials structure (component → assembly).
- Sensitivity analysis: how the plan and cost move as capacity or setup cost change.
- A Streamlit UI to edit demand and constraints and re-solve live.

## License

MIT

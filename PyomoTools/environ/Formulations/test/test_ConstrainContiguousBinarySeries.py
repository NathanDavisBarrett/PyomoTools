import pickle

import pyomo.environ as pyo

from ..ConstrainContiguousBinarySeries import (
    ConstrainContiguousBinarySeries,
    ConstrainContiguousBinarySeriesData,
)
from PyomoTools.base.Solvers import DefaultSolver, WrappedSolver


def GetBinarySeries(n: int, mx: bool = True):
    m = pyo.ConcreteModel()
    m.X = pyo.Var(range(n), domain=pyo.Binary)

    if mx:
        m.obj = pyo.Objective(expr=sum(m.X[i] for i in range(n)), sense=pyo.maximize)
    else:
        m.obj = pyo.Objective(expr=sum(m.X[i] for i in range(n)), sense=pyo.minimize)

    return m


def executeSetIndicesTest(n: int, start: int, end: int, reportPath):
    m = GetBinarySeries(n)
    m.CCBS = ConstrainContiguousBinarySeries(X=[m.X[i] for i in range(n)])

    # Set indices
    m.CCBS.StartIndex.fix(start)
    m.CCBS.EndIndex.fix(end)

    solver = WrappedSolver(DefaultSolver("MILP"))
    results = solver.solve(m, tee=False)
    assert results.solver.termination_condition == pyo.TerminationCondition.optimal

    from PyomoTools.environ import InfeasibilityReport

    rep = InfeasibilityReport(m, onlyInfeasibilities=False)
    rep.WriteFile(str(reportPath))

    # Check if the binary variables are set correctly
    for i in range(n):
        if start <= i <= end:
            assert (
                pyo.value(m.X[i]) == 1
            ), f"X[{i}] should be 1 but is {pyo.value(m.X[i])}"
        else:
            assert (
                pyo.value(m.X[i]) == 0
            ), f"X[{i}] should be 0 but is {pyo.value(m.X[i])}"


def test_MiddleIndices(tmp_path):
    executeSetIndicesTest(10, 3, 6, tmp_path / "infeasibilityReport.txt")


def test_ZeroStart(tmp_path):
    executeSetIndicesTest(10, 0, 5, tmp_path / "infeasibilityReport.txt")


def test_TerminalEnd(tmp_path):
    executeSetIndicesTest(10, 5, 9, tmp_path / "infeasibilityReport.txt")


def test_Alternating():
    n = 10
    m = GetBinarySeries(n)
    m.CCBS = ConstrainContiguousBinarySeries(X=[m.X[i] for i in range(n)])

    m.X[3].fix(1)
    m.X[4].fix(0)
    m.X[5].fix(1)

    solver = DefaultSolver("MILP")
    results = solver.solve(m, tee=False)
    assert len(results.solution) == 0, "Expected zero solutions"


def test_FillBetween():
    n = 10
    m = GetBinarySeries(n)
    m.CCBS = ConstrainContiguousBinarySeries(X=[m.X[i] for i in range(n)])

    m.X[3].fix(1)
    m.X[8].fix(1)

    solver = DefaultSolver("MILP")
    results = solver.solve(m, tee=False)
    assert results.solver.termination_condition == pyo.TerminationCondition.optimal

    # Check if the binary variables are set correctly
    for i in range(3, 9):
        assert pyo.value(m.X[i]) == 1, f"X[{i}] should be 1 but is {pyo.value(m.X[i])}"


def test_DetermineStartStop():
    n = 10
    m = GetBinarySeries(n)
    m.CCBS = ConstrainContiguousBinarySeries(X=[m.X[i] for i in range(n)])

    m.X[0].fix(0)
    m.X[4].fix(1)
    m.X[9].fix(0)

    solver = DefaultSolver("MILP")
    results = solver.solve(m, tee=False)
    assert results.solver.termination_condition == pyo.TerminationCondition.optimal

    start_val = pyo.value(m.CCBS.StartIndex)
    end_val = pyo.value(m.CCBS.EndIndex)

    assert start_val >= 0 and start_val <= 4
    assert end_val >= 4 and end_val <= 9


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
ELEMENT_CONSTRAINTS = {
    "AfterStartUpperBound",
    "AfterStartLowerBound",
    "BeforeEndUpperBound",
    "BeforeEndLowerBound",
    "XDefinition",
}


def _constraintNames(blk):
    return {c.local_name for c in blk.component_objects(pyo.Constraint)}


def _scalar_model(n=4, **kw):
    m = GetBinarySeries(n)
    m.CCBS = ConstrainContiguousBinarySeries(X=m.X, **kw)
    return m


def test_ComponentsLiveOnTheBlock():
    m = _scalar_model()
    blk = m.CCBS
    assert isinstance(blk, ConstrainContiguousBinarySeriesData)
    assert blk.StartIndex.bounds == (0, 3) and blk.EndIndex.bounds == (0, 3)
    assert blk.StartIndex.value == 0 and blk.EndIndex.value == 3
    assert blk.IsAfterStart[2].is_binary() and blk.IsBeforeEnd[2].is_binary()
    assert _constraintNames(blk) == ELEMENT_CONSTRAINTS | {"MinimumLengthConstraint"}
    assert len(blk.XDefinition) == 4
    m = _scalar_model(maximumLength=2)
    assert "MaximumLengthConstraint" in _constraintNames(m.CCBS)


def test_LengthLimits():
    n = 8
    for mx, kw, expected in [
        (True, {"maximumLength": 3}, 3),
        (False, {"minimumLength": 2}, 2),
    ]:
        m = GetBinarySeries(n, mx=mx)
        m.CCBS = ConstrainContiguousBinarySeries(X=m.X, **kw)
        DefaultSolver("MILP").solve(m)
        assert round(sum(pyo.value(m.X[i]) for i in range(n))) == expected


def test_IndexedPerElementDict():
    m = pyo.ConcreteModel()
    m.U = pyo.Set(initialize=["a", "b"])
    m.T = pyo.RangeSet(0, 5)
    m.X = pyo.Var(m.U, m.T, domain=pyo.Binary)
    m.CCBS = ConstrainContiguousBinarySeries(
        m.U,
        X={u: [m.X[u, t] for t in m.T] for u in m.U},
        maximumLength={"a": 2, "b": 4},
    )
    m.obj = pyo.Objective(expr=sum(m.X.values()), sense=pyo.maximize)
    DefaultSolver("MILP").solve(m)
    assert m.CCBS["a"].maximumLength == 2 and m.CCBS["b"].maximumLength == 4
    assert round(sum(pyo.value(m.X["a", t]) for t in m.T)) == 2
    assert round(sum(pyo.value(m.X["b", t]) for t in m.T)) == 4
    assert m.CCBS["a"].StartIndex is not m.CCBS["b"].StartIndex


def _point(n, X, start, end):
    isAfter = [1 if i >= start else 0 for i in range(n)]
    isBefore = [1 if i <= end else 0 for i in range(n)]
    return list(X) + [start, end] + isAfter + isBefore


def test_StandaloneModelAndFeasibility():
    n = 4
    blk = _scalar_model(n=n).CCBS
    assert blk.variableNames == (
        ["X0", "X1", "X2", "X3", "StartIndex", "EndIndex"]
        + [f"IsAfterStart{i}" for i in range(n)]
        + [f"IsBeforeEnd{i}" for i in range(n)]
    )
    assert blk._testFeasibility(_point(n, [0, 1, 1, 0], 1, 2))
    assert blk._testFeasibility(_point(n, [1, 1, 1, 1], 0, 3))
    # X not matching the start / end indices
    assert not blk._testFeasibility(_point(n, [0, 1, 0, 0], 1, 2))
    # Inconsistent IsAfterStart
    bad = _point(n, [0, 1, 1, 0], 1, 2)
    bad[blk.variableNames.index("IsAfterStart1")] = 0  # StartIndex = 1 needs 1
    assert not blk._testFeasibility(bad)

    standalone = blk.generateStandaloneModel()
    assert _constraintNames(standalone) == ELEMENT_CONSTRAINTS | {
        "MinimumLengthConstraint"
    }
    assert standalone.StartIndex.bounds == (0, n - 1)
    assert standalone.X0.bounds == (0, 1)
    assert len(standalone.XDefinition) == n


def test_CloneAndPickle():
    m = _scalar_model()
    for m2 in (m.clone(), pickle.loads(pickle.dumps(m))):
        blk = m2.CCBS
        assert blk.originalVariables[0] is m2.X[0]
        assert blk.originalVariables[4] is blk.StartIndex
        assert blk.constraintFunctions[0].__self__ is blk
        assert blk.XDefinition[1].body is not None

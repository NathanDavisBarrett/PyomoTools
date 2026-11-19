import pyomo.environ as pyo
import numpy as np

from ..ConditionalLeq import ConditionalLeq
from ....base.Solvers import DefaultSolver


def test_leq():
    Amin = -2
    Amax = 10

    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(Amin, Amax))
    alpha = 5
    m.CL = ConditionalLeq(A=m.A, alpha=alpha, A_bounds=(Amin, Amax))
    X = m.CL.X

    m.A.fix(7)

    m.obj = pyo.Objective(expr=X, sense=pyo.maximize)

    solver = DefaultSolver("MILP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert np.allclose(pyo.value(X), 0)


def test_geq():
    Amin = -2
    Amax = 10

    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(Amin, Amax))
    alpha = 5
    m.CL = ConditionalLeq(A=m.A, alpha=alpha, A_bounds=(Amin, Amax))
    X = m.CL.X

    m.A.fix(3)

    m.obj = pyo.Objective(expr=X, sense=pyo.minimize)

    solver = DefaultSolver("MILP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert np.allclose(pyo.value(X), 1)


def test_middle():
    Amin = -2
    Amax = 10

    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(Amin, Amax))
    alpha = 5
    m.CL = ConditionalLeq(A=m.A, alpha=alpha, epsilon=2, A_bounds=(Amin, Amax))
    X = m.CL.X

    m.A.fix(5.5)

    m.obj = pyo.Objective(expr=X, sense=pyo.minimize)

    solver = DefaultSolver("MILP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible


def test_minimum():
    Amin = -2
    Amax = 10

    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(Amin, Amax))
    alpha = -2
    m.CL = ConditionalLeq(A=m.A, alpha=alpha, A_bounds=(Amin, Amax))
    X = m.CL.X

    m.A.fix(4.5)

    m.obj = pyo.Objective(expr=X, sense=pyo.maximize)

    solver = DefaultSolver("MILP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert np.allclose(pyo.value(X), 0)


def test_maximum():
    Amin = -2
    Amax = 10

    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(Amin, Amax))
    alpha = 10
    m.CL = ConditionalLeq(A=m.A, alpha=alpha, A_bounds=(Amin, Amax))
    X = m.CL.X

    m.A.fix(4.5)

    m.obj = pyo.Objective(expr=X, sense=pyo.minimize)

    solver = DefaultSolver("MILP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert np.allclose(pyo.value(X), 1)


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
import pickle

from ..ConditionalLeq import ConditionalLeqData


def _scalar_model(**kw):
    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(-2, 10))
    m.CL = ConditionalLeq(A=m.A, alpha=5, **kw)
    return m


def test_ComponentsLiveOnTheBlock():
    m = _scalar_model()
    assert isinstance(m.CL, ConditionalLeqData)
    assert m.CL.X.is_binary()
    names = {c.local_name for c in m.CL.component_objects(pyo.Constraint)}
    assert names == {"UpperBound", "LowerBound"}
    # Bounds inferred from A when A_bounds is not given
    assert (m.CL.Amin, m.CL.Amax) == (-2, 10)


def test_ManualBinary():
    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Reals, bounds=(-2, 10))
    m.Z = pyo.Var(domain=pyo.Binary)
    m.CL = ConditionalLeq(A=m.A, alpha=5, X=m.Z)
    assert not hasattr(m.CL, "X")
    assert m.CL.originalVariables[1] is m.Z


def test_MissingBoundsRaises():
    m = pyo.ConcreteModel()
    m.A = pyo.Var()
    try:
        m.CL = ConditionalLeq(A=m.A, alpha=5)
    except AssertionError:
        return
    raise AssertionError("expected missing bounds to raise")


def test_IndexedPerElementParams():
    m = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=[1, 2])
    m.A = pyo.Var(m.T, bounds=(-2, 10))
    m.CL = ConditionalLeq(
        m.T, A=m.A, alpha={1: 3, 2: 6}, A_bounds={1: (-5, 5), 2: None}, epsilon=0.5
    )
    assert (m.CL[1].Amin, m.CL[1].Amax, m.CL[1].alpha) == (-5, 5, 3)
    assert (m.CL[2].Amin, m.CL[2].Amax, m.CL[2].alpha) == (-2, 10, 6)
    assert m.CL[1].epsilon == m.CL[2].epsilon == 0.5
    assert m.CL[1].X is not m.CL[2].X

    m.A[1].fix(4)
    m.A[2].fix(4)
    solver = DefaultSolver("MILP")
    for sense in (pyo.maximize, pyo.minimize):
        m.del_component("obj")
        m.obj = pyo.Objective(expr=m.CL[1].X + m.CL[2].X, sense=sense)
        result = solver.solve(m, tee=False)
        assert result.solver.termination_condition == pyo.TerminationCondition.optimal
        # Geq: 4 >= 3 -> X=1, 4 < 6 -> X=0.  Leq: 4 > 3 -> X=0, 4 <= 6 -> X=1.
        expected = (1, 0) if "Leq" == "Geq" else (0, 1)
        assert np.allclose([pyo.value(m.CL[1].X), pyo.value(m.CL[2].X)], expected)


def test_StandaloneModelAndFeasibility():
    m = _scalar_model()
    blk = m.CL
    assert blk.variableNames == ["A", "X"]
    assert blk._testFeasibility([3, 1])
    assert blk._testFeasibility([7, 0])
    assert not blk._testFeasibility([3, 0])
    assert not blk._testFeasibility([7, 1])
    standalone = blk.generateStandaloneModel()
    assert {c.local_name for c in standalone.component_objects(pyo.Constraint)} == {
        "UpperBound", "LowerBound"
    }
    assert standalone.A.bounds == (-2, 10)
    assert standalone.X.bounds == (0, 1)


def test_CloneAndPickle():
    m = _scalar_model()
    for m2 in (m.clone(), pickle.loads(pickle.dumps(m))):
        assert m2.CL.originalVariables[0] is m2.A
        assert m2.CL.originalVariables[1] is m2.CL.X
        assert m2.CL.constraintFunctions[0].__self__ is m2.CL

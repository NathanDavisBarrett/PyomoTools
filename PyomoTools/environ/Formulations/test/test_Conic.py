import pickle

import pyomo.environ as pyo
import numpy as np
import pytest

from ..Conic import Conic, ConicData
from ....base.Solvers import DefaultSolver


def test_even_order():
    Amin = -5
    Amax = 5
    order = 2
    m = pyo.ConcreteModel()
    m.junk = pyo.Var(domain=pyo.NonNegativeReals)
    m.x = pyo.Var(range(3), domain=pyo.Reals, bounds=(Amin, Amax))
    m.r = pyo.Var(domain=pyo.NonNegativeReals)
    m.Cone = Conic(x=[m.x[i] for i in range(3)], r=m.r, order=order)
    # Feasible: sum(x_i^2) <= r^2
    for i, v in enumerate([1.0, 2.0, 1.0]):
        m.x[i].fix(v)
    m.r.fix(3.0)
    m.obj = pyo.Objective(expr=m.junk, sense=pyo.minimize)
    solver = DefaultSolver("NLP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert np.allclose(pyo.value(m.r), 3.0)
    # Infeasible: sum(x_i^2) > r^2
    for i, v in enumerate([2.0, 2.0, 2.0]):
        m.x[i].fix(v)
    m.r.fix(2.0)
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible


def test_odd_order():
    Amin = -5
    Amax = 5
    order = 3
    m = pyo.ConcreteModel()
    m.junk = pyo.Var(domain=pyo.NonNegativeReals)
    m.x = pyo.Var(range(2), domain=pyo.Reals, bounds=(Amin, Amax))
    m.r = pyo.Var(domain=pyo.NonNegativeReals)
    m.Cone = Conic(x=[m.x[i] for i in range(2)], r=m.r, order=order)
    # Feasible: sum(x_i^3) <= r^3 and sum(-x_i^3) <= r^3
    m.x[0].fix(1.0)
    m.x[1].fix(-1.0)
    m.r.fix(2.0)
    m.obj = pyo.Objective(expr=m.junk, sense=pyo.minimize)
    solver = DefaultSolver("NLP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert np.allclose(pyo.value(m.r), 2.0)
    # Infeasible: sum(x_i^3) > r^3 or sum(-x_i^3) > r^3
    m.x[0].fix(3.0)
    m.x[1].fix(3.0)
    m.r.fix(1.0)
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible


def test_explicit_r_nonnegativity():
    Amin = -5
    Amax = 5
    order = 3
    m = pyo.ConcreteModel()
    m.junk = pyo.Var(domain=pyo.NonNegativeReals)
    m.x = pyo.Var(range(2), domain=pyo.Reals, bounds=(Amin, Amax))
    m.r = pyo.Var(domain=pyo.Reals, bounds=(-10, 10))
    m.Cone = Conic(
        x=[m.x[i] for i in range(2)],
        r=m.r,
        order=order,
        explicit_r_nonnegativity=True,
    )
    # r < 0 should be infeasible
    m.x[0].fix(0.0)
    m.x[1].fix(0.0)
    m.r.fix(-1.0)
    m.obj = pyo.Objective(expr=m.junk, sense=pyo.minimize)
    solver = DefaultSolver("NLP")
    result = solver.solve(m, tee=False)
    assert result.solver.termination_condition == pyo.TerminationCondition.infeasible


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
def _constraintNames(blk):
    return {c.local_name for c in blk.component_objects(pyo.Constraint)}


def _scalar_model(order=2, **kw):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(2), bounds=(-5, 5))
    m.r = pyo.Var(bounds=(0, 10))
    m.Cone = Conic(x=[m.x[0], m.x[1]], r=m.r, order=order, **kw)
    return m


def test_ComponentsLiveOnTheBlock():
    m = _scalar_model(order=2)
    assert isinstance(m.Cone, ConicData)
    assert _constraintNames(m.Cone) == {"r_nonnegativity", "conic_constraint"}
    m = _scalar_model(order=3, explicit_r_nonnegativity=False)
    assert _constraintNames(m.Cone) == {"conic_constraint", "conic_constraint_neg"}


def test_IndexedComponentAsX():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(3))
    m.r = pyo.Var()
    m.Cone = Conic(x=m.x, r=m.r, order=2)
    assert m.Cone.variableNames == ["x0", "x1", "x2", "r"]
    assert m.Cone.originalVariables == [m.x[0], m.x[1], m.x[2], m.r]


def test_InvalidOrder():
    with pytest.raises(AssertionError):
        _scalar_model(order=0)


def test_IndexedPerElementDict():
    m = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=[1, 2])
    m.I = pyo.Set(initialize=[0, 1, 2])
    m.x = pyo.Var(m.T, m.I)
    m.r = pyo.Var(m.T)
    m.Cone = Conic(
        m.T,
        x={t: [m.x[t, i] for i in m.I] for t in m.T},
        r=m.r,
        order={1: 2, 2: 3},
    )
    assert m.Cone[1].order == 2 and m.Cone[2].order == 3
    assert m.Cone[2].originalVariables == [m.x[2, 0], m.x[2, 1], m.x[2, 2], m.r[2]]
    assert "conic_constraint_neg" not in _constraintNames(m.Cone[1])
    assert "conic_constraint_neg" in _constraintNames(m.Cone[2])


def test_StandaloneModelAndFeasibility():
    blk = _scalar_model(order=3).Cone
    # point order follows variableNames = [x0, x1, r]
    assert blk.variableNames == ["x0", "x1", "r"]
    assert blk._testFeasibility([1.0, -1.0, 2.0])
    assert not blk._testFeasibility([3.0, 3.0, 1.0])
    assert not blk._testFeasibility([-3.0, -3.0, 1.0])  # violates the _neg side
    assert not blk._testFeasibility([0.0, 0.0, -1.0])  # r >= 0
    standalone = blk.generateStandaloneModel()
    assert _constraintNames(standalone) == {
        "r_nonnegativity", "conic_constraint", "conic_constraint_neg"
    }
    assert standalone.x0.bounds == (-5, 5)
    assert standalone.r.bounds == (0, 10)


def test_CloneAndPickle():
    m = _scalar_model()
    for m2 in (m.clone(), pickle.loads(pickle.dumps(m))):
        assert m2.Cone.originalVariables[-1] is m2.r
        assert m2.Cone.constraintFunctions[0].__self__ is m2.Cone

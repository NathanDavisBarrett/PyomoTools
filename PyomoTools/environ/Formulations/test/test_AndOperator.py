import pickle

import pyomo.environ as pyo

from ..AndOperator import AndOperator, AndOperatorData
from ....base.Solvers import DefaultSolver

CONSTRAINT_NAMES = {"A_geq_B_plus_C_minus_1", "A_leq_B", "A_leq_C"}


def _constraintNames(blk):
    return {c.local_name for c in blk.component_objects(pyo.Constraint)}


def test_Construction():
    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Binary)
    m.B = pyo.Var(domain=pyo.Binary)
    m.C = pyo.Var(domain=pyo.Binary)

    m.AO = AndOperator(A=m.A, B=m.B, C=m.C)

    # Check that constraints were created
    assert _constraintNames(m.AO) == CONSTRAINT_NAMES


def test_Construction_Indexed():
    m = pyo.ConcreteModel()
    m.I = pyo.Set(initialize=[1, 2, 3])
    m.A = pyo.Var(m.I, domain=pyo.Binary)
    m.B = pyo.Var(m.I, domain=pyo.Binary)
    m.C = pyo.Var(m.I, domain=pyo.Binary)

    m.AO = AndOperator(m.I, A=m.A, B=m.B, C=m.C)

    # Check that constraints were created
    for i in m.I:
        assert _constraintNames(m.AO[i]) == CONSTRAINT_NAMES
        assert m.AO[i].originalVariables == [m.B[i], m.C[i], m.A[i]]


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
def _scalar_model():
    m = pyo.ConcreteModel()
    m.A = pyo.Var(domain=pyo.Binary)
    m.B = pyo.Var(domain=pyo.Binary)
    m.C = pyo.Var(domain=pyo.Binary)
    m.AO = AndOperator(A=m.A, B=m.B, C=m.C)
    return m


def test_TruthTable():
    # (B, C, expected A)
    for b, c, a in [(1,1,1),(0,1,0),(1,0,0),(0,0,0)]:
        m = _scalar_model()
        m.B.fix(b)
        m.C.fix(c)
        m.obj = pyo.Objective(expr=m.A, sense=pyo.maximize)
        DefaultSolver("MILP").solve(m)
        assert round(pyo.value(m.A)) == a
        m.obj.sense = pyo.minimize
        DefaultSolver("MILP").solve(m)
        assert round(pyo.value(m.A)) == a


def test_IndexedPerElementDict():
    m = pyo.ConcreteModel()
    m.I = pyo.Set(initialize=[1, 2])
    m.A = pyo.Var(m.I, domain=pyo.Binary)
    m.B = pyo.Var(domain=pyo.Binary)
    m.C1 = pyo.Var(domain=pyo.Binary)
    m.C2 = pyo.Var(domain=pyo.Binary)
    m.AO = AndOperator(m.I, A=m.A, B=m.B, C={1: m.C1, 2: m.C2})
    assert m.AO[1].originalVariables == [m.B, m.C1, m.A[1]]
    assert m.AO[2].originalVariables == [m.B, m.C2, m.A[2]]


def test_StandaloneModelAndFeasibility():
    blk = _scalar_model().AO
    assert isinstance(blk, AndOperatorData)
    # point order follows variableNames = [B, C, A]
    assert blk.variableNames == ["B", "C", "A"]
    for b, c, a in [(1,1,1),(0,1,0),(1,0,0),(0,0,0)]:
        assert blk._testFeasibility([b, c, a])
        assert not blk._testFeasibility([b, c, 1 - a])
    assert not blk._testFeasibility([1, 1, 0])
    standalone = blk.generateStandaloneModel()
    assert _constraintNames(standalone) == CONSTRAINT_NAMES
    assert standalone.A.bounds == (0, 1)


def test_CloneAndPickle():
    m = _scalar_model()
    for m2 in (m.clone(), pickle.loads(pickle.dumps(m))):
        assert m2.AO.originalVariables[2] is m2.A
        assert m2.AO.constraintFunctions[0].__self__ is m2.AO

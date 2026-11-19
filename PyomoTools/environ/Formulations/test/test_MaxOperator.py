import pyomo.environ as pyo
import numpy as np
from ..MaxOperator import MaxOperator
from ....base.Solvers import DefaultSolver


def nonIndexed_Base(includeBinary, fullModel):
    solver = DefaultSolver("MILP")
    model = pyo.ConcreteModel()

    bBounds = (2, 10)
    cBounds = (-50, 100)

    model.A = pyo.Var()
    model.B = pyo.Var(bounds=bBounds)
    model.C = pyo.Var(bounds=cBounds)
    if includeBinary:
        model.Y = pyo.Var(domain=pyo.Binary)

    model.MO = MaxOperator(
        A=model.A,
        B=model.B,
        C=model.C,
        bBounds=bBounds,
        cBounds=cBounds,
        Y=model.Y if includeBinary else None,
        allowMaximizationPotential=fullModel,
    )

    if fullModel:
        model.obj = pyo.Objective(expr=model.A, sense=pyo.maximize)

        solver.solve(model)

        assert np.allclose([pyo.value(model.A), pyo.value(model.C)], [100, 100])

        model.obj.deactivate()

    model.obj1 = pyo.Objective(expr=model.A, sense=pyo.minimize)
    solver.solve(model)

    assert np.allclose([pyo.value(model.A), pyo.value(model.B)], [2, 2])

    if not fullModel:
        assert not hasattr(model.MO, "Y")


def test_NonIndexed_FullModel_ManualBinary():
    nonIndexed_Base(includeBinary=True, fullModel=True)


def test_NonIndexed_FullModel_AutoBinary():
    nonIndexed_Base(includeBinary=False, fullModel=True)


def test_NonIndexed_ConvexModel():
    nonIndexed_Base(includeBinary=False, fullModel=False)


def indexed_Base(includeBinary, fullModel):
    solver = DefaultSolver("MILP")
    model = pyo.ConcreteModel()

    n = 3
    model.TestSet = pyo.Set(initialize=list(range(n)))

    bBounds = (2, 10)
    cBounds = (-50, 100)

    model.A = pyo.Var(model.TestSet * model.TestSet)
    model.B = pyo.Var(model.TestSet * model.TestSet, bounds=bBounds)
    model.C = pyo.Var(model.TestSet * model.TestSet, bounds=cBounds)
    if includeBinary:
        model.Y = pyo.Var(model.TestSet * model.TestSet, domain=pyo.Binary)

    model.MO = MaxOperator(
        model.TestSet * model.TestSet,
        A=model.A,
        B=model.B,
        C=model.C,
        bBounds={ii: bBounds for ii in model.TestSet * model.TestSet},
        cBounds={ii: cBounds for ii in model.TestSet * model.TestSet},
        Y=model.Y if includeBinary else None,
        allowMaximizationPotential=fullModel,
    )

    if fullModel:
        model.obj = pyo.Objective(
            expr=sum(model.A[i1, i2] for i1, i2 in model.TestSet * model.TestSet),
            sense=pyo.maximize,
        )

        solver.solve(model)

        for ii in model.TestSet * model.TestSet:
            assert np.allclose(
                [pyo.value(model.A[ii]), pyo.value(model.C[ii])], [100, 100]
            )

        model.obj.deactivate()

    model.obj1 = pyo.Objective(
        expr=sum(model.A[i1, i2] for i1, i2 in model.TestSet * model.TestSet),
        sense=pyo.minimize,
    )
    solver.solve(model)

    for ii in model.TestSet * model.TestSet:
        assert np.allclose([pyo.value(model.A[ii]), pyo.value(model.B[ii])], [2, 2])

    if not fullModel:
        for ii in model.TestSet * model.TestSet:
            assert not hasattr(model.MO[ii], "Y")


def test_Indexed_FullModel_ManualBinary():
    indexed_Base(includeBinary=True, fullModel=True)


def test_Indexed_FullModel_AutoBinary():
    indexed_Base(includeBinary=False, fullModel=True)


def test_Indexed_ConvexModel():
    indexed_Base(includeBinary=False, fullModel=False)


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
import pickle

from ..MaxOperator import MaxOperatorData

CONVEX_NAMES = set("A_geq_B,A_geq_C".split(","))
BINARY_NAMES = CONVEX_NAMES | set("B_minus_C_leq_MY,C_minus_B_leq_M_minus_MY,A_leq_B_plus_M_minus_MY,A_leq_C_plus_MY".split(","))


def _scalar_model(**kw):
    model = pyo.ConcreteModel()
    model.A = pyo.Var()
    model.B = pyo.Var()
    model.C = pyo.Var()
    model.MO = MaxOperator(
        A=model.A, B=model.B, C=model.C, bBounds=(2, 10), cBounds=(-50, 100), **kw
    )
    return model


def _names(blk):
    return {c.local_name for c in blk.component_objects(pyo.Constraint)}


def test_ComponentsLiveOnTheBlock():
    model = _scalar_model()
    assert isinstance(model.MO, MaxOperatorData)
    assert model.MO.Y.is_binary()
    assert _names(model.MO) == BINARY_NAMES
    assert model.MO.bigM == 98


def test_ConvexComponents():
    model = _scalar_model(allowMaximizationPotential=False)
    assert not hasattr(model.MO, "Y")
    assert model.MO.variableNames == ["B", "C", "A"]
    assert _names(model.MO) == CONVEX_NAMES


def test_ConvexWithoutBounds():
    model = pyo.ConcreteModel()
    model.A = pyo.Var()
    model.B = pyo.Var()
    model.C = pyo.Var()
    model.MO = MaxOperator(A=model.A, B=model.B, C=model.C, allowMaximizationPotential=False)
    assert _names(model.MO) == CONVEX_NAMES


def test_IndexedPerElementParams():
    model = pyo.ConcreteModel()
    model.T = pyo.Set(initialize=[1, 2])
    model.A = pyo.Var(model.T)
    model.B = pyo.Var(model.T, bounds=(0, 5))
    model.C = pyo.Var(model.T, bounds=(0, 2))
    model.MO = MaxOperator(
        model.T,
        A=model.A,
        B=model.B,
        C=model.C,
        bBounds={1: (0, 1), 2: (0, 5)},
        cBounds=(0, 2),
    )
    assert model.MO[1].bigM == 2 and model.MO[2].bigM == 5
    assert model.MO[1].Y is not model.MO[2].Y

    model.B[1].fix(1)
    model.C[1].fix(0.5)
    model.B[2].fix(0)
    model.C[2].fix(2)
    model.obj = pyo.Objective(expr=sum(model.A[t] for t in model.T), sense=pyo.maximize)
    DefaultSolver("MILP").solve(model)
    for t in model.T:
        assert np.allclose(pyo.value(model.A[t]), max(model.B[t].value, model.C[t].value))


def test_StandaloneModelAndFeasibility():
    model = _scalar_model()
    blk = model.MO
    # point order follows variableNames = [B, C, A, Y]
    assert blk.variableNames == ["B", "C", "A", "Y"]
    assert blk._testFeasibility([5, 3, 5, 1])
    assert blk._testFeasibility([3, 5, 5, 0])
    assert not blk._testFeasibility([5, 3, 5, 0])
    assert not blk._testFeasibility([5, 3, 6, 1])
    standalone = blk.generateStandaloneModel()
    assert _names(standalone) == BINARY_NAMES
    assert standalone.A.bounds == (2, 100)
    assert standalone.B.bounds == (2, 10)

    convex = _scalar_model(allowMaximizationPotential=False).MO
    assert convex._testFeasibility([5, 3, 6])
    assert not convex._testFeasibility([5, 3, 4])


def test_CloneAndPickle():
    model = _scalar_model()
    for m2 in (model.clone(), pickle.loads(pickle.dumps(model))):
        assert m2.MO.originalVariables[2] is m2.A
        assert m2.MO.originalVariables[3] is m2.MO.Y
        assert m2.MO.constraintFunctions[0].__self__ is m2.MO

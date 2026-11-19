import pyomo.environ as pyo
from ..PWL import PWL
from ....base.Solvers import DefaultSolver

import numpy as np


def test_functionGenerator():
    def myFunc(x, magnitude, shift):
        return magnitude * np.sin(x - shift)

    myMag = 5
    myShift = np.pi / 2
    xBounds = (0, 2 * np.pi)

    model = pyo.ConcreteModel()
    model.X = pyo.Var(bounds=xBounds)
    model.Y = pyo.Var()

    model.PWL = PWL(
        func=myFunc,
        xVar=model.X,
        yVar=model.Y,
        xBounds=xBounds,
        numSegments=6,
        funcArgs=(myMag,),
        funcKwargs={"shift": myShift},
        verify=False,
    )

    model.obj = pyo.Objective(expr=model.Y, sense=pyo.maximize)
    solver = DefaultSolver("MILP")

    textX = np.linspace(*xBounds, 10)

    for x in textX:
        model.X.fix(x)
        solver.solve(model)
        yPred = myFunc(x, myMag, myShift)

        assert np.allclose(
            [pyo.value(model.Y)],
            [
                yPred,
            ],
            atol=0.1 * myMag,
        )


def test_arrayGenerator():
    def myFunc(x, magnitude, shift):
        return magnitude * np.sin(x - shift)

    myMag = 5
    myShift = np.pi / 2
    xBounds = (0, 2 * np.pi)

    xs = np.linspace(*xBounds, 20)
    ys = myFunc(xs, myMag, myShift)
    points = np.vstack([xs, ys]).T

    model = pyo.ConcreteModel()
    model.X = pyo.Var(bounds=xBounds)
    model.Y = pyo.Var()

    model.PWL = PWL(
        func=points,
        xVar=model.X,
        yVar=model.Y,
        xBounds=xBounds,
        numSegments=6,
        funcArgs=(myMag,),
        funcKwargs={"shift": myShift},
        verify=False,
    )

    model.obj = pyo.Objective(expr=model.Y, sense=pyo.maximize)
    solver = DefaultSolver("MILP")

    textX = np.linspace(*xBounds, 10)

    for x in textX:
        model.X.fix(x)
        solver.solve(model)
        yPred = myFunc(x, myMag, myShift)

        assert np.allclose(
            [pyo.value(model.Y)],
            [
                yPred,
            ],
            atol=0.1 * myMag,
        )


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
import pytest
from pyomo.core.base.piecewise import PiecewiseData

from ..PWL import PWLData

_POINTS = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 0.0]])


def _scalar_model(**kw):
    model = pyo.ConcreteModel()
    model.X = pyo.Var(bounds=(0, 3))
    model.Y = pyo.Var()
    model.PWL = PWL(
        func=_POINTS,
        xVar=model.X,
        yVar=model.Y,
        xBounds=(0, 3),
        numSegments=2,
        verify=False,
        **kw,
    )
    return model


def test_ComponentNames():
    model = _scalar_model()
    assert isinstance(model.PWL, PWLData)
    assert isinstance(model.PWL.piecewise, PiecewiseData)
    assert model.PWL.xBreaks == [0.0, 1.0, 3.0]
    assert model.PWL.yBreaks == [0.0, 2.0, 0.0]


def test_BadRelation():
    with pytest.raises(ValueError):
        _scalar_model(relation="!=")


def test_Relations():
    solver = DefaultSolver("MILP")
    for relation, sense, expected in (
        ("<=", pyo.maximize, 1.0),
        (">=", pyo.minimize, 1.0),
    ):
        model = _scalar_model(relation=relation)
        model.X.fix(2.0)
        model.Y.setlb(-100)
        model.Y.setub(100)
        model.obj = pyo.Objective(expr=model.Y, sense=sense)
        solver.solve(model)
        assert abs(pyo.value(model.Y) - expected) <= 1e-6


def test_IndexedPerElement():
    model = pyo.ConcreteModel()
    model.T = pyo.Set(initialize=[1, 2])
    model.X = pyo.Var(model.T, bounds=(0, 3))
    model.Y = pyo.Var(model.T)
    model.PWL = PWL(
        model.T,
        func={1: _POINTS, 2: np.array([[0.0, 1.0], [3.0, 4.0]])},
        xVar=model.X,
        yVar=model.Y,
        xBounds=(0, 3),
        numSegments=2,
        verify=False,
    )
    assert model.PWL[2].yBreaks == [1.0, 4.0]
    model.X.fix(2.0)
    model.obj = pyo.Objective(expr=model.Y[1] + model.Y[2], sense=pyo.maximize)
    DefaultSolver("MILP").solve(model)
    assert abs(pyo.value(model.Y[1]) - 1.0) <= 1e-6
    assert abs(pyo.value(model.Y[2]) - 3.0) <= 1e-6


def test_FeasibilityStandaloneAndEval():
    blk = _scalar_model().PWL
    assert blk.variableNames == ["xVar", "yVar"]
    assert blk.bounds == {"xVar": [0.0, 3.0], "yVar": [0.0, 2.0]}
    assert blk.eval(2.0) == 1.0
    assert blk._testFeasibility([2.0, 1.0])
    assert not blk._testFeasibility([2.0, 1.5])
    standalone = blk.generateStandaloneModel()
    standalone.xVar.fix(0.5)
    standalone.obj = pyo.Objective(expr=standalone.yVar)
    DefaultSolver("MILP").solve(standalone)
    assert abs(pyo.value(standalone.yVar) - 1.0) <= 1e-6


def test_Clone():
    # Not pickled: Pyomo's own Piecewise component builds its constraints from
    # local rule functions, which cannot be pickled (independent of this block).
    model = _scalar_model()
    for m2 in (model.clone(),):
        assert m2.PWL.originalVariables[0] is m2.X
        m2.X.fix(2.0)
        m2.obj = pyo.Objective(expr=m2.Y)
        DefaultSolver("MILP").solve(m2)
        assert abs(pyo.value(m2.Y) - 1.0) <= 1e-6

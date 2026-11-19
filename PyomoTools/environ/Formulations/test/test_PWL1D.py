from ..PWL1D import PWL1D
from ....base.Formulations.PWL1D import PWL1DParameters

import pyomo.environ as pyo
from ....base.Solvers import DefaultSolver


def test_general():
    """Test general PWL function using SOS2 formulation."""
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()

    params = PWL1DParameters(points=[(0, 0), (5, 5), (10, 0)])

    model.PWL = PWL1D(params=params, xVar=model.x, yVar=model.y)
    assert isinstance(model.PWL.weights, pyo.Var)
    assert isinstance(model.PWL.weightSum, pyo.Constraint)
    assert isinstance(model.PWL.sos2, pyo.SOSConstraint)
    assert isinstance(model.PWL.xValue, pyo.Constraint)
    assert isinstance(model.PWL.yValue, pyo.Constraint)

    model.c1 = pyo.Constraint(expr=model.y == model.x - 5)

    model.obj = pyo.Objective(expr=model.y, sense=pyo.maximize)

    solver = DefaultSolver("MILP")
    result = solver.solve(model, tee=False)

    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert abs(pyo.value(model.x) - 7.5) <= 1e-5
    assert abs(pyo.value(model.y) - 2.5) <= 1e-5


def test_concave():
    """Test concave PWL function using inequality constraints."""
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()

    params = PWL1DParameters(points=[(0, 0), (5, 5), (10, 0)], includeLB_y=False)

    model.PWL = PWL1D(params=params, xVar=model.x, yVar=model.y)
    assert isinstance(model.PWL.concaveInequalities, pyo.Constraint)

    model.c1 = pyo.Constraint(expr=model.y == model.x - 5)
    model.c2 = pyo.Constraint(expr=model.y == -model.x + 5)

    model.obj = pyo.Objective(expr=model.y, sense=pyo.maximize)

    solver = DefaultSolver("MILP")
    result = solver.solve(model, tee=False)

    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert abs(pyo.value(model.x) - 5.0) <= 1e-5
    assert abs(pyo.value(model.y) - 0.0) <= 1e-5


def test_convex():
    """Test convex PWL function using inequality constraints."""
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()

    params = PWL1DParameters(points=[(0, 5), (5, 0), (10, 5)], includeUB_y=False)

    model.PWL = PWL1D(params=params, xVar=model.x, yVar=model.y)
    assert isinstance(model.PWL.convexInequalities, pyo.Constraint)

    model.c1 = pyo.Constraint(expr=model.x == 3.5)
    model.c2 = pyo.Constraint(expr=model.y == 4.1)

    model.obj = pyo.Objective(expr=model.y, sense=pyo.maximize)

    solver = DefaultSolver("MILP")
    result = solver.solve(model, tee=False)

    assert result.solver.termination_condition == pyo.TerminationCondition.optimal


def test_linear():
    """Test linear PWL function (two points only)."""
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()

    params = PWL1DParameters(points=[(0, 0), (5, 10)])

    model.PWL = PWL1D(params=params, xVar=model.x, yVar=model.y)
    assert isinstance(model.PWL.linearEquality, pyo.Constraint)

    model.c1 = pyo.Constraint(expr=model.x == 2.5)

    model.obj = pyo.Objective(expr=model.y, sense=pyo.maximize)

    solver = DefaultSolver("LP")
    result = solver.solve(model, tee=False)

    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert abs(pyo.value(model.x) - 2.5) <= 1e-5
    assert abs(pyo.value(model.y) - 5.0) <= 1e-5  # y = 2*x, so y = 2*2.5 = 5


def _component_names(blk):
    return {
        c.local_name
        for c in blk.component_objects(
            (pyo.Var, pyo.Constraint, pyo.SOSConstraint, pyo.Set, pyo.RangeSet),
            descend_into=False,
        )
    }


def test_construction():
    """Test that components are properly created and named."""
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()

    # Test general PWL
    params_general = PWL1DParameters(points=[(0, 0), (5, 5), (10, 0)])
    model.PWL = PWL1D(params=params_general, xVar=model.x, yVar=model.y)

    # Check that components were created
    assert _component_names(model.PWL) == {
        "points",
        "weights",
        "weightSum",
        "sos2",
        "xValue",
        "yValue",
        "x_lb",
        "x_ub",
    }

    # Test linear PWL
    model2 = pyo.ConcreteModel()
    model2.a = pyo.Var()
    model2.b = pyo.Var()

    params_linear = PWL1DParameters(points=[(0, 0), (1, 1)])
    model2.PWL = PWL1D(params=params_linear, xVar=model2.a, yVar=model2.b)

    # Check that constraint was created
    assert _component_names(model2.PWL) == {"linearEquality", "x_lb", "x_ub"}

    # Convex / concave
    model3 = pyo.ConcreteModel()
    model3.x = pyo.Var()
    model3.y = pyo.Var()
    model3.PWL = PWL1D(
        params=PWL1DParameters(
            points=[(0, 5), (5, 0), (10, 5)], includeUB_y=False, includeUB_x=False
        ),
        xVar=model3.x,
        yVar=model3.y,
    )
    assert _component_names(model3.PWL) == {"segments", "convexInequalities", "x_lb"}


def test_indexed():
    """Test PWL function with indexed variables."""
    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=["A", "B"])
    model.x = pyo.Var(model.I)
    model.y = pyo.Var(model.I)

    # Create a dictionary of parameters, one for each index
    params = {
        "A": PWL1DParameters(points=[(0, 0), (5, 5), (10, 0)]),
        "B": PWL1DParameters(points=[(0, 0), (5, 5), (10, 0)]),
    }

    model.PWL = PWL1D(model.I, params=params, xVar=model.x, yVar=model.y)

    # Add constraints for y values
    model.c1 = pyo.Constraint(expr=model.y["A"] == model.x["A"] - 5)
    model.c2 = pyo.Constraint(expr=model.y["B"] == model.x["B"] - 2.5)

    model.obj = pyo.Objective(expr=model.y["A"] + model.y["B"], sense=pyo.maximize)

    solver = DefaultSolver("MILP")
    result = solver.solve(model, tee=False)

    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert abs(pyo.value(model.y["A"]) - 2.5) <= 1e-5
    assert abs(pyo.value(model.y["B"]) - 3.75) <= 1e-5


def test_parameter_validation():
    """Test that parameter validation works correctly."""
    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=["A", "B"])
    model.x = pyo.Var(model.I)
    model.y = pyo.Var(model.I)

    # Test 1: Non-indexed block with dictionary should raise error
    params_dict = {
        "A": PWL1DParameters(points=[(0, 0), (1, 1)]),
        "B": PWL1DParameters(points=[(0, 0), (1, 1)]),
    }

    try:
        model.PWL = PWL1D(params=params_dict, xVar=model.x["A"], yVar=model.y["A"])
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "should be a single PWL1DParameters object" in str(e)

    # Test 2: Indexed block with a single params object shares it (the old
    # function API raised here; the block API shares non-dict arguments).
    model2 = pyo.ConcreteModel()
    model2.I = pyo.Set(initialize=["A", "B"])
    model2.x = pyo.Var(model2.I)
    model2.y = pyo.Var(model2.I)

    params_single = PWL1DParameters(points=[(0, 0), (1, 1)])

    model2.PWL = PWL1D(model2.I, params=params_single, xVar=model2.x, yVar=model2.y)
    assert model2.PWL["A"].params is model2.PWL["B"].params

    # Test 3: Missing index in dictionary should raise error
    model3 = pyo.ConcreteModel()
    model3.I = pyo.Set(initialize=["A", "B", "C"])
    model3.x = pyo.Var(model3.I)
    model3.y = pyo.Var(model3.I)

    params_incomplete = {
        "A": PWL1DParameters(points=[(0, 0), (1, 1)]),
        "B": PWL1DParameters(points=[(0, 0), (1, 1)]),
        # Missing "C"
    }

    try:
        model3.PWL = PWL1D(
            model3.I, params=params_incomplete, xVar=model3.x, yVar=model3.y
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Missing PWL1DParameters for index C" in str(e)


# --------------------------------------------------------------------------- #
# Block-API specifics
# --------------------------------------------------------------------------- #
import pickle

from ..PWL1D import PWL1DData


def _scalar_model(points, **kw):
    model = pyo.ConcreteModel()
    model.x = pyo.Var()
    model.y = pyo.Var()
    model.PWL = PWL1D(
        params=PWL1DParameters(points=points, **kw), xVar=model.x, yVar=model.y
    )
    return model


def test_IndexedPerElement():
    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=["A", "B"])
    model.x = pyo.Var(model.I)
    model.y = pyo.Var(model.I)
    model.PWL = PWL1D(
        model.I,
        params={
            "A": PWL1DParameters(points=[(0, 0), (2, 4)]),
            "B": PWL1DParameters(points=[(0, 5), (5, 0), (10, 5)], includeUB_y=False),
        },
        xVar=model.x,
        yVar=model.y,
    )
    assert isinstance(model.PWL["A"], PWL1DData)
    assert hasattr(model.PWL["A"], "linearEquality")
    assert hasattr(model.PWL["B"], "convexInequalities")
    assert model.PWL["B"].originalVariables[0] is model.x["B"]


def test_FeasibilityAndStandalone():
    # point order follows variableNames = [xVar, yVar]
    general = _scalar_model([(0, 0), (5, 5), (10, 0)]).PWL
    assert general.variableNames == ["xVar", "yVar"]
    assert general.bounds == {"xVar": [0, 10], "yVar": [0, 5]}
    assert general._testFeasibility([2.5, 2.5])
    assert not general._testFeasibility([2.5, 2.0])
    assert not general._testFeasibility([11.0, 0.0])

    convex = _scalar_model([(0, 5), (5, 0), (10, 5)], includeUB_y=False).PWL
    assert convex._testFeasibility([2.5, 4.0])
    assert not convex._testFeasibility([2.5, 2.0])
    assert not convex._testFeasibility([-1.0, 10.0])

    linear = _scalar_model([(0, 0), (5, 10)]).PWL
    assert linear._testFeasibility([2.5, 5.0])
    assert not linear._testFeasibility([2.5, 4.0])

    for blk in (general, convex, linear):
        standalone = blk.generateStandaloneModel()
        assert _component_names(standalone) == _component_names(blk) | {
            "xVar",
            "yVar",
        }

    # The standalone general model solves to the PWL value
    standalone = general.generateStandaloneModel()
    standalone.c = pyo.Constraint(expr=standalone.xVar == 7.5)
    standalone.obj = pyo.Objective(expr=standalone.yVar, sense=pyo.maximize)
    DefaultSolver("MILP").solve(standalone, tee=False)
    assert abs(pyo.value(standalone.yVar) - 2.5) <= 1e-5


def test_CloneAndPickle():
    for points, kw in (
        ([(0, 0), (5, 5), (10, 0)], {}),
        ([(0, 5), (5, 0), (10, 5)], {"includeUB_y": False}),
    ):
        model = _scalar_model(points, **kw)
        for m2 in (model.clone(), pickle.loads(pickle.dumps(model))):
            assert m2.PWL.originalVariables[0] is m2.x
            assert m2.PWL.constraintFunctions[0].__self__ is m2.PWL
            m2.c = pyo.Constraint(expr=m2.x == 7.5)
            m2.obj = pyo.Objective(expr=m2.y, sense=pyo.minimize)
            DefaultSolver("MILP").solve(m2, tee=False)
            assert abs(pyo.value(m2.y) - 2.5) <= 1e-5

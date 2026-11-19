"""Tests for the phase-ordered environ BaseModel (kernel BaseModel replacement)."""

import pickle
from abc import abstractmethod
from dataclasses import dataclass

import pytest
import pyomo.environ as pyo
from pyomo.core.expr import identify_variables
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from pyomo.core.base.piecewise import Piecewise

from PyomoTools.environ import BaseModel, BaseModelData  # public import path
from ...base.Solvers import DefaultSolver


# --------------------------------------------------------------------------- #
# Fixture classes (module level so they pickle)
# --------------------------------------------------------------------------- #


@dataclass
class TankParams:
    capacity: float = 10.0


class RecorderData(BaseModelData):
    """Records the order in which phases run."""

    def Setup(self, params=None):
        super().Setup(params=params)
        self.log = ["Setup"]

    def Variables(self):
        super().Variables()
        self.log.append("Variables")

    def ChildBlocks(self):
        super().ChildBlocks()
        self.log.append("ChildBlocks")

    def Constraints(self):
        super().Constraints()
        self.log.append("Constraints")

    def Objective(self):
        super().Objective()
        self.log.append("Objective")


class Recorder(CustomBlock):
    _ComponentDataClass = RecorderData
    _default_ctype = None
    _default_rule = staticmethod(RecorderData._build_rule)

    def __init__(self, *args, params=None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class IndexedRecorder(Recorder):
    pass


class ScalarRecorder(ScalarCustomBlockMixin, RecorderData, Recorder):
    pass


Recorder._indexed_custom_block = IndexedRecorder
Recorder._scalar_custom_block = ScalarRecorder


class TankBaseData(BaseModelData):
    """Parent declares a constraint that uses a variable only children declare
    (the reason for the phase ordering)."""

    def Variables(self):
        super().Variables()
        self.level = pyo.Var(bounds=(0, self.params.capacity))

    def Constraints(self):
        super().Constraints()
        self.outflow_limit = pyo.Constraint(expr=self.outflow <= self.level)

    @property
    @abstractmethod
    def outflow(self): ...


class DrainTankData(TankBaseData):
    def Variables(self):
        super().Variables()
        self.drain = pyo.Var(domain=pyo.NonNegativeReals)

    @property
    def outflow(self):
        return self.drain


class DrainTank(CustomBlock):
    _ComponentDataClass = DrainTankData
    _default_ctype = None
    _default_rule = staticmethod(DrainTankData._build_rule)

    def __init__(self, *args, params=None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class IndexedDrainTank(DrainTank):
    pass


class ScalarDrainTank(ScalarCustomBlockMixin, DrainTankData, DrainTank):
    pass


DrainTank._indexed_custom_block = IndexedDrainTank
DrainTank._scalar_custom_block = ScalarDrainTank


class TankBase(CustomBlock):  # component for the abstract class
    _ComponentDataClass = TankBaseData
    _default_ctype = None
    _default_rule = staticmethod(TankBaseData._build_rule)


class IndexedTankBase(TankBase):
    pass


class ScalarTankBase(ScalarCustomBlockMixin, TankBaseData, TankBase):
    pass


TankBase._indexed_custom_block = IndexedTankBase
TankBase._scalar_custom_block = ScalarTankBase


class PlantData(BaseModelData):
    """Uses all four phases: child blocks built from params, linking
    constraints over them, and its own objective."""

    def Variables(self):
        super().Variables()
        self.total = pyo.Var()

    def ChildBlocks(self):
        super().ChildBlocks()
        self.tanks = pyo.Block()
        for name, p in self.params.items():
            self.tanks.add_component(name, DrainTank(params=p))

    def Constraints(self):
        super().Constraints()
        self.total_def = pyo.Constraint(
            expr=self.total == sum(t.drain for t in self.tanks.component_data_objects(pyo.Block, descend_into=False))
        )

    def Objective(self):
        super().Objective()
        self.obj = pyo.Objective(expr=self.total, sense=pyo.maximize)


class Plant(CustomBlock):
    _ComponentDataClass = PlantData
    _default_ctype = None
    _default_rule = staticmethod(PlantData._build_rule)

    def __init__(self, *args, params=None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class IndexedPlant(Plant):
    pass


class ScalarPlant(ScalarCustomBlockMixin, PlantData, Plant):
    pass


Plant._indexed_custom_block = IndexedPlant
Plant._scalar_custom_block = ScalarPlant


class SlicedData(BaseModelData):
    """Indexed-argument slicing: x and cap are per element, scale is shared."""

    _indexed_arguments = ("x", "cap")

    def Setup(self, *, x, cap, scale=1.0):
        super().Setup()
        # External components go in a container: `self.x = x` would try to
        # move a scalar Var from its parent block into this one.
        self.inputs = {"x": x}
        self.cap, self.scale = cap, scale

    def Constraints(self):
        super().Constraints()
        self.limit = pyo.Constraint(expr=self.scale * self.inputs["x"] <= self.cap)


class Sliced(CustomBlock):
    _ComponentDataClass = SlicedData
    _default_ctype = None
    _default_rule = staticmethod(SlicedData._build_rule)


class IndexedSliced(Sliced):
    pass


class ScalarSliced(ScalarCustomBlockMixin, SlicedData, Sliced):
    pass


Sliced._indexed_custom_block = IndexedSliced
Sliced._scalar_custom_block = ScalarSliced


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_phase_order_scalar():
    m = pyo.ConcreteModel()
    m.r = Recorder(params="p")
    assert m.r.log == ["Setup", "Variables", "ChildBlocks", "Constraints", "Objective"]
    assert m.r.params == "p"


@pytest.mark.parametrize("index", [[1, 2], [("a", 1), ("b", 2)]])
def test_phase_order_indexed(index):
    m = pyo.ConcreteModel()
    m.r = Recorder(index, params="p")
    for i in index:
        assert isinstance(m.r[i], RecorderData)
        assert m.r[i].log[0] == "Setup" and m.r[i].log[-1] == "Objective"
    # nothing leaks onto the indexed container
    assert "log" not in vars(m.r)


def test_base_model_is_usable_directly():
    m = pyo.ConcreteModel()
    m.b = BaseModel(params={"a": 1})
    assert isinstance(m.b, BaseModelData) and m.b.params == {"a": 1}


def test_parent_constraint_uses_child_variable():
    m = pyo.ConcreteModel()
    m.t = DrainTank(params=TankParams(capacity=4))
    assert m.t.level.ub == 4
    assert m.t.outflow_limit.body is not None
    assert any(v is m.t.drain for v in identify_variables(m.t.outflow_limit.body))


def test_abstract_parent_cannot_be_built():
    m = pyo.ConcreteModel()
    with pytest.raises(TypeError, match="outflow"):
        m.t = TankBase(params=TankParams())
    assert not hasattr(m, "t")


def test_child_blocks_and_block_level_objective_solve():
    m = pyo.ConcreteModel()
    m.plant = Plant(params={"t1": TankParams(3), "t2": TankParams(5)})
    assert isinstance(m.plant.tanks.t1, DrainTankData)
    assert m.plant.tanks.t2.level.ub == 5
    DefaultSolver("LP").solve(m)
    assert pyo.value(m.plant.total) == pytest.approx(8)


def test_indexed_argument_slicing():
    m = pyo.ConcreteModel()
    m.I = pyo.Set(initialize=[1, 2, 3])
    m.x = pyo.Var(m.I)
    m.s = Sliced(m.I, x=m.x, cap={1: 10, 2: 20, 3: 30}, scale=2.0)
    for i in m.I:
        assert m.s[i].inputs["x"] is m.x[i]
        assert m.s[i].cap == 10 * i
        assert m.s[i].scale == 2.0
        assert m.s[i].limit.upper == 10 * i


def test_indexed_argument_slicing_tuple_index():
    m = pyo.ConcreteModel()
    idx = [("a", 1), ("b", 2)]
    m.x = pyo.Var(idx)
    m.s = Sliced(idx, x=m.x, cap={k: k[1] for k in idx})
    assert m.s["b", 2].inputs["x"] is m.x["b", 2] and m.s["b", 2].cap == 2


def test_scalar_block_does_not_slice():
    m = pyo.ConcreteModel()
    m.x = pyo.Var()
    m.s = Sliced(x=m.x, cap=7)
    assert m.s.inputs["x"] is m.x and m.s.cap == 7


def test_clone_and_pickle():
    m = pyo.ConcreteModel()
    m.plant = Plant(params={"t1": TankParams(3)})
    for m2 in (m.clone(), pickle.loads(pickle.dumps(m))):
        assert isinstance(m2.plant, PlantData)
        assert isinstance(m2.plant.tanks.t1, DrainTankData)
        assert m2.plant.tanks.t1.level is not m.plant.tanks.t1.level


def test_assigning_external_scalar_component_is_refused():
    """Pinned gotcha: a scalar Var owned by another block cannot be stored as
    a plain attribute (Pyomo treats it as moving the component)."""

    m = pyo.ConcreteModel()
    m.x = pyo.Var()
    m.b = BaseModel()
    with pytest.raises(RuntimeError, match="Re-assigning the component"):
        m.b.x_ref = m.x


# --------------------------------------------------------------------------- #
# Subclassing BaseModel directly (generated Indexed/Scalar variants)
# --------------------------------------------------------------------------- #


class PumpData(BaseModelData):
    _indexed_arguments = ("params",)

    def Variables(self):
        super().Variables()
        self.flow = pyo.Var(bounds=(0, self.params.capacity))


class Pump(BaseModel):
    _ComponentDataClass = PumpData

    def __init__(self, *args, params: TankParams = None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class ExplicitPump(BaseModel):  # BaseModel subclass with hand-written variants
    _ComponentDataClass = PumpData


class IndexedExplicitPump(ExplicitPump):
    pass


class ScalarExplicitPump(ScalarCustomBlockMixin, PumpData, ExplicitPump):
    pass


ExplicitPump._indexed_custom_block = IndexedExplicitPump
ExplicitPump._scalar_custom_block = ScalarExplicitPump


def test_subclassing_basemodel_routes_scalar_and_indexed():
    m = pyo.ConcreteModel()
    m.p = Pump(params=TankParams(3))
    m.q = Pump([1, 2], params={1: TankParams(1), 2: TankParams(2)})
    assert type(m.p).__name__ == "ScalarPump" and isinstance(m.p, PumpData)
    assert type(m.q).__name__ == "IndexedPump"
    assert m.p.flow.ub == 3 and m.q[2].flow.ub == 2
    # published in this module, so pickle can find them
    assert globals()["IndexedPump"] is Pump._indexed_custom_block
    assert globals()["ScalarPump"] is Pump._scalar_custom_block


def test_subclassing_basemodel_pickles_and_clones_indexed():
    m = pyo.ConcreteModel()
    m.q = Pump([1, 2], params={1: TankParams(1), 2: TankParams(2)})
    for m2 in (m.clone(), pickle.loads(pickle.dumps(m))):
        assert m2.q[2].flow.ub == 2 and m2.q[2].flow is not m.q[2].flow


def test_hand_written_variants_on_basemodel_subclass_are_used():
    m = pyo.ConcreteModel()
    m.p = ExplicitPump(params=TankParams(1))
    m.q = ExplicitPump([1], params={1: TankParams(1)})
    assert type(m.p) is ScalarExplicitPump and type(m.q) is IndexedExplicitPump


def test_component_class_requires_basemodeldata():
    with pytest.raises(TypeError, match="BaseModelData subclass"):

        class Bad(BaseModel):
            _ComponentDataClass = pyo.Block


def test_abstract_data_class_can_be_declared_but_not_built():
    class AbstractUnit(BaseModel):
        _ComponentDataClass = TankBaseData

    m = pyo.ConcreteModel()
    with pytest.raises(TypeError, match="outflow"):
        m.t = AbstractUnit(params=TankParams())


# --------------------------------------------------------------------------- #
# Enforcement
# --------------------------------------------------------------------------- #


def _Build(dataBody, **kwargs):
    """Build a one-off block whose data class has the given methods."""
    data = type("UnitData", (BaseModelData,), dict(dataBody))
    component = type("Unit", (BaseModel,), {"_ComponentDataClass": data})
    m = pyo.ConcreteModel()
    m.u = component(**kwargs)
    return m


@pytest.mark.parametrize(
    "phase, make, belongs",
    [
        ("Constraints", lambda b: pyo.Var(), "Variables"),
        ("Variables", lambda b: pyo.Constraint(expr=b.x >= 0), "Constraints"),
        ("Variables", lambda b: pyo.Expression(expr=b.x), "Expressions or Constraints"),
        ("Constraints", lambda b: pyo.Objective(expr=b.x), "Objective"),
        ("Constraints", lambda b: pyo.Block(), "ChildBlocks"),
        ("Variables", lambda b: BaseModel(), "ChildBlocks"),
    ],
)
def test_component_in_wrong_phase_is_rejected(phase, make, belongs):
    def add(b):
        b.bad = make(b)

    def Variables(self):
        BaseModelData.Variables(self)
        self.x = pyo.Var(bounds=(0, 2))
        if phase == "Variables":
            add(self)

    def Constraints(self):
        BaseModelData.Constraints(self)
        add(self)

    body = {"Variables": Variables}
    if phase == "Constraints":
        body["Constraints"] = Constraints
    with pytest.raises(RuntimeError, match=f"'bad'.*declared in {phase}.*belongs in {belongs}"):
        _Build(body)


def test_allowed_components_outside_their_main_phase():
    def Variables(self):
        BaseModelData.Variables(self)
        self.x = pyo.Var(bounds=(0, 2))
        self.y = pyo.Var()
        self.pts = pyo.RangeSet(0, 2)

    def Constraints(self):
        BaseModelData.Constraints(self)
        self.e = pyo.Expression(expr=2 * self.x)
        self.ref = pyo.Reference(self.x)  # a Var-typed alias, not a new Var
        self.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
        self.segs = pyo.RangeSet(1, 2)  # sets and params are unrestricted
        self.k = pyo.Param(initialize=1)
        self.pw = Piecewise(self.y, self.x, pw_pts=[0, 1, 2], f_rule=[0, 1, 4], pw_constr_type="EQ")

    def Objective(self):
        BaseModelData.Objective(self)
        self.cost = pyo.Expression(expr=self.y)
        self.obj = pyo.Objective(expr=self.cost)

    m = _Build({"Variables": Variables, "Constraints": Constraints, "Objective": Objective})
    assert isinstance(m.u.pw, Piecewise) and m.u.ref.is_reference()


def test_missing_super_call_is_reported():
    class NoSuperData(BaseModelData):
        def Variables(self):
            self.x = pyo.Var()

    class NoSuperChildData(NoSuperData):
        def Variables(self):
            super().Variables()

    class NoSuperChild(BaseModel):
        _ComponentDataClass = NoSuperChildData

    m = pyo.ConcreteModel()
    with pytest.raises(TypeError, match=r"super\(\)\.Variables\(\).*NoSuperChildData, NoSuperData"):
        m.u = NoSuperChild()


def test_phase_method_cannot_be_called_after_build():
    m = pyo.ConcreteModel()
    m.t = DrainTank(params=TankParams())
    with pytest.raises(RuntimeError, match=r"Constraints\(\) was called outside the build"):
        m.t.Constraints()
    with pytest.raises(RuntimeError, match="outside the build"):
        m.t.Setup(params=None)  # base phase, not overridden by DrainTankData


def test_data_class_with_init_is_rejected():
    with pytest.raises(TypeError, match="defines __init__"):

        class InitData(BaseModelData):
            def __init__(self, component):
                super().__init__(component)


def test_components_may_be_added_after_build(caplog):
    m = pyo.ConcreteModel()
    m.t = DrainTank(params=TankParams())
    with caplog.at_level("DEBUG", logger="PyomoTools.environ.BaseModel"):
        m.t.extra = pyo.Var()
        m.t.extra_limit = pyo.Constraint(expr=m.t.extra <= m.t.level)
    assert "after it was built" in caplog.text
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m)


def test_guard_is_cleared_when_build_fails():
    def Variables(self):
        BaseModelData.Variables(self)
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        _Build({"Variables": Variables})


# --------------------------------------------------------------------------- #
# Expressions phase
# --------------------------------------------------------------------------- #


class LoadBaseData(BaseModelData):
    """Parent constraint uses an Expression only the subclass declares."""

    def Variables(self):
        super().Variables()
        self.cap = pyo.Var(bounds=(0, 10))

    def Constraints(self):
        super().Constraints()
        self.limit = pyo.Constraint(expr=self.load <= self.cap)


class TwoPartLoadData(LoadBaseData):
    def Variables(self):
        super().Variables()
        self.a = pyo.Var(bounds=(0, 4))
        self.b = pyo.Var(bounds=(0, 4))

    def Expressions(self):
        super().Expressions()
        self.load = pyo.Expression(expr=self.a + self.b)


class TwoPartLoad(BaseModel):
    _ComponentDataClass = TwoPartLoadData


def test_phases_run_in_order():
    order = []

    def make(name):
        def method(self):
            getattr(BaseModelData, name)(self)
            order.append(name)

        return method

    names = ["Parameters", "Variables", "ChildBlocks", "Expressions", "Constraints", "Objective"]
    _Build({n: make(n) for n in names})
    assert order == names


def test_parent_constraint_uses_child_expression():
    m = pyo.ConcreteModel()
    m.u = TwoPartLoad()
    body_vars = list(identify_variables(m.u.limit.body))
    assert any(v is m.u.a for v in body_vars) and any(v is m.u.b for v in body_vars)


@pytest.mark.parametrize(
    "make, belongs",
    [
        (lambda b: pyo.Var(), "Variables"),
        (lambda b: pyo.Constraint(expr=b.x >= 0), "Constraints"),
        (lambda b: pyo.Block(), "ChildBlocks"),
    ],
)
def test_only_expressions_in_expressions_phase(make, belongs):
    def Variables(self):
        BaseModelData.Variables(self)
        self.x = pyo.Var()

    def Expressions(self):
        BaseModelData.Expressions(self)
        self.ok = pyo.Expression(expr=2 * self.x)
        self.bad = make(self)

    with pytest.raises(RuntimeError, match=f"'bad'.*declared in Expressions.*belongs in {belongs}"):
        _Build({"Variables": Variables, "Expressions": Expressions})


# --------------------------------------------------------------------------- #
# Parameters phase
# --------------------------------------------------------------------------- #


class ValveData(BaseModelData):
    def Parameters(self):
        super().Parameters()
        self.limit = pyo.Param(initialize=self.params.capacity, mutable=True)
        self.steps = pyo.Set(initialize=[1, 2])

    def Variables(self):
        super().Variables()
        self.flow = pyo.Var(self.steps, bounds=(0, self.params.capacity))

    def Constraints(self):
        super().Constraints()
        self.cap = pyo.Constraint(self.steps, rule=self._CapRule)

    def _CapRule(self, b, t):
        return b.flow[t] <= b.limit


class Valve(BaseModel):
    _ComponentDataClass = ValveData


def test_parameters_phase_declares_mutable_params():
    m = pyo.ConcreteModel()
    m.v = Valve(params=TankParams(4))
    assert pyo.value(m.v.cap[1].upper) == 4
    m.v.limit = 2  # mutable: the constraint follows without a rebuild
    assert pyo.value(m.v.cap[1].upper) == 2


def test_var_in_parameters_phase_is_rejected():
    def Parameters(self):
        BaseModelData.Parameters(self)
        self.bad = pyo.Var()

    with pytest.raises(RuntimeError, match="'bad'.*declared in Parameters.*belongs in Variables"):
        _Build({"Parameters": Parameters})

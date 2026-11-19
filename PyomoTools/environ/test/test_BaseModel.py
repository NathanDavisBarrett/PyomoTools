"""Tests for the phase-ordered environ BaseModel (kernel BaseModel replacement)."""

import pickle
from abc import abstractmethod
from dataclasses import dataclass

import pytest
import pyomo.environ as pyo
from pyomo.core.expr import identify_variables
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin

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

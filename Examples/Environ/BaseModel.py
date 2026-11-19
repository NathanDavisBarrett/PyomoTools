"""
How to build object-oriented pyomo.environ models with PyomoTools' BaseModel.

BaseModel runs, for every block, Setup -> Variables -> ChildBlocks ->
Constraints -> Objective.  Each subclass overrides the phases it needs and
calls super() first, so every variable (from any class in the hierarchy)
exists before any constraint is written.

Model: two tanks that can each be switched on; a switched-on tank drains
between 2 and its capacity.  Maximize the total drain with at most one tank on.
"""

from abc import abstractmethod
from dataclasses import dataclass

import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin

from PyomoTools.environ import BaseModelData
from PyomoTools.environ.Formulations import DoubleSidedBigM
from PyomoTools.base.Solvers import DefaultSolver


@dataclass
class TankParams:
    capacity: float


# --------------------------------------------------------------------------- #
# An abstract unit: declares the variables and constraints every tank has, and
# leaves the drain limit to its subclasses.
# --------------------------------------------------------------------------- #
class TankData(BaseModelData):
    def Variables(self):
        super().Variables()
        self.on = pyo.Var(domain=pyo.Binary)
        self.potential = pyo.Var(bounds=(0, self.params.capacity))
        self.drain = pyo.Var(domain=pyo.NonNegativeReals)

    def ChildBlocks(self):
        super().ChildBlocks()
        # drain = on * potential, as a PyomoTools formulation block
        self.switch = DoubleSidedBigM(
            A=self.drain,
            B=self.potential,
            X=self.on,
            Bmin=0,
            Bmax=self.params.capacity,
        )

    def Constraints(self):
        super().Constraints()
        self.minimum = pyo.Constraint(expr=self.potential >= self.MinimumDrain())

    @abstractmethod
    def MinimumDrain(self) -> float: ...


class SimpleTankData(TankData):
    # In an indexed SimpleTank, element k receives params[k] (params is a dict).
    _indexed_arguments = ("params",)

    def MinimumDrain(self):
        return 2.0


# The four component classes (explicit so Pylance can see them).
class SimpleTank(CustomBlock):
    _ComponentDataClass = SimpleTankData
    _default_ctype = None
    _default_rule = staticmethod(SimpleTankData._build_rule)

    def __init__(self, *args, params: TankParams = None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class IndexedSimpleTank(SimpleTank):
    pass


class ScalarSimpleTank(ScalarCustomBlockMixin, SimpleTankData, SimpleTank):
    pass


SimpleTank._indexed_custom_block = IndexedSimpleTank
SimpleTank._scalar_custom_block = ScalarSimpleTank


# --------------------------------------------------------------------------- #
# The system: builds the tanks as child blocks, links them, owns the objective.
# --------------------------------------------------------------------------- #
class SystemData(BaseModelData):
    def ChildBlocks(self):
        super().ChildBlocks()
        # Indexed block, one element per tank name.
        self.tanks = SimpleTank(list(self.params), params=self.params)

    def Constraints(self):
        super().Constraints()
        self.one_on = pyo.Constraint(expr=sum(t.on for t in self.tanks.values()) <= 1)

    def Objective(self):
        super().Objective()
        self.obj = pyo.Objective(
            expr=sum(t.drain for t in self.tanks.values()), sense=pyo.maximize
        )


class System(CustomBlock):
    _ComponentDataClass = SystemData
    _default_ctype = None
    _default_rule = staticmethod(SystemData._build_rule)

    def __init__(self, *args, params: dict = None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class IndexedSystem(System):
    pass


class ScalarSystem(ScalarCustomBlockMixin, SystemData, System):
    pass


System._indexed_custom_block = IndexedSystem
System._scalar_custom_block = ScalarSystem


if __name__ == "__main__":
    model = pyo.ConcreteModel()
    model.system = System(params={"a": TankParams(5.0), "b": TankParams(8.0)})

    DefaultSolver("MILP").solve(model)
    for k, tank in model.system.tanks.items():
        print(k, "on" if round(pyo.value(tank.on)) else "off", pyo.value(tank.drain))

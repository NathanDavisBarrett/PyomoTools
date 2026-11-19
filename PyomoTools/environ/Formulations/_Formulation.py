"""Base data class for PyomoTools environ formulations.

The environ counterpart of ``PyomoTools.kernel.Formulations._Formulation``.
A formulation is a :class:`~PyomoTools.environ.BaseModel.BaseModelData` whose
``Setup`` registers the variables taking part in the relationship and whose
``Constraints`` phase registers constraint functions.  Registering (instead of
assigning ``pyo.Constraint`` directly) lets the formulation be re-built on
stand-alone variables for plotting and feasibility checks, exactly as in kernel.

Each constraint function receives the registered variables in the order of
``variableNames`` and returns either a relational expression or a bool (a bool
means "always satisfied / not applicable" and adds no constraint)::

    class MyRelationData(_FormulationData):
        _indexed_arguments = ("A", "B")

        def Setup(self, *, A, B, Bmax):
            self.RegisterVariables(["A", "B"], {"A": (A, None), "B": (B, (0, Bmax))})
            self.Bmax = Bmax

        def Constraints(self):
            super().Constraints()
            self.registerConstraint(self.Cap, name="Cap")

        def Cap(self, A, B):
            return A <= B
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pyomo.environ as pyo
from pyomo.core.base.var import VarData

from ..BaseModel import BaseModelData
from ...base.Formulations.PlotFeasibleScatter import PlotFeasibleScatter

VariableInfo = Dict[str, Tuple[Any, Optional[Tuple[Optional[float], Optional[float]]]]]


def ComponentBounds(component) -> Tuple[Optional[float], Optional[float]]:
    """(lb, ub) of a Var, (v, v) of a number, (None, None) otherwise."""
    if isinstance(component, (int, float)):
        return (component, component)
    if isinstance(component, VarData):
        return (component.lb, component.ub)
    return (None, None)


class _FormulationData(BaseModelData):
    """Base data class for all environ formulations in PyomoTools."""

    # ------------------------------------------------------------------ #
    # Registration helpers (call from Setup / Variables / Constraints)
    # ------------------------------------------------------------------ #
    def RegisterVariables(self, variableNames: List[str], variableInfo: VariableInfo):
        """Record the variables (or expressions / constants) of the relationship.

        Parameters
        ----------
        variableNames: list of str
            The order in which variables are passed to constraint functions.
        variableInfo: dict
            Maps each name to ``(component, bounds)``.  ``component`` may be
            None if the formulation creates it later (call
            :meth:`SetOriginalVariable` from ``Variables``).  ``bounds`` may be
            None or contain None entries; missing entries fall back to the
            component's own bounds.  Bounds are only used for plotting and
            stand-alone models.
        """
        self.variableNames = list(variableNames)
        self.originalVariables = [variableInfo[n][0] for n in self.variableNames]
        self._declaredBounds = {n: variableInfo[n][1] for n in self.variableNames}
        self._constraintFunctionNames: List[Union[str, Callable]] = []
        self.constraintNames: List[str] = []
        self._ComputeBounds()

    def SetOriginalVariable(self, name: str, component):
        """Replace a registered variable, e.g. with one created in ``Variables``."""
        self.originalVariables[self.variableNames.index(name)] = component
        self._ComputeBounds()

    def _ComputeBounds(self):
        self.bounds = {}
        self.plotAvailable = True
        for name, var in zip(self.variableNames, self.originalVariables):
            declared = self._declaredBounds[name]
            bounds = [None, None] if declared is None else list(declared)
            if len(bounds) != 2:
                raise ValueError(
                    f"Bounds for variable '{name}' must be a tuple of length 2."
                )
            own = ComponentBounds(var)
            if bounds[0] is None:
                bounds[0] = own[0]
            if bounds[1] is None:
                bounds[1] = own[1]
            if bounds[0] is None or bounds[1] is None:
                self.plotAvailable = False
            self.bounds[name] = bounds

    def registerConstraint(
        self, func: Callable[..., Union[Any, bool]], name: Optional[str] = None
    ):
        """Register a constraint function and add its constraint to this block.

        ``func`` receives the registered variables in ``variableNames`` order
        and returns a relational expression or a bool (bool adds nothing).
        Bound methods of this block are stored by name so the block can be
        cloned and pickled.
        """
        if name is None:
            name = f"Constraint_{len(self._constraintFunctionNames) + 1}"

        if getattr(func, "__self__", None) is self:
            if func.__name__ == name:
                # The constraint component would shadow the method it is
                # looked up by (kernel tolerated this; environ cannot).
                raise ValueError(
                    f"Constraint name '{name}' must differ from the name of its "
                    f"constraint function (e.g. '{name}Func')."
                )
            self._constraintFunctionNames.append(func.__name__)
        else:
            self._constraintFunctionNames.append(func)
        self.constraintNames.append(name)

        expr = func(*self.originalVariables)
        if isinstance(expr, (bool, np.bool_)):
            return
        self.add_component(name, pyo.Constraint(expr=expr))

    @property
    def constraintFunctions(self) -> List[Callable]:
        """The registered constraint functions, in registration order."""
        return [
            getattr(self, f) if isinstance(f, str) else f
            for f in self._constraintFunctionNames
        ]

    # ------------------------------------------------------------------ #
    # Stand-alone analysis (mirrors kernel _Formulation)
    # ------------------------------------------------------------------ #
    def generateStandaloneModel(self) -> pyo.ConcreteModel:
        """A ConcreteModel with one bounded Var per registered variable and
        the registered constraints written on those Vars."""
        model = pyo.ConcreteModel()
        for name in self.variableNames:
            model.add_component(
                name, pyo.Var(bounds=(self.bounds[name][0], self.bounds[name][1]))
            )
        standaloneVars = [model.component(n) for n in self.variableNames]
        for func, name in zip(self.constraintFunctions, self.constraintNames):
            expr = func(*standaloneVars)
            if isinstance(expr, (bool, np.bool_)):
                continue
            model.add_component(name, pyo.Constraint(expr=expr))
        return model

    def _testFeasibility(self, point) -> bool:
        """True if ``point`` (values in ``variableNames`` order) satisfies every
        registered constraint function."""
        for func in self.constraintFunctions:
            result = func(*point)
            if not isinstance(result, (bool, np.bool_)):
                result = bool(int(round(pyo.value(result))))
            if not result:
                return False
        return True

    def Plot_Scatter(self, numSamples=10000, color="blue", dotSize=10):
        """Plot the feasible region by sampling and feasibility-testing points."""
        PlotFeasibleScatter(
            self.variableNames,
            self.bounds,
            self._testFeasibility,
            numSamples=numSamples,
            color=color,
            dotSize=dotSize,
        )

    def Plot(self):
        """Plot the feasible region (polytope) of the stand-alone model."""
        from ..Polytope import Polytope

        model = self.generateStandaloneModel()
        Polytope(model, [model.component(n) for n in self.variableNames]).Plot()

from ...base.Formulations.PWL1D import PWL1DParameters, PWL1DType

import numpy as np
import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from collections.abc import Mapping
from typing import Union, Dict, Any

from ._Formulation import _FormulationData


class PWL1DData(_FormulationData):
    """
    A block to model a piecewise linear function y = f(x) in MILP or LP form.
    The formulation depends on ``params.pwl_type``.

    Components
    ----------
    linearEquality: pyo.Constraint
        LINEAR only: the single line through the two points.
    segments: pyo.RangeSet
        CONVEX / CONCAVE only: segment indices 1..num_points-1.
    convexInequalities / concaveInequalities: pyo.Constraint (indexed by segments)
        CONVEX / CONCAVE only: one inequality per segment.
    points: pyo.RangeSet
        GENERAL only: point indices 0..num_points-1.
    weights: pyo.Var (indexed by points)
        GENERAL only: non-negative SOS2 weights.
    weightSum, xValue, yValue: pyo.Constraint
        GENERAL only: weights sum to 1; x and y are the weighted points.
    sos2: pyo.SOSConstraint
        GENERAL only: SOS2 on ``weights``.
    x_lb, x_ub: pyo.Constraint
        x within the point range (if ``params.includeLB_x`` / ``includeUB_x``).

    Only ``linearEquality``, ``x_lb`` and ``x_ub`` are registered constraint
    functions; ``_testFeasibility`` and ``generateStandaloneModel`` are
    overridden here to also cover the segment / SOS2 components.
    """

    _indexed_arguments = ("params", "xVar", "yVar")

    def _ResolveIndexedArguments(self, idx, kwargs):
        params = kwargs.get("params")
        if isinstance(params, Mapping) and idx not in params:
            raise ValueError(
                f"Missing PWL1DParameters for index {idx} in params dictionary"
            )
        return super()._ResolveIndexedArguments(idx, kwargs)

    def Setup(
        self,
        *,
        params: PWL1DParameters,
        xVar: Union[pyo.Var, pyo.Expression],
        yVar: Union[pyo.Var, pyo.Expression],
    ):
        if not isinstance(params, PWL1DParameters):
            raise ValueError(
                "params should be a single PWL1DParameters object (or, for an "
                "indexed block, a dictionary mapping each index to PWL1DParameters), "
                f"not {type(params).__name__}"
            )
        self.params = params
        self.pwl_type = params.pwl_type
        if self.pwl_type not in (
            PWL1DType.LINEAR,
            PWL1DType.CONVEX,
            PWL1DType.CONCAVE,
            PWL1DType.GENERAL,
        ):
            raise ValueError(f"Unsupported PWL type: {self.pwl_type}")

        (xlb, xub), (ylb, yub) = params._point_box
        self.RegisterVariables(
            ["xVar", "yVar"],
            {"xVar": (xVar, (xlb, xub)), "yVar": (yVar, (ylb, yub))},
        )

    def Variables(self):
        super().Variables()
        if self.pwl_type == PWL1DType.GENERAL:
            self._AddWeights(self)

    def Constraints(self):
        super().Constraints()
        if self.pwl_type == PWL1DType.LINEAR:
            self.registerConstraint(self.linearEqualityFunc, name="linearEquality")
        else:
            self._AddInternalConstraints(self, *self.originalVariables)
        if self.params.includeLB_x:
            self.registerConstraint(self.x_lbFunc, name="x_lb")
        if self.params.includeUB_x:
            self.registerConstraint(self.x_ubFunc, name="x_ub")

    # ------------------------------------------------------------------ #
    # Registered constraint functions (work on Pyomo objects and floats)
    # ------------------------------------------------------------------ #
    def linearEqualityFunc(self, xVar, yVar):
        p1, p2 = self.params.points[0], self.params.points[1]
        return (yVar - p1[1]) * (p2[0] - p1[0]) == (xVar - p1[0]) * (p2[1] - p1[1])

    def x_lbFunc(self, xVar, yVar):
        return xVar >= self.params.points[0][0]

    def x_ubFunc(self, xVar, yVar):
        return xVar <= self.params.points[-1][0]

    def SegmentFunc(self, i, xVar, yVar):
        """Inequality for segment ``i`` (1-based) of a CONVEX / CONCAVE PWL."""
        p1, p2 = self.params.points[i - 1], self.params.points[i]
        dx = p2[0] - p1[0]
        lhs = (yVar - p1[1]) * dx
        rhs = (xVar - p1[0]) * (p2[1] - p1[1])
        if (self.pwl_type == PWL1DType.CONVEX) == (dx >= 0):
            return lhs >= rhs
        return lhs <= rhs

    # ------------------------------------------------------------------ #
    # Internal (non-registered) components, also used for standalone models
    # ------------------------------------------------------------------ #
    def _AddWeights(self, blk):
        blk.points = pyo.RangeSet(0, self.params.num_points - 1)
        blk.weights = pyo.Var(blk.points, domain=pyo.NonNegativeReals)

    def _AddInternalConstraints(self, blk, xVar, yVar):
        pts = self.params.points
        if self.pwl_type in (PWL1DType.CONVEX, PWL1DType.CONCAVE):
            blk.segments = pyo.RangeSet(1, len(pts) - 1)
            name = (
                "convexInequalities"
                if self.pwl_type == PWL1DType.CONVEX
                else "concaveInequalities"
            )
            # Pass the expressions as a dict (not a closure) so the block can
            # be cloned and pickled.
            exprs = {i: self.SegmentFunc(i, xVar, yVar) for i in blk.segments}
            blk.add_component(name, pyo.Constraint(blk.segments, rule=exprs))
        elif self.pwl_type == PWL1DType.GENERAL:
            w = blk.weights
            blk.weightSum = pyo.Constraint(expr=sum(w[i] for i in blk.points) == 1)
            blk.sos2 = pyo.SOSConstraint(var=w, sos=2)
            blk.xValue = pyo.Constraint(
                expr=xVar == sum(w[i] * pts[i][0] for i in blk.points)
            )
            blk.yValue = pyo.Constraint(
                expr=yVar == sum(w[i] * pts[i][1] for i in blk.points)
            )

    # ------------------------------------------------------------------ #
    # Analysis overrides
    # ------------------------------------------------------------------ #
    def _testFeasibility(self, point, tol: float = 1e-6) -> bool:
        if not super()._testFeasibility(point):
            return False
        x, y = (float(pyo.value(v)) for v in point)
        if self.pwl_type in (PWL1DType.CONVEX, PWL1DType.CONCAVE):
            return all(
                bool(self.SegmentFunc(i, x, y))
                for i in range(1, self.params.num_points)
            )
        if self.pwl_type == PWL1DType.GENERAL:
            xs = [p[0] for p in self.params.points]
            ys = [p[1] for p in self.params.points]
            if x < xs[0] - tol or x > xs[-1] + tol:
                return False
            return abs(y - float(np.interp(x, xs, ys))) <= tol
        return True

    def generateStandaloneModel(self) -> pyo.ConcreteModel:
        model = super().generateStandaloneModel()
        if self.pwl_type == PWL1DType.GENERAL:
            self._AddWeights(model)
        if self.pwl_type != PWL1DType.LINEAR:
            self._AddInternalConstraints(model, model.xVar, model.yVar)
        return model


class PWL1D(CustomBlock):
    """
    A block to model a piecewise linear function in MILP or LP form.

    The block creates the appropriate constraints based on the PWL type:
    - LINEAR: Single linear equality constraint (``linearEquality``)
    - CONVEX: Linear inequalities for convex hull (``convexInequalities``)
    - CONCAVE: Linear inequalities for concave envelope (``concaveInequalities``)
    - GENERAL: SOS2 formulation with weights (``weights``, ``weightSum``,
      ``sos2``, ``xValue``, ``yValue``)

    plus ``x_lb`` / ``x_ub`` if requested by ``params``.

    Scalar use::

        m.pwl = PWL1D(params=p, xVar=m.x, yVar=m.y)

    Indexed use (params, xVar and yVar may be indexed components or dicts keyed
    by the block index; a single PWL1DParameters is shared by every element)::

        m.pwl = PWL1D(m.I, params={"A": pA, "B": pB}, xVar=m.x, yVar=m.y)

    Parameters
    ----------
    params: PWL1DParameters | Dict[Any, PWL1DParameters]
        The parameters defining the piecewise linear function.
    xVar: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing the x-coordinate
    yVar: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing the y-coordinate
    """

    _ComponentDataClass = PWL1DData
    _default_ctype = None
    _default_rule = staticmethod(PWL1DData._build_rule)

    def __init__(
        self,
        *args,
        params: Union[PWL1DParameters, Dict[Any, PWL1DParameters]],
        xVar: Union[pyo.Var, pyo.Expression],
        yVar: Union[pyo.Var, pyo.Expression],
        **kwargs,
    ):
        super().__init__(*args, params=params, xVar=xVar, yVar=yVar, **kwargs)


class IndexedPWL1D(PWL1D):
    pass


class ScalarPWL1D(ScalarCustomBlockMixin, PWL1DData, PWL1D):
    pass


PWL1D._indexed_custom_block = IndexedPWL1D
PWL1D._scalar_custom_block = ScalarPWL1D

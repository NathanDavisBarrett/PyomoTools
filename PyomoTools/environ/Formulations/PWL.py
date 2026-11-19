import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from inspect import isfunction
import matplotlib.pyplot as plt
import numpy as np
from pyomo.core import Piecewise
from pwlf import PiecewiseLinFit
from typing import Callable, Union

from ._Formulation import _FormulationData

_CONSTR_TYPE_MAP = {"==": "EQ", "<=": "UB", ">=": "LB"}


class PWLData(_FormulationData):
    """
    A block that creates a PWL approximation y (relation) f(x) of a function
    (fitted with ``pwlf``) or of a given array of points, using Pyomo's
    ``Piecewise`` component.

    Components
    ----------
    piecewise: pyomo.core.Piecewise
        The Pyomo Piecewise block linking ``yVar`` to ``xVar``.

    Attributes
    ----------
    xBreaks, yBreaks: list of float
        The breakpoints used.

    No constraint functions are registered (``Piecewise`` builds its own
    variables and constraints); ``_testFeasibility`` and
    ``generateStandaloneModel`` are overridden to use the breakpoints.
    """

    _indexed_arguments = ("func", "xVar", "yVar", "xBounds", "numSegments")

    def Setup(
        self,
        *,
        func: Union[Callable, np.ndarray],
        xVar: pyo.Var,
        yVar: pyo.Var,
        xBounds: list,
        numSegments: int,
        relation: str = "==",
        funcArgs: tuple = (),
        funcKwargs: dict = {},
        verify: bool = True,
        formulation: str = "DCC",
        numFineResolutionSegments: int = 50,
    ):
        if isfunction(func):
            xData = np.linspace(xBounds[0], xBounds[1], numFineResolutionSegments)
            yData = np.array([func(x, *funcArgs, **funcKwargs) for x in xData])

            my_pwlf = PiecewiseLinFit(xData, yData)
            xBreaks = my_pwlf.fit(numSegments)
            yBreaks = my_pwlf.predict(xBreaks)

            if verify:
                fig, ax = plt.subplots(1, 1)
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.plot(xData, yData, label="Original Function")
                ax.plot(xBreaks, yBreaks, label="PWL Approximation")
                ax.legend()
                ax.set_title(
                    'Your code will resume once you close this window.\nTo disable visual verification, pass "verify=False" to the PWL block.'
                )
                plt.show()
        else:
            func = np.asarray(func)
            xBreaks = func[:, 0]
            yBreaks = func[:, 1]
            if verify:
                fig, ax = plt.subplots(1, 1)
                ax.set_xlabel("x")
                ax.set_ylabel("y")
                ax.plot(xBreaks, yBreaks, ".", color="tab:blue")
                ax.plot(xBreaks, yBreaks, color="tab:blue")
                ax.set_title(
                    'Your code will resume once you close this window.\nTo disable visual verification, pass "verify=False" to the PWL block.'
                )
                plt.show()

        if relation not in _CONSTR_TYPE_MAP:
            raise ValueError(f'"{relation}" is not a recognized relation.')

        self.xBreaks = [float(x) for x in xBreaks]
        self.yBreaks = [float(y) for y in yBreaks]
        self.relation = relation
        self.formulation = formulation

        self.RegisterVariables(
            ["xVar", "yVar"],
            {
                "xVar": (xVar, (min(self.xBreaks), max(self.xBreaks))),
                "yVar": (yVar, (min(self.yBreaks), max(self.yBreaks))),
            },
        )

    def Constraints(self):
        super().Constraints()
        xVar, yVar = self.originalVariables
        self.piecewise = self._MakePiecewise(xVar, yVar)

    def _MakePiecewise(self, xVar, yVar):
        return Piecewise(
            yVar,
            xVar,
            pw_constr_type=_CONSTR_TYPE_MAP[self.relation],
            pw_pts=list(self.xBreaks),
            f_rule=list(self.yBreaks),
            pw_repn=self.formulation,
        )

    # ------------------------------------------------------------------ #
    # Analysis overrides
    # ------------------------------------------------------------------ #
    def eval(self, x=None):
        """The PWL value f(x); x defaults to the current value of ``xVar``."""
        if x is None:
            x = pyo.value(self.originalVariables[0])
        order = np.argsort(self.xBreaks)
        return float(
            np.interp(x, np.asarray(self.xBreaks)[order], np.asarray(self.yBreaks)[order])
        )

    def _testFeasibility(self, point, tol: float = 1e-6) -> bool:
        x, y = (float(pyo.value(v)) for v in point)
        if x < min(self.xBreaks) - tol or x > max(self.xBreaks) + tol:
            return False
        f = self.eval(x)
        if self.relation == "==":
            return abs(y - f) <= tol
        if self.relation == "<=":
            return y <= f + tol
        return y >= f - tol

    def generateStandaloneModel(self) -> pyo.ConcreteModel:
        model = super().generateStandaloneModel()
        model.piecewise = self._MakePiecewise(model.xVar, model.yVar)
        return model


class PWL(CustomBlock):
    """
    A block that creates a PWL approximation of the function provided.

    Scalar use::

        m.pwl = PWL(func=f, xVar=m.x, yVar=m.y, xBounds=(0, 1), numSegments=4,
                    verify=False)

    Indexed use (func, xVar, yVar, xBounds and numSegments may be indexed
    components or dicts keyed by the block index)::

        m.pwl = PWL(m.T, func=f, xVar=m.x, yVar=m.y, xBounds=(0, 1),
                    numSegments=4, verify=False)

    Parameters
    ----------
    func: python function OR a numpy array
        The nonlinear function you'd like to approximate using PWL. This should be a python function that takes in the value "x" (along with some other optional arguments or key-word arguments) and returns the value "y".

        Alternatively you could pass a numpy array of shape (n,2) where n is a number of points. The first column should be all the x-coordinates of the points of the function. The second column should be all the y-coordinates.
    xVar: pyo.Var
        The pyomo variable that represents "x" in this relationship
    yVar: pyo.Var
        The pyomo variable that represents "y" in this relationship
    xBounds: list
        A list of two floats representing the minimum and maximum possible values of "x"
    numSegments: int
        The number of linear segments to have in this relationship.
    relation: str (optional, Default = "==")
        The type of relationship you'd like this to be: "==", "<=", or ">="
    funcArgs: tuple (optional, Default = ())
        Additional positional arguments to pass to "func" (``args`` in the
        old function API).
    funcKwargs: dict (optional, Default = {})
        Additional key-word arguments to pass to "func" (``kwargs`` in the
        old function API).
    verify: bool (optional, Default = True)
        An indication of whether or not you'd like to verify that the PWL approximation is a decent approximation by visually inspecting it.
    formulation: str (optional, Default = "DCC")
        The PWL formulation style to use. For options, see the "pw_repn" section of the "Piecewise Linear Expressions" sections of this site: https://pyomo.readthedocs.io/en/stable/pyomo_modeling_components/Expressions.html#piecewise-linear-expressions . Note that "SOS2" is generally the fastest, but it is only compatible with a few solvers ("guorbi","cplex", "cbc","scip")
    numFineResolutionSegments: int (optional, Default=50)
        When determining the optimal PWL points, we first approximate the "func" provided as a series of discrete points. This is the number of points to use in this discretization. Note that when numSegments gets bigger (e.g. larger than 6) it can take this code a long time to optimize the PWL points. In such a case, you may want to consider decreeing this value to boost computational time. Also note that if you bypass the automatic generation of the PWL points by passing an array of existing points as "func", you can simply disregard this parameter.
    """

    _ComponentDataClass = PWLData
    _default_ctype = None
    _default_rule = staticmethod(PWLData._build_rule)

    def __init__(
        self,
        *args,
        func: Union[Callable, np.ndarray],
        xVar: pyo.Var,
        yVar: pyo.Var,
        xBounds: list,
        numSegments: int,
        relation: str = "==",
        funcArgs: tuple = (),
        funcKwargs: dict = {},
        verify: bool = True,
        formulation: str = "DCC",
        numFineResolutionSegments: int = 50,
        **kwargs,
    ):
        super().__init__(
            *args,
            func=func,
            xVar=xVar,
            yVar=yVar,
            xBounds=xBounds,
            numSegments=numSegments,
            relation=relation,
            funcArgs=funcArgs,
            funcKwargs=funcKwargs,
            verify=verify,
            formulation=formulation,
            numFineResolutionSegments=numFineResolutionSegments,
            **kwargs,
        )


class IndexedPWL(PWL):
    pass


class ScalarPWL(ScalarCustomBlockMixin, PWLData, PWL):
    pass


PWL._indexed_custom_block = IndexedPWL
PWL._scalar_custom_block = ScalarPWL

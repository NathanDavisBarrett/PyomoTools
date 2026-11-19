import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union

from ._Formulation import _FormulationData, ComponentBounds


class DoubleSidedBigMData(_FormulationData):
    """
    A block to model the following relationship in MILP form:

        A = X * B + C

    where
    * A is a Real number
    * B is a Real number
    * C is a Real number, binary, or parameter
    * X is a binary.

    Components
    ----------
    X: pyo.Var
        Only if no ``X`` argument was given: the generated binary.
    LowerBound0, LowerBound1: pyo.Constraint
        Lower bounds for X = 0 / X = 1 (if ``includeLowerBounds``).
    UpperBound0, UpperBound1: pyo.Constraint
        Upper bounds for X = 0 / X = 1 (if ``includeUpperBounds``).
    """

    _indexed_arguments = ("A", "B", "Bmin", "Bmax", "C", "X")

    def Setup(
        self,
        *,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        Bmin: float,
        Bmax: float,
        C: Union[pyo.Var, pyo.Expression, float] = 0.0,
        X: Union[pyo.Var, pyo.Expression] = None,
        includeUpperBounds: bool = True,
        includeLowerBounds: bool = True,
    ):
        Cbounds = ComponentBounds(C)
        Abounds = (
            None if Cbounds[0] is None else min(Bmin, Cbounds[0]),
            None if Cbounds[1] is None else max(Bmax, Cbounds[1]),
        )
        self.RegisterVariables(
            ["B", "X", "A", "C"],
            {
                "A": (A, Abounds),
                "B": (B, (Bmin, Bmax)),
                "X": (X, (0, 1)),
                "C": (C, Cbounds),
            },
        )
        self.Bmin = Bmin
        self.Bmax = Bmax
        self.includeUpperBounds = includeUpperBounds
        self.includeLowerBounds = includeLowerBounds

    def Variables(self):
        super().Variables()
        if self.originalVariables[self.variableNames.index("X")] is None:
            self.X = pyo.Var(domain=pyo.Binary)
            self.SetOriginalVariable("X", self.X)

    def Constraints(self):
        super().Constraints()
        if self.includeLowerBounds:
            self.registerConstraint(self.LowerBound0Func, name="LowerBound0")
            self.registerConstraint(self.LowerBound1Func, name="LowerBound1")
        if self.includeUpperBounds:
            self.registerConstraint(self.UpperBound0Func, name="UpperBound0")
            self.registerConstraint(self.UpperBound1Func, name="UpperBound1")

    def LowerBound0Func(self, B, X, A, C):
        return A >= self.Bmin * X + C

    def LowerBound1Func(self, B, X, A, C):
        return A >= B + self.Bmax * (X - 1) + C

    def UpperBound0Func(self, B, X, A, C):
        return A <= self.Bmax * X + C

    def UpperBound1Func(self, B, X, A, C):
        return A <= B + self.Bmin * (X - 1) + C

    def eval(self):
        """Assuming values are loaded for B, X, and C, return the value of A."""
        B, X, _, C = self.originalVariables
        return pyo.value(B) * pyo.value(X) + pyo.value(C)


class DoubleSidedBigM(CustomBlock):
    """
    A block to model the following relationship in MILP form:

        A = X * B + C

    where A and B are Real, C is a Real number, binary, or parameter, and X is
    a binary.

    Scalar use::

        m.rel = DoubleSidedBigM(A=m.A, B=m.B, Bmin=-2, Bmax=10)

    Indexed use (A, B, Bmin, Bmax, C and X may be indexed components or dicts
    keyed by the block index; anything else is shared by every element)::

        m.rel = DoubleSidedBigM(m.T, A=m.A, B=m.B, Bmin=bmin, Bmax=bmax)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship
    B: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "B" in this relationship
    Bmin: float | dict
        The minimum possible value of "B"
    Bmax: float | dict
        The maximum possible value of "B"
    C: pyo.Var | pyo.Expression | float | dict (optional, Default=0.0)
        The value of "C" in this relationship.
    X: pyo.Var | pyo.Expression (optional, Default = None)
        The Pyomo variable or expression representing "X" in this relationship.
        If "X" is an expression it must evaluate to a binary value in the true
        feasible space. If None is provided, a binary variable ``X`` is created
        on the block.
    includeUpperBounds: bool (optional, Default=True)
        Whether to add the upper bounds of this relationship. Only set this to
        False if "A" will never be maximized.
    includeLowerBounds: bool (optional, Default=True)
        Whether to add the lower bounds of this relationship. Only set this to
        False if "A" will never be minimized.
    """

    _ComponentDataClass = DoubleSidedBigMData
    _default_ctype = None
    _default_rule = staticmethod(DoubleSidedBigMData._build_rule)

    def __init__(
        self,
        *args,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        Bmin: Union[float, dict],
        Bmax: Union[float, dict],
        C: Union[pyo.Var, pyo.Expression, float, dict] = 0.0,
        X: Union[pyo.Var, pyo.Expression] = None,
        includeUpperBounds: bool = True,
        includeLowerBounds: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            A=A,
            B=B,
            Bmin=Bmin,
            Bmax=Bmax,
            C=C,
            X=X,
            includeUpperBounds=includeUpperBounds,
            includeLowerBounds=includeLowerBounds,
            **kwargs,
        )


class IndexedDoubleSidedBigM(DoubleSidedBigM):
    pass


class ScalarDoubleSidedBigM(ScalarCustomBlockMixin, DoubleSidedBigMData, DoubleSidedBigM):
    pass


DoubleSidedBigM._indexed_custom_block = IndexedDoubleSidedBigM
DoubleSidedBigM._scalar_custom_block = ScalarDoubleSidedBigM

import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union, Tuple

from ._Formulation import _FormulationData


class ConditionalGeqData(_FormulationData):
    """
    A block to model the following relationship in MILP form:

        A <= alpha - epsilon  if X == 0
        A >= alpha            if X == 1

    See :class:`ConditionalGeq` for the parameters.

    Components
    ----------
    X: pyo.Var
        Only if no ``X`` argument was given: the generated binary.
    UpperBound: pyo.Constraint
        X * (alpha - Amin) <= A - Amin
    LowerBound: pyo.Constraint
        X * (Amax - (alpha - epsilon)) >= A - (alpha - epsilon)
    """

    _indexed_arguments = ("A", "alpha", "X", "epsilon", "A_bounds")

    def Setup(
        self,
        *,
        A: Union[pyo.Var, pyo.Expression],
        alpha: float,
        X: Union[pyo.Var, pyo.Expression] = None,
        epsilon: float = 1e-5,
        A_bounds: Tuple[float, float] = None,
    ):
        Amin, Amax = self.GetBounds(A, A_bounds)

        assert (
            Amin <= Amax - epsilon
        ), "The minimum bound of A must be less than or equal to the maximum bound of A minus epsilon."

        self.RegisterVariables(
            ["A", "X"], {"A": (A, (Amin, Amax)), "X": (X, (0, 1))}
        )
        self.alpha = alpha
        self.epsilon = epsilon
        self.Amin = Amin
        self.Amax = Amax

    def Variables(self):
        super().Variables()
        if self.originalVariables[self.variableNames.index("X")] is None:
            self.X = pyo.Var(domain=pyo.Binary)
            self.SetOriginalVariable("X", self.X)

    def Constraints(self):
        super().Constraints()
        self.registerConstraint(self.UpperBoundFunc, name="UpperBound")
        self.registerConstraint(self.LowerBoundFunc, name="LowerBound")

    def UpperBoundFunc(self, A, X):
        return X * (self.alpha - self.Amin) <= A - self.Amin

    def LowerBoundFunc(self, A, X):
        return X * (self.Amax - (self.alpha - self.epsilon)) >= A - (
            self.alpha - self.epsilon
        )

    @staticmethod
    def GetBounds(A, A_bounds) -> Tuple[float, float]:
        """
        Get the bounds (Amin, Amax) of "A".

        ``A_bounds`` may be a (min, max) pair (either entry None to fall back
        to the bound of "A" itself), a single number (used for both bounds) or
        None (use the bounds of "A").
        """
        if A_bounds is not None:
            if isinstance(A_bounds, (tuple, list)):
                Amin, Amax = A_bounds
            else:
                Amin, Amax = A_bounds, A_bounds
        else:
            Amin = None
            Amax = None

        if Amin is None and hasattr(A, "lb"):
            Amin = A.lb
        if Amax is None and hasattr(A, "ub"):
            Amax = A.ub

        assert (
            Amin is not None
        ), "Unable to determine the lower bound of A. Please provide A_bounds or ensure A has intrinsic bounds."
        assert (
            Amax is not None
        ), "Unable to determine the upper bound of A. Please provide A_bounds or ensure A has intrinsic bounds."

        return Amin, Amax


class ConditionalGeq(CustomBlock):
    """
    A block to model the following relationship in MILP form:

        A < alpha  if X == 0
        A >= alpha if X == 1

    Or, more precisely:

        A <= alpha - epsilon  if X == 0
        A >= alpha            if X == 1

    where
    * A is a variable (real or integer)
    * X is a binary
    * alpha is a constant parameter
    * epsilon is a small positive constant. Note that a zero-valued epsilon is allowed but will lead to X==0 and X==1 being valid at A == alpha. A negative value is also allowed but will lead to X==0 and X==1 being valid for alpha <= A <= alpha - epsilon.

    Scalar use::

        m.cg = ConditionalGeq(A=m.A, alpha=5, A_bounds=(-2, 10))

    Indexed use (A, alpha, X, epsilon and A_bounds may be indexed components
    or dicts keyed by the block index; anything else is shared by every
    element)::

        m.cg = ConditionalGeq(m.T, A=m.A, alpha=alphas)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship.
    alpha: float | dict
        The value of "alpha" in this relationship. This is the threshold that "A" must meet or exceed when "X" is 1.
    X: pyo.Var | pyo.Expression (optional, Default = None)
        The Pyomo variable or expression representing "X" in this relationship. Note that if "X" is an expression, it must evaluate to a binary value in the true feasible space. If None is provided, a binary variable ``X`` is created on the block.
    epsilon: float | dict (optional, Default=1e-5)
        A small positive constant to ensure strict inequality when "X" is 0.
    A_bounds: Tuple[float,float] | dict (optional, Default=None)
        A tuple indicating the minimum and maximum possible values of "A". This is required if "A" does not have intrinsic bounds already defined or if "A" is an expression. A None entry falls back to the corresponding bound of "A".
    """

    _ComponentDataClass = ConditionalGeqData
    _default_ctype = None
    _default_rule = staticmethod(ConditionalGeqData._build_rule)

    def __init__(
        self,
        *args,
        A: Union[pyo.Var, pyo.Expression],
        alpha: Union[float, dict],
        X: Union[pyo.Var, pyo.Expression] = None,
        epsilon: Union[float, dict] = 1e-5,
        A_bounds: Union[Tuple[float, float], dict] = None,
        **kwargs,
    ):
        super().__init__(
            *args,
            A=A,
            alpha=alpha,
            X=X,
            epsilon=epsilon,
            A_bounds=A_bounds,
            **kwargs,
        )


class IndexedConditionalGeq(ConditionalGeq):
    pass


class ScalarConditionalGeq(ScalarCustomBlockMixin, ConditionalGeqData, ConditionalGeq):
    pass


ConditionalGeq._indexed_custom_block = IndexedConditionalGeq
ConditionalGeq._scalar_custom_block = ScalarConditionalGeq

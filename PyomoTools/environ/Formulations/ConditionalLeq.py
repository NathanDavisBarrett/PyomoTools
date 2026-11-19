import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union, Tuple

from .ConditionalGeq import ConditionalGeqData


class ConditionalLeqData(ConditionalGeqData):
    """
    A block to model the following relationship in MILP form:

        A >= alpha + epsilon  if X == 0
        A <= alpha            if X == 1

    This is ConditionalGeq applied to A' = 2*alpha - A (with bounds
    (2*alpha - Amax, 2*alpha - Amin)), written out in terms of A.  See
    :class:`ConditionalLeq` for the parameters.

    Components
    ----------
    X: pyo.Var
        Only if no ``X`` argument was given: the generated binary.
    UpperBound: pyo.Constraint
        X * (Amax - alpha) <= Amax - A
    LowerBound: pyo.Constraint
        X * (alpha - Amin + epsilon) >= alpha - A + epsilon
    """

    # Setup, Variables, Constraints and GetBounds are inherited from
    # ConditionalGeqData: the bound check Amin <= Amax - epsilon is the same
    # for A and for A' = 2*alpha - A.

    def UpperBoundFunc(self, A, X):
        # Geq upper bound on A': X * (alpha - A'min) <= A' - A'min
        return X * (self.Amax - self.alpha) <= self.Amax - A

    def LowerBoundFunc(self, A, X):
        # Geq lower bound on A': X * (A'max - (alpha - eps)) >= A' - (alpha - eps)
        return X * (self.alpha - self.Amin + self.epsilon) >= self.alpha - A + self.epsilon


class ConditionalLeq(CustomBlock):
    """
    A block to model the following relationship in MILP form:

        A > alpha  if X == 0
        A <= alpha if X == 1

    Or, more precisely:

        A >= alpha + epsilon  if X == 0
        A <= alpha            if X == 1

    where
    * A is a variable (real or integer)
    * X is a binary
    * alpha is a constant parameter
    * epsilon is a small positive constant

    Ideologically, this relationship is the same as ConditionalGeq, but with A' = 2*alpha - A

    Scalar use::

        m.cl = ConditionalLeq(A=m.A, alpha=5, A_bounds=(-2, 10))

    Indexed use (A, alpha, X, epsilon and A_bounds may be indexed components
    or dicts keyed by the block index; anything else is shared by every
    element)::

        m.cl = ConditionalLeq(m.T, A=m.A, alpha=alphas)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship.
    alpha: float | dict
        The value of "alpha" in this relationship. This is the threshold that "A" must not exceed when "X" is 1.
    X: pyo.Var | pyo.Expression (optional, Default = None)
        The Pyomo variable or expression representing "X" in this relationship. Note that if "X" is an expression, it must evaluate to a binary value in the true feasible space. If None is provided, a binary variable ``X`` is created on the block.
    epsilon: float | dict (optional, Default=1e-5)
        A small positive constant to ensure strict inequality when "X" is 0.
    A_bounds: Tuple[float,float] | dict (optional, Default=None)
        A tuple indicating the minimum and maximum possible values of "A". This is required if "A" does not have intrinsic bounds already defined or if "A" is an expression. A None entry falls back to the corresponding bound of "A".
    """

    _ComponentDataClass = ConditionalLeqData
    _default_ctype = None
    _default_rule = staticmethod(ConditionalLeqData._build_rule)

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


class IndexedConditionalLeq(ConditionalLeq):
    pass


class ScalarConditionalLeq(ScalarCustomBlockMixin, ConditionalLeqData, ConditionalLeq):
    pass


ConditionalLeq._indexed_custom_block = IndexedConditionalLeq
ConditionalLeq._scalar_custom_block = ScalarConditionalLeq

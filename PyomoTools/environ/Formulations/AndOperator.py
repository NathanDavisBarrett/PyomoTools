import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union

from ._Formulation import _FormulationData


class AndOperatorData(_FormulationData):
    """
    A block to model the following relationship in MILP or LP form:

        A = B && C

    See :class:`AndOperator` for the parameters.

    Components
    ----------
    A_geq_B_plus_C_minus_1: pyo.Constraint
        A >= B + C - 1
    A_leq_B: pyo.Constraint
        A <= B
    A_leq_C: pyo.Constraint
        A <= C
    """

    _indexed_arguments = ("A", "B", "C")

    def Setup(
        self,
        *,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
    ):
        self.RegisterVariables(
            ["B", "C", "A"], {"A": (A, (0, 1)), "B": (B, (0, 1)), "C": (C, (0, 1))}
        )

    def Constraints(self):
        super().Constraints()
        self.registerConstraint(
            self.A_geq_B_plus_C_minus_1Func, name="A_geq_B_plus_C_minus_1"
        )
        self.registerConstraint(self.A_leq_BFunc, name="A_leq_B")
        self.registerConstraint(self.A_leq_CFunc, name="A_leq_C")

    def A_geq_B_plus_C_minus_1Func(self, B, C, A):
        return A >= B + C - 1

    def A_leq_BFunc(self, B, C, A):
        return A <= B

    def A_leq_CFunc(self, B, C, A):
        return A <= C


class AndOperator(CustomBlock):
    """
    A block to model the following relationship in MILP or LP form:

        A = B && C

    This is accomplished by the following constraints:

        A >= B + C - 1
        A <= B
        A <= C

    Scalar use::

        m.andOp = AndOperator(A=m.A, B=m.B, C=m.C)

    Indexed use (A, B and C may be indexed components or dicts keyed by the
    block index)::

        m.andOp = AndOperator(m.T, A=m.A, B=m.B, C=m.C)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship. Note that "A" should either be or evaluate to a binary value (0 or 1).
    B: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "B" in this relationship. Note that "B" should either be or evaluate to a binary value (0 or 1).
    C: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "C" in this relationship. Note that "C" should either be or evaluate to a binary value (0 or 1).
    """

    _ComponentDataClass = AndOperatorData
    _default_ctype = None
    _default_rule = staticmethod(AndOperatorData._build_rule)

    def __init__(
        self,
        *args,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
        **kwargs,
    ):
        super().__init__(*args, A=A, B=B, C=C, **kwargs)


class IndexedAndOperator(AndOperator):
    pass


class ScalarAndOperator(ScalarCustomBlockMixin, AndOperatorData, AndOperator):
    pass


AndOperator._indexed_custom_block = IndexedAndOperator
AndOperator._scalar_custom_block = ScalarAndOperator

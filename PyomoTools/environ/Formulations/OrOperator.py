import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union

from ._Formulation import _FormulationData


class OrOperatorData(_FormulationData):
    """
    A block to model the following relationship in MILP or LP form:

        A = B || C

    See :class:`OrOperator` for the parameters.

    Components
    ----------
    A_leq_B_plus_C: pyo.Constraint
        A <= B + C
    A_geq_B: pyo.Constraint
        A >= B
    A_geq_C: pyo.Constraint
        A >= C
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
        self.registerConstraint(self.A_leq_B_plus_CFunc, name="A_leq_B_plus_C")
        self.registerConstraint(self.A_geq_BFunc, name="A_geq_B")
        self.registerConstraint(self.A_geq_CFunc, name="A_geq_C")

    def A_leq_B_plus_CFunc(self, B, C, A):
        return A <= B + C

    def A_geq_BFunc(self, B, C, A):
        return A >= B

    def A_geq_CFunc(self, B, C, A):
        return A >= C


class OrOperator(CustomBlock):
    """
    A block to model the following relationship in MILP or LP form:

        A = B || C

    This is accomplished by the following constraints:

        A <= B + C
        A >= B
        A >= C

    Scalar use::

        m.orOp = OrOperator(A=m.A, B=m.B, C=m.C)

    Indexed use (A, B and C may be indexed components or dicts keyed by the
    block index)::

        m.orOp = OrOperator(m.T, A=m.A, B=m.B, C=m.C)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship. Note that "A" should either be or evaluate to a binary value (0 or 1).
    B: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "B" in this relationship. Note that "B" should either be or evaluate to a binary value (0 or 1).
    C: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "C" in this relationship. Note that "C" should either be or evaluate to a binary value (0 or 1).
    """

    _ComponentDataClass = OrOperatorData
    _default_ctype = None
    _default_rule = staticmethod(OrOperatorData._build_rule)

    def __init__(
        self,
        *args,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
        **kwargs,
    ):
        super().__init__(*args, A=A, B=B, C=C, **kwargs)


class IndexedOrOperator(OrOperator):
    pass


class ScalarOrOperator(ScalarCustomBlockMixin, OrOperatorData, OrOperator):
    pass


OrOperator._indexed_custom_block = IndexedOrOperator
OrOperator._scalar_custom_block = ScalarOrOperator

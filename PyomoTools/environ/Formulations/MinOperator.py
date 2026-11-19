import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union, Tuple

from .MaxOperator import MaxOperatorData


class MinOperatorData(MaxOperatorData):
    """
    A block to model the following relationship in MILP or LP form:

        A = min(B,C)

    implemented as -A = max(-B,-C) (the MaxOperator constraints written on the
    negated operands).  See :class:`MinOperator` for the parameters.

    Components
    ----------
    A_leq_B, A_leq_C: pyo.Constraint
        -A >= -B and -A >= -C (always).
    Y: pyo.Var
        Only if ``allowMinimizationPotential`` and no ``Y`` argument was given:
        the generated binary (1 if B is the minimum, 0 if C is).
    C_minus_B_leq_MY, B_minus_C_leq_M_minus_MY: pyo.Constraint
        -B - (-C) <= M * Y and -C - (-B) <= M * (1 - Y)
        (if ``allowMinimizationPotential``).
    A_geq_B_minus_M_plus_MY, A_geq_C_minus_MY: pyo.Constraint
        -A <= -B + M * (1 - Y) and -A <= -C + M * Y
        (if ``allowMinimizationPotential``).
    """

    _binaryConstraints = (
        ("_constraint_C_minus_B_leq_MY", "C_minus_B_leq_MY"),
        ("_constraint_B_minus_C_leq_M_minus_MY", "B_minus_C_leq_M_minus_MY"),
        ("_constraint_A_leq_B", "A_leq_B"),
        ("_constraint_A_leq_C", "A_leq_C"),
        ("_constraint_A_geq_B_minus_M_plus_MY", "A_geq_B_minus_M_plus_MY"),
        ("_constraint_A_geq_C_minus_MY", "A_geq_C_minus_MY"),
    )
    _convexConstraints = (
        ("_constraint_A_leq_B", "A_leq_B"),
        ("_constraint_A_leq_C", "A_leq_C"),
    )

    def Setup(
        self,
        *,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
        bBounds: Tuple[float, float] = None,
        cBounds: Tuple[float, float] = None,
        Y: pyo.Var = None,
        allowMinimizationPotential: bool = True,
    ):
        # bigM = max(|bmax - cmin|, |cmax - bmin|) is unchanged by negating
        # B and C (and their bounds), so it is computed on the original bounds.
        self._RegisterOperands(A, B, C, bBounds, cBounds, Y, allowMinimizationPotential, min)

    # MaxOperator constraints on (-B, -C, -A).
    def _constraint_A_leq_B(self, B, C, A, *args):
        return self._constraint_A_geq_B(-B, -C, -A)

    def _constraint_A_leq_C(self, B, C, A, *args):
        return self._constraint_A_geq_C(-B, -C, -A)

    def _constraint_C_minus_B_leq_MY(self, B, C, A, Y):
        return self._constraint_B_minus_C_leq_MY(-B, -C, -A, Y)

    def _constraint_B_minus_C_leq_M_minus_MY(self, B, C, A, Y):
        return self._constraint_C_minus_B_leq_M_minus_MY(-B, -C, -A, Y)

    def _constraint_A_geq_B_minus_M_plus_MY(self, B, C, A, Y):
        return self._constraint_A_leq_B_plus_M_minus_MY(-B, -C, -A, Y)

    def _constraint_A_geq_C_minus_MY(self, B, C, A, Y):
        return self._constraint_A_leq_C_plus_MY(-B, -C, -A, Y)


class MinOperator(CustomBlock):
    """
    A block to model the following relationship in MILP or LP form:

        A = min(B,C)

    Note that this is equivalent to

        -A = max(-B,-C)

    which is exactly how this will be implemented in the model.

    Scalar use::

        m.mo = MinOperator(A=m.A, B=m.B, C=m.C, bBounds=(2, 10), cBounds=(-50, 100))

    Indexed use (A, B, C, bBounds, cBounds and Y may be indexed components or
    dicts keyed by the block index; anything else is shared by every
    element)::

        m.mo = MinOperator(m.T, A=m.A, B=m.B, C=m.C, bBounds=bb, cBounds=cb)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship
    B: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "B" in this relationship
    C: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "C" in this relationship
    bBounds: tuple | dict (optional, Default=None)
        The minimum and maximum possible values of "B". If allowMinimizationPotential is False, bBounds can be left as None.
    cBounds: tuple | dict (optional, Default=None)
        The minimum and maximum possible values of "C". If allowMinimizationPotential is False, cBounds can be left as None.
    Y: pyo.Var (optional, Default=None)
        The Pyomo binary variable potentially needed for representing in this relationship. If None is provided and one is needed, a binary variable ``Y`` is created on the block.
    allowMinimizationPotential: bool (optional, Default=True)
        An indication of whether or not to configure this relationship in such a way to allow "A" to be minimized. If "A" will strictly be maximized, this relationship can simply be modeled as a convex set of two inequality constraints. But if "A" can or will be minimized, this relationship must be modeled using a Binary.
    """

    _ComponentDataClass = MinOperatorData
    _default_ctype = None
    _default_rule = staticmethod(MinOperatorData._build_rule)

    def __init__(
        self,
        *args,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
        bBounds: Union[Tuple[float, float], dict] = None,
        cBounds: Union[Tuple[float, float], dict] = None,
        Y: pyo.Var = None,
        allowMinimizationPotential: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            A=A,
            B=B,
            C=C,
            bBounds=bBounds,
            cBounds=cBounds,
            Y=Y,
            allowMinimizationPotential=allowMinimizationPotential,
            **kwargs,
        )


class IndexedMinOperator(MinOperator):
    pass


class ScalarMinOperator(ScalarCustomBlockMixin, MinOperatorData, MinOperator):
    pass


MinOperator._indexed_custom_block = IndexedMinOperator
MinOperator._scalar_custom_block = ScalarMinOperator

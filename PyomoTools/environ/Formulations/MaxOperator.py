import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from typing import Union, Tuple
import numpy as np

from ._Formulation import _FormulationData


class MaxOperatorData(_FormulationData):
    """
    A block to model the following relationship in MILP or LP form:

        A = max(B,C)

    See :class:`MaxOperator` for the parameters.

    Components
    ----------
    A_geq_B, A_geq_C: pyo.Constraint
        A >= B and A >= C (always).
    Y: pyo.Var
        Only if ``allowMaximizationPotential`` and no ``Y`` argument was given:
        the generated binary (1 if B is the maximum, 0 if C is).
    B_minus_C_leq_MY, C_minus_B_leq_M_minus_MY: pyo.Constraint
        B - C <= M * Y and C - B <= M * (1 - Y) (if ``allowMaximizationPotential``).
    A_leq_B_plus_M_minus_MY, A_leq_C_plus_MY: pyo.Constraint
        A <= B + M * (1 - Y) and A <= C + M * Y (if ``allowMaximizationPotential``).
    """

    _indexed_arguments = ("A", "B", "C", "bBounds", "cBounds", "Y")

    def Setup(
        self,
        *,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
        bBounds: Tuple[float, float] = None,
        cBounds: Tuple[float, float] = None,
        Y: pyo.Var = None,
        allowMaximizationPotential: bool = True,
    ):
        self._RegisterOperands(A, B, C, bBounds, cBounds, Y, allowMaximizationPotential, max)

    def _RegisterOperands(self, A, B, C, bBounds, cBounds, Y, allowBinary, op):
        """Register [B, C, A(, Y)]; A's plotting bounds are op() of B's and C's."""
        Abounds = [None, None]
        if bBounds is not None and cBounds is not None:
            for i in (0, 1):
                if bBounds[i] is not None and cBounds[i] is not None:
                    Abounds[i] = op(bBounds[i], cBounds[i])
        Abounds = tuple(Abounds)
        names = ["B", "C", "A"]
        info = {"A": (A, Abounds), "B": (B, bBounds), "C": (C, cBounds)}
        if allowBinary:
            names.append("Y")
            info["Y"] = (Y, (0, 1))
        self.RegisterVariables(names, info)

        self.allowBinary = allowBinary
        if allowBinary:
            # The maximum difference between B and C
            self.bigM = float(
                np.max(
                    [np.abs(bBounds[1] - cBounds[0]), np.abs(cBounds[1] - bBounds[0])]
                )
            )

    def Variables(self):
        super().Variables()
        if self.allowBinary and self.originalVariables[3] is None:
            self.Y = pyo.Var(domain=pyo.Binary)
            self.SetOriginalVariable("Y", self.Y)

    #: (constraint function, constraint name) pairs, in registration order.
    _binaryConstraints = (
        ("_constraint_B_minus_C_leq_MY", "B_minus_C_leq_MY"),
        ("_constraint_C_minus_B_leq_M_minus_MY", "C_minus_B_leq_M_minus_MY"),
        ("_constraint_A_geq_B", "A_geq_B"),
        ("_constraint_A_geq_C", "A_geq_C"),
        ("_constraint_A_leq_B_plus_M_minus_MY", "A_leq_B_plus_M_minus_MY"),
        ("_constraint_A_leq_C_plus_MY", "A_leq_C_plus_MY"),
    )
    _convexConstraints = (
        ("_constraint_A_geq_B", "A_geq_B"),
        ("_constraint_A_geq_C", "A_geq_C"),
    )

    def Constraints(self):
        super().Constraints()
        pairs = self._binaryConstraints if self.allowBinary else self._convexConstraints
        for funcName, name in pairs:
            self.registerConstraint(getattr(self, funcName), name=name)

    def _constraint_A_geq_B(self, B, C, A, *args):
        return A >= B

    def _constraint_A_geq_C(self, B, C, A, *args):
        return A >= C

    def _constraint_B_minus_C_leq_MY(self, B, C, A, Y):
        return B - C <= self.bigM * Y

    def _constraint_C_minus_B_leq_M_minus_MY(self, B, C, A, Y):
        return C - B <= self.bigM * (1 - Y)

    def _constraint_A_leq_B_plus_M_minus_MY(self, B, C, A, Y):
        return A <= B + self.bigM * (1 - Y)

    def _constraint_A_leq_C_plus_MY(self, B, C, A, Y):
        return A <= C + self.bigM * Y


class MaxOperator(CustomBlock):
    """
    A block to model the following relationship in MILP or LP form:

        A = max(B,C)

    Scalar use::

        m.mo = MaxOperator(A=m.A, B=m.B, C=m.C, bBounds=(2, 10), cBounds=(-50, 100))

    Indexed use (A, B, C, bBounds, cBounds and Y may be indexed components or
    dicts keyed by the block index; anything else is shared by every
    element)::

        m.mo = MaxOperator(m.T, A=m.A, B=m.B, C=m.C, bBounds=bb, cBounds=cb)

    Parameters
    ----------
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship
    B: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "B" in this relationship
    C: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "C" in this relationship
    bBounds: tuple | dict (optional, Default=None)
        The minimum and maximum possible values of "B". If allowMaximizationPotential is False, bBounds can be left as None.
    cBounds: tuple | dict (optional, Default=None)
        The minimum and maximum possible values of "C". If allowMaximizationPotential is False, cBounds can be left as None.
    Y: pyo.Var (optional, Default=None)
        The Pyomo binary variable potentially needed for representing in this relationship. If None is provided and one is needed, a binary variable ``Y`` is created on the block.
    allowMaximizationPotential: bool (optional, Default=True)
        An indication of whether or not to configure this relationship in such a way to allow "A" to be maximized. If "A" will strictly be minimized, this relationship can simply be modeled as a convex set of two inequality constraints. But if "A" can or will be maximized, this relationship must be modeled using a Binary.
    """

    _ComponentDataClass = MaxOperatorData
    _default_ctype = None
    _default_rule = staticmethod(MaxOperatorData._build_rule)

    def __init__(
        self,
        *args,
        A: Union[pyo.Var, pyo.Expression],
        B: Union[pyo.Var, pyo.Expression],
        C: Union[pyo.Var, pyo.Expression],
        bBounds: Union[Tuple[float, float], dict] = None,
        cBounds: Union[Tuple[float, float], dict] = None,
        Y: pyo.Var = None,
        allowMaximizationPotential: bool = True,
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
            allowMaximizationPotential=allowMaximizationPotential,
            **kwargs,
        )


class IndexedMaxOperator(MaxOperator):
    pass


class ScalarMaxOperator(ScalarCustomBlockMixin, MaxOperatorData, MaxOperator):
    pass


MaxOperator._indexed_custom_block = IndexedMaxOperator
MaxOperator._scalar_custom_block = ScalarMaxOperator

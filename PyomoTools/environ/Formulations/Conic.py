import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from pyomo.core.base.indexed_component import IndexedComponent
from typing import Iterable, Union

from ._Formulation import _FormulationData, ComponentBounds


class ConicData(_FormulationData):
    """
    A block enforcing the conic relationship ``||x||_order <= r``.

    See :class:`Conic` for the parameters.  The registered variables are
    ``x0, ..., x{n-1}, r`` (one name per element of ``x``), in that order.

    Components
    ----------
    r_nonnegativity: pyo.Constraint
        r >= 0 (if ``explicit_r_nonnegativity``)
    conic_constraint: pyo.Constraint
        sum(x_i^order) <= r^order
    conic_constraint_neg: pyo.Constraint
        sum(-x_i^order) <= r^order (only if ``order`` is odd)
    """

    _indexed_arguments = ("x", "r", "order")

    def Setup(
        self,
        *,
        x: Iterable[Union[pyo.Var, pyo.Expression, float]],
        r: Union[pyo.Var, pyo.Expression, float],
        order: int,
        explicit_r_nonnegativity: bool = True,
    ):
        assert isinstance(order, int) and order > 0, "Order must be a positive integer."
        if isinstance(x, IndexedComponent) and x.is_indexed():
            x = list(x.values())
        else:
            x = list(x)

        names = [f"x{i}" for i in range(len(x))] + ["r"]
        info = {f"x{i}": (xi, ComponentBounds(xi)) for i, xi in enumerate(x)}
        info["r"] = (r, ComponentBounds(r))
        self.RegisterVariables(names, info)
        self.order = order
        self.explicit_r_nonnegativity = explicit_r_nonnegativity

    def Constraints(self):
        super().Constraints()
        if self.explicit_r_nonnegativity:
            self.registerConstraint(self.r_nonnegativityFunc, name="r_nonnegativity")
        self.registerConstraint(self.conic_constraintFunc, name="conic_constraint")
        if self.order % 2 != 0:
            self.registerConstraint(
                self.conic_constraint_negFunc, name="conic_constraint_neg"
            )

    # Constraint functions receive x0, ..., x{n-1}, r.
    def r_nonnegativityFunc(self, *v):
        return v[-1] >= 0

    def conic_constraintFunc(self, *v):
        *x, r = v
        return sum(xi**self.order for xi in x) <= r**self.order

    def conic_constraint_negFunc(self, *v):
        *x, r = v
        return sum(-(xi**self.order) for xi in x) <= r**self.order


class Conic(CustomBlock):
    """
    A block for enforcing conic constraints.

    A conic relationship is of the form:

        ||x||_o <= r

    where o is the order of the conic constraint (a positive integer), ||.||_o
    is the L-o norm, x is an iterable of either expressions or variables, and
    r >= 0 is an expression or variable.

    In practice, this constraint is implemented as:

        sum(x_i^o for x_i in x) <= r^o        if o is even

        sum(x_i^o for x_i in x) <= r^o   AND    if o is odd
        sum(-x_i^o for x_i in x) <= r^o         ...

    Scalar use::

        m.cone = Conic(x=[m.x[i] for i in m.I], r=m.r, order=2)

    Indexed use (x, r and order may be dicts keyed by the block index; r may
    also be an indexed component; anything else is shared by every element)::

        m.cone = Conic(m.T, x={t: [m.x[t, i] for i in m.I] for t in m.T}, r=m.r, order=2)

    Parameters
    ----------
    x : Iterable[pyo.Var | pyo.Expression | float] | dict
        The left-hand side of the conic constraint. An indexed component
        (e.g. ``m.x``) is taken as the list of its elements.
    r : pyo.Var | pyo.Expression | float | dict
        The right-hand side of the conic constraint.
    order : int | dict
        The order of the conic constraint (must be positive integer).
    explicit_r_nonnegativity : bool, optional
        Whether to explicitly enforce the non-negativity of r. Default is True.
    """

    _ComponentDataClass = ConicData
    _default_ctype = None
    _default_rule = staticmethod(ConicData._build_rule)

    def __init__(
        self,
        *args,
        x: Union[Iterable[Union[pyo.Var, pyo.Expression, float]], dict],
        r: Union[pyo.Var, pyo.Expression, float, dict],
        order: Union[int, dict],
        explicit_r_nonnegativity: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            x=x,
            r=r,
            order=order,
            explicit_r_nonnegativity=explicit_r_nonnegativity,
            **kwargs,
        )


class IndexedConic(Conic):
    pass


class ScalarConic(ScalarCustomBlockMixin, ConicData, Conic):
    pass


Conic._indexed_custom_block = IndexedConic
Conic._scalar_custom_block = ScalarConic

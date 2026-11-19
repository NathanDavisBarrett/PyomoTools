"""Phase-ordered base block for object-oriented ``pyomo.environ`` models.

This is the environ counterpart of the kernel ``BaseModel`` pattern::

    class BaseModel(pmo.block, ABC):
        def __init__(self, params=None):
            super().__init__()
            self.params = params
            self.Variables()
            self.ChildBlocks()
            self.Constraints()
            self.Objective()

A block built from :class:`BaseModelData` runs, in order:

1. ``Setup(**kwargs)``  - store the keyword arguments given to the block
2. ``Variables()``      - declare variables
3. ``ChildBlocks()``    - declare child blocks
4. ``Constraints()``    - declare constraints (and expressions)
5. ``Objective()``      - declare objectives (optional; Pyomo allows an
   Objective on any block, but the full model must end up with exactly one
   active objective when solved)

Because every variable of every class in the hierarchy is declared before any
constraint, a parent class's constraint can safely use a variable that only a
child class declares.  Each override should call ``super()`` first::

    class MyUnitData(BaseModelData):
        def Variables(self):
            super().Variables()
            self.flow = pyo.Var(domain=pyo.NonNegativeReals)

        def Constraints(self):
            super().Constraints()
            self.cap = pyo.Constraint(expr=self.flow <= self.params.capacity)

Every concrete data class also needs its four component classes so that
Pyomo (and Pylance) know about it::

    class MyUnit(CustomBlock):
        _ComponentDataClass = MyUnitData
        _default_ctype = None
        _default_rule = staticmethod(MyUnitData._build_rule)  # see below

        def __init__(self, *args, params=None, **kwargs):
            super().__init__(*args, params=params, **kwargs)

    class IndexedMyUnit(MyUnit):
        pass

    class ScalarMyUnit(ScalarCustomBlockMixin, MyUnitData, MyUnit):
        pass

    MyUnit._indexed_custom_block = IndexedMyUnit
    MyUnit._scalar_custom_block = ScalarMyUnit

    m = pyo.ConcreteModel()
    m.unit = MyUnit(params=p)             # scalar block
    m.units = MyUnit(m.T, params=p)       # indexed block, one element per t

Indexed blocks
--------------
Pyomo passes the same keyword arguments to every element of an indexed block.
Arguments named in a data class's ``_indexed_arguments`` are sliced per element
before ``Setup`` is called: if the value is an indexed component (``Var``,
``Expression``, ``Param``, ...) or a ``Mapping``, element ``t`` receives
``value[t]``; any other value is shared by all elements.

Differences from kernel to keep in mind
---------------------------------------
* Build arguments must be keywords.  Positional arguments are index sets.
* Do not override ``__init__`` on the data class; put logic in the phases.
* Rule methods used with ``rule=self._my_rule`` must take the block as their
  first argument after ``self``: ``def _my_rule(self, b, t)``.
* ``clone()`` deep-copies plain attributes such as ``params``.
* Do not store a component owned by another block as an attribute
  (``self.A = A`` with ``A = m.A``, a scalar Var): Pyomo reads that as moving
  the component and refuses.  Keep such references in a container
  (``self.inputs = {"A": A}``); indexed elements such as ``m.A[t]`` are fine.
"""

from abc import ABC
from collections.abc import Mapping
from typing import Any, Dict, Tuple

import pyomo.environ as pyo
from pyomo.core.base.block import BlockData, CustomBlock, ScalarCustomBlockMixin
from pyomo.core.base.indexed_component import IndexedComponent


def ValueAtIndex(value: Any, idx: Any) -> Any:
    """Return ``value[idx]`` for indexed components and mappings, else ``value``."""
    if isinstance(value, IndexedComponent) and value.is_indexed():
        return value[idx]
    if isinstance(value, Mapping):
        return value[idx]
    return value


class BaseModelData(BlockData, ABC):
    """Data class for phase-ordered blocks.  See the module docstring."""

    #: Names of build arguments that are sliced per element of an indexed block.
    _indexed_arguments: Tuple[str, ...] = ()

    # ------------------------------------------------------------------ #
    # Pyomo-facing construction rule.  Not meant to be overridden.
    # ------------------------------------------------------------------ #
    def _build_rule(self, *idx, **kwargs):
        # Pyomo calls rule(block, None) for scalar blocks, rule(block, i) for
        # simple indices and rule(block, i, j, ...) for tuple indices.
        idx = idx[0] if len(idx) == 1 else (idx or None)
        if self.parent_component().is_indexed():
            kwargs = self._ResolveIndexedArguments(idx, kwargs)
        self.Setup(**kwargs)
        self.Variables()
        self.ChildBlocks()
        self.Constraints()
        self.Objective()

    def _ResolveIndexedArguments(self, idx, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        resolved = dict(kwargs)
        for name in self._indexed_arguments:
            if name in resolved:
                resolved[name] = ValueAtIndex(resolved[name], idx)
        return resolved

    # ------------------------------------------------------------------ #
    # Phases.  Override any of them; call super() first.
    # ------------------------------------------------------------------ #
    def Setup(self, params=None):
        """Store the build arguments.  Runs before every other phase."""
        self.params = params

    def Variables(self):
        """Declare the variables of this block."""
        pass

    def ChildBlocks(self):
        """Declare the child blocks of this block."""
        pass

    def Constraints(self):
        """Declare the constraints (and expressions) of this block."""
        pass

    def Objective(self):
        """Declare objectives, if this block owns any."""
        pass


class BaseModel(CustomBlock):
    """A phase-ordered block.  Usually subclassed; see the module docstring."""

    _ComponentDataClass = BaseModelData
    _default_ctype = None
    # staticmethod: CustomBlock reads this via getattr(self, ...); a plain
    # function would bind to the *component*, which breaks indexed blocks.
    _default_rule = staticmethod(BaseModelData._build_rule)

    def __init__(self, *args, params=None, **kwargs):
        super().__init__(*args, params=params, **kwargs)


class IndexedBaseModel(BaseModel):
    pass


class ScalarBaseModel(ScalarCustomBlockMixin, BaseModelData, BaseModel):
    pass


BaseModel._indexed_custom_block = IndexedBaseModel
BaseModel._scalar_custom_block = ScalarBaseModel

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
2. ``Parameters()``     - declare ``pyo.Param`` / ``pyo.Set`` components
   (optional: plain Python numbers in ``params`` work too; a mutable Param
   can be changed later without rebuilding, and shows by name and value in
   infeasibility reports)
3. ``Variables()``      - declare variables
4. ``ChildBlocks()``    - declare child blocks (including formulation blocks)
5. ``Expressions()``    - declare named expressions that constraints of this
   block, a parent class or a parent block may use
6. ``Constraints()``    - declare constraints
7. ``Objective()``      - declare objectives (optional; Pyomo allows an
   Objective on any block, but the full model must end up with exactly one
   active objective when solved)

Because every variable (and expression) of every class in the hierarchy is
declared before any constraint, a parent class's constraint can safely use a
variable or expression that only a child class declares.  Each override should call ``super()`` first::

    class MyUnitData(BaseModelData):
        def Variables(self):
            super().Variables()
            self.flow = pyo.Var(domain=pyo.NonNegativeReals)

        def Constraints(self):
            super().Constraints()
            self.cap = pyo.Constraint(expr=self.flow <= self.params.capacity)

Declaring the component class
-----------------------------
Subclass :class:`BaseModel` and name the data class; the indexed and scalar
variants (``IndexedMyUnit`` / ``ScalarMyUnit``) are generated and published
in the module, so indexed blocks pickle::

    class MyUnit(BaseModel):
        _ComponentDataClass = MyUnitData

        # optional, so Pylance shows the build arguments
        def __init__(self, *args, params: MyParams = None, **kwargs):
            super().__init__(*args, params=params, **kwargs)

The fully explicit form also works (the PyomoTools formulations use it; it is
only needed when the generated variants must be customised)::

    class MyUnit(CustomBlock):
        _ComponentDataClass = MyUnitData
        _default_ctype = None
        _default_rule = staticmethod(MyUnitData._build_rule)

    class IndexedMyUnit(MyUnit): pass
    class ScalarMyUnit(ScalarCustomBlockMixin, MyUnitData, MyUnit): pass
    MyUnit._indexed_custom_block = IndexedMyUnit
    MyUnit._scalar_custom_block = ScalarMyUnit

Use::

    m = pyo.ConcreteModel()
    m.unit = MyUnit(params=p)             # scalar block
    m.units = MyUnit(m.T, params=p)       # indexed block, one element per t

Enforced rules
--------------
While a block is being built, these are checked and violations raise:

* Components go in their phase: ``Var`` in Variables; ``Constraint`` in
  Constraints; ``Expression`` in Expressions, Constraints or Objective
  (use Expressions when another class's constraints need it); ``Objective`` in
  Objective; ``Block`` (child blocks, formulation blocks) in ChildBlocks,
  except ``Piecewise`` and ``Disjunct`` which may also go in Constraints.
  Other component types (Set, Param, Suffix, SOSConstraint,
  LogicalConstraint, Disjunction, ...) and ``Reference`` components are not
  restricted: they carry no ordering hazard (e.g. an index set declared next
  to the constraints it indexes).
* Every override of Parameters / Variables / ChildBlocks / Expressions /
  Constraints / Objective calls
  ``super()`` (otherwise base-class components would silently be missing).
  ``Setup`` is exempt: it receives the block's own keyword arguments, so an
  override may replace it (call ``super().Setup(...)`` to keep ``params``).
* Phase methods are only called by the build (calling ``block.Constraints()``
  again later would duplicate components).
* Data classes do not define ``__init__``; put the logic in the phases.

After the build nothing is restricted: Pyomo transformations, suffixes and
model extensions may add components (logged at DEBUG level).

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
* Rule methods used with ``rule=self._my_rule`` must take the block as their
  first argument after ``self``: ``def _my_rule(self, b, t)``.  Use methods,
  not lambdas: a lambda rule makes the model unpicklable.
* ``clone()`` deep-copies plain attributes such as ``params``.
* Do not store a component owned by another block as an attribute
  (``self.A = A`` with ``A = m.A``, a scalar Var): Pyomo reads that as moving
  the component and refuses.  Keep such references in a container
  (``self.inputs = {"A": A}``); indexed elements such as ``m.A[t]`` are fine.
"""

import functools
import logging
import sys
from abc import ABC
from collections.abc import Mapping
from typing import Any, Dict, Tuple

import pyomo.environ as pyo
from pyomo.core.base.block import BlockData, CustomBlock, ScalarCustomBlockMixin
from pyomo.core.base.global_set import UnindexedComponent_set
from pyomo.core.base.indexed_component import IndexedComponent
from pyomo.core.base.piecewise import Piecewise

_LOGGER = logging.getLogger(__name__)

#: The build phases, in the order they run.
PHASES: Tuple[str, ...] = (
    "Setup",
    "Parameters",
    "Variables",
    "ChildBlocks",
    "Expressions",
    "Constraints",
    "Objective",
)

# ctype -> phases in which a component of that ctype may be declared.
# ctypes not listed here are not restricted.
_ALLOWED_PHASES = {
    pyo.Var: ("Variables",),
    pyo.Constraint: ("Constraints",),
    pyo.Expression: ("Expressions", "Constraints", "Objective"),
    pyo.Objective: ("Objective",),
    pyo.Block: ("ChildBlocks",),
}
# Constraint-like modelling blocks, also allowed in Constraints.
_CONSTRAINT_BLOCKS = ("ChildBlocks", "Constraints")


def ValueAtIndex(value: Any, idx: Any) -> Any:
    """Return ``value[idx]`` for indexed components and mappings, else ``value``."""
    if isinstance(value, IndexedComponent) and value.is_indexed():
        return value[idx]
    if isinstance(value, Mapping):
        return value[idx]
    return value


def _AllowedPhases(val) -> Tuple[str, ...]:
    """Phases in which ``val`` may be declared, or () if it is unrestricted."""
    if isinstance(val, IndexedComponent) and val.is_reference():
        return ()
    if isinstance(val, Piecewise) or val.ctype.__name__ == "Disjunct":
        return _CONSTRAINT_BLOCKS
    return _ALLOWED_PHASES.get(val.ctype, ())


def _PhaseMethod(name: str, func):
    """Wrap a phase override so it can only run during that build phase."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        current = self.__dict__.get("_bmPhase")
        if current != name:
            raise RuntimeError(
                f"{type(self).__name__}.{name}() was called outside the build "
                f"(current phase: {current}).  Phase methods run once, when the "
                "block is constructed; to add components afterwards, add them "
                "directly to the block."
            )
        return func(self, *args, **kwargs)

    wrapper._bmPhaseMethod = True
    return wrapper


class BaseModelData(BlockData, ABC):
    """Data class for phase-ordered blocks.  See the module docstring."""

    #: Names of build arguments that are sliced per element of an indexed block.
    _indexed_arguments: Tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} defines __init__; BaseModelData subclasses "
                "must put their logic in Setup / Parameters / Variables / "
                "ChildBlocks / Expressions / Constraints / Objective instead."
            )
        for name in PHASES:
            func = cls.__dict__.get(name)
            if callable(func) and not getattr(func, "_bmPhaseMethod", False):
                setattr(cls, name, _PhaseMethod(name, func))

    # ------------------------------------------------------------------ #
    # Pyomo-facing construction rule.  Not meant to be overridden.
    # ------------------------------------------------------------------ #
    def _build_rule(self, *idx, **kwargs):
        # Pyomo calls rule(block, None) for scalar blocks, rule(block, i) for
        # simple indices and rule(block, i, j, ...) for tuple indices.
        idx = idx[0] if len(idx) == 1 else (idx or None)
        if self.parent_component().is_indexed():
            kwargs = self._ResolveIndexedArguments(idx, kwargs)
        try:
            for name in PHASES:
                self._bmPhase = name
                self._bmPhaseReached = False
                method = getattr(self, name)
                method(**kwargs) if name == "Setup" else method()
                # Setup receives the block's own keyword arguments, so an
                # override may replace it rather than extend it.
                if name != "Setup" and not self._bmPhaseReached:
                    owners = [
                        c.__name__
                        for c in type(self).__mro__
                        if name in c.__dict__ and c is not BaseModelData
                    ]
                    raise TypeError(
                        f"Building {type(self).__name__}: BaseModelData.{name} "
                        f"never ran, so an override does not call "
                        f"super().{name}(); it is one of {', '.join(owners)}."
                    )
        finally:
            self._bmPhase = None
        self._bmBuilt = True

    def _ResolveIndexedArguments(self, idx, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        resolved = dict(kwargs)
        for name in self._indexed_arguments:
            if name in resolved:
                resolved[name] = ValueAtIndex(resolved[name], idx)
        return resolved

    def add_component(self, name, val):
        phase = self.__dict__.get("_bmPhase")
        if phase is not None:
            allowed = _AllowedPhases(val)
            if allowed and phase not in allowed:
                raise RuntimeError(
                    f"{type(self).__name__}: component '{name}' "
                    f"({val.ctype.__name__}) was declared in {phase}(); it "
                    f"belongs in {' or '.join(allowed)}()."
                )
        elif self.__dict__.get("_bmBuilt"):
            _LOGGER.debug(
                "Adding '%s' (%s) to %s after it was built.",
                name,
                val.ctype.__name__,
                self.name,
            )
        return super().add_component(name, val)

    # ------------------------------------------------------------------ #
    # Phases.  Override any of them; call super() first.
    # ------------------------------------------------------------------ #
    def Setup(self, params=None):
        """Store the build arguments.  Runs before every other phase."""
        self._bmPhaseReached = True
        self.params = params

    def Parameters(self):
        """Declare the Params (and Sets) of this block."""
        self._bmPhaseReached = True

    def Variables(self):
        """Declare the variables of this block."""
        self._bmPhaseReached = True

    def ChildBlocks(self):
        """Declare the child blocks of this block."""
        self._bmPhaseReached = True

    def Expressions(self):
        """Declare named expressions used by constraints (here or elsewhere)."""
        self._bmPhaseReached = True

    def Constraints(self):
        """Declare the constraints of this block."""
        self._bmPhaseReached = True

    def Objective(self):
        """Declare objectives, if this block owns any."""
        self._bmPhaseReached = True


# The base class's own phases are guarded too (direct calls after the build).
for _name in PHASES:
    setattr(BaseModelData, _name, _PhaseMethod(_name, BaseModelData.__dict__[_name]))
del _name


def _BuildRule(block, *idx, **kwargs):
    """Construction rule of every BaseModel block (module level so it pickles)."""
    return block._build_rule(*idx, **kwargs)


class BaseModel(CustomBlock):
    """A phase-ordered block component.  Subclass it and set
    ``_ComponentDataClass``; see the module docstring."""

    _ComponentDataClass = BaseModelData
    _default_ctype = None
    # staticmethod: CustomBlock reads this via getattr(self, ...); a plain
    # function would bind to the *component*, which breaks indexed blocks.
    _default_rule = staticmethod(_BuildRule)

    def __new__(cls, *args, **kwargs):
        # Pyomo's CustomBlock.__new__ only routes classes whose first base is
        # CustomBlock.  Route any class that owns a scalar/indexed pair.
        if "_scalar_custom_block" in cls.__dict__:
            if not args or (args[0] is UnindexedComponent_set and len(args) == 1):
                cls = cls._scalar_custom_block
            else:
                cls = cls._indexed_custom_block
        return super(CustomBlock, cls).__new__(cls, *args, **kwargs)

    def __init__(self, *args, params=None, **kwargs):
        super().__init__(*args, params=params, **kwargs)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Only a class naming its own data class gets a fresh pair; the
        # Indexed/Scalar variants themselves (generated or hand-written) do not.
        if "_ComponentDataClass" in cls.__dict__:
            _DeclareVariants(cls)


def _DeclareVariants(component):
    data = component._ComponentDataClass
    if not (isinstance(data, type) and issubclass(data, BaseModelData)):
        raise TypeError(
            f"{component.__name__}._ComponentDataClass must be a BaseModelData "
            f"subclass, not {data!r}."
        )
    module = sys.modules.get(component.__module__)
    prefix = component.__qualname__[: -len(component.__name__)]
    variants = {}
    for kind, bases in (
        ("Indexed", (component,)),
        ("Scalar", (ScalarCustomBlockMixin, data, component)),
    ):
        name = kind + component.__name__
        variant = type(
            name,
            bases,
            {"__module__": component.__module__, "__qualname__": prefix + name},
        )
        variants[kind] = variant
        # Publish module-level classes so pickle can find them by name.
        if module is not None and not prefix:
            existing = module.__dict__.get(name)
            if existing is not None and not (
                isinstance(existing, type) and issubclass(existing, CustomBlock)
            ):
                raise TypeError(
                    f"Cannot publish {name} for {component.__name__}: module "
                    f"{component.__module__} already defines {name}."
                )
            setattr(module, name, variant)
    component._indexed_custom_block = variants["Indexed"]
    component._scalar_custom_block = variants["Scalar"]


class IndexedBaseModel(BaseModel):
    pass


class ScalarBaseModel(ScalarCustomBlockMixin, BaseModelData, BaseModel):
    pass


BaseModel._indexed_custom_block = IndexedBaseModel
BaseModel._scalar_custom_block = ScalarBaseModel

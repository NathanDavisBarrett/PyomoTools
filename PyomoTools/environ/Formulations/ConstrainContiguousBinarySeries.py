import numpy as np
import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
from pyomo.core.base.indexed_component import IndexedComponent
from typing import Iterable, Union

from ._Formulation import _FormulationData


class ConstrainContiguousBinarySeriesData(_FormulationData):
    """
    A block forcing the 1-valued entries of a binary series X to be contiguous.

    See :class:`ConstrainContiguousBinarySeries` for the parameters.

    The registered variables are ``X0..X{n-1}, StartIndex, EndIndex,
    IsAfterStart0..IsAfterStart{n-1}, IsBeforeEnd0..IsBeforeEnd{n-1}``.  The
    per-element constraints are indexed by ``range(n)``; their constraint
    functions take the element index first (``func(i, *variables)``) and are
    included in :meth:`generateStandaloneModel` and :meth:`_testFeasibility`.

    Components
    ----------
    StartIndex, EndIndex: pyo.Var
        Integer start / end index of the 1-valued sub-series, in [0, n-1].
    IsAfterStart, IsBeforeEnd: pyo.Var (indexed by range(n))
        Binaries: IsAfterStart[i] = 1 iff StartIndex <= i;
        IsBeforeEnd[i] = 1 iff EndIndex >= i.
    MinimumLengthConstraint: pyo.Constraint
        StartIndex <= EndIndex - minimumLength + 1
    MaximumLengthConstraint: pyo.Constraint
        EndIndex <= StartIndex + maximumLength - 1 (if ``maximumLength`` given)
    AfterStartUpperBound, AfterStartLowerBound: pyo.Constraint (indexed by range(n))
        ConditionalLeq(A=StartIndex, alpha=i, X=IsAfterStart[i], epsilon=1)
    BeforeEndUpperBound, BeforeEndLowerBound: pyo.Constraint (indexed by range(n))
        ConditionalGeq(A=EndIndex, alpha=i, X=IsBeforeEnd[i], epsilon=1)
    XDefinition: pyo.Constraint (indexed by range(n))
        X[i] == IsAfterStart[i] + IsBeforeEnd[i] - 1
    """

    _indexed_arguments = ("X", "minimumLength", "maximumLength")

    #: (constraint function name, component name) of the per-element constraints
    _elementConstraints = (
        ("AfterStartUpperBoundFunc", "AfterStartUpperBound"),
        ("AfterStartLowerBoundFunc", "AfterStartLowerBound"),
        ("BeforeEndUpperBoundFunc", "BeforeEndUpperBound"),
        ("BeforeEndLowerBoundFunc", "BeforeEndLowerBound"),
        ("XDefinitionFunc", "XDefinition"),
    )

    def Setup(
        self,
        *,
        X: Iterable[Union[pyo.Var, pyo.Expression]],
        minimumLength: int = 1,
        maximumLength: int = None,
    ):
        if isinstance(X, IndexedComponent) and X.is_indexed():
            X = list(X.values())
        else:
            X = list(X)
        n = len(X)
        if n == 0:
            raise ValueError("X must contain at least one element.")
        self.n = n
        self.minimumLength = minimumLength
        self.maximumLength = maximumLength

        names = (
            [f"X{i}" for i in range(n)]
            + ["StartIndex", "EndIndex"]
            + [f"IsAfterStart{i}" for i in range(n)]
            + [f"IsBeforeEnd{i}" for i in range(n)]
        )
        info = {f"X{i}": (X[i], (0, 1)) for i in range(n)}
        info["StartIndex"] = (None, (0, n - 1))
        info["EndIndex"] = (None, (0, n - 1))
        for i in range(n):
            info[f"IsAfterStart{i}"] = (None, (0, 1))
            info[f"IsBeforeEnd{i}"] = (None, (0, 1))
        self.RegisterVariables(names, info)

    def Variables(self):
        super().Variables()
        n = self.n
        self.StartIndex = pyo.Var(domain=pyo.Integers, bounds=(0, n - 1), initialize=0)
        self.EndIndex = pyo.Var(
            domain=pyo.Integers, bounds=(0, n - 1), initialize=n - 1
        )
        self.IsAfterStart = pyo.Var(range(n), domain=pyo.Binary, initialize=0)
        self.IsBeforeEnd = pyo.Var(range(n), domain=pyo.Binary, initialize=0)

        # Assign directly, then recompute bounds once (SetOriginalVariable
        # would recompute them for every one of the 2n + 2 variables).
        index = {name: k for k, name in enumerate(self.variableNames)}
        self.originalVariables[index["StartIndex"]] = self.StartIndex
        self.originalVariables[index["EndIndex"]] = self.EndIndex
        for i in range(n):
            self.originalVariables[index[f"IsAfterStart{i}"]] = self.IsAfterStart[i]
            self.originalVariables[index[f"IsBeforeEnd{i}"]] = self.IsBeforeEnd[i]
        self._ComputeBounds()

    def Constraints(self):
        super().Constraints()
        self.registerConstraint(
            self.MinimumLengthFunc, name="MinimumLengthConstraint"
        )
        if self.maximumLength is not None:
            self.registerConstraint(
                self.MaximumLengthFunc, name="MaximumLengthConstraint"
            )
        self.AfterStartUpperBound = pyo.Constraint(
            range(self.n), rule=self._AfterStartUpperBoundRule
        )
        self.AfterStartLowerBound = pyo.Constraint(
            range(self.n), rule=self._AfterStartLowerBoundRule
        )
        self.BeforeEndUpperBound = pyo.Constraint(
            range(self.n), rule=self._BeforeEndUpperBoundRule
        )
        self.BeforeEndLowerBound = pyo.Constraint(
            range(self.n), rule=self._BeforeEndLowerBoundRule
        )
        self.XDefinition = pyo.Constraint(range(self.n), rule=self._XDefinitionRule)

    # ------------------------------------------------------------------ #
    # Variable unpacking (works on Pyomo components and plain floats)
    # ------------------------------------------------------------------ #
    def _Unpack(self, v):
        n = self.n
        X = v[:n]
        StartIndex, EndIndex = v[n], v[n + 1]
        IsAfterStart = v[n + 2 : 2 * n + 2]
        IsBeforeEnd = v[2 * n + 2 : 3 * n + 2]
        return X, StartIndex, EndIndex, IsAfterStart, IsBeforeEnd

    # ------------------------------------------------------------------ #
    # Constraint functions
    # ------------------------------------------------------------------ #
    def MinimumLengthFunc(self, *v):
        _, StartIndex, EndIndex, _, _ = self._Unpack(v)
        return StartIndex <= EndIndex - self.minimumLength + 1

    def MaximumLengthFunc(self, *v):
        _, StartIndex, EndIndex, _, _ = self._Unpack(v)
        return EndIndex <= StartIndex + self.maximumLength - 1

    # ConditionalLeq(A=StartIndex, alpha=i, X=IsAfterStart[i], epsilon=1,
    # A_bounds=(0, n-1)): IsAfterStart[i] = 1 iff StartIndex <= i
    def AfterStartUpperBoundFunc(self, i, *v):
        _, StartIndex, _, IsAfterStart, _ = self._Unpack(v)
        Amax = self.n - 1
        return IsAfterStart[i] * (Amax - i) <= Amax - StartIndex

    def AfterStartLowerBoundFunc(self, i, *v):
        _, StartIndex, _, IsAfterStart, _ = self._Unpack(v)
        Amin, epsilon = 0, 1
        return IsAfterStart[i] * (i - Amin + epsilon) >= i - StartIndex + epsilon

    # ConditionalGeq(A=EndIndex, alpha=i, X=IsBeforeEnd[i], epsilon=1,
    # A_bounds=(0, n-1)): IsBeforeEnd[i] = 1 iff EndIndex >= i
    def BeforeEndUpperBoundFunc(self, i, *v):
        _, _, EndIndex, _, IsBeforeEnd = self._Unpack(v)
        Amin = 0
        return IsBeforeEnd[i] * (i - Amin) <= EndIndex - Amin

    def BeforeEndLowerBoundFunc(self, i, *v):
        _, _, EndIndex, _, IsBeforeEnd = self._Unpack(v)
        Amax, epsilon = self.n - 1, 1
        return IsBeforeEnd[i] * (Amax - (i - epsilon)) >= EndIndex - (i - epsilon)

    def XDefinitionFunc(self, i, *v):
        X, _, _, IsAfterStart, IsBeforeEnd = self._Unpack(v)
        return X[i] == IsAfterStart[i] + IsBeforeEnd[i] - 1

    # Rules for the indexed constraint components (bound methods, so the
    # block stays clonable and picklable).
    def _AfterStartUpperBoundRule(self, b, i):
        return self.AfterStartUpperBoundFunc(i, *self.originalVariables)

    def _AfterStartLowerBoundRule(self, b, i):
        return self.AfterStartLowerBoundFunc(i, *self.originalVariables)

    def _BeforeEndUpperBoundRule(self, b, i):
        return self.BeforeEndUpperBoundFunc(i, *self.originalVariables)

    def _BeforeEndLowerBoundRule(self, b, i):
        return self.BeforeEndLowerBoundFunc(i, *self.originalVariables)

    def _XDefinitionRule(self, b, i):
        return self.XDefinitionFunc(i, *self.originalVariables)

    # ------------------------------------------------------------------ #
    # Stand-alone analysis: include the per-element constraints
    # ------------------------------------------------------------------ #
    def generateStandaloneModel(self) -> pyo.ConcreteModel:
        model = super().generateStandaloneModel()
        standaloneVars = [model.component(n) for n in self.variableNames]
        for funcName, name in self._elementConstraints:
            func = getattr(self, funcName)
            model.add_component(
                name,
                pyo.Constraint(
                    range(self.n),
                    rule=lambda m, i, func=func: func(i, *standaloneVars),
                ),
            )
        return model

    def _testFeasibility(self, point) -> bool:
        if not super()._testFeasibility(point):
            return False
        for funcName, _ in self._elementConstraints:
            func = getattr(self, funcName)
            for i in range(self.n):
                result = func(i, *point)
                if not isinstance(result, (bool, np.bool_)):
                    result = bool(int(round(pyo.value(result))))
                if not result:
                    return False
        return True


class ConstrainContiguousBinarySeries(CustomBlock):
    """
    A block to model the following relationship in MILP form:

        Given X[t], a series of binary variables, only a contiguous sub-series of them can be 1-valued.

    Examples where this behavior arises include:
    * A series of binary variables representing whether or not a machine is on at each time step t. The machine can only turn on and off one time in the series.

    A very tight (though not necessarily compact) formulation of this relationship involves an Integer start and end index, StartIndex and EndIndex, such that X[i] = 1 if and only if StartIndex <= i <= EndIndex.

    Scalar use::

        m.ccbs = ConstrainContiguousBinarySeries(X=[m.X[t] for t in m.T])
        m.ccbs.StartIndex, m.ccbs.EndIndex   # the generated integer indices

    Indexed use (X, minimumLength and maximumLength may be dicts keyed by the
    block index; anything else is shared by every element)::

        m.ccbs = ConstrainContiguousBinarySeries(
            m.U, X={u: [m.X[u, t] for t in m.T] for u in m.U}
        )

    Parameters
    ----------
    X: Iterable[pyo.Var | pyo.Expression] | dict
        An iterable of Pyomo binary variables representing the series of binary variables to constrain. An indexed component (e.g. ``m.X``) is taken as the list of its elements.
    minimumLength: int | dict (optional, Default=1)
        The minimum length of the contiguous sub-series that can be 1-valued.
    maximumLength: int | dict (optional, Default=None)
        The maximum length of the contiguous sub-series that can be 1-valued. If None, there is no maximum length constraint.
    """

    _ComponentDataClass = ConstrainContiguousBinarySeriesData
    _default_ctype = None
    _default_rule = staticmethod(ConstrainContiguousBinarySeriesData._build_rule)

    def __init__(
        self,
        *args,
        X: Union[Iterable[Union[pyo.Var, pyo.Expression]], dict],
        minimumLength: Union[int, dict] = 1,
        maximumLength: Union[int, dict] = None,
        **kwargs,
    ):
        super().__init__(
            *args,
            X=X,
            minimumLength=minimumLength,
            maximumLength=maximumLength,
            **kwargs,
        )


class IndexedConstrainContiguousBinarySeries(ConstrainContiguousBinarySeries):
    pass


class ScalarConstrainContiguousBinarySeries(
    ScalarCustomBlockMixin,
    ConstrainContiguousBinarySeriesData,
    ConstrainContiguousBinarySeries,
):
    pass


ConstrainContiguousBinarySeries._indexed_custom_block = (
    IndexedConstrainContiguousBinarySeries
)
ConstrainContiguousBinarySeries._scalar_custom_block = (
    ScalarConstrainContiguousBinarySeries
)

import pyomo.environ as pyo
from pyomo.core.base.block import CustomBlock, ScalarCustomBlockMixin
import numpy as np
import enum
from typing import Union
from warnings import warn

from ._Formulation import _FormulationData


class Relation(enum.Enum):
    GEQ = 0
    LEQ = 1
    EQ = 2


class RealBinaryIndicatorData(_FormulationData):
    """
    A block to model the following relationship in MILP form:

        X = 1 if (A >= alphaPrime) and (Y = 1) else 0      (Relation.GEQ)
        X = 1 if (A <= alphaPrime) and (Y = 1) else 0      (Relation.LEQ)

    using three planar cuts in (X, Y, A) space (or a single equality if
    alphaPrime lies outside [alphaMin, alphaMax]).

    Components
    ----------
    Plane1, Plane2, Plane3: pyo.Constraint
        The three planar cuts (if alphaMin <= alphaPrime <= alphaMax).
    XZero: pyo.Constraint
        X == 0 (if the threshold can never be met).
    XEqualsY: pyo.Constraint
        X == Y (if the threshold is always met).
    """

    _indexed_arguments = ("X", "Y", "A", "alphaPrime", "alphaMin", "alphaMax", "epsilon")

    def Setup(
        self,
        *,
        X: Union[pyo.Var, pyo.Expression],
        Y: Union[pyo.Var, pyo.Expression],
        A: Union[pyo.Var, pyo.Expression],
        alphaPrime: float,
        alphaMin: float,
        alphaMax: float,
        aRelation: Relation = Relation.GEQ,
        epsilon: float = 1e-6,
    ):
        self.RegisterVariables(
            ["X", "Y", "A"],
            {"X": (X, (0, 1)), "Y": (Y, (0, 1)), "A": (A, (alphaMin, alphaMax))},
        )
        if epsilon <= 0:
            warn(
                f"Epsilon value {epsilon} is non-positive. This may lead to numerical issues in the formulation.",
                UserWarning,
            )
        assert (
            alphaMin <= alphaMax
        ), f"alphaMin ({alphaMin}) must be less than or equal to alphaMax ({alphaMax})"

        self.alphaPrime = alphaPrime
        self.alphaMin = alphaMin
        self.alphaMax = alphaMax
        self.aRelation = aRelation
        self.epsilon = epsilon

        # Each plane: ([C1, C2, C3, C4], isGeq) for C1*X + C2*Y + C3*A (>=|<=) C4
        self.planes = []
        if aRelation == Relation.GEQ:
            if alphaPrime > alphaMax:
                self.mode = "XZero"
            elif alphaPrime < alphaMin:
                self.mode = "XEqualsY"
            else:
                self.mode = "Planes"
                self._AddPlane(
                    [(0, 0, alphaMin), (0, 1, alphaMin), (1, 1, alphaPrime)],
                    (1, 1, alphaMin),
                )
                self._AddPlane(
                    [(0, 0, alphaMin), (1, 1, alphaMin), (0, 0, alphaMax)],
                    (1, 0, alphaMin),
                )
                self._AddPlane(
                    [(0, 1, alphaPrime - epsilon), (0, 0, alphaMax), (1, 1, alphaMax)],
                    (0, 1, alphaMax),
                )
        elif aRelation == Relation.LEQ:
            if alphaPrime > alphaMax:
                self.mode = "XEqualsY"
            elif alphaPrime < alphaMin:
                self.mode = "XZero"
            else:
                self.mode = "Planes"
                self._AddPlane(
                    [(0, 0, alphaMin), (0, 1, alphaPrime + epsilon), (1, 1, alphaMin)],
                    (0, 1, alphaMin),
                )
                self._AddPlane(
                    [(0, 0, alphaMin), (1, 1, alphaMin), (0, 0, alphaMax)],
                    (1, 0, alphaMin),
                )
                self._AddPlane(
                    [(0, 1, alphaMax), (1, 1, alphaPrime), (0, 0, alphaMax)],
                    (1, 1, alphaMax),
                )
        else:
            raise ValueError(
                f"Invalid Relation: {aRelation}. Must be Relation.GEQ or Relation.LEQ"
            )

    @staticmethod
    def computePlane(points) -> np.ndarray:
        """
        Computes the plane defined by three points in 3D space.
        Returns coefficients [C1, C2, C3, C4] for: C1*X + C2*Y + C3*A = C4
        """
        points = np.asarray(points, dtype=float)
        v1 = points[1] - points[0]
        v2 = points[2] - points[0]
        normal = np.cross(v1, v2)
        d = np.dot(normal, points[0])
        return np.array([normal[0], normal[1], normal[2], d])

    def _AddPlane(self, points, violatingPoint):
        """Store the plane through ``points``, oriented so that
        ``violatingPoint`` is cut off."""
        C = self.computePlane(points)
        predictedValue = C[:3] @ np.array(violatingPoint, dtype=float)
        self.planes.append(([float(c) for c in C], bool(predictedValue < C[3])))

    def Constraints(self):
        super().Constraints()
        if self.mode == "XZero":
            self.registerConstraint(self.XZeroFunc, name="XZero")
        elif self.mode == "XEqualsY":
            self.registerConstraint(self.XEqualsYFunc, name="XEqualsY")
        else:
            self.registerConstraint(self.Plane1Func, name="Plane1")
            self.registerConstraint(self.Plane2Func, name="Plane2")
            self.registerConstraint(self.Plane3Func, name="Plane3")

    def XZeroFunc(self, X, Y, A):
        return X == 0

    def XEqualsYFunc(self, X, Y, A):
        return X == Y

    def _PlaneExpr(self, k, X, Y, A):
        C, isGeq = self.planes[k]
        lhs = C[0] * X + C[1] * Y + C[2] * A
        return lhs >= C[3] if isGeq else lhs <= C[3]

    def Plane1Func(self, X, Y, A):
        return self._PlaneExpr(0, X, Y, A)

    def Plane2Func(self, X, Y, A):
        return self._PlaneExpr(1, X, Y, A)

    def Plane3Func(self, X, Y, A):
        return self._PlaneExpr(2, X, Y, A)


class RealBinaryIndicator(CustomBlock):
    """
    A block to model the following relationship in MILP form:

        X = 1 if (A >= alphaPrime) and (Y = 1) else 0

    or

        X = 1 if (A <= alphaPrime) and (Y = 1) else 0

    (depending of the Relation provided)

    where
    * A is a continuous variable (or expression) between alphaMin and alphaMax
    * alphaMin <= alphaPrime <= alphaMax are constant parameters
    * Y is a binary variable (or expression that evaluates to binary)
    * X is a binary variable (or expression that evaluates to binary)

    This is accomplished by constraining three planes defined by the following
    collections of (X,Y,A) points:

    Relation.GEQ:
        1. (0,0,alphaMin), (0,1,alphaMin), (1,1,alphaPrime)
        2. (0,0,alphaMin), (1,1,alphaMin), (0,0,alphaMax)
        3. (0,1,alphaPrime-epsilon), (0,0,alphaMax), (1,1,alphaMax)

    Relation.LEQ:
        1. (0,0,alphaMin), (0,1,alphaPrime+epsilon), (1,1,alphaMin)
        2. (0,0,alphaMin), (1,1,alphaMin), (0,0,alphaMax)
        3. (0,1,alphaMax), (1,1,alphaPrime), (0,0,alphaMax)

    If alphaPrime lies outside [alphaMin, alphaMax], a single constraint
    X == 0 or X == Y is added instead.

    Scalar use::

        m.rbi = RealBinaryIndicator(X=m.X, Y=m.Y, A=m.A, alphaPrime=5,
                                    alphaMin=1, alphaMax=10)

    Indexed use (X, Y, A, alphaPrime, alphaMin, alphaMax and epsilon may be
    indexed components or dicts keyed by the block index)::

        m.rbi = RealBinaryIndicator(m.T, X=m.X, Y=m.Y, A=m.A, ...)

    Parameters
    ----------
    X: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "X" in this relationship. Should be binary.
    Y: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "Y" in this relationship. Should be binary.
    A: pyo.Var | pyo.Expression
        The Pyomo variable or expression representing "A" in this relationship. Should be continuous.
    alphaPrime: float | dict
        The threshold value for the relationship.
    alphaMin: float | dict
        The minimum possible value of "A".
    alphaMax: float | dict
        The maximum possible value of "A".
    aRelation: Relation (optional, Default=Relation.GEQ)
        Whether the relationship is >= (GEQ) or <= (LEQ).
    epsilon: float | dict (optional, Default=1e-6)
        A small positive constant for numerical stability.
    """

    _ComponentDataClass = RealBinaryIndicatorData
    _default_ctype = None
    _default_rule = staticmethod(RealBinaryIndicatorData._build_rule)

    def __init__(
        self,
        *args,
        X: Union[pyo.Var, pyo.Expression],
        Y: Union[pyo.Var, pyo.Expression],
        A: Union[pyo.Var, pyo.Expression],
        alphaPrime: float,
        alphaMin: float,
        alphaMax: float,
        aRelation: Relation = Relation.GEQ,
        epsilon: float = 1e-6,
        **kwargs,
    ):
        super().__init__(
            *args,
            X=X,
            Y=Y,
            A=A,
            alphaPrime=alphaPrime,
            alphaMin=alphaMin,
            alphaMax=alphaMax,
            aRelation=aRelation,
            epsilon=epsilon,
            **kwargs,
        )


class IndexedRealBinaryIndicator(RealBinaryIndicator):
    pass


class ScalarRealBinaryIndicator(
    ScalarCustomBlockMixin, RealBinaryIndicatorData, RealBinaryIndicator
):
    pass


RealBinaryIndicator._indexed_custom_block = IndexedRealBinaryIndicator
RealBinaryIndicator._scalar_custom_block = ScalarRealBinaryIndicator

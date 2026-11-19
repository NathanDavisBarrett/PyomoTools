from ..base.GenerateExpressionVisualization import GenerateExpressionVisualization

import pyomo.kernel as pmo
import re
import numpy as np
import warnings

# If there are any non-standard functions to be evaluated in the constraints, we'll define them here.
log = np.log
exp = np.exp
sin = np.sin
cos = np.cos
tan = np.tan
sqrt = np.sqrt


class InfeasibilityReport:
    """
    A class to hold information pertaining to a set of violated constraints within a pyomo model.

    **NOTE #1**: Typically if a solver determines that a model is infeasible, it will not load a solution into the model object. Thus you cannot use this class in this case. However, if you manually load a solution into a model (e.g. by using the IO.LoadModelSolutionFromExcel function of this package), you and detect and infeasibilities that are present with that solution within this model

    **NOTE #2**: The generated report (from str(report) or from report.WriteFile) are structured as follows: Each violated constraint has 4 lines:
        1) The fully symbolic expression
        2) The symbolic expression with all values substituted in but with whitespace conserved for ease of comparison with the fully symbolic expression
        3) The substituted expression but with all unnecessary white space removed
        4) The substituted expression evaluated down to it's right-hand-side and left-hand-side

    Constructor Parameters
    ----------------------
    model: pmo.block
        The pyomo model (containing a solution) that you'd like to generate the infeasibility report for.
    aTol: float (optional, Default = 1e-3)
        The absolute tolerance to use when evaluating whether or not a given constraint is violated or not.
    onlyInfeasibilities: bool (optional, Default = True)
        An indication that you'd only like infeasibilities listed in this report. If False, all constraints will in included in the report.
    ignoreIncompleteConstraints: bool (optional, Default = False)
        Sometimes a model solution might be incomplete (i.e. not all the variables in the model have a determined value). In such a case, it's ambiguous as to whether or not that constraint is satisfied or violated. False here will raise an error if this phenomenon is encountered. True will simply ignore that constraint if this phenomenon is encountered.

    Members:
    --------
    exprs:
        A dict mapping the name of each violated constraint (str) to either that constraint's expression string or another dict that maps that constraint's indices to those indices' expression strings
    substitutedExprs:
        A dict with the same structure as exprs but with the value of each variable substituted into the expression string.
    """

    def __init__(
        self,
        model: pmo.block,
        aTol=1e-3,
        onlyInfeasibilities=True,
        ignoreIncompleteConstraints=False,
        name=None,
    ):
        self.name = name
        self.expr_visualizations = {}
        self.onlyInfeasibilities = onlyInfeasibilities
        self.ignoreIncompleteConstraints = ignoreIncompleteConstraints

        self.sub_reports = {}

        self.numInfeas = 0

        # Find all children from within this block.
        for c in model.children():
            cName = c.local_name if hasattr(c, "local_name") else str(c)
            fullName = c.name
            try:
                obj = getattr(model, cName)
            except Exception:
                if ".DCC_constraint" in cName:
                    continue
                warnings.warn(f'Warning! Could not locate child object named "{c}"')
                continue

            if isinstance(
                obj,
                (
                    pmo.variable,
                    pmo.variable_dict,
                    pmo.variable_list,
                    pmo.variable_tuple,
                    pmo.parameter,
                    pmo.parameter_dict,
                    pmo.parameter_list,
                    pmo.parameter_tuple,
                    pmo.objective,
                    pmo.objective_dict,
                    pmo.objective_list,
                    pmo.objective_tuple,
                    pmo.expression,
                    pmo.expression_dict,
                    pmo.expression_list,
                    pmo.expression_tuple,
                    # pmo.sos1, #TODO: Should SOS's be given consideration here?
                    # pmo.sos2,
                    # pmo.sos_dict,
                    # pmo.sos_list,
                    # pmo.sos_tuple
                ),
            ):
                continue
            elif isinstance(obj, (pmo.constraint_list, pmo.constraint_tuple)):
                for index in range(len(obj)):
                    if obj[index].active and not self.TestFeasibility(
                        obj[index], aTol=aTol
                    ):
                        self.AddInfeasibility(
                            name=str(c), index=index, constr=obj[index]
                        )
            elif isinstance(obj, pmo.constraint_dict):
                for index in obj:
                    if obj[index].active and not self.TestFeasibility(
                        obj[index], aTol=aTol
                    ):
                        self.AddInfeasibility(
                            name=str(c), index=index, constr=obj[index]
                        )
            elif isinstance(obj, pmo.constraint):
                if obj.active and not self.TestFeasibility(obj, aTol=aTol):
                    self.AddInfeasibility(name=c, constr=obj)

            elif isinstance(obj, (pmo.block_list, pmo.block_tuple)):
                for index in range(len(obj)):
                    subName = f"{fullName}[{index}]"
                    subReport = InfeasibilityReport(
                        obj[index],
                        aTol=aTol,
                        onlyInfeasibilities=onlyInfeasibilities,
                        ignoreIncompleteConstraints=ignoreIncompleteConstraints,
                        name=subName,
                    )
                    self.sub_reports[subName] = subReport
                    self.numInfeas += subReport.numInfeas
            elif isinstance(obj, pmo.block_dict):
                for index in obj:
                    subName = f"{fullName}[{index}]"
                    subReport = InfeasibilityReport(
                        obj[index],
                        aTol=aTol,
                        onlyInfeasibilities=onlyInfeasibilities,
                        ignoreIncompleteConstraints=ignoreIncompleteConstraints,
                        name=subName,
                    )
                    self.sub_reports[subName] = subReport
                    self.numInfeas += subReport.numInfeas
            elif isinstance(obj, pmo.block):
                subName = fullName
                subReport = InfeasibilityReport(
                    obj,
                    aTol=aTol,
                    onlyInfeasibilities=onlyInfeasibilities,
                    ignoreIncompleteConstraints=ignoreIncompleteConstraints,
                    name=subName,
                )
                self.sub_reports[subName] = subReport
                self.numInfeas += subReport.numInfeas
            else:
                pass

    def TestFeasibility(self, constr: pmo.constraint, aTol=1e-5):
        """
        A function to test whether or not a given constraint is violated by the solution contained within it.

        Parameters
        ----------
        constr: pmo.constraint
            The constraint object you'd like to test.
        aTol: float (optional, Default = 1e-3)
            The absolute tolerance to use when evaluating whether or not a given constraint is violated or not.

        Returns
        bool:
            True if the solution is feasible with respect to this constraint or False if it is not.
        """
        if not self.onlyInfeasibilities:
            return False

        # Bounds may contain parameters, so evaluate them to numbers.
        lower = None if constr.lower is None else pmo.value(constr.lower)
        upper = None if constr.upper is None else pmo.value(constr.upper)
        body = constr.body
        if body is None:
            return True
        body = pmo.value(
            body, exception=self.ignoreIncompleteConstraints
        )  # pyo.value(constr,exception=not self.ignoreIncompleteConstraints)

        if body is None:
            return self.ignoreIncompleteConstraints

        if lower is not None:
            if body < lower - aTol:
                return False
        if upper is not None:
            if body > upper + aTol:
                return False
        return True

    def AddInfeasibility(self, name: str, constr: pmo.constraint, index: object = None):
        """
        A function to add a violated constraint to this report

        Parameters:
        -----------
        name: str
            The name of the violated constraint
        constr: pyo.Constraint
            The constraint object
        index: object (optional, Default=None)
            If the constraint is indexed, pass the appropriate index here.
        """
        try:
            self.numInfeas += 1
            if index is None:
                self.expr_visualizations[name] = GenerateExpressionVisualization(
                    constr.expr
                )
            else:
                if name not in self.expr_visualizations:
                    self.expr_visualizations[name] = {}
                self.expr_visualizations[name][index] = GenerateExpressionVisualization(
                    constr.expr
                )
        except Exception as e:
            raise Exception(
                f"Warning! Could not visualize infeasibility for constraint {name}"
                + (f"[{index}]" if index else "")
                + f": {str(e)}"
            ) from e

    def Iterator(self):
        """
        A python generator object (iterator) that iterates over each infeasibility.

        Iterates are lists of strings of the following format: ConstraintName[Index (if appropriate)]: Expr \n SubstitutedExpression
        """
        for c in self.expr_visualizations:
            cName = str(c)
            if isinstance(self.expr_visualizations[c], dict):
                for i in self.expr_visualizations[c]:
                    varName = "{}[{}]: ".format(cName, i)

                    spaces = " " * len(varName)

                    visualization = self.expr_visualizations[c][i].split("\n")

                    for j in range(len(visualization)):
                        if j == 0:
                            visualization[j] = varName + visualization[j]
                        else:
                            visualization[j] = spaces + visualization[j]

                    yield visualization
            else:
                varName = "{}: ".format(cName)

                spaces = " " * len(varName)

                visualization = self.expr_visualizations[c].split("\n")

                for j in range(len(visualization)):
                    if j == 0:
                        visualization[j] = varName + visualization[j]
                    else:
                        visualization[j] = spaces + visualization[j]
                yield visualization

    def __len__(self):
        return self.numInfeas + sum(r.numInfeas for r in self.sub_reports.values())

    def to_string(self, recursionDepth=1, include_evaluations: bool = True):
        """
        A function to convert this report to a string.
        """
        if self.numInfeas == 0:
            return ""

        leftPad = "| " * (recursionDepth - 1)
        lines = [
            leftPad + (self.name if self.name is not None else "ROOT"),
        ]
        leftPad += "| "

        fullPad = f"\n{leftPad}"

        for infeas in self.Iterator():
            if not include_evaluations:
                infeas = [
                    infeas[0],
                ]
            lines.append(leftPad + fullPad.join(infeas))
            lines.append(leftPad)
        # lines.append(leftPad)

        myResult = "\n".join(lines)

        subResults = []
        for subReport in self.sub_reports.values():
            subResults.append(
                subReport.to_string(recursionDepth + 1, include_evaluations) + fullPad
            )

        totalResult = myResult
        if len(subResults) > 0:
            totalResult += "\n" + "\n".join(subResults)

        # totalResult += fullPad

        return totalResult

    def __str__(self):
        """
        A function to convert this report to a string.

        Usage
        -----
        result = str(reportObject)
        """
        return self.to_string()

    def WriteFile(self, fileName: str, include_evaluations: bool = True):
        """
        A function to write the output to a file.
        """
        with open(fileName, "w", encoding="utf-8") as f:
            f.write(self.to_string(include_evaluations=include_evaluations))

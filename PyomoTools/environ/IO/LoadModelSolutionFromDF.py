import pyomo.environ as pyo
from .LoadVarSolutionFromDF import LoadVarSolutionFromDF


def LoadModelSolutionFromDF(model: pyo.ConcreteModel, data: dict):
    """
    A function to load values from a dict of pandas dataframes to a pyomo model.

    **NOTE**: The formatting of the input data will be inferred using the same organizational scheme as ModelToDF. Please reference the ModelToDF documentation for details.

    Parameters
    ----------
    model: pyo.ConcreteModel
        The pyomo model you'd like to load data into
    data: dict
        A dict mapping the name of each variable in the model the a panadas dataframe containing the values to load for that variable
    """
    for readableVarName in data:
        varName = readableVarName
        # find_component resolves names of variables in sub-blocks, e.g.
        # "plant.splitter.X" or "rel[1].X" (getattr only finds top-level ones).
        var = model.find_component(varName)
        if var is None:
            raise KeyError(f"Variable '{varName}' was not found in the model.")
        LoadVarSolutionFromDF(var, data[readableVarName])

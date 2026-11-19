"""Every formulation declares its arguments twice: on the component's
``__init__`` (for Pylance / code completion) and on the data class's ``Setup``
(where they are used).  Keep the two in sync."""

import inspect

import pytest
from pyomo.core.base.block import CustomBlock

import PyomoTools.environ.Formulations as F

COMPONENTS = [
    getattr(F, n)
    for n in F.__all__
    if isinstance(getattr(F, n), type) and issubclass(getattr(F, n), CustomBlock)
]


def _keyword_params(func):
    return {
        p.name: p.default
        for p in inspect.signature(func).parameters.values()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name != "self"
    }


@pytest.mark.parametrize("component", COMPONENTS, ids=lambda c: c.__name__)
def test_init_matches_setup(component):
    data_cls = component._ComponentDataClass
    assert _keyword_params(component.__init__) == _keyword_params(data_cls.Setup)


@pytest.mark.parametrize("component", COMPONENTS, ids=lambda c: c.__name__)
def test_boilerplate(component):
    data_cls = component._ComponentDataClass
    assert issubclass(component._scalar_custom_block, data_cls)
    assert issubclass(component._indexed_custom_block, component)
    # staticmethod-wrapped rule: indexed blocks build each element, not the container
    assert isinstance(inspect.getattr_static(component, "_default_rule"), staticmethod)
    assert set(data_cls._indexed_arguments) <= set(_keyword_params(data_cls.Setup))

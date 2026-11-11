"""Fixed-size lists of any field type: ``Index[7]``, ``Const<zone>[2]``, ``Timeseries[3]``, ...

Behavioral cases exec the generated module and evaluate it; error cases
check the compile-time diagnostics.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    TIME_AXIS,
    ConstIndex,
    DistributionEnsemble,
    DistributionIndex,
    Evaluation,
    Index,
    Scenario,
    TimeseriesIndex,
)
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402

_SOURCE = (
    "axis zone: Set(length=3)\n"
    "model M:\n"
    "    inputs:\n"
    "        a: Index<zone>\n"
    "        c: Const<zone>[2]\n"
    "        t: Timeseries[2]\n"
    "    outputs:\n"
    "        y: Index<zone>[2]\n"
    "        s: Timeseries[2]\n"
    "    compute:\n"
    "        outputs.y[i] = inputs.c[i] * inputs.a for i in 0..2\n"
    "        outputs.s[i] = inputs.t[i] * 2 for i in 0..2\n"
)


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(compile_source(source), "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def _inputs(ns: dict, c: list | None = None) -> object:
    zone = ns["ZONE_AXIS"]
    if c is None:
        c = [ConstIndex(f"c{k}", np.full(3, k + 1.0), axes=(zone,)) for k in range(2)]
    return ns["M"].Inputs(
        a=Index("a", np.array([1.0, 2.0, 3.0]), axes=(zone,)),
        c=c,
        t=[Index(f"t{k}", np.arange(4.0) + k, axes=(TIME_AXIS,)) for k in range(2)],
    )


def test_list_fields_annotate_their_element_class():
    """A ``T[N]`` field is a ``list`` of the class ``T`` alone compiles to."""
    ns = _exec_module(_SOURCE)
    annotations = {**ns["M"].Inputs.__annotations__, **ns["M"].Outputs.__annotations__}
    const_zone, zone = ns["_ConstZoneIndex"], ns["_ZoneIndex"]
    assert annotations["c"] == list[const_zone]
    assert annotations["t"] == list[TimeseriesIndex]
    assert annotations["y"] == list[zone]


def test_unrolled_elements_take_the_list_fields_class():
    """Each unrolled element is wrapped in the field's own class and evaluates element-wise."""
    ns = _exec_module(_SOURCE)
    model = ns["M"](inputs=_inputs(ns))
    assert all(isinstance(element, ns["_ZoneIndex"]) for element in model.outputs.y)
    assert all(isinstance(element, TimeseriesIndex) for element in model.outputs.s)

    result = Evaluation(Scenario(model)).evaluate()
    np.testing.assert_allclose([result.expected(e).values for e in model.outputs.y], [[1, 2, 3], [2, 4, 6]])
    np.testing.assert_allclose([result.expected(e).values for e in model.outputs.s], [[0, 2, 4, 6], [2, 4, 6, 8]])


@pytest.mark.parametrize("axes", [(), ("zone", "time")])
def test_list_elements_are_checked_against_the_declared_axes(axes):
    """An input list element carrying other axes than the declared ones is rejected by the contract."""
    ns = _exec_module(_SOURCE)
    axis_objects = {"zone": ns["ZONE_AXIS"], "time": TIME_AXIS}
    shape = {"zone": 3, "time": 4}
    wrong = ConstIndex("c0", np.ones(tuple(shape[a] for a in axes)), axes=tuple(axis_objects[a] for a in axes))
    good = ConstIndex("c1", np.ones(3), axes=(ns["ZONE_AXIS"],))
    with pytest.raises(ValueError, match=r"Inputs\.c\[0\]: declared axes"):
        ns["M"](inputs=_inputs(ns, c=[wrong, good]))


def test_list_of_distributions():
    """``Distribution[N]`` is a list of independent distribution indexes, usable element by element."""
    source = (
        "model M:\n    inputs:\n        d: Distribution[2]\n    outputs:\n        total: Index\n"
        "    compute:\n        outputs.total = sum(inputs.d[k] for k in 0..2)\n"
    )
    ns = _exec_module(source)
    assert ns["M"].Inputs.__annotations__["d"] == list[DistributionIndex]
    d = [DistributionIndex(f"d{k}", stats.uniform, {"loc": float(k + 1), "scale": 1e-9}) for k in range(2)]
    model = ns["M"](inputs=ns["M"].Inputs(d=d))
    scenario = Scenario(model)
    result = Evaluation(scenario).evaluate(ensemble=DistributionEnsemble(scenario, size=5))
    assert result.expected(model.outputs.total).values == pytest.approx(3.0)


def test_unrolled_scratch_local_is_a_list_of_plain_indexes():
    """An unrolled scratch local has no declared type, so its elements are plain ``Index`` values."""
    ns = _exec_module(
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        total: Index\n"
        "    compute:\n        x[k] = inputs.a * k for k in 0..3\n        outputs.total = sum(x[k] for k in 0..3)\n"
    )
    model = ns["M"](inputs=ns["M"].Inputs(a=Index("a", 2.0)))
    result = Evaluation(Scenario(model)).evaluate()
    assert result.expected(model.outputs.total).values == pytest.approx(6.0)


_MODEL = (
    "axis zone: Set(length=3)\n"
    "model M:\n    inputs:\n        a: Index<zone>\n"
    "    outputs:\n        y: Const<zone>[2]\n        z: Index\n"
    "    compute:\n"
)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        (
            "outputs.y = inputs.a",
            r"'outputs\.y' is a list of 2 \(Const<zone>\[2\]\); assign its elements with "
            r"'outputs\.y\[i\] = \.\.\. for i in 0\.\.2'",
        ),
        (
            "outputs.z[i] = inputs.a for i in 0..2",
            r"'outputs\.z' is a single Index, not a list; assign it with 'outputs\.z = \.\.\.'",
        ),
        (
            "outputs.y[i] = inputs.a for i in 0..3",
            r"'outputs\.y' is a list of 2 \(Const<zone>\[2\]\), but 0\.\.3 assigns 3 elements",
        ),
        (
            "x: Index[2] = inputs.a",
            r"x: an inline type cannot be a list \(\[2\]\)",
        ),
    ],
)
def test_list_shape_mismatch_is_a_compile_error(statement, message):
    """Whole-list and element-wise assignments must match the target's declared shape and size."""
    with pytest.raises(TwindexCompileError, match=message):
        compile_source(f"{_MODEL}        {statement}\n        outputs.z = inputs.a.sum(axis=axes.zone)\n")

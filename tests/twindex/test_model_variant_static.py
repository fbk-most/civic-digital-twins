"""Flow-sensitive cross-branch submodule-type consistency for `if`/`else` static submodule selection.

A local bound to different submodule types across branches must stay a
safe read past the point where the branches merge back together — but
only for fields actually read there. This is deliberately *not* a blanket
equality/intersection check between the two arms' full declared shapes
(an earlier, over-corrected design): Twindex sees every read site
statically, so it validates each `sub.outputs.x`/`sub.expose.x` read
against exactly the submodule types reachable at that read, uniformly for
`outputs` and `expose`.
"""

# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import Evaluation, Index, Scenario  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("mode", ["a", "b"])
def test_branches_with_matching_submodule_output_names_compile_and_run(mode: str):
    """Two submodule types sharing the field actually read after the merge point are a safe cross-branch read."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 2.0\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 3.0\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        "        else:\n"
        "            sub = B(inputs: {x = inputs.x})\n"
        "        end\n"
        "        outputs.result = sub.outputs.y\n"
    )
    Composite = _exec_module(compile_source(source))["Composite"]
    x = Index("x", 5.0)
    m = Composite(inputs=Composite.Inputs(x=x), config=Composite.Config(mode=mode))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == (10.0 if mode == "a" else 15.0)


@pytest.mark.parametrize("mode", ["a", "b"])
def test_branches_with_differing_extra_fields_still_compile_if_only_the_shared_field_is_read_after_merge(
    mode: str,
):
    """A's extra `y2` output doesn't block a post-merge read of `y`, which both A and B declare."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n        y2: Index\n"
        "    compute:\n        outputs.y = inputs.x\n        outputs.y2 = inputs.x * 100.0\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 3.0\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        "        else:\n"
        "            sub = B(inputs: {x = inputs.x})\n"
        "        end\n"
        "        outputs.result = sub.outputs.y\n"
    )
    Composite = _exec_module(compile_source(source))["Composite"]
    x = Index("x", 5.0)
    m = Composite(inputs=Composite.Inputs(x=x), config=Composite.Config(mode=mode))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == (5.0 if mode == "a" else 15.0)


def test_reading_a_branch_specific_field_inside_that_same_branch_is_unrestricted():
    """A field only one branch's type declares is a safe read *inside* that branch, before any merge."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n        extra: Index\n"
        "    compute:\n        outputs.y = inputs.x\n        outputs.extra = inputs.x * 100.0\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 3.0\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n        result_a: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        "            outputs.result_a = sub.outputs.extra\n"
        "        else:\n"
        "            sub = B(inputs: {x = inputs.x})\n"
        "            outputs.result_a = inputs.x\n"
        "        end\n"
        "        outputs.result = sub.outputs.y\n"
    )
    Composite = _exec_module(compile_source(source))["Composite"]
    x = Index("x", 5.0)
    m = Composite(inputs=Composite.Inputs(x=x), config=Composite.Config(mode="a"))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == 5.0
    assert result[m.outputs.result_a] == 500.0


def test_reading_a_field_missing_from_one_branchs_type_after_merge_is_a_compile_error():
    """A post-merge read of a field only one of the two candidate types declares is a compile error."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        z: Index\n"
        "    compute:\n        outputs.z = inputs.x\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        "        else:\n"
        "            sub = B(inputs: {x = inputs.x})\n"
        "        end\n"
        "        outputs.result = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="not a declared output field"):
        compile_source(source)


def test_reading_a_field_missing_from_one_branchs_type_via_expose_after_merge_is_a_compile_error():
    """Same check applies to `expose`, treated uniformly with `outputs`."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n    expose:\n        e: Index\n"
        "    compute:\n        outputs.y = inputs.x\n        expose.e = inputs.x\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        "        else:\n"
        "            sub = B(inputs: {x = inputs.x})\n"
        "        end\n"
        "        outputs.result = sub.expose.e\n"
    )
    with pytest.raises(TwindexCompileError, match="not a declared expose field"):
        compile_source(source)

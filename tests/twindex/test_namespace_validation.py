"""Tests for the namespace-prefix rules in civic_digital_twins.twindex.codegen.

Every declared field (inputs/config/outputs/expose) is read and, for
outputs/expose, written through its namespace prefix; a bare name is
always a scratch local. These tests cover the validation that makes that
guarantee actually hold — the fragility it closes (silent shadowing of a
declared field by a same-named local, or an output/expose field aliasing
another declared field) rather than the happy-path codegen already
covered by test_codegen.py's golden tests.
"""

# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("lark")

from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402

_HEADER = "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n"


def test_bare_local_colliding_with_a_declared_name_is_rejected():
    """A scratch local can't reuse a declared input/output/config/expose name."""
    source = _HEADER + "    compute:\n        a = 1\n        outputs.b = a\n"
    with pytest.raises(TwindexCompileError, match="collides with a declared field"):
        compile_source(source)


def test_assigning_to_inputs_is_rejected():
    """`inputs.*` is read-only; assigning to it gets a specific error, not a generic parse failure."""
    source = _HEADER + "    compute:\n        inputs.a = 1\n        outputs.b = a\n"
    with pytest.raises(TwindexCompileError, match="read-only"):
        compile_source(source)


def test_assigning_to_config_is_rejected():
    """`config.*` is read-only, same as `inputs.*`."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        "    outputs:\n        b: Index\n"
        '    config:\n        policy: str = "x"\n'
        '    compute:\n        config.policy = "y"\n        outputs.b = a\n'
    )
    with pytest.raises(TwindexCompileError, match="read-only"):
        compile_source(source)


def test_outputs_assignment_to_an_undeclared_field_is_rejected():
    """An `outputs.name = ...` target not declared in `outputs:` is a compile error, not a silent typo."""
    source = _HEADER + "    compute:\n        outputs.wrong = inputs.a\n"
    with pytest.raises(TwindexCompileError, match="not a declared output field"):
        compile_source(source)


def test_expose_assignment_to_an_undeclared_field_is_rejected():
    """Same check for `expose.name = ...`."""
    source = _HEADER + "    compute:\n        expose.wrong = inputs.a\n        outputs.b = inputs.a\n"
    with pytest.raises(TwindexCompileError, match="not a declared expose field"):
        compile_source(source)


def test_reading_an_input_via_bare_name_is_rejected():
    """A bare reference to a name that's actually a declared input is undeclared, not auto-resolved."""
    source = _HEADER + "    compute:\n        outputs.b = a\n"
    with pytest.raises(TwindexCompileError, match="not declared"):
        compile_source(source)


def test_reading_outputs_field_before_it_is_assigned_is_rejected():
    """`outputs.b` read before any `outputs.b = ...` has run is a clear 'used before assigned' error."""
    source = _HEADER + "    compute:\n        c = outputs.b\n        outputs.b = inputs.a\n"
    with pytest.raises(TwindexCompileError, match="read before being assigned"):
        compile_source(source)


def test_outputs_and_expose_sharing_a_name_is_rejected():
    """A field declared in both `outputs:` and `expose:` would collide at the generated-Python-variable level."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        "    outputs:\n        b: Index\n"
        "    expose:\n        b: Index\n"
        "    compute:\n        outputs.b = inputs.a\n"
    )
    with pytest.raises(TwindexCompileError, match="declared in both outputs and expose"):
        compile_source(source)


def test_outputs_and_inputs_sharing_a_name_is_allowed():
    """Inputs/outputs sharing a name is safe — always distinctly prefixed, no Python-level collision."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        "    outputs:\n        a: Index\n"
        "    compute:\n        outputs.a = inputs.a * 2\n"
    )
    generated = compile_source(source)
    assert "outputs.a" not in generated  # surface prefix is gone; the underlying local is just `a`
    assert "class Outputs" in generated

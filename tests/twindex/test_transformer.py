"""Tests for civic_digital_twins.twindex.transformer."""

# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("lark")

import lark  # noqa: E402

from civic_digital_twins.twindex import ir  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402
from civic_digital_twins.twindex.parser import parse  # noqa: E402
from civic_digital_twins.twindex.transformer import transform  # noqa: E402


def test_transform_produces_a_model_def():
    """A well-formed model transforms into an ir.ModelDef with the right name."""
    tree = parse(
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n    compute:\n        b = a\n"
    )
    model = transform(tree)
    assert isinstance(model, ir.ModelDef)
    assert model.name == "M"


def test_duplicate_block_is_a_compile_error_not_a_visit_error():
    """A repeated block (e.g. two `inputs:` sections) raises TwindexCompileError directly.

    lark.Transformer.transform() wraps callback exceptions in
    lark.exceptions.VisitError; callers should never see that wrapper.
    """
    source = (
        "model M:\n"
        "    inputs:\n"
        "        a: Index\n"
        "    inputs:\n"
        "        b: Index\n"
        "    outputs:\n"
        "        c: Index\n"
        "    compute:\n"
        "        c = a\n"
    )
    tree = parse(source)
    with pytest.raises(TwindexCompileError, match="declared more than once"):
        transform(tree)


def test_non_twindex_error_inside_transform_is_not_swallowed():
    """An unrelated exception isn't misidentified as a TwindexCompileError."""
    tree = parse(
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n    compute:\n        b = a\n"
    )

    class _BoomTransformer(lark.Transformer):
        def start(self, children):
            raise ValueError("boom")

    with pytest.raises(lark.exceptions.VisitError):
        _BoomTransformer().transform(tree)


def test_unrolled_assign_loop_variable_mismatch_is_a_compile_error():
    """`name[e] = expr for f in 0..3` (mismatched loop variable) raises TwindexCompileError."""
    source = (
        "model M:\n"
        "    inputs:\n"
        "        a: Index[3]\n"
        "    outputs:\n"
        "        b: Index[3]\n"
        "    compute:\n"
        "        b[e] = a[f] for f in 0..3\n"
    )
    tree = parse(source)
    with pytest.raises(TwindexCompileError, match="must match"):
        transform(tree)

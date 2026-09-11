"""Tests for civic_digital_twins.twindex.parser."""

# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

pytest.importorskip("lark")

from civic_digital_twins.twindex.errors import TwindexSyntaxError  # noqa: E402
from civic_digital_twins.twindex.parser import parse  # noqa: E402

_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("name", ["routing_model.twx", "traffic_model.twx", "inflow_smoke.twx"])
def test_worked_examples_parse_without_error(name: str):
    """Each worked-example fixture parses into a tree without raising."""
    source = (_FIXTURES / name).read_text()
    tree = parse(source)
    assert tree.data == "start"


def test_missing_colon_after_model_name_is_a_syntax_error():
    """A malformed 'model' header raises TwindexSyntaxError, not a raw Lark exception."""
    with pytest.raises(TwindexSyntaxError):
        parse("model Broken\n    inputs:\n        x: Index\n")


def test_missing_end_after_if_else_is_a_syntax_error():
    """`if`/`else` is the one construct needing an explicit terminator; a missing `end` fails to parse."""
    source = (
        "model Broken:\n"
        "    inputs:\n"
        "        demand: Index\n"
        "    outputs:\n"
        "        cost: Index\n"
        "    compute:\n"
        "        if demand > 0:\n"
        "            cost = demand\n"
        "        else:\n"
        "            cost = demand\n"
    )
    with pytest.raises(TwindexSyntaxError):
        parse(source)


def test_whitespace_layout_is_insignificant():
    """Whitespace is not significant: a compact, unindented model still parses."""
    source = "model M: inputs: demand: Index outputs: cost: Index compute: cost = demand * 2.0"
    tree = parse(source)
    assert tree.data == "start"


def test_syntax_error_carries_line_and_column():
    """TwindexSyntaxError exposes line/column so tooling can point at the offending source."""
    with pytest.raises(TwindexSyntaxError) as excinfo:
        parse("model Broken\n")
    assert excinfo.value.line is not None
    assert excinfo.value.column is not None

"""Builds the Twindex Lark parser and turns parse errors into :class:`.errors.TwindexSyntaxError`."""

# SPDX-License-Identifier: Apache-2.0

import functools
from pathlib import Path

import lark

from .errors import TwindexSyntaxError

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")


@functools.cache
def _parser() -> lark.Lark:
    grammar = _GRAMMAR_PATH.read_text()
    return lark.Lark(grammar, parser="lalr")


def parse(source: str) -> lark.Tree:
    """Parse Twindex *source* into a Lark parse tree, or raise :class:`TwindexSyntaxError`."""
    try:
        return _parser().parse(source)
    except lark.exceptions.UnexpectedInput as exc:
        line = getattr(exc, "line", None)
        column = getattr(exc, "column", None)
        raise TwindexSyntaxError(str(exc).splitlines()[0], line=line, column=column) from exc

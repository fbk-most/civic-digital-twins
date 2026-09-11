"""Twindex-specific exceptions."""

# SPDX-License-Identifier: Apache-2.0


class TwindexError(Exception):
    """Base class for all Twindex compiler errors."""


class TwindexSyntaxError(TwindexError):
    """A ``.twx`` source file could not be parsed."""

    def __init__(self, message: str, line: int | None = None, column: int | None = None) -> None:
        self.line = line
        self.column = column
        if line is not None:
            message = f"{message} (line {line}, column {column})"
        super().__init__(message)


class TwindexCompileError(TwindexError):
    """A ``.twx`` source file parsed but could not be compiled to Python.

    Raised for e.g. an identifier that resolves to nothing declared as an
    input, config field, or local name — every identifier referenced in a
    ``compute:`` block must resolve to one of these.
    """

"""Twindex: a declarative model-definition language compiling to `@define`-contract Python.

This package is the ``civic-digital-twins[twindex]`` extra — nothing in
``civic_digital_twins.dt_model`` imports it, so installing core
``civic_digital_twins`` pulls in neither ``lark`` nor ``ruff``.
"""

# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from .codegen import generate
from .errors import TwindexCompileError, TwindexError, TwindexSyntaxError
from .parser import parse
from .transformer import transform

__all__ = [
    "TwindexCompileError",
    "TwindexError",
    "TwindexSyntaxError",
    "compile_file",
    "compile_source",
]


def compile_source(source: str) -> str:
    """Compile Twindex *source* (a ``.twx`` file's contents) into Python source.

    *source* is a sequence of ``axis NAME: ...``, ``shape NAME = <...>`` and
    ``model NAME: ...`` declarations; a later model may reference an earlier one as a submodule
    (see the ``compute:`` grammar), never a later one.
    """
    tree = parse(source)
    decls = transform(tree)
    return generate(decls)


def compile_file(src_path: str | Path, dst_path: str | Path) -> None:
    """Compile the ``.twx`` file at *src_path*, writing generated Python to *dst_path*."""
    src_path, dst_path = Path(src_path), Path(dst_path)
    dst_path.write_text(compile_source(src_path.read_text()))

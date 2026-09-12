"""Tests for the civic_digital_twins.twindex top-level file-based API (compile_file)."""

# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

pytest.importorskip("lark")

from civic_digital_twins.twindex import compile_file, compile_source  # noqa: E402

_FIXTURES = Path(__file__).parent / "fixtures"


def test_compile_file_writes_the_same_output_as_compile_source(tmp_path: Path):
    """compile_file() is just compile_source() plumbed through file I/O — round-trip check."""
    src_path = _FIXTURES / "routing_model.twx"
    dst_path = tmp_path / "routing_model.py"

    compile_file(src_path, dst_path)

    assert dst_path.read_text() == compile_source(src_path.read_text())

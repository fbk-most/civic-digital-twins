"""Importing the package on a deprecated Python version warns."""

# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
import warnings

import pytest

import civic_digital_twins


def test_python_3_12_import_warns(monkeypatch):
    """On Python 3.12, importing the package emits a FutureWarning naming the version to upgrade to."""
    monkeypatch.setattr(sys, "version_info", (3, 12, 0, "final", 0))
    with pytest.warns(FutureWarning, match=r"Python 3\.12 support is deprecated .* Python 3\.13 or later"):
        importlib.reload(civic_digital_twins)


def test_supported_python_import_does_not_warn(monkeypatch):
    """On Python 3.13 or later, importing the package emits no warning."""
    monkeypatch.setattr(sys, "version_info", (3, 13, 0, "final", 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.reload(civic_digital_twins)

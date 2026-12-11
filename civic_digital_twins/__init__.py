"""Civic Digital Twins Modelling Framework."""
# SPDX-License-Identifier: Apache-2.0

import sys
import warnings

if sys.version_info < (3, 13):
    warnings.warn(
        "Python 3.12 support is deprecated and will be removed in a future milestone. "
        "Please upgrade to Python 3.13 or later.",
        FutureWarning,
        stacklevel=2,
    )

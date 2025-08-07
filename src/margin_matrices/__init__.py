"""
Copyright (c) 2025 Max Jerdee. All rights reserved.

margin-matrices: Count and sample integer matrices with given margins
"""

from __future__ import annotations

# first party imports
from margin_matrices.count import log_count
from margin_matrices.estimate import log_estimate
from margin_matrices.sample import sample

from ._version import version as __version__

__all__ = [
    "__version__",
    "log_count",
    "log_estimate",
    "sample",
]
    
from __future__ import annotations

import importlib.metadata

import margin_matrices as m


def test_version():
    assert importlib.metadata.version("margin_matrices") == m.__version__

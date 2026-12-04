"""Bare-wheel import smoke tests. Must not require torch/numpy/datasets."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_import_nra_datasets_without_torch():
    import nra_datasets

    assert nra_datasets.__version__
    assert callable(nra_datasets.load)


def test_nra_datasets_does_not_import_torch():
    import sys as _sys

    mods_before = set(_sys.modules)
    import nra_datasets  # noqa: F401

    newly = set(_sys.modules) - mods_before
    assert "torch" not in newly
    assert "tensorflow" not in newly
    assert "jax" not in newly

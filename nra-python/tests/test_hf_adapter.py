"""
Hugging Face adapter tests for nra_datasets.hf_adapter.

Verifies module import, graceful fallback when 'datasets' is not installed,
and function/class signatures.
"""

import os
import sys
import inspect
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Ensure mock nra module is available
from nra_datasets.pure_python_reader import mock_nra_module

try:
    import nra
except ImportError:
    mock_nra_module()
    import nra


# ──────────────────────────── Tests ───────────────────────────────


class TestAdapterImport:
    """Module must import cleanly without requiring HF datasets at module level."""

    def test_import_hf_adapter_module(self):
        """hf_adapter module must be importable without errors."""
        import nra_datasets.hf_adapter as hf_mod
        assert hasattr(hf_mod, "load_nra_as_hf")
        assert hasattr(hf_mod, "NRAHFAdapter")

    def test_load_nra_as_hf_is_callable(self):
        """load_nra_as_hf must be a callable function."""
        from nra_datasets.hf_adapter import load_nra_as_hf
        assert callable(load_nra_as_hf)

    def test_nrahfadapter_has_to_hf(self):
        """NRAHFAdapter class must expose a to_hf static method."""
        from nra_datasets.hf_adapter import NRAHFAdapter
        assert hasattr(NRAHFAdapter, "to_hf")
        assert callable(NRAHFAdapter.to_hf)


class TestAdapterRequiresDatasets:
    """Calling load_nra_as_hf without 'datasets' installed must raise ImportError."""

    def test_raises_import_error_without_datasets(self, monkeypatch, tmp_path):
        """
        If the 'datasets' package is not installed, load_nra_as_hf must raise
        a clear ImportError with an installation hint.
        """
        from nra_datasets.hf_adapter import load_nra_as_hf
        from nra_datasets.pure_python_reader import PurePythonBetaWriter

        # Create a minimal archive
        archive_path = str(tmp_path / "test_hf.nra")
        writer = PurePythonBetaWriter(archive_path, raw_mode=True)
        writer.write_file("a.bin", b"hello")
        writer.close()

        # Temporarily hide the 'datasets' package
        import importlib
        original = sys.modules.get("datasets")
        sys.modules["datasets"] = None  # Block import

        try:
            with pytest.raises(ImportError, match="datasets"):
                load_nra_as_hf(archive_path)
        finally:
            # Restore
            if original is not None:
                sys.modules["datasets"] = original
            else:
                sys.modules.pop("datasets", None)


class TestAdapterFunctionSignatures:
    """Function signatures must match expected parameters."""

    def test_load_nra_as_hf_signature(self):
        """load_nra_as_hf must accept source, transform, features, streaming, return_tensors."""
        from nra_datasets.hf_adapter import load_nra_as_hf
        sig = inspect.signature(load_nra_as_hf)
        param_names = list(sig.parameters.keys())
        assert "source" in param_names
        assert "transform" in param_names
        assert "features" in param_names
        assert "streaming" in param_names
        assert "return_tensors" in param_names

    def test_load_nra_as_hf_defaults(self):
        """Default values for optional params must be sensible."""
        from nra_datasets.hf_adapter import load_nra_as_hf
        sig = inspect.signature(load_nra_as_hf)
        params = sig.parameters
        assert params["transform"].default is None
        assert params["features"].default is None
        assert params["streaming"].default is False
        assert params["return_tensors"].default is False

    def test_nrahfadapter_to_hf_signature(self):
        """NRAHFAdapter.to_hf must accept dataset, features, streaming."""
        from nra_datasets.hf_adapter import NRAHFAdapter
        sig = inspect.signature(NRAHFAdapter.to_hf)
        param_names = list(sig.parameters.keys())
        assert "dataset" in param_names
        assert "features" in param_names
        assert "streaming" in param_names

"""
HuggingFace and PyTorch Datasets integration for Neural Ready Archive (NRA).

Optional extras (`torch`, `hf`, `numpy`, `jax`, `tf`, `all`) are not imported
at package import time. `import nra_datasets` works on a bare wheel.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

__version__ = "2.7.0"

try:
    import nra  # noqa: F401
except ImportError:
    warnings.warn(
        "\n"
        "NRA Warning: compiled Rust extension 'nra' was not found.\n"
        "Activated slow Pure-Python fallback reader.\n"
        "Install the compiled binary: pip install nra --prefer-binary\n"
        "Or build locally: cd nra-python && pip install -e .\n",
        UserWarning,
        stacklevel=2,
    )
    from .pure_python_reader import mock_nra_module

    mock_nra_module()

_LAZY_ATTRS = {
    "NRAMapDataset": (".pytorch", "NRAMapDataset"),
    "NRACloudDataset": (".pytorch", "NRACloudDataset"),
    "NRAIterableDataset": (".pytorch", "NRAIterableDataset"),
    "NRACurriculumSorter": (".curriculum", "NRACurriculumSorter"),
    "GravitationalLensingSorter": (".lensing", "GravitationalLensingSorter"),
    "sort_manifest_lensing_json": (".lensing", "sort_manifest_lensing_json"),
    "NRADistributedSampler": (".pytorch_ddp", "NRADistributedSampler"),
    "load_nra_as_hf": (".hf_adapter", "load_nra_as_hf"),
    "NRAHFAdapter": (".hf_adapter", "NRAHFAdapter"),
    "AutoDataset": (".jit_converter", "AutoDataset"),
    "NRAJaxDataset": (".tf_jax", "NRAJaxDataset"),
    "NRAJaxIterableDataset": (".tf_jax", "NRAJaxIterableDataset"),
    "NRATfDataset": (".tf_jax", "NRATfDataset"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_ATTRS.keys()))


def start_mcp_server():
    """Start the NRA MCP (Model Context Protocol) Server on stdio."""
    from .mcp_server import main

    main()


def load(archive_path, split="train", streaming=False):
    """
    Load NRA archive as HuggingFace Dataset.

    Usage:
        import nra_datasets
        ds = nra_datasets.load("/path/to/data.nra")
        for item in ds:
            print(item["file_id"], len(item["bytes"]))
    """
    del split
    from .hf_adapter import load_nra_as_hf

    return load_nra_as_hf(
        source=archive_path,
        streaming=streaming,
    )

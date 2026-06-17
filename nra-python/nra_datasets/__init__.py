"""
HuggingFace and PyTorch Datasets integration for Neural Ready Archive (NRA).
"""

__version__ = "2.5.0"

import warnings
import sys

try:
    import nra
except ImportError:
    # Trigger warning about slow Pure-Python fallback
    warnings.warn(
        "\n"
        "⚠️ NRA Warning: Compiled Rust extension 'nra' was not found.\n"
        "Activated slow Pure-Python fallback reader (throughput will be reduced).\n"
        "To unlock peak performance (up to 130,000+ FPS), please install the compiled binary:\n"
        "  pip install nra-datasets --prefer-binary\n"
        "Or build it locally from the source repository:\n"
        "  cd nra-python && pip install -e .\n",
        UserWarning,
        stacklevel=2
    )
    from .pure_python_reader import mock_nra_module
    mock_nra_module()

from .pytorch import NRAMapDataset, NRACloudDataset, NRAIterableDataset
from .curriculum import NRACurriculumSorter
from .lensing import GravitationalLensingSorter, sort_manifest_lensing_json
from .pytorch_ddp import NRADistributedSampler
from .hf_adapter import load_nra_as_hf, NRAHFAdapter
from .jit_converter import AutoDataset


def start_mcp_server():
    """Start the NRA MCP (Model Context Protocol) Server on stdio."""
    from .mcp_server import main
    main()

# Lazy JAX / TensorFlow exports to avoid dependency crashes
def NRAJaxDataset(*args, **kwargs):
    from .tf_jax import NRAJaxDataset as _NRAJaxDataset
    return _NRAJaxDataset(*args, **kwargs)

def NRAJaxIterableDataset(*args, **kwargs):
    from .tf_jax import NRAJaxIterableDataset as _NRAJaxIterableDataset
    return _NRAJaxIterableDataset(*args, **kwargs)

def NRATfDataset(*args, **kwargs):
    from .tf_jax import NRATfDataset as _NRATfDataset
    return _NRATfDataset(*args, **kwargs)

def load(archive_path, split="train", streaming=False):
    """
    Load NRA archive as HuggingFace Dataset.
    
    Usage:
        import nra_datasets
        ds = nra_datasets.load("/path/to/data.nra")
        for item in ds:
            print(item["file_id"], len(item["bytes"]))
    """
    from .hf_adapter import load_nra_as_hf
    
    # HF load_dataset returns an IterableDataset or Dataset directly via load_nra_as_hf
    return load_nra_as_hf(
        source=archive_path,
        streaming=streaming,
    )


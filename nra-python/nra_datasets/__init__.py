"""
HuggingFace and PyTorch Datasets integration for Neural Ready Archive (NRA).
"""

__version__ = "1.6.0"

from .pytorch import NRAMapDataset, NRACloudDataset, NRAIterableDataset
from .curriculum import NRACurriculumSorter
from .lensing import GravitationalLensingSorter, sort_manifest_lensing_json
from .pytorch_ddp import NRADistributedSampler
from .hf_adapter import load_nra_as_hf, NRAHFAdapter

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
    import datasets
    import os
    
    script_path = os.path.join(os.path.dirname(__file__), "nra_loader.py")
    
    return datasets.load_dataset(
        script_path,
        data_files=archive_path,
        split=split,
        streaming=streaming,
    )


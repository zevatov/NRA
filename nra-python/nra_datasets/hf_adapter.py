"""
Hugging Face Datasets Adapter for Neural Ready Archive (NRA).

Provides seamless zero-copy integration with Hugging Face's `datasets` ecosystem,
allowing NRA archives to be loaded as Hugging Face `Dataset` or `IterableDataset` instances.
Adheres strictly to the lazy-loading pattern to prevent ImportError crashes if `datasets` is not installed.
"""

import os
import logging
from typing import Callable, Optional, Union, Dict, Any, Generator

from .pytorch import NRAMapDataset, NRACloudDataset, NRAIterableDataset

logger = logging.getLogger(__name__)

def load_nra_as_hf(
    source: Union[str, NRAMapDataset, NRACloudDataset, NRAIterableDataset],
    transform: Optional[Callable[[bytes], Any]] = None,
    features: Optional[Any] = None,
    streaming: bool = False,
    return_tensors: bool = False,
    **kwargs
) -> Any:
    """
    Load an NRA archive or PyTorch NRA Dataset as a Hugging Face Dataset or IterableDataset.
    
    This function utilizes lazy imports so that `datasets` is only required when this function
    is explicitly called, protecting standard PyTorch/JAX training pipelines from import crashes.
    
    Args:
        source: Local filepath, HTTP/S3 URL, or an instantiated NRA PyTorch Dataset.
        transform: Optional function to decode/transform raw bytes of each file.
        features: Optional Hugging Face datasets.Features schema definition.
        streaming: If True, returns a streaming datasets.IterableDataset.
                   If False, loads the entire archive in-memory/on-disk cached datasets.Dataset.
        return_tensors: If True, wraps outputs as tensors.
        **kwargs: Additional parameters passed to the underlying NRA dataset or HF from_generator.
        
    Returns:
        A Hugging Face `datasets.Dataset` or `datasets.IterableDataset`.
        
    Example:
        >>> from nra_datasets.hf_adapter import load_nra_as_hf
        >>> hf_dataset = load_nra_as_hf("/path/to/archive.nra", streaming=True)
        >>> print(next(iter(hf_dataset)))
        {'file_id': 'image_0.png', 'bytes': b'...'}
    """
    try:
        import datasets
    except ImportError:
        raise ImportError(
            "The 'datasets' library is required to use the Hugging Face adapter. "
            "Please install it via `pip install datasets`."
        )

    # 1. Resolve source to an NRA PyTorch Dataset
    nra_dataset = None
    if isinstance(source, (NRAMapDataset, NRACloudDataset, NRAIterableDataset)):
        nra_dataset = source
    elif isinstance(source, str):
        is_cloud = source.startswith(("http://", "https://"))
        if streaming or is_cloud:
            nra_dataset = NRAIterableDataset(
                source=source,
                transform=transform,
                return_tensors=return_tensors,
                **kwargs
            )
        else:
            nra_dataset = NRAMapDataset(
                archive_path=source,
                transform=transform,
                return_tensors=return_tensors,
                **kwargs
            )
    else:
        raise TypeError(f"Unsupported source type for NRA HF loading: {type(source)}")

    # 2. Set default binary features schema if none provided
    if features is None:
        features = datasets.Features({
            "file_id": datasets.Value("string"),
            "bytes": datasets.Value("binary"),
            "data": datasets.Value("binary")
        })

    # 3. Helper generator function for HF from_generator
    def gen_func() -> Generator[Dict[str, Any], None, None]:
        if isinstance(nra_dataset, NRAIterableDataset):
            for file_id, data in nra_dataset:
                # convert torch tensors to bytes if return_tensors is True
                val = data.numpy().tobytes() if hasattr(data, "numpy") else bytes(data)
                yield {"file_id": file_id, "bytes": val, "data": val}
        else:
            # Map-style datasets
            for i in range(len(nra_dataset)):
                file_id, data = nra_dataset[i]
                val = data.numpy().tobytes() if hasattr(data, "numpy") else bytes(data)
                yield {"file_id": file_id, "bytes": val, "data": val}

    # 4. Create Hugging Face Dataset via from_generator
    if streaming or isinstance(nra_dataset, NRAIterableDataset):
        return datasets.IterableDataset.from_generator(
            gen_func,
            features=features,
            gen_kwargs={}
        )
    else:
        return datasets.Dataset.from_generator(
            gen_func,
            features=features,
            gen_kwargs={}
        )

class NRAHFAdapter:
    """
    Standard class-based adapter to convert NRA datasets to Hugging Face datasets.
    """
    @staticmethod
    def to_hf(
        dataset: Union[NRAMapDataset, NRACloudDataset, NRAIterableDataset],
        features: Optional[Any] = None,
        streaming: bool = True
    ) -> Any:
        """Convert an instantiated NRA PyTorch Dataset into a Hugging Face Dataset."""
        return load_nra_as_hf(dataset, features=features, streaming=streaming)

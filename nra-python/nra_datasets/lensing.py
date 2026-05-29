"""
Gravitational Lensing Layout (Idea #16) - Manifold Alignment & Hilbert Curve Sorting.

Projects high-dimensional semantic embeddings to a 2D space using low-overhead PCA,
maps them to a 1D space using a space-filling Hilbert Curve, and returns a sorted
order of files to guarantee physical storage locality for semantically similar data.
"""

import json
import logging
import numpy as np
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

def hilbert_xy2d(n: int, x: int, y: int) -> int:
    """
    Convert 2D coordinates (x, y) on a grid of size n x n to a 1D Hilbert index.
    
    Args:
        n: Grid size (must be a power of 2).
        x: X-coordinate (0 <= x < n).
        y: Y-coordinate (0 <= y < n).
    """
    d = 0
    s = n // 2
    
    def rot(n_val: int, x_val: int, y_val: int, rx: int, ry: int) -> Tuple[int, int]:
        if ry == 0:
            if rx == 1:
                x_val = n_val - 1 - x_val
                y_val = n_val - 1 - y_val
            return y_val, x_val
        return x_val, y_val

    while s > 0:
        rx = int((x & s) > 0)
        ry = int((y & s) > 0)
        d += s * s * ((3 * rx) ^ ry)
        x, y = rot(s, x, y, rx, ry)
        s //= 2
    return d

class GravitationalLensingSorter:
    """
    Implements Hilbert curve sorting of multi-dimensional embeddings to preserve
    semantic spatial proximity in a 1D serialized sequence on disk.
    """
    
    @staticmethod
    def fast_pca(embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
        """
        High-performance, low-overhead PCA implementation using NumPy.
        Uses dual matrix trick (Gram matrix SVD) when N < D for extreme speed.
        """
        n_samples, n_features = embeddings.shape
        if n_samples < 2:
            return np.zeros((n_samples, n_components))
            
        # 1. Center the data
        mean = np.mean(embeddings, axis=0)
        centered = embeddings - mean
        
        # 2. Compute components based on matrix dimension relationship
        if n_samples < n_features:
            # Dual PCA (Gram matrix trick) - shape: N x N
            gram = np.dot(centered, centered.T)
            eigvals, eigvecs = np.linalg.eigh(gram)
            
            # Sort eigenvalues and eigenvectors in descending order
            idx = np.argsort(eigvals)[::-1]
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]
            
            # Take top components and scale them to preserve variance scaling
            coords = eigvecs[:, :n_components]
            for i in range(min(n_components, len(eigvals))):
                if eigvals[i] > 1e-9:
                    coords[:, i] *= np.sqrt(max(0.0, eigvals[i]))
            return coords
        else:
            # Standard Covariance PCA - shape: D x D
            cov = np.dot(centered.T, centered) / (n_samples - 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            
            # Sort descending
            idx = np.argsort(eigvals)[::-1]
            eigvecs = eigvecs[:, idx]
            
            # Project onto top eigenvectors
            top_vecs = eigvecs[:, :n_components]
            return np.dot(centered, top_vecs)

    @classmethod
    def sort_by_lensing(cls, file_ids: List[str], embeddings_dict: Dict[str, List[float]], order: int = 16) -> List[str]:
        """
        Sort file IDs using Gravitational Lensing Hilbert layout.
        
        Args:
            file_ids: List of files to sort.
            embeddings_dict: Dict mapping file_id to embedding vector.
            order: Order of the Hilbert curve (grid size will be 2^order).
        """
        # Filter files that actually have embeddings
        valid_files = [fid for fid in file_ids if fid in embeddings_dict]
        missing_files = [fid for fid in file_ids if fid not in embeddings_dict]
        
        if not valid_files:
            logger.warning("No files with embeddings found. Returning original order.")
            return file_ids
            
        # Convert embeddings dict to a compact NumPy array
        vectors = np.array([embeddings_dict[fid] for fid in valid_files], dtype=np.float32)
        
        # 1. Project to 2D
        coords_2d = cls.fast_pca(vectors, n_components=2)
        
        # 2. Normalize coordinates to fit the grid [0, grid_size - 1]^2
        grid_size = 1 << order
        min_vals = np.min(coords_2d, axis=0)
        max_vals = np.max(coords_2d, axis=0)
        
        ranges = max_vals - min_vals
        # Avoid division by zero
        ranges[ranges < 1e-9] = 1.0
        
        # Scale to 0..grid_size-1
        scaled_coords = (coords_2d - min_vals) / ranges * (grid_size - 1)
        grid_coords = np.clip(scaled_coords, 0, grid_size - 1).astype(np.int32)
        
        # 3. Compute Hilbert index for each point
        hilbert_indices = []
        for i, fid in enumerate(valid_files):
            x, y = grid_coords[i, 0], grid_coords[i, 1]
            h_idx = hilbert_xy2d(grid_size, x, y)
            hilbert_indices.append((fid, h_idx))
            
        # Sort valid files by Hilbert curve index
        hilbert_indices.sort(key=lambda item: item[1])
        sorted_valid = [item[0] for item in hilbert_indices]
        
        # Recombine sorted valid files with missing files (appended at the end)
        return sorted_valid + missing_files

def sort_manifest_lensing_json(file_ids: List[str], embeddings_json_path: str) -> List[str]:
    """
    Helper function to load embeddings from a JSON file and return sorted file_ids.
    embeddings_json_path must point to a JSON file containing { "file_id": [vector_values] }.
    """
    try:
        with open(embeddings_json_path, "r") as f:
            embeddings_dict = json.load(f)
        return GravitationalLensingSorter.sort_by_lensing(file_ids, embeddings_dict)
    except Exception as e:
        logger.error(f"Failed to load or sort embeddings via lensing: {e}. Falling back to original order.")
        return file_ids

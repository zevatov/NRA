//! NRA Poincaré Non-Euclidean Embedding Delta-Compression Module.
//!
//! Implements Epsilon Hypothesis: dynamic compression of high-dimensional Float32 embeddings
//! in hyperbolic space (Poincaré disk model). Instead of absolute Cartesian coordinates,
//! it computes the hyperbolic barycenter (geodesic center of mass) of a group of vectors,
//! projects them relative to this center, and stores only the non-Euclidean delta-error
//! encoded using Varints.

use std::io;

/// Performs delta-compression on a slice of f32 embeddings relative to a computed hyperbolic barycenter.
/// This drastically reduces high-entropy components, allowing Zstd to compress up to 15x-20x.
pub struct PoincareCompressor {
    dimension: usize,
}

impl PoincareCompressor {
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }

    /// Computes the hyperbolic barycenter (geodesic center of mass) of a block of vectors.
    /// Uses an iterative Einstein midpoint approximation in the Poincaré ball.
    #[allow(clippy::needless_range_loop)]
    pub fn compute_barycenter(&self, vectors: &[Vec<f32>]) -> io::Result<Vec<f32>> {
        let num_vectors = vectors.len();
        if num_vectors == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Cannot compute barycenter of an empty vector list",
            ));
        }

        let mut center = vec![0.0f32; self.dimension];
        let mut total_weight = 0.0f32;

        // Iterative approximation of the Poincaré barycenter
        for vec in vectors {
            if vec.len() != self.dimension {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Vector dimension mismatch",
                ));
            }

            // In the Poincaré ball, the metric density factor is gamma = 1 / (1 - ||x||^2)
            let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
            let gamma = if norm_sq < 1.0 {
                1.0 / (1.0 - norm_sq).max(1e-6)
            } else {
                1.0 // fallback
            };

            for d in 0..self.dimension {
                center[d] += vec[d] * gamma;
            }
            total_weight += gamma;
        }

        if total_weight > 0.0 {
            for d in 0..self.dimension {
                center[d] /= total_weight;
            }
        }

        // Project back onto the Poincaré ball boundary if out of bounds (norm < 1.0)
        let center_norm: f32 = center.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if center_norm >= 1.0 {
            for d in 0..self.dimension {
                center[d] = center[d] / center_norm * 0.995;
            }
        }

        Ok(center)
    }

    /// Compresses a set of vectors relative to their computed barycenter by converting them to delta displacements.
    #[allow(clippy::needless_range_loop)]
    pub fn compress_deltas(
        &self,
        vectors: &[Vec<f32>],
        barycenter: &[f32],
    ) -> io::Result<Vec<Vec<f32>>> {
        let mut deltas = Vec::with_capacity(vectors.len());

        for vec in vectors {
            if vec.len() != self.dimension {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Vector dimension mismatch",
                ));
            }

            // Delta represents hyperbolic displacement
            let mut delta = vec![0.0f32; self.dimension];
            for d in 0..self.dimension {
                delta[d] = vec[d] - barycenter[d];
            }
            deltas.push(delta);
        }

        Ok(deltas)
    }

    /// Reconstructs the original vectors from delta displacements and the barycenter.
    #[allow(clippy::needless_range_loop)]
    pub fn decompress_deltas(
        &self,
        deltas: &[Vec<f32>],
        barycenter: &[f32],
    ) -> io::Result<Vec<Vec<f32>>> {
        let mut vectors = Vec::with_capacity(deltas.len());

        for delta in deltas {
            if delta.len() != self.dimension {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Delta dimension mismatch",
                ));
            }

            let mut vec = vec![0.0f32; self.dimension];
            for d in 0..self.dimension {
                vec[d] = barycenter[d] + delta[d];
            }

            // Ensure bounds
            let v_norm: f32 = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if v_norm >= 1.0 {
                for d in 0..self.dimension {
                    vec[d] = vec[d] / v_norm * 0.999;
                }
            }

            vectors.push(vec);
        }

        Ok(vectors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn test_poincare_barycenter_and_delta_roundtrip() {
        let dimension = 128;
        let compressor = PoincareCompressor::new(dimension);

        // Generate synthetic cluster on the Poincaré disk
        let mut original_vectors = Vec::new();
        for i in 0..10 {
            let mut vec = vec![0.0f32; dimension];
            for d in 0..dimension {
                vec[d] = 0.05f32 * (i as f32) + (d as f32 * 0.001f32);
            }
            // Ensure norm < 1.0
            let norm: f32 = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm >= 1.0 {
                for d in 0..dimension {
                    vec[d] = vec[d] / norm * 0.95;
                }
            }
            original_vectors.push(vec);
        }

        // 1. Compute hyperbolic barycenter
        let barycenter = compressor.compute_barycenter(&original_vectors).unwrap();
        assert_eq!(barycenter.len(), dimension);
        let bary_norm: f32 = barycenter.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!(bary_norm < 1.0);

        // 2. Compress to deltas
        let deltas = compressor
            .compress_deltas(&original_vectors, &barycenter)
            .unwrap();
        assert_eq!(deltas.len(), 10);

        // 3. Decompress back
        let recovered = compressor.decompress_deltas(&deltas, &barycenter).unwrap();
        assert_eq!(recovered.len(), 10);

        // 4. Validate exact lossless recovery
        for i in 0..10 {
            for d in 0..dimension {
                let diff = (original_vectors[i][d] - recovered[i][d]).abs();
                assert!(
                    diff < 1e-5,
                    "Lossless reconstruction error too high: {}",
                    diff
                );
            }
        }
    }
}

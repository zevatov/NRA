//! Gravitational Lensing Layout (Idea #16) - Manifold Alignment & Hilbert Curve Sorting.
//!
//! Projects high-dimensional semantic embeddings to a 2D space using low-overhead PCA,
//! maps them to a 1D space using a space-filling Hilbert Curve, and returns a sorted
//! order of files to guarantee physical storage locality for semantically similar data.

use std::collections::HashMap;

/// Convert 2D coordinates (x, y) on a grid of size n x n to a 1D Hilbert index.
///
/// Args:
///     n: Grid size (must be a power of 2).
///     x: X-coordinate (0 <= x < n).
///     y: Y-coordinate (0 <= y < n).
pub fn hilbert_xy2d(n: u32, x: u32, y: u32) -> u64 {
    let mut d = 0u64;
    let mut s = (n / 2) as i32;
    let mut x = x as i32;
    let mut y = y as i32;

    while s > 0 {
        let rx = ((x & s) > 0) as i32;
        let ry = ((y & s) > 0) as i32;
        d += (s as u64) * (s as u64) * (((3 * rx) ^ ry) as u64);

        // inline rot:
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            // Swap x and y
            std::mem::swap(&mut x, &mut y);
        }

        s /= 2;
    }
    d
}

/// High-performance, low-overhead PCA implementation.
/// Projects N x D embeddings to N x 2 coordinates using SVD Power Iteration.
/// Scales eigenvalues/eigenvectors to preserve semantic variance.
#[allow(clippy::needless_range_loop)]
pub fn fast_pca_2d(data: &[Vec<f32>]) -> Vec<(f32, f32)> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    let d = data[0].len();
    if d == 0 {
        return vec![(0.0, 0.0); n];
    }

    // 1. Center the data
    let mut mean = vec![0.0f32; d];
    for row in data {
        for j in 0..d {
            mean[j] += row[j];
        }
    }
    for j in 0..d {
        mean[j] /= n as f32;
    }

    let mut centered = vec![vec![0.0f32; d]; n];
    for i in 0..n {
        for j in 0..d {
            centered[i][j] = data[i][j] - mean[j];
        }
    }

    // 2. Compute top 2 components of covariance matrix or Gram matrix (whichever is smaller)

    if n < d {
        // Gram matrix G (N x N)
        let mut g = vec![vec![0.0f32; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0f32;
                for k in 0..d {
                    sum += centered[i][k] * centered[j][k];
                }
                g[i][j] = sum;
            }
        }

        // Power iteration for 1st eigenvector of G
        let mut v1 = vec![1.0f32; n];
        for _ in 0..100 {
            let mut next = vec![0.0f32; n];
            for i in 0..n {
                for j in 0..n {
                    next[i] += g[i][j] * v1[j];
                }
            }
            let norm = next.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm < 1e-9 {
                break;
            }
            for i in 0..n {
                v1[i] = next[i] / norm;
            }
        }

        // Lambda 1
        let mut g_v1 = vec![0.0f32; n];
        for i in 0..n {
            for j in 0..n {
                g_v1[i] += g[i][j] * v1[j];
            }
        }
        let lambda1 = v1
            .iter()
            .zip(g_v1.iter())
            .map(|(&x, &y)| x * y)
            .sum::<f32>();

        // Deflate G: G2 = G - lambda1 * v1 * v1^T
        let mut g2 = vec![vec![0.0f32; n]; n];
        for i in 0..n {
            for j in 0..n {
                g2[i][j] = g[i][j] - lambda1 * v1[i] * v1[j];
            }
        }

        // Power iteration for 2nd eigenvector of G
        let mut v2 = vec![1.0f32; n];
        for _ in 0..100 {
            let mut next = vec![0.0f32; n];
            for i in 0..n {
                for j in 0..n {
                    next[i] += g2[i][j] * v2[j];
                }
            }
            let norm = next.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm < 1e-9 {
                break;
            }
            for i in 0..n {
                v2[i] = next[i] / norm;
            }
        }

        let s1 = lambda1.max(0.0).sqrt();
        let mut g2_v2 = vec![0.0f32; n];
        for i in 0..n {
            for j in 0..n {
                g2_v2[i] += g2[i][j] * v2[j];
            }
        }
        let lambda2 = v2
            .iter()
            .zip(g2_v2.iter())
            .map(|(&x, &y)| x * y)
            .sum::<f32>();
        let s2 = lambda2.max(0.0).sqrt();

        let mut coords = vec![(0.0f32, 0.0f32); n];
        for i in 0..n {
            coords[i] = (v1[i] * s1, v2[i] * s2);
        }
        coords
    } else {
        // Covariance matrix C (D x D)
        let mut c = vec![vec![0.0f32; d]; d];
        let divisor = if n > 1 { n as f32 - 1.0 } else { 1.0 };
        for i in 0..d {
            for j in 0..d {
                let mut sum = 0.0f32;
                for k in 0..n {
                    sum += centered[k][i] * centered[k][j];
                }
                c[i][j] = sum / divisor;
            }
        }

        // Power iteration for 1st eigenvector of C
        let mut v1 = vec![1.0f32; d];
        for _ in 0..100 {
            let mut next = vec![0.0f32; d];
            for i in 0..d {
                for j in 0..d {
                    next[i] += c[i][j] * v1[j];
                }
            }
            let norm = next.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm < 1e-9 {
                break;
            }
            for i in 0..d {
                v1[i] = next[i] / norm;
            }
        }

        // Lambda 1
        let mut c_v1 = vec![0.0f32; d];
        for i in 0..d {
            for j in 0..d {
                c_v1[i] += c[i][j] * v1[j];
            }
        }
        let lambda1 = v1
            .iter()
            .zip(c_v1.iter())
            .map(|(&x, &y)| x * y)
            .sum::<f32>();

        // Deflate C
        let mut c2 = vec![vec![0.0f32; d]; d];
        for i in 0..d {
            for j in 0..d {
                c2[i][j] = c[i][j] - lambda1 * v1[i] * v1[j];
            }
        }

        // Power iteration for 2nd eigenvector of C
        let mut v2 = vec![1.0f32; d];
        for _ in 0..100 {
            let mut next = vec![0.0f32; d];
            for i in 0..d {
                for j in 0..d {
                    next[i] += c2[i][j] * v2[j];
                }
            }
            let norm = next.iter().map(|&x| x * x).sum::<f32>().sqrt();
            if norm < 1e-9 {
                break;
            }
            for i in 0..d {
                v2[i] = next[i] / norm;
            }
        }

        // Project centered onto v1 and v2
        let mut coords = vec![(0.0f32, 0.0f32); n];
        for i in 0..n {
            let mut c1 = 0.0f32;
            let mut c2_val = 0.0f32;
            for j in 0..d {
                c1 += centered[i][j] * v1[j];
                c2_val += centered[i][j] * v2[j];
            }
            coords[i] = (c1, c2_val);
        }
        coords
    }
}

/// Sort file IDs using Gravitational Lensing Hilbert layout.
///
/// Returns a new ordered vector of file IDs where semantically close items
/// are stored contiguous. Files without embeddings are preserved at the end.
pub fn sort_by_lensing(
    file_ids: &[String],
    embeddings_dict: &HashMap<String, Vec<f32>>,
    order: u32,
) -> Vec<String> {
    let mut valid_files = Vec::new();
    let mut missing_files = Vec::new();

    for fid in file_ids {
        if embeddings_dict.contains_key(fid) {
            valid_files.push(fid.clone());
        } else {
            missing_files.push(fid.clone());
        }
    }

    if valid_files.is_empty() {
        return file_ids.to_vec();
    }

    // Convert map to vectors
    let vectors: Vec<Vec<f32>> = valid_files
        .iter()
        .map(|fid| embeddings_dict.get(fid).unwrap().clone())
        .collect();

    // 1. Perform 2D PCA projection
    let coords_2d = fast_pca_2d(&vectors);

    // 2. Compute min/max coordinates
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for &(x, y) in &coords_2d {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }

    let range_x = if (max_x - min_x).abs() < 1e-9 {
        1.0f32
    } else {
        max_x - min_x
    };
    let range_y = if (max_y - min_y).abs() < 1e-9 {
        1.0f32
    } else {
        max_y - min_y
    };

    // 3. Grid mapping and Hilbert index calculations
    let grid_size = 1u32 << order;
    let max_grid = (grid_size - 1) as f32;

    let mut hilbert_indices = Vec::new();
    for (i, fid) in valid_files.into_iter().enumerate() {
        let (raw_x, raw_y) = coords_2d[i];

        let norm_x = ((raw_x - min_x) / range_x).clamp(0.0, 1.0);
        let norm_y = ((raw_y - min_y) / range_y).clamp(0.0, 1.0);

        let grid_x = (norm_x * max_grid).round() as u32;
        let grid_y = (norm_y * max_grid).round() as u32;

        let h_idx = hilbert_xy2d(grid_size, grid_x, grid_y);
        hilbert_indices.push((fid, h_idx));
    }

    // Sort by Hilbert index ascending
    hilbert_indices.sort_by_key(|&(_, h_idx)| h_idx);

    let mut sorted_file_ids: Vec<String> =
        hilbert_indices.into_iter().map(|(fid, _)| fid).collect();
    sorted_file_ids.extend(missing_files);

    sorted_file_ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hilbert_xy2d() {
        assert_eq!(hilbert_xy2d(4, 0, 0), 0);
        assert_eq!(hilbert_xy2d(4, 1, 0), 1);
        assert_eq!(hilbert_xy2d(4, 1, 1), 2);
        assert_eq!(hilbert_xy2d(4, 0, 1), 3);
    }

    #[test]
    fn test_fast_pca_2d() {
        let points = vec![
            vec![1.0, 2.0, 3.0],
            vec![2.0, 3.0, 4.0],
            vec![5.0, 6.0, 7.0],
            vec![6.0, 7.0, 8.0],
        ];
        let coords = fast_pca_2d(&points);
        assert_eq!(coords.len(), 4);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn test_sort_by_lensing() {
        let file_ids: Vec<String> = (0..10).map(|i| format!("file_{}.bin", i)).collect();
        let mut embeddings = HashMap::new();
        // Clustered around 10.0
        for i in 0..5 {
            embeddings.insert(file_ids[i].clone(), vec![10.0, 10.0, 10.0]);
        }
        // Clustered around -10.0
        for i in 5..10 {
            embeddings.insert(file_ids[i].clone(), vec![-10.0, -10.0, -10.0]);
        }

        let sorted = sort_by_lensing(&file_ids, &embeddings, 8);
        assert_eq!(sorted.len(), 10);

        // Either first 5 are clustered around 10.0 and last 5 around -10.0, or vice versa.
        // Let's verify they are contiguous.
        let first_cluster_member = &sorted[0];
        let is_cluster_1 = file_ids[0..5].contains(first_cluster_member);
        if is_cluster_1 {
            for item in &sorted[0..5] {
                assert!(file_ids[0..5].contains(item));
            }
            for item in &sorted[5..10] {
                assert!(file_ids[5..10].contains(item));
            }
        } else {
            for item in &sorted[0..5] {
                assert!(file_ids[5..10].contains(item));
            }
            for item in &sorted[5..10] {
                assert!(file_ids[0..5].contains(item));
            }
        }
    }
}

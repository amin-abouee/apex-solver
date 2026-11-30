//! Rayon-parallel brute-force nearest-neighbour search.
//!
//! `O(|query| · |reference|)`, computed as independent per-query searches —
//! the same "independent per-point work → rayon" shape as
//! the tracker's per-point tracking loop. No spatial index
//! (KD-tree): correct and simple for the point-cloud sizes this crate targets
//! (up to a few thousand points); for much larger clouds, downsample first.

use nalgebra::Vector3;
use rayon::prelude::*;

/// For each point in `query`, the `(index, squared distance)` of its nearest
/// neighbour in `reference`.
///
/// Returns `(0, f64::MAX)` for a query point when `reference` is empty —
/// callers are expected to have already validated `reference` is non-empty.
pub fn nearest_neighbors(query: &[Vector3<f64>], reference: &[Vector3<f64>]) -> Vec<(usize, f64)> {
    query
        .par_iter()
        .map(|q| {
            reference
                .iter()
                .enumerate()
                .map(|(i, r)| (i, (q - r).norm_squared()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((0, f64::MAX))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_exact_nearest_neighbor() {
        let reference = vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(10.0, 0.0, 0.0),
            Vector3::new(0.0, 10.0, 0.0),
        ];
        let query = vec![
            Vector3::new(0.1, 0.1, 0.0),
            Vector3::new(9.5, 0.2, 0.0),
            Vector3::new(0.2, 9.8, 0.0),
        ];
        let result = nearest_neighbors(&query, &reference);
        assert_eq!(result[0].0, 0);
        assert_eq!(result[1].0, 1);
        assert_eq!(result[2].0, 2);
    }

    #[test]
    fn is_deterministic_across_runs() {
        let reference: Vec<Vector3<f64>> = (0..200)
            .map(|i| Vector3::new(f64::from(i), (f64::from(i) * 0.7).sin(), 0.0))
            .collect();
        let query: Vec<Vector3<f64>> = (0..500)
            .map(|i| Vector3::new(f64::from(i) * 0.3, (f64::from(i) * 1.1).cos(), 0.0))
            .collect();
        let a = nearest_neighbors(&query, &reference);
        let b = nearest_neighbors(&query, &reference);
        assert_eq!(a, b);
    }
}

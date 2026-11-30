//! Point-cloud ingestion: centroid downsampling and map integration.
//!
//! [`downsample_points`] is the classic voxel-grid filter (PCL semantics):
//! one output point per occupied voxel, the centroid of the points that
//! fell into it. `VoxelMap<PointAccumulator>::integrate_points` adds points
//! to a persistent map instead of returning a fresh cloud — the
//! build-a-map counterpart of the one-shot filter.

use nalgebra::Vector3;
use rayon::prelude::*;

use super::chunked::VoxelMap;
use super::{PointAccumulator, voxel_index};
use crate::lidar::error::{LidarError, LidarResult};

/// A voxel size that is finite and positive.
pub(super) fn validate_voxel_size(voxel_size: f64) -> LidarResult<()> {
    if voxel_size.is_finite() && voxel_size > 0.0 {
        Ok(())
    } else {
        tracing::error!(voxel_size, "invalid voxel size");
        Err(LidarError::InvalidVoxelSize { voxel_size })
    }
}

/// Centroid-downsample `points` onto a `voxel_size` grid: one output point
/// per occupied voxel, at the mean of the points that fell inside.
///
/// Built on the flat backend: downsampling is build-dominated (one pass of
/// inserts + one iteration + a sort), and the flat hash wins that profile
/// on both bench scenes. Deterministic: the output is sorted by voxel key
/// (x, then y, then z), so identical input yields bit-identical output.
/// Points with non-finite coordinates land in saturating buckets (see
/// [`voxel_index`]) — filter them upstream if
/// that is not wanted.
///
/// # Errors
/// [`LidarError::InvalidVoxelSize`] unless `voxel_size` is finite and > 0.
pub fn downsample_points(
    points: &[Vector3<f64>],
    voxel_size: f64,
) -> Result<Vec<Vector3<f64>>, LidarError> {
    validate_voxel_size(voxel_size)?;
    // One sort of (voxel, input index): each voxel's points summed in input
    // order, the voxels in key order — no hashing.
    let mut keyed: Vec<(super::VoxelKey, usize)> = points
        .iter()
        .enumerate()
        .map(|(index, point)| (voxel_index(*point, voxel_size), index))
        .collect();
    keyed.sort_unstable();
    let mut centroids = Vec::new();
    for run in keyed.chunk_by(|a, b| a.0 == b.0) {
        let mut acc = PointAccumulator::new();
        for &(_, index) in run {
            acc.add_point(points[index]);
        }
        centroids.push(acc.mean());
    }
    Ok(centroids)
}

impl VoxelMap<PointAccumulator> {
    /// Add every point to the map, accumulating per-voxel centroids.
    ///
    /// Sequential and bitwise-deterministic (points are visited in input
    /// order; each accumulator's sum is built in that order).
    ///
    /// # Errors
    /// [`LidarError::InvalidVoxelSize`] unless `voxel_size` is finite and > 0.
    pub fn integrate_points(
        &mut self,
        points: &[Vector3<f64>],
        voxel_size: f64,
    ) -> Result<(), LidarError> {
        validate_voxel_size(voxel_size)?;
        for point in points {
            self.update_or_insert(
                voxel_index(*point, voxel_size),
                || {
                    let mut acc = PointAccumulator::new();
                    acc.add_point(*point);
                    acc
                },
                |acc| acc.add_point(*point),
            );
        }
        Ok(())
    }

    /// Parallel counterpart of [`integrate_points`](Self::integrate_points):
    /// points are sharded into per-thread maps (rayon `par_chunks.map`),
    /// merged once into `self`.
    ///
    /// The merged map holds the same voxels with the same *point sets* as
    /// the sequential path, but each centroid's floating-point summation
    /// order follows the shard schedule — results match the sequential
    /// accumulate to within f64 rounding of the reordered sum, not bitwise.
    /// Use the sequential path where bitwise reproducibility matters.
    ///
    /// # Errors
    /// [`LidarError::InvalidVoxelSize`] unless `voxel_size` is finite and > 0.
    pub fn integrate_points_parallel(
        &mut self,
        points: &[Vector3<f64>],
        voxel_size: f64,
    ) -> Result<(), LidarError> {
        validate_voxel_size(voxel_size)?;
        const SHARD_POINTS: usize = 8192;
        // Shards are built in parallel and merged once, *not* pairwise
        // reduced: a reduce tree copies every entry O(log(shards)) times,
        // which on the 1M-point bench cost more than it saved. Random-point
        // shards are nearly disjoint, so the final merge is linear in the
        // total voxel count.
        let shards: Vec<VoxelMap<PointAccumulator>> = points
            .par_chunks(SHARD_POINTS)
            .map(|chunk| {
                let mut shard = VoxelMap::<PointAccumulator>::new();
                for point in chunk {
                    shard.update_or_insert(
                        voxel_index(*point, voxel_size),
                        || {
                            let mut acc = PointAccumulator::new();
                            acc.add_point(*point);
                            acc
                        },
                        |acc| acc.add_point(*point),
                    );
                }
                shard
            })
            .collect();
        for shard in shards {
            self.merge_from(shard);
        }
        Ok(())
    }
}

impl std::ops::AddAssign for PointAccumulator {
    fn add_assign(&mut self, rhs: Self) {
        self.sum += rhs.sum;
        self.count += rhs.count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lidar::voxel::VoxelHash;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn downsample_one_point_per_voxel_at_the_centroid() -> TestResult {
        let size = 0.1_f64;
        // Three clusters in three distinct voxels; two points share a voxel.
        let points = vec![
            Vector3::new(0.01, 0.01, 0.01),
            Vector3::new(0.02, 0.09, 0.02), // same voxel as the first
            Vector3::new(-0.31, 0.0, 0.0),  // voxel (-4, 0, 0)
            Vector3::new(5.0, 5.0, 5.0),
        ];
        let out = downsample_points(&points, size)?;
        assert_eq!(out.len(), 3, "4 points → 3 occupied voxels");
        // Key-sorted order: (-4,0,0) < (0,0,0) < (50,50,50). The first
        // voxel holds exactly one point, so its centroid is that point.
        let first = out[0];
        assert!((first - Vector3::new(-0.31, 0.0, 0.0)).norm() < 1e-12);
        // The shared voxel's centroid is the mean of its two points.
        let shared = out[1];
        let expected_mean = (Vector3::new(0.01, 0.01, 0.01) + Vector3::new(0.02, 0.09, 0.02)) / 2.0;
        assert!((shared - expected_mean).norm() < 1e-12);
        Ok(())
    }

    #[test]
    fn downsample_is_deterministic_and_key_sorted() -> TestResult {
        let mut state = 0x0DDB_11A5_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let points: Vec<Vector3<f64>> = (0..2000)
            .map(|_| {
                Vector3::new(
                    (next() % 10_000) as f64 / 100.0 - 50.0,
                    (next() % 10_000) as f64 / 100.0 - 50.0,
                    (next() % 10_000) as f64 / 100.0 - 50.0,
                )
            })
            .collect();
        let a = downsample_points(&points, 0.25)?;
        let b = downsample_points(&points, 0.25)?;
        assert_eq!(a, b, "identical input, bit-identical output");
        // Sorted by key: re-deriving the keys from consecutive outputs must
        // be non-decreasing.
        let keys: Vec<_> = a.iter().map(|p| voxel_index(*p, 0.25)).collect();
        for w in keys.windows(2) {
            assert!(
                w[0] <= w[1],
                "keys must be non-decreasing: {:?} {:?}",
                w[0],
                w[1]
            );
        }
        Ok(())
    }

    #[test]
    fn downsample_rejects_invalid_voxel_sizes() -> TestResult {
        let points = vec![Vector3::zeros()];
        assert!(matches!(
            downsample_points(&points, 0.0),
            Err(LidarError::InvalidVoxelSize { .. })
        ));
        assert!(matches!(
            downsample_points(&points, -1.0),
            Err(LidarError::InvalidVoxelSize { .. })
        ));
        assert!(matches!(
            downsample_points(&points, f64::NAN),
            Err(LidarError::InvalidVoxelSize { .. })
        ));
        Ok(())
    }

    #[test]
    fn integration_accumulates_across_calls_and_backends_agree() -> TestResult {
        let size = 0.5_f64;
        let points: Vec<Vector3<f64>> = (0..500)
            .map(|i| Vector3::new(f64::from(i) * 0.01, 0.0, 0.0))
            .collect();

        let mut chunked = VoxelMap::<PointAccumulator>::new();
        chunked.integrate_points(&points, size)?;
        let mut flat = VoxelHash::<PointAccumulator>::new();
        for point in &points {
            flat.update_or_insert(
                voxel_index(*point, size),
                || {
                    let mut acc = PointAccumulator::new();
                    acc.add_point(*point);
                    acc
                },
                |acc| acc.add_point(*point),
            );
        }

        assert_eq!(chunked.len(), flat.len());
        let chunked_sorted = super::super::collect_sorted(chunked.iter());
        let flat_sorted = super::super::collect_sorted(flat.iter());
        for (a, b) in chunked_sorted.iter().zip(flat_sorted.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1, "same point order → identical accumulators");
        }
        Ok(())
    }

    #[test]
    fn parallel_integration_matches_sequential_voxel_sets() -> TestResult {
        let mut state = 0x0DD5_2EED_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let size = 0.2_f64;
        let points: Vec<Vector3<f64>> = (0..20_000)
            .map(|_| {
                Vector3::new(
                    (next() % 20_000) as f64 / 200.0 - 50.0,
                    (next() % 20_000) as f64 / 200.0 - 50.0,
                    (next() % 20_000) as f64 / 200.0 - 50.0,
                )
            })
            .collect();

        let mut sequential = VoxelMap::<PointAccumulator>::new();
        sequential.integrate_points(&points, size)?;
        let mut parallel = VoxelMap::<PointAccumulator>::new();
        parallel.integrate_points_parallel(&points, size)?;

        assert_eq!(sequential.len(), parallel.len());
        let seq_sorted = super::super::collect_sorted(sequential.iter());
        let par_sorted = super::super::collect_sorted(parallel.iter());
        for (a, b) in seq_sorted.iter().zip(par_sorted.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.count(), b.1.count(), "same points per voxel");
            // Centroids equal within f64 reordering of the same sum.
            let diff = (a.1.mean() - b.1.mean()).norm();
            assert!(diff < 1e-9, "centroid drift {diff:.3e}");
        }
        Ok(())
    }
}

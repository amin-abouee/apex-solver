//! Sparse voxel mapping for the Apex ecosystem.
//!
//! A sensor-agnostic volumetric map layer: it ingests **points** (from mono
//! triangulation, stereo/RGB-D depth, LiDAR returns, or fisheye multi-view —
//! anything that produces 3-D coordinates) and stores them in a sparse voxel
//! grid, so downstream consumers (registration, landmark queries,
//! downsampling, meshing) see a bounded, spatially indexed representation
//! instead of an ever-growing cloud.
//!
//! # Two storage backends, one contract
//!
//! - [`VoxelHash`] — a flat `HashMap<[i32; 3], V>` keyed by voxel index. The
//!   pattern KISS-ICP proved: simplest, fastest for small-to-medium maps,
//!   one hash lookup per voxel access.
//! - [`VoxelMap`] — a chunked two-level structure (the Bonxai/OpenVDB
//!   design): voxels live in 16³ chunks held in a chunk hash map, each chunk
//!   packing its entries sorted by local index. No per-voxel hashing after
//!   the chunk lookup, contiguous binary-search reads, deterministic
//!   iteration order, and memory proportional to occupied voxels (packed
//!   entries, never a dense 4096-slot array).
//!
//! Both expose the same surface ([`insert`](VoxelHash::insert),
//! [`get`](VoxelHash::get), [`update_or_insert`](VoxelHash::update_or_insert),
//! [`query_box_pairs`](VoxelHash::query_box_pairs), iteration), so callers choose a
//! backend without changing their logic — and the bench suite
//! (`benches/mapping.rs`) measures where the crossover sits.
//!
//! # Determinism
//!
//! Iteration order of both backends is **unspecified** (chunk/hash-map
//! order). Everything order-sensitive the module exposes —
//! [`downsample_points`], `integrate_points` — produces **key-sorted,
//! run-to-run deterministic** output. The parallel integrator is
//! deterministic in *content* but its floating-point summation order (and
//! therefore the last ulp of accumulated centroids) depends on the rayon
//! schedule; the sequential path is bitwise-stable.
//!
//! # No unsafe, no hashing tricks (yet)
//!
//! The backends use `std::HashMap`'s SipHash. If benchmarks show hashing
//! dominating at production map sizes, a keyed hasher (`ahash`/`FxHash`) is
//! the next measured experiment — it changes one type parameter, not the
//! design.

use nalgebra::Vector3;

pub mod chunked;
pub mod filter;
pub mod flat;
pub mod planes;
pub mod window;

pub use chunked::VoxelMap;
pub use filter::downsample_points;
pub use flat::VoxelHash;
pub use planes::{PlaneMatch, PlaneVoxel, UNTAGGED, VoxelPlaneConfig, VoxelPlaneMap};
pub use window::{
    MapPlane, PlaneBundle, ScanPoint, WindowPlaneMatch, WindowVoxelConfig, WindowVoxelMap,
};

/// Integer voxel index: `floor(p / voxel_size)` per axis.
pub type VoxelKey = [i32; 3];

/// Voxel containing `point`: floor division per axis.
///
/// Floor (not truncation) keeps the grid symmetric around the origin — the
/// voxel containing `-0.1` at `voxel_size = 1.0` is `-1`, mirroring the one
/// containing `+0.1` (`0`). A NaN coordinate saturates through Rust's
/// float-to-int `as` cast to `0` and ±infinities to `i32::MIN`/`MAX` (the
/// documented `as` semantics); such keys are still *some* valid bucket, and
/// callers who care should reject non-finite input before mapping.
#[inline]
pub fn voxel_index(point: Vector3<f64>, voxel_size: f64) -> VoxelKey {
    [
        (point.x / voxel_size).floor() as i32,
        (point.y / voxel_size).floor() as i32,
        (point.z / voxel_size).floor() as i32,
    ]
}

/// Centre of the voxel `key` in world coordinates (the same grid
/// [`voxel_index`] maps onto).
#[inline]
pub fn voxel_center(key: VoxelKey, voxel_size: f64) -> Vector3<f64> {
    let half = 0.5 * voxel_size;
    Vector3::new(
        f64::from(key[0]) * voxel_size + half,
        f64::from(key[1]) * voxel_size + half,
        f64::from(key[2]) * voxel_size + half,
    )
}

/// Running point accumulator for one voxel: sum + count, centroid on demand.
///
/// `mean` returns the average of everything added so far; a fresh
/// accumulator (count 0) yields the zero vector, mirroring `Vector3::zeros`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PointAccumulator {
    sum: Vector3<f64>,
    count: u64,
}

impl PointAccumulator {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one point to the running sum.
    pub fn add_point(&mut self, point: Vector3<f64>) {
        self.sum += point;
        self.count += 1;
    }

    /// Number of points added.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Centroid of the accumulated points (zero for an empty accumulator).
    pub fn mean(&self) -> Vector3<f64> {
        if self.count == 0 {
            return Vector3::zeros();
        }
        self.sum / self.count as f64
    }
}

/// A closed integer voxel-index box, inclusive on both ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelBox {
    pub min: VoxelKey,
    pub max: VoxelKey,
}

impl VoxelBox {
    /// Smallest voxel-index box covering the sphere `center ± radius`.
    ///
    /// A non-finite center or radius saturates through the same `as`-cast
    /// semantics as [`voxel_index`]; the box stays well-formed (min ≤ max is
    /// *not* guaranteed for degenerate input — iteration clamps each axis by
    /// swapping, see [`VoxelBox::axis_range`]).
    pub fn covering_sphere(center: Vector3<f64>, radius: f64, voxel_size: f64) -> Self {
        let min = voxel_index(center - Vector3::repeat(radius), voxel_size);
        let max = voxel_index(center + Vector3::repeat(radius), voxel_size);
        Self { min, max }
    }

    /// Inclusive inclusive integer range on one axis, swapped if inverted.
    pub fn axis_range(&self, axis: usize) -> (i32, i32) {
        let (a, b) = (self.min[axis], self.max[axis]);
        if a <= b { (a, b) } else { (b, a) }
    }
}

/// Shared map-surface behaviour so callers can be generic over the backend.
pub trait VoxelStorage<V> {
    /// Insert `value` at `key`, returning the previous occupant.
    fn insert(&mut self, key: VoxelKey, value: V) -> Option<V>;

    /// Read the value at `key`.
    fn get(&self, key: VoxelKey) -> Option<&V>;

    /// Whether `key` is occupied.
    fn contains_key(&self, key: VoxelKey) -> bool;

    /// Read-modify-write: insert `insert()`'s value when vacant, otherwise
    /// run `update` on the occupant. Returns whether the key was occupied
    /// before the call.
    fn update_or_insert(
        &mut self,
        key: VoxelKey,
        insert: impl FnOnce() -> V,
        update: impl FnOnce(&mut V),
    ) -> bool;

    /// Number of occupied voxels.
    fn len(&self) -> usize;

    /// Whether the map holds no voxels.
    fn is_empty(&self) -> bool;

    /// Visit every `(key, value)` pair. Order unspecified.
    fn for_each(&self, f: impl FnMut(VoxelKey, &V));

    /// Visit every occupied voxel whose **centre** lies within `radius` of
    /// `center` (inclusive). Order unspecified.
    fn query_sphere(
        &self,
        center: Vector3<f64>,
        radius: f64,
        voxel_size: f64,
        f: impl FnMut(VoxelKey, &V),
    );
}

/// Collect `(key, value)` pairs into a key-sorted Vec — the deterministic
/// form used by tests to compare backends.
#[cfg(test)]
pub(crate) fn collect_sorted<'a, V>(
    pairs: impl Iterator<Item = (VoxelKey, &'a V)>,
) -> Vec<(VoxelKey, &'a V)>
where
    V: 'a,
{
    let mut out: Vec<_> = pairs.collect();
    out.sort_by_key(|(key, _)| *key);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lidar::voxel::chunked::Chunk;
    use std::collections::HashSet;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn voxel_index_floors_negative_coordinates() -> TestResult {
        let one = 1.0_f64;
        assert_eq!(voxel_index(Vector3::new(0.9, 0.9, 0.9), one), [0, 0, 0]);
        assert_eq!(
            voxel_index(Vector3::new(-0.1, -0.1, -0.1), one),
            [-1, -1, -1]
        );
        assert_eq!(
            voxel_index(Vector3::new(-1.0, -1.0, -1.0), one),
            [-1, -1, -1]
        );
        assert_eq!(
            voxel_index(Vector3::new(-1.1, -1.1, -1.1), one),
            [-2, -2, -2]
        );
        // Truncation would have sent -0.1 to 0 — the asymmetric grid bug.
        Ok(())
    }

    #[test]
    fn voxel_index_scales_with_voxel_size() -> TestResult {
        let size = 0.05_f64; // 5 cm
        assert_eq!(
            voxel_index(Vector3::new(0.049, -0.001, 1.0), size),
            [0, -1, 20]
        );
        Ok(())
    }

    #[test]
    fn index_center_round_trip() -> TestResult {
        // For any key, the centre maps back to the same key at any size.
        for size in [0.05, 0.1, 1.0, 7.5] {
            for key in [[0, 0, 0], [-1, 3, -7], [i32::MIN / 2, i32::MAX / 2, 0]] {
                let centre = voxel_center(key, size);
                assert_eq!(voxel_index(centre, size), key, "key {key:?} size {size}");
            }
        }
        Ok(())
    }

    #[test]
    fn degenerate_coordinates_saturate_without_panicking() -> TestResult {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        // NaN → 0 (saturating cast), +inf → i32::MAX, -inf → i32::MIN.
        assert_eq!(voxel_index(Vector3::new(nan, nan, nan), 1.0), [0, 0, 0]);
        assert_eq!(
            voxel_index(Vector3::new(inf, -inf, inf), 1.0),
            [i32::MAX, i32::MIN, i32::MAX]
        );
        Ok(())
    }

    #[test]
    fn accumulator_mean_is_the_running_centroid() -> TestResult {
        let mut acc = PointAccumulator::new();
        assert_eq!(acc.count(), 0);
        assert_eq!(acc.mean(), Vector3::zeros());
        acc.add_point(Vector3::new(1.0, 0.0, 0.0));
        acc.add_point(Vector3::new(2.0, 3.0, 0.0));
        let mean = acc.mean();
        assert!((mean.x - 1.5).abs() < 1e-12 && (mean.y - 1.5).abs() < 1e-12);
        assert_eq!(acc.count(), 2);
        Ok(())
    }

    #[test]
    fn covering_sphere_box_bounds_the_query() -> TestResult {
        let bx = VoxelBox::covering_sphere(Vector3::new(0.0, 0.0, 0.0), 0.75, 1.0);
        // floor(±0.75): only voxels -1 and 0 can have centres within 0.75.
        assert_eq!(
            (bx.axis_range(0), bx.axis_range(1), bx.axis_range(2)),
            ((-1, 0), (-1, 0), (-1, 0))
        );
        Ok(())
    }

    /// Both backends must behave identically: same occupied set, same values,
    /// same update semantics, same sphere queries.
    #[test]
    fn backends_agree_on_a_randomized_scene() -> TestResult {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let size = 0.1_f64;
        let mut flat = VoxelHash::<u32>::new();
        let mut chunked = VoxelMap::<u32>::new();

        for _ in 0..4000 {
            let p = Vector3::new(
                (next() % 2000) as f64 / 100.0 - 10.0,
                (next() % 2000) as f64 / 100.0 - 10.0,
                (next() % 2000) as f64 / 100.0 - 10.0,
            );
            let key = voxel_index(p, size);
            let value = (next() % 1000) as u32;
            flat.update_or_insert(key, || value, |v| *v += value);
            chunked.update_or_insert(key, || value, |v| *v += value);
        }

        assert_eq!(flat.len(), chunked.len());

        let flat_sorted = collect_sorted(flat.iter());
        let chunked_sorted = collect_sorted(chunked.iter());
        assert_eq!(flat_sorted.len(), chunked_sorted.len());
        for (a, b) in flat_sorted.iter().zip(chunked_sorted.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
        }

        // Sphere queries agree, and contain exactly the brute-force answer.
        let center = Vector3::new(1.234, -2.345, 3.456);
        let radius = 1.5_f64;
        let flat_q = collect_sorted(flat.query_sphere_pairs(center, radius, size).into_iter());
        let chunked_q =
            collect_sorted(chunked.query_sphere_pairs(center, radius, size).into_iter());
        assert_eq!(flat_q, chunked_q);

        let mut brute: HashSet<VoxelKey> = HashSet::new();
        for (key, _) in flat_sorted.iter() {
            let c = voxel_center(*key, size);
            let d = c - center;
            if d.norm_squared() <= radius * radius {
                brute.insert(*key);
            }
        }
        assert_eq!(flat_q.len(), brute.len());
        for (key, _) in flat_q.iter() {
            assert!(brute.contains(key));
        }

        // Negative or NaN radius returns nothing on both backends.
        assert!(flat.query_sphere_pairs(center, -1.0, size).is_empty());
        assert!(chunked.query_sphere_pairs(center, -1.0, size).is_empty());
        assert!(flat.query_sphere_pairs(center, f64::NAN, size).is_empty());
        assert!(
            chunked
                .query_sphere_pairs(center, f64::NAN, size)
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn chunk_local_index_round_trips() -> TestResult {
        // Every in-chunk local offset maps to a unique linear index and back.
        let mut seen = HashSet::new();
        for x in 0..chunked::CHUNK_SIDE as usize {
            for y in 0..chunked::CHUNK_SIDE as usize {
                for z in 0..chunked::CHUNK_SIDE as usize {
                    let idx = Chunk::<u32>::local_index([x, y, z]);
                    assert!(seen.insert(idx), "duplicate local index {idx}");
                    assert_eq!(Chunk::<u32>::local_coords(idx), [x, y, z]);
                }
            }
        }
        Ok(())
    }
}

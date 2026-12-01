//! Flat voxel storage: one `HashMap<VoxelKey, V>` over the whole grid.
//!
//! The pattern KISS-ICP runs in production: simplest possible sparse map,
//! one hash lookup per voxel access, memory exactly proportional to
//! occupied voxels. For small-to-medium maps (roughly ≤ a few hundred
//! thousand voxels, where the whole working set is cache-resident) this is
//! typically the fastest backend; the chunked [`VoxelMap`](crate::lidar::voxel::VoxelMap)
//! takes over as locality and iteration costs dominate. `benches/mapping.rs`
//! measures the crossover.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use nalgebra::Vector3;

use super::{VoxelBox, VoxelKey, VoxelStorage};

/// Flat sparse voxel map: `HashMap` from voxel index to payload.
///
/// See the [module docs](crate::lidar::voxel) for the backend trade-off and the
/// determinism contract (iteration order unspecified; every order-sensitive
/// API this module exposes sorts by key).
#[derive(Debug, Clone)]
pub struct VoxelHash<V> {
    map: HashMap<VoxelKey, V>,
}

impl<V> Default for VoxelHash<V> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
        }
    }
}

impl<V> VoxelHash<V> {
    /// An empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of occupied voxels.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the map holds no voxels.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Insert `value` at `key`, returning the previous occupant.
    pub fn insert(&mut self, key: VoxelKey, value: V) -> Option<V> {
        self.map.insert(key, value)
    }

    /// Read the value at `key`.
    pub fn get(&self, key: VoxelKey) -> Option<&V> {
        self.map.get(&key)
    }

    /// Mutably read the value at `key`.
    pub fn get_mut(&mut self, key: VoxelKey) -> Option<&mut V> {
        self.map.get_mut(&key)
    }

    /// Remove the voxel at `key`, returning its value.
    pub fn remove(&mut self, key: VoxelKey) -> Option<V> {
        self.map.remove(&key)
    }

    pub(crate) fn entry(&mut self, key: VoxelKey) -> Entry<'_, VoxelKey, V> {
        self.map.entry(key)
    }

    /// Whether `key` is occupied.
    pub fn contains_key(&self, key: VoxelKey) -> bool {
        self.map.contains_key(&key)
    }

    /// Read-modify-write: insert `insert()`'s value when vacant, otherwise
    /// run `update` on the occupant. Returns whether the key was occupied
    /// before the call.
    pub fn update_or_insert(
        &mut self,
        key: VoxelKey,
        insert: impl FnOnce() -> V,
        update: impl FnOnce(&mut V),
    ) -> bool {
        match self.map.entry(key) {
            Entry::Occupied(mut entry) => {
                update(entry.get_mut());
                true
            }
            Entry::Vacant(entry) => {
                entry.insert(insert());
                false
            }
        }
    }

    /// Remove every voxel.
    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Iterate every `(key, value)` pair. Order unspecified.
    pub fn iter(&self) -> impl Iterator<Item = (VoxelKey, &V)> {
        self.map.iter().map(|(key, value)| (*key, value))
    }

    /// Visit every occupied voxel whose **centre** lies within `radius` of
    /// `center` (inclusive). Order unspecified. Zero heap allocations.
    pub fn query_sphere<'a>(
        &'a self,
        center: Vector3<f64>,
        radius: f64,
        voxel_size: f64,
        mut f: impl FnMut(VoxelKey, &'a V),
    ) {
        if !radius.is_finite() || radius < 0.0 || !voxel_size.is_finite() || voxel_size <= 0.0 {
            return;
        }
        let radius_sq = radius * radius;
        let bx = VoxelBox::covering_sphere(center, radius, voxel_size);
        let (x0, x1) = bx.axis_range(0);
        let (y0, y1) = bx.axis_range(1);
        let (z0, z1) = bx.axis_range(2);
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    let key = [x, y, z];
                    if let Some(value) = self.map.get(&key) {
                        let d = super::voxel_center(key, voxel_size) - center;
                        if d.norm_squared() <= radius_sq {
                            f(key, value);
                        }
                    }
                }
            }
        }
    }

    /// All occupied voxels whose **centre** lies within `radius` of `center`
    /// (inclusive), as `(key, value)` pairs. Order unspecified.
    pub fn query_sphere_pairs(
        &self,
        center: Vector3<f64>,
        radius: f64,
        voxel_size: f64,
    ) -> Vec<(VoxelKey, &V)> {
        let mut out = Vec::new();
        self.query_sphere(center, radius, voxel_size, |key, value| {
            out.push((key, value));
        });
        out
    }

    /// All occupied voxels inside the closed box, as `(key, value)` pairs.
    /// Order unspecified.
    pub fn query_box_pairs(&self, bx: VoxelBox) -> Vec<(VoxelKey, &V)> {
        let (x0, x1) = bx.axis_range(0);
        let (y0, y1) = bx.axis_range(1);
        let (z0, z1) = bx.axis_range(2);
        let mut out = Vec::new();
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    if let Some(value) = self.map.get(&[x, y, z]) {
                        out.push(([x, y, z], value));
                    }
                }
            }
        }
        out
    }
}

impl<V> VoxelStorage<V> for VoxelHash<V> {
    fn insert(&mut self, key: VoxelKey, value: V) -> Option<V> {
        VoxelHash::insert(self, key, value)
    }

    fn get(&self, key: VoxelKey) -> Option<&V> {
        VoxelHash::get(self, key)
    }

    fn contains_key(&self, key: VoxelKey) -> bool {
        VoxelHash::contains_key(self, key)
    }

    fn update_or_insert(
        &mut self,
        key: VoxelKey,
        insert: impl FnOnce() -> V,
        update: impl FnOnce(&mut V),
    ) -> bool {
        VoxelHash::update_or_insert(self, key, insert, update)
    }

    fn len(&self) -> usize {
        VoxelHash::len(self)
    }

    fn is_empty(&self) -> bool {
        VoxelHash::is_empty(self)
    }

    fn for_each(&self, mut f: impl FnMut(VoxelKey, &V)) {
        for (key, value) in self.iter() {
            f(key, value);
        }
    }

    fn query_sphere(
        &self,
        center: Vector3<f64>,
        radius: f64,
        voxel_size: f64,
        f: impl FnMut(VoxelKey, &V),
    ) {
        VoxelHash::query_sphere(self, center, radius, voxel_size, f);
    }
}

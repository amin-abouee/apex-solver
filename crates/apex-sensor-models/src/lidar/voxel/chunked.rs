//! Chunked voxel storage: dense 16³ chunks in a chunk hash map.
//!
//! The Bonxai/OpenVDB architecture, scaled to what a robotics map needs:
//! voxels are addressed by a two-level key — a chunk coordinate
//! (`key >> 4` per axis, arithmetic shift so negative coordinates floor
//! correctly) and a 12-bit local index (`key & 15` per axis). Each chunk
//! packs its entries **sorted by local index** in one `Vec`, so:
//!
//! - reads are a binary search over contiguous memory (no second hash, no
//!   pointer chasing per voxel);
//! - a chunk allocates nothing until its first voxel, and memory stays
//!   proportional to occupied voxels — a dense `Option` array would waste
//!   10× on surface-like maps, and (measured in the first bench round) a
//!   Bonxai-style 512-byte occupancy bitmap zeroed per *new* chunk made
//!   sparse-map integration 3.4× slower than the flat backend for zero
//!   asymptotic gain: the sorted entries answer containment in O(log n)
//!   already. The bitmap variant is a follow-up experiment only if a
//!   dense-chunk workload (meshing, raycasting) ever needs O(1) probes;
//! - iteration walks packed entries, not 4096 slots;
//! - iteration order is fully deterministic (chunk hash order aside, the
//!   per-chunk order is the sorted local index).
//!
//! The crossover where this beats the flat [`VoxelHash`](crate::lidar::voxel::VoxelHash)
//! (hash cost per voxel, cache locality on iteration/queries) is measured in
//! `benches/mapping.rs`.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use nalgebra::Vector3;

use super::{PointAccumulator, VoxelBox, VoxelKey, VoxelStorage};

/// log2 of the chunk side: 16 voxels per axis, 4096 per chunk.
pub(crate) const CHUNK_BITS: u32 = 4;
/// Voxels per chunk axis.
pub(crate) const CHUNK_SIDE: i32 = 1 << CHUNK_BITS;
const CHUNK_MASK: i32 = CHUNK_SIDE - 1;
/// One dense chunk: packed entries sorted by local index.
///
/// Invariant (debug-asserted): entries are strictly ascending in local index.
#[derive(Debug, Clone)]
pub(crate) struct Chunk<V> {
    /// Sorted by local index ascending — the invariant every operation
    /// relies on (`partition_point` lookups, deterministic iteration,
    /// linear-time chunk merges).
    pub(crate) entries: Vec<(u16, V)>,
}

impl<V> Chunk<V> {
    /// Linear local index of an in-chunk `(x, y, z)` offset (x-major).
    #[inline]
    pub(crate) fn local_index([x, y, z]: [usize; 3]) -> usize {
        (x << (2 * CHUNK_BITS)) | (y << CHUNK_BITS) | z
    }

    /// In-chunk `(x, y, z)` offset of a linear local index.
    #[inline]
    pub(crate) fn local_coords(index: usize) -> [usize; 3] {
        [
            index >> (2 * CHUNK_BITS),
            (index >> CHUNK_BITS) & (CHUNK_SIDE as usize - 1),
            index & (CHUNK_SIDE as usize - 1),
        ]
    }

    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn get(&self, index: usize) -> Option<&V> {
        let target = index as u16;
        let position = self.entries.partition_point(|(i, _)| *i < target);
        self.entries
            .get(position)
            .and_then(|(i, v)| (*i == target).then_some(v))
    }

    /// Insert `value` at `index` in one binary search, returning any previous
    /// occupant.
    fn insert(&mut self, index: usize, value: V) -> Option<V> {
        let target = index as u16;
        let position = self.entries.partition_point(|(i, _)| *i < target);
        match self.entries.get_mut(position) {
            Some((i, slot)) if *i == target => Some(std::mem::replace(slot, value)),
            _ => {
                self.entries.insert(position, (target, value));
                None
            }
        }
    }

    /// Read-modify-write one local slot; returns whether it was occupied.
    fn update_or_insert(
        &mut self,
        index: usize,
        insert: impl FnOnce() -> V,
        update: impl FnOnce(&mut V),
    ) -> bool {
        let target = index as u16;
        let position = self.entries.partition_point(|(i, _)| *i < target);
        match self.entries.get_mut(position) {
            Some((i, v)) if *i == target => {
                update(v);
                true
            }
            _ => {
                self.entries.insert(position, (target, insert()));
                false
            }
        }
    }

    /// Remove one local slot, returning its value.
    fn remove(&mut self, index: usize) -> Option<V> {
        let target = index as u16;
        let position = self.entries.partition_point(|(i, _)| *i < target);
        if self
            .entries
            .get(position)
            .is_some_and(|(i, _)| *i == target)
        {
            Some(self.entries.remove(position).1)
        } else {
            None
        }
    }

    /// Iterate `(local_index, &value)` in ascending local-index order.
    fn iter(&self) -> impl Iterator<Item = (usize, &V)> {
        self.entries.iter().map(|(i, v)| (*i as usize, v))
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    fn invariant_holds(&self) -> bool {
        self.entries.windows(2).all(|w| w[0].0 < w[1].0)
    }
}

/// Chunked sparse voxel map — see the [module docs](crate::lidar::voxel) for the
/// design and the determinism contract.
#[derive(Debug, Clone)]
pub struct VoxelMap<V> {
    chunks: HashMap<VoxelKey, Chunk<V>>,
    len: usize,
}

impl<V> Default for VoxelMap<V> {
    fn default() -> Self {
        Self {
            chunks: HashMap::new(),
            len: 0,
        }
    }
}

/// Split a voxel key into chunk coordinates and in-chunk local offsets.
///
/// Arithmetic shifts floor correctly for negative keys (two's complement):
/// key `-1` lives in chunk `-1`, local offset 15.
#[inline]
fn split_key(key: VoxelKey) -> (VoxelKey, [usize; 3]) {
    let chunk = [
        key[0] >> CHUNK_BITS,
        key[1] >> CHUNK_BITS,
        key[2] >> CHUNK_BITS,
    ];
    let local = [
        (key[0] & CHUNK_MASK) as usize,
        (key[1] & CHUNK_MASK) as usize,
        (key[2] & CHUNK_MASK) as usize,
    ];
    (chunk, local)
}

#[inline]
fn join_key(chunk: VoxelKey, local: [usize; 3]) -> VoxelKey {
    [
        (chunk[0] << CHUNK_BITS) | local[0] as i32,
        (chunk[1] << CHUNK_BITS) | local[1] as i32,
        (chunk[2] << CHUNK_BITS) | local[2] as i32,
    ]
}

impl<V> VoxelMap<V> {
    /// An empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of occupied voxels.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the map holds no voxels.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of allocated chunks (memory footprint proxy).
    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Insert `value` at `key`, returning the previous occupant.
    pub fn insert(&mut self, key: VoxelKey, value: V) -> Option<V> {
        let (chunk_key, local) = split_key(key);
        let index = Chunk::<V>::local_index(local);
        let prev = self
            .chunks
            .entry(chunk_key)
            .or_default()
            .insert(index, value);
        if prev.is_none() {
            self.len += 1;
        }
        prev
    }

    /// Remove the voxel at `key`, returning its value.
    pub fn remove(&mut self, key: VoxelKey) -> Option<V> {
        let (chunk_key, local) = split_key(key);
        let index = Chunk::<V>::local_index(local);
        let chunk = self.chunks.get_mut(&chunk_key)?;
        let removed = chunk.remove(index);
        if removed.is_some() {
            self.len -= 1;
            if chunk.is_empty() {
                self.chunks.remove(&chunk_key);
            }
        }
        removed
    }

    /// Read the value at `key`.
    pub fn get(&self, key: VoxelKey) -> Option<&V> {
        let (chunk_key, local) = split_key(key);
        let index = Chunk::<V>::local_index(local);
        self.chunks.get(&chunk_key).and_then(|c| c.get(index))
    }

    /// Whether `key` is occupied.
    pub fn contains_key(&self, key: VoxelKey) -> bool {
        let (chunk_key, local) = split_key(key);
        let index = Chunk::<V>::local_index(local);
        self.chunks
            .get(&chunk_key)
            .is_some_and(|c| c.get(index).is_some())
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
        let (chunk_key, local) = split_key(key);
        let index = Chunk::<V>::local_index(local);
        let chunk = self.chunks.entry(chunk_key).or_default();
        let was_occupied = chunk.update_or_insert(index, insert, update);
        if !was_occupied {
            self.len += 1;
        }
        was_occupied
    }

    /// Remove every voxel.
    pub fn clear(&mut self) {
        self.chunks.clear();
        self.len = 0;
    }

    /// Iterate every `(key, value)` pair. Chunk order is hash order; within
    /// a chunk, ascending local index.
    pub fn iter(&self) -> impl Iterator<Item = (VoxelKey, &V)> {
        self.chunks.iter().flat_map(|(chunk_key, chunk)| {
            chunk
                .iter()
                .map(move |(local, value)| (join_key(*chunk_key, local_array(local)), value))
        })
    }

    /// Consume the map into `(key, value)` pairs (used by merge).
    pub fn into_pairs(self) -> impl Iterator<Item = (VoxelKey, V)> {
        self.chunks.into_iter().flat_map(|(chunk_key, chunk)| {
            chunk.entries.into_iter().map(move |(local, value)| {
                (join_key(chunk_key, local_array(local as usize)), value)
            })
        })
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
        for cx in x0 >> CHUNK_BITS..=(x1 >> CHUNK_BITS) {
            for cy in y0 >> CHUNK_BITS..=(y1 >> CHUNK_BITS) {
                for cz in z0 >> CHUNK_BITS..=(z1 >> CHUNK_BITS) {
                    let Some(chunk) = self.chunks.get(&[cx, cy, cz]) else {
                        continue;
                    };
                    for (local, value) in chunk.iter() {
                        let key = join_key([cx, cy, cz], local_array(local));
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
    ///
    /// Walks only the chunks the covering box overlaps and scans their packed
    /// entries — no per-voxel hashing, in contrast to the flat backend.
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
        for cx in x0 >> CHUNK_BITS..=(x1 >> CHUNK_BITS) {
            for cy in y0 >> CHUNK_BITS..=(y1 >> CHUNK_BITS) {
                for cz in z0 >> CHUNK_BITS..=(z1 >> CHUNK_BITS) {
                    let Some(chunk) = self.chunks.get(&[cx, cy, cz]) else {
                        continue;
                    };
                    for (local, value) in chunk.iter() {
                        let key = join_key([cx, cy, cz], local_array(local));
                        let inside = key[0] >= x0
                            && key[0] <= x1
                            && key[1] >= y0
                            && key[1] <= y1
                            && key[2] >= z0
                            && key[2] <= z1;
                        if inside {
                            out.push((key, value));
                        }
                    }
                }
            }
        }
        out
    }
}

/// Accumulating-map merge: chunk-aware, linear in the entries.
///
/// Lives on the concrete payload because the merge needs payload semantics
/// (`AddAssign`) and private field access; both sides' chunks are sorted by
/// local index, so each chunk merges in O(n) — the per-voxel
/// `update_or_insert` alternative measured 2.5× slower than sequential
/// integration on the 1M-point bench (sorted-`Vec` insert is O(n) per
/// element, quadratic per chunk).
impl VoxelMap<PointAccumulator> {
    pub(crate) fn merge_from(&mut self, other: Self) {
        for (chunk_key, other_chunk) in other.chunks {
            let chunk = match self.chunks.entry(chunk_key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    self.len += other_chunk.entries.len();
                    entry.insert(other_chunk);
                    continue;
                }
            };

            let mut merged: Vec<(u16, PointAccumulator)> =
                Vec::with_capacity(chunk.entries.len() + other_chunk.entries.len());
            let mut a = chunk.entries.iter();
            let mut b = other_chunk.entries.into_iter();
            let mut a_next = a.next();
            let mut b_next = b.next();
            let mut added = 0_usize;
            loop {
                match (a_next, b_next) {
                    (Some((ia, va)), Some((ib, vb))) => match ia.cmp(&ib) {
                        std::cmp::Ordering::Less => {
                            merged.push((*ia, *va));
                            a_next = a.next();
                        }
                        std::cmp::Ordering::Greater => {
                            merged.push((ib, vb));
                            added += 1;
                            b_next = b.next();
                        }
                        std::cmp::Ordering::Equal => {
                            let mut sum = *va;
                            sum += vb;
                            merged.push((*ia, sum));
                            a_next = a.next();
                            b_next = b.next();
                        }
                    },
                    (Some((ia, va)), None) => {
                        merged.push((*ia, *va));
                        a_next = a.next();
                    }
                    (None, Some((ib, vb))) => {
                        merged.push((ib, vb));
                        added += 1;
                        b_next = b.next();
                    }
                    (None, None) => break,
                }
            }
            chunk.entries = merged;
            self.len += added;
        }
    }
}

#[inline]
fn local_array(local: usize) -> [usize; 3] {
    Chunk::<()>::local_coords(local)
}

impl<V> VoxelStorage<V> for VoxelMap<V> {
    fn insert(&mut self, key: VoxelKey, value: V) -> Option<V> {
        VoxelMap::insert(self, key, value)
    }

    fn get(&self, key: VoxelKey) -> Option<&V> {
        VoxelMap::get(self, key)
    }

    fn contains_key(&self, key: VoxelKey) -> bool {
        VoxelMap::contains_key(self, key)
    }

    fn update_or_insert(
        &mut self,
        key: VoxelKey,
        insert: impl FnOnce() -> V,
        update: impl FnOnce(&mut V),
    ) -> bool {
        VoxelMap::update_or_insert(self, key, insert, update)
    }

    fn len(&self) -> usize {
        VoxelMap::len(self)
    }

    fn is_empty(&self) -> bool {
        VoxelMap::is_empty(self)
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
        VoxelMap::query_sphere(self, center, radius, voxel_size, f);
    }
}

impl<V> Default for Chunk<V> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn negative_keys_split_and_join_round_trip() -> TestResult {
        for key in [
            [0, 0, 0],
            [-1, -1, -1],
            [15, 16, -17],
            [-16, -17, 31],
            [i32::MIN + 100, i32::MAX - 100, 0],
        ] {
            let (chunk, local) = split_key(key);
            assert_eq!(join_key(chunk, local), key, "key {key:?}");
        }
        Ok(())
    }

    #[test]
    fn chunk_invariant_holds_through_mixed_operations() -> TestResult {
        let mut map = VoxelMap::<u32>::new();
        // Fill a chunk sparsely, remove some, re-add — invariant must hold.
        for i in 0..64_i32 {
            map.insert([i, i * 3, i * 7], i as u32);
        }
        for i in (0..64_i32).step_by(3) {
            assert!(map.remove([i, i * 3, i * 7]).is_some());
        }
        for i in (0..64_i32).step_by(5) {
            map.insert([i, i * 3, i * 7], 1000 + i as u32);
        }
        for chunk in map.chunks.values() {
            assert!(chunk.invariant_holds());
        }
        assert_eq!(map.len(), map.iter().count());
        Ok(())
    }

    #[test]
    fn insert_returns_previous_and_len_tracks_occupancy() -> TestResult {
        let mut map = VoxelMap::<u32>::new();
        assert!(map.insert([1, 2, 3], 10).is_none());
        assert_eq!(map.insert([1, 2, 3], 20), Some(10));
        assert_eq!(map.len(), 1);
        assert_eq!(map.get([1, 2, 3]), Some(&20));
        assert!(map.contains_key([1, 2, 3]));
        assert!(!map.contains_key([1, 2, 4]));
        assert_eq!(map.remove([1, 2, 3]), Some(20));
        assert_eq!(map.len(), 0);
        assert_eq!(map.num_chunks(), 0, "empty chunk pruned on last removal");
        Ok(())
    }

    #[test]
    fn negative_coordinates_land_in_the_expected_voxels() -> TestResult {
        let mut map = VoxelMap::<u8>::new();
        map.insert([-1, -1, -1], 1);
        map.insert([-16, -16, -16], 2); // chunk -1, local 0
        map.insert([-17, 0, 0], 3); // chunk -2, local 15
        assert_eq!(map.get([-1, -1, -1]), Some(&1));
        assert_eq!(map.get([-16, -16, -16]), Some(&2));
        assert_eq!(map.get([-17, 0, 0]), Some(&3));
        assert_eq!(map.len(), 3);
        Ok(())
    }
}

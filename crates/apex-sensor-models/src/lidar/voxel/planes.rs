//! A voxel map of planes — the LiDAR map of VoxelMap / FAST-LIVO2.
//!
//! World points (with covariances) are binned into voxels. Each voxel refits
//! its plane while it is still learning (fewer than `max_points` points) and
//! then freezes, as VoxelMap does once a voxel's plane has converged. A voxel
//! whose points are not thin enough holds no plane.
//!
//! [`VoxelPlaneMap::nearest_plane`] answers the scan-to-map association: the
//! planes of the point's voxel and its six face neighbours, the closest one
//! within a distance bound wins — VoxelMap's search, one octree level deep.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use nalgebra::{Matrix3, Vector3};

use super::flat::VoxelHash;
use super::{VoxelKey, voxel_index};
use crate::lidar::error::LidarError;
use crate::lidar::plane::{PlaneFit, fit_plane};

/// Map parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelPlaneConfig {
    /// Voxel edge \[m\].
    pub voxel_size: f64,
    /// Points after which a voxel freezes its plane.
    pub max_points: usize,
    /// Points before a voxel tries a plane.
    pub min_points: usize,
    /// Largest RMS thickness of a plane \[m\].
    pub max_thickness: f64,
    /// Smallest in-plane spread, as a multiple of the thickness.
    pub planarity_ratio: f64,
}

impl Default for VoxelPlaneConfig {
    /// VoxelMap's handheld defaults: 0.5 m voxels, planes from 5 points,
    /// frozen at 50, at most 5 cm thick.
    fn default() -> Self {
        Self {
            voxel_size: 0.5,
            max_points: 50,
            min_points: 5,
            max_thickness: 0.05,
            planarity_ratio: 3.0,
        }
    }
}

/// One voxel: its points while it learns, and its plane once planar.
#[derive(Clone, Debug, Default)]
pub struct PlaneVoxel {
    points: Vec<Vector3<f64>>,
    covariances: Vec<Matrix3<f64>>,
    /// The source of each point (a frame id), [`UNTAGGED`] when unknown.
    tags: Vec<u64>,
    plane: Option<PlaneFit>,
    frozen: bool,
}

impl PlaneVoxel {
    /// The voxel's plane, if its points are planar.
    pub fn plane(&self) -> Option<&PlaneFit> {
        self.plane.as_ref()
    }

    /// The voxel's points, in the world.
    pub fn points(&self) -> &[Vector3<f64>] {
        &self.points
    }

    /// The source tag of each point, parallel to [`Self::points`].
    pub fn tags(&self) -> &[u64] {
        &self.tags
    }

    /// Points accumulated (capped at the freeze size).
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the voxel holds no points.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Whether the plane is frozen.
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }
}

/// A scan point associated with a map plane.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneMatch<'a> {
    /// The map plane.
    pub plane: &'a PlaneFit,
    /// Signed distance of the point from it \[m\].
    pub distance: f64,
    /// The voxel holding the plane.
    pub voxel: VoxelKey,
}

/// The six face neighbours and the voxel itself.
const NEIGHBOURS: [[i32; 3]; 7] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

/// The tag of a point inserted without a source.
pub const UNTAGGED: u64 = u64::MAX;

/// A voxel map of planes.
#[derive(Clone, Debug)]
pub struct VoxelPlaneMap {
    config: VoxelPlaneConfig,
    voxels: VoxelHash<PlaneVoxel>,
    /// Voxels holding points of each tag, so a source can be withdrawn.
    tagged: HashMap<u64, Vec<VoxelKey>>,
}

impl VoxelPlaneMap {
    /// An empty map.
    ///
    /// # Errors
    ///
    /// [`LidarError::InvalidVoxelSize`] unless the voxel size is finite and
    /// positive.
    pub fn new(config: VoxelPlaneConfig) -> Result<Self, LidarError> {
        super::filter::validate_voxel_size(config.voxel_size)?;
        Ok(Self {
            config,
            voxels: VoxelHash::new(),
            tagged: HashMap::new(),
        })
    }

    /// The map parameters.
    pub fn config(&self) -> &VoxelPlaneConfig {
        &self.config
    }

    /// Number of occupied voxels.
    pub fn len(&self) -> usize {
        self.voxels.len()
    }

    /// Whether the map is empty.
    pub fn is_empty(&self) -> bool {
        self.voxels.is_empty()
    }

    /// Number of voxels holding a plane.
    pub fn plane_count(&self) -> usize {
        self.voxels
            .iter()
            .filter(|(_, v)| v.plane.is_some())
            .count()
    }

    /// The voxel at `key`.
    pub fn voxel(&self, key: VoxelKey) -> Option<&PlaneVoxel> {
        self.voxels.get(key)
    }

    /// Add world points with their world-frame covariances, untagged. See
    /// [`Self::insert_tagged`].
    pub fn insert(&mut self, points: &[Vector3<f64>], covariances: &[Matrix3<f64>]) {
        self.insert_tagged(points, covariances, UNTAGGED);
    }

    /// Add world points with their world-frame covariances from source `tag`
    /// (a frame), which [`Self::remove_tagged`] can later withdraw — to
    /// re-insert a frame at a refined pose. Non-finite points are skipped.
    /// Every touched voxel that is still learning refits its plane once,
    /// after all its new points are in.
    pub fn insert_tagged(
        &mut self,
        points: &[Vector3<f64>],
        covariances: &[Matrix3<f64>],
        tag: u64,
    ) {
        let mut touched: Vec<VoxelKey> = Vec::new();
        let cap = self.config.max_points;
        for (point, covariance) in points.iter().zip(covariances) {
            if !point.iter().all(|v| v.is_finite()) || !covariance.iter().all(|v| v.is_finite()) {
                continue;
            }
            let key = voxel_index(*point, self.config.voxel_size);
            let inserted = match self.voxels.entry(key) {
                Entry::Occupied(mut entry) => {
                    let voxel = entry.get_mut();
                    if !voxel.frozen && voxel.points.len() < cap {
                        voxel.points.push(*point);
                        voxel.covariances.push(*covariance);
                        voxel.tags.push(tag);
                        true
                    } else {
                        false
                    }
                }
                Entry::Vacant(entry) => {
                    entry.insert(PlaneVoxel {
                        points: vec![*point],
                        covariances: vec![*covariance],
                        tags: vec![tag],
                        ..PlaneVoxel::default()
                    });
                    true
                }
            };
            if inserted {
                touched.push(key);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        if tag != UNTAGGED {
            let keys = self.tagged.entry(tag).or_default();
            keys.extend(&touched);
            keys.sort_unstable();
            keys.dedup();
        }
        for key in touched {
            self.refit(key);
        }
    }

    /// Withdraw every point of source `tag` and refit the voxels it touched
    /// (they learn again if they had frozen). Returns the points removed.
    pub fn remove_tagged(&mut self, tag: u64) -> usize {
        let Some(keys) = self.tagged.remove(&tag) else {
            return 0;
        };
        let mut removed = 0;
        for key in keys {
            if let Some(voxel) = self.voxels.get_mut(key) {
                let before = voxel.points.len();
                let mut write = 0usize;
                for read in 0..before {
                    if voxel.tags[read] != tag {
                        if write != read {
                            voxel.points[write] = voxel.points[read];
                            voxel.covariances[write] = voxel.covariances[read];
                            voxel.tags[write] = voxel.tags[read];
                        }
                        write += 1;
                    }
                }
                voxel.points.truncate(write);
                voxel.covariances.truncate(write);
                voxel.tags.truncate(write);
                removed += before - write;
                voxel.frozen = false;
            }
            self.refit(key);
        }
        removed
    }

    fn refit(&mut self, key: VoxelKey) {
        let config = self.config;
        if let Some(voxel) = self.voxels.get_mut(key) {
            if voxel.points.len() < config.min_points {
                voxel.plane = None;
                voxel.frozen = false;
                return;
            }
            // A voxel whose points do not fit a plane (degenerate,
            // non-finite) simply has none: an expected per-voxel outcome.
            voxel.plane = fit_plane(&voxel.points, &voxel.covariances)
                .ok()
                .filter(|fit| fit.is_planar(config.max_thickness, config.planarity_ratio));
            voxel.frozen = voxel.points.len() >= config.max_points;
        }
    }

    /// The closest plane to world point `point` among its voxel and the six
    /// face neighbours, if within `max_distance` and within one voxel of the
    /// plane's centroid along the plane.
    pub fn nearest_plane(&self, point: &Vector3<f64>, max_distance: f64) -> Option<PlaneMatch<'_>> {
        let centre = voxel_index(*point, self.config.voxel_size);
        let reach = self.config.voxel_size * 3.0_f64.sqrt();
        NEIGHBOURS
            .iter()
            .filter_map(|offset| {
                let key = [
                    centre[0] + offset[0],
                    centre[1] + offset[1],
                    centre[2] + offset[2],
                ];
                let plane = self.voxels.get(key)?.plane.as_ref()?;
                let distance = plane.signed_distance(point);
                let along = (point - plane.centroid - plane.normal * distance).norm();
                (distance.abs() <= max_distance && along <= reach).then_some(PlaneMatch {
                    plane,
                    distance,
                    voxel: key,
                })
            })
            .min_by(|a, b| a.distance.abs().total_cmp(&b.distance.abs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points on the floor `z = 0` and the wall `x = 2`, 0.1 m apart.
    fn room() -> Vec<Vector3<f64>> {
        let floor = (0..30).flat_map(|i| {
            (0..30)
                .map(move |j| Vector3::new(0.1 * f64::from(i) - 1.0, 0.1 * f64::from(j) - 1.0, 0.0))
        });
        let wall = (0..30).flat_map(|j| {
            (0..20).map(move |k| {
                Vector3::new(2.0, 0.1 * f64::from(j) - 1.0, 0.1 * f64::from(k) + 0.05)
            })
        });
        floor.chain(wall).collect()
    }

    fn map_of(points: &[Vector3<f64>]) -> Result<VoxelPlaneMap, LidarError> {
        let mut map = VoxelPlaneMap::new(VoxelPlaneConfig::default())?;
        map.insert(points, &vec![Matrix3::identity() * 1e-4; points.len()]);
        Ok(map)
    }

    #[test]
    fn planar_voxels_hold_planes_with_the_right_normals() -> Result<(), LidarError> {
        let map = map_of(&room())?;
        assert!(map.plane_count() > 10, "{}", map.plane_count());
        let floor = map.nearest_plane(&Vector3::new(0.33, -0.21, 0.02), 0.1);
        let floor = floor.ok_or(LidarError::InvalidVoxelSize { voxel_size: 0.0 })?;
        assert!(floor.plane.normal.z.abs() > 0.999);
        assert!((floor.distance.abs() - 0.02).abs() < 1e-9);
        let wall = map.nearest_plane(&Vector3::new(1.97, 0.4, 1.0), 0.1);
        let wall = wall.ok_or(LidarError::InvalidVoxelSize { voxel_size: 0.0 })?;
        assert!(wall.plane.normal.x.abs() > 0.999);
        assert!((wall.distance.abs() - 0.03).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn far_points_and_empty_space_find_no_plane() -> Result<(), LidarError> {
        let map = map_of(&room())?;
        assert!(
            map.nearest_plane(&Vector3::new(0.3, 0.3, 0.3), 0.1)
                .is_none()
        );
        assert!(
            map.nearest_plane(&Vector3::new(30.0, 0.0, 0.0), 1.0)
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn non_planar_voxels_hold_no_plane() -> Result<(), LidarError> {
        // A 0.4 m blob inside one voxel.
        let blob: Vec<Vector3<f64>> = (0..60)
            .map(|k| {
                let k = f64::from(k);
                Vector3::new(
                    0.1 + 0.3 * (k * 0.7).sin().abs(),
                    0.1 + 0.3 * (k * 1.3).cos().abs(),
                    0.1 + 0.3 * (k * 2.1).sin().abs(),
                )
            })
            .collect();
        let map = map_of(&blob)?;
        assert_eq!(map.len(), 1);
        assert_eq!(map.plane_count(), 0);
        Ok(())
    }

    #[test]
    fn voxels_freeze_at_the_cap() -> Result<(), LidarError> {
        let floor: Vec<Vector3<f64>> = (0..20)
            .flat_map(|i| {
                (0..20).map(move |j| {
                    Vector3::new(0.02 * f64::from(i) + 0.05, 0.02 * f64::from(j) + 0.05, 0.1)
                })
            })
            .collect();
        let map = map_of(&floor)?;
        let voxel = map
            .voxel(voxel_index(floor[0], 0.5))
            .ok_or(LidarError::InvalidVoxelSize { voxel_size: 0.0 })?;
        assert_eq!(voxel.len(), 50);
        assert!(voxel.is_frozen() && voxel.plane().is_some() && !voxel.is_empty());
        Ok(())
    }

    #[test]
    fn a_tagged_source_can_be_withdrawn_and_reinserted() -> Result<(), LidarError> {
        let none = || LidarError::InvalidVoxelSize { voxel_size: 0.0 };
        let floor: Vec<Vector3<f64>> = (0..10)
            .flat_map(|i| {
                (0..10).map(move |j| {
                    Vector3::new(0.04 * f64::from(i) + 0.05, 0.04 * f64::from(j) + 0.05, 0.1)
                })
            })
            .collect();
        let covariances = vec![Matrix3::identity() * 1e-4; floor.len()];
        let mut map = VoxelPlaneMap::new(VoxelPlaneConfig::default())?;
        map.insert_tagged(&floor[..30], &covariances[..30], 7);
        map.insert(&floor[30..45], &covariances[30..45]);
        let key = voxel_index(floor[0], 0.5);
        let voxel = map.voxel(key).ok_or_else(none)?;
        assert_eq!(voxel.points().len(), 45);
        assert_eq!(voxel.tags().iter().filter(|t| **t == 7).count(), 30);
        assert!(!voxel.is_empty() && voxel.plane().is_some());

        assert_eq!(map.remove_tagged(7), 30);
        let voxel = map.voxel(key).ok_or_else(none)?;
        assert_eq!(voxel.points().len(), 15);
        assert!(voxel.tags().iter().all(|t| *t == UNTAGGED));
        assert_eq!(map.remove_tagged(7), 0);

        // Re-inserted lifted by 2 cm, the plane follows.
        let lifted: Vec<Vector3<f64>> = floor[..30]
            .iter()
            .map(|p| p + Vector3::new(0.0, 0.0, 0.02))
            .collect();
        map.insert_tagged(&lifted, &covariances[..30], 7);
        let plane = map
            .voxel(key)
            .and_then(PlaneVoxel::plane)
            .ok_or_else(none)?;
        assert!(plane.centroid.z > 0.1 && plane.centroid.z < 0.12);
        Ok(())
    }

    #[test]
    fn a_bad_voxel_size_is_rejected() {
        let config = VoxelPlaneConfig {
            voxel_size: 0.0,
            ..VoxelPlaneConfig::default()
        };
        assert!(VoxelPlaneMap::new(config).is_err());
    }

    #[test]
    fn non_finite_points_are_skipped() -> Result<(), LidarError> {
        let mut map = VoxelPlaneMap::new(VoxelPlaneConfig::default())?;
        map.insert(&[Vector3::new(f64::NAN, 0.0, 0.0)], &[Matrix3::identity()]);
        assert!(map.is_empty());
        assert_eq!(map.config().max_points, 50);

        let mut bad_cov = Matrix3::identity();
        bad_cov[(0, 0)] = f64::NAN;
        map.insert(&[Vector3::new(0.1, 0.1, 0.1)], &[bad_cov]);
        assert!(map.is_empty());
        Ok(())
    }
}

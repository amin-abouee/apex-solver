//! A sliding-window voxel plane map — Voxel-SLAM's local-mapping octree.
//!
//! The world is cut into cubic root voxels; a root whose points are not
//! planar splits into eight children, down to `max_layer`. Each leaf holds:
//!
//! - the points of every frame still in the window, in that frame's body
//!   frame, so a re-optimized pose moves them;
//! - "fixed" world points of frames already marginalized (up to
//!   `max_fixed`), which anchor the plane;
//! - the plane fitted to both, with its uncertainty, for scan-to-map
//!   matching.
//!
//! Per sweep: [`WindowVoxelMap::insert`] the new frame, [`WindowVoxelMap::recut`]
//! (re-judge planarity, split), take [`WindowVoxelMap::bundles`] for the
//! window adjustment, then [`WindowVoxelMap::marginalize`] — refit planes at
//! the adjusted poses and move the oldest frame's points to the fixed set.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Isometry3, Matrix3, SMatrix, Vector3};
use rayon::prelude::*;

use super::filter::validate_voxel_size;
use crate::lidar::error::LidarResult;
use crate::lidar::moments::Moments;
use crate::lidar::plane::fit_plane;

/// A scan point in its body frame, with its covariance there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanPoint {
    /// Position in the body frame \[m\].
    pub point: Vector3<f64>,
    /// Covariance in the body frame \[m²\].
    pub covariance: Matrix3<f64>,
}

/// Map parameters (Voxel-SLAM's defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct WindowVoxelConfig {
    /// Root voxel edge \[m\].
    pub voxel_size: f64,
    /// Deepest layer a root splits to (root = 0).
    pub max_layer: usize,
    /// A leaf needs more points than this to be judged.
    pub min_points: usize,
    /// Largest smallest-scatter-eigenvalue of a plane \[m²\].
    pub plane_eigen: f64,
    /// Largest `λ_min/λ_mid` of a plane taken into the window adjustment.
    pub bundle_ratio: f64,
    /// Fixed points kept per leaf; beyond, marginalized points are dropped
    /// and the plane is frozen.
    pub max_fixed: usize,
}

impl Default for WindowVoxelConfig {
    fn default() -> Self {
        Self {
            voxel_size: 1.0,
            max_layer: 2,
            min_points: 5,
            plane_eigen: 0.0025,
            bundle_ratio: 0.12,
            max_fixed: 100,
        }
    }
}

/// A leaf's plane for scan-to-map matching.
#[derive(Clone, Debug, PartialEq)]
pub struct MapPlane {
    /// Unit normal.
    pub normal: Vector3<f64>,
    /// Centroid of the points it was fitted to.
    pub center: Vector3<f64>,
    /// Covariance of `(n, q)` (normal, then centroid).
    pub covariance: SMatrix<f64, 6, 6>,
    /// Largest scatter eigenvalue \[m²\] — the plane's extent.
    pub radius: f64,
}

impl MapPlane {
    /// Offset `d` of `nᵀp + d = 0`.
    pub fn offset(&self) -> f64 {
        -self.normal.dot(&self.center)
    }
}

/// A match of a world point to a map plane.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowPlaneMatch {
    /// The plane.
    pub plane: MapPlane,
    /// Variance of the point-to-plane distance, point and plane \[m²\].
    pub variance: f64,
}

/// One plane for the window adjustment: each window frame's points on it
/// (body-frame moments) and the fixed world points.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneBundle {
    /// `(frame, moments)` for each window frame with points on the plane.
    pub frames: Vec<(u64, Moments)>,
    /// Moments of the fixed world points.
    pub fixed: Moments,
}

/// A window frame's points in a leaf, in its body frame, with their
/// moments kept as the points arrive: the frame's pose moves the moments,
/// and a sweep never re-sums the points.
#[derive(Clone, Debug, Default)]
struct FramePoints {
    points: Vec<ScanPoint>,
    moments: Moments,
}

impl FramePoints {
    fn push(&mut self, point: ScanPoint) {
        self.moments.push(&point.point);
        self.points.push(point);
    }
}

#[derive(Clone, Debug, Default)]
struct Leaf {
    window: BTreeMap<u64, FramePoints>,
    fixed: Vec<ScanPoint>,
    fixed_moments: Moments,
    plane: Option<MapPlane>,
    is_plane: bool,
    eigenvalues: [f64; 3],
    last_count: f64,
}

impl Leaf {
    fn total(&self, poses: &BTreeMap<u64, Isometry3<f64>>) -> Moments {
        let mut total = self.fixed_moments;
        for (frame, points) in &self.window {
            if let Some(pose) = poses.get(frame) {
                total.merge(&points.moments.transformed(pose));
            }
        }
        total
    }

    fn world_points(
        &self,
        poses: &BTreeMap<u64, Isometry3<f64>>,
    ) -> (Vec<Vector3<f64>>, Vec<Matrix3<f64>>) {
        let mut points: Vec<Vector3<f64>> = self.fixed.iter().map(|p| p.point).collect();
        let mut covariances: Vec<Matrix3<f64>> = self.fixed.iter().map(|p| p.covariance).collect();
        for (frame, frame_points) in &self.window {
            let Some(pose) = poses.get(frame) else {
                continue;
            };
            let r = pose.rotation.to_rotation_matrix().into_inner();
            for p in &frame_points.points {
                points.push(pose.transform_point(&p.point.into()).coords);
                covariances.push(r * p.covariance * r.transpose());
            }
        }
        (points, covariances)
    }
}

#[derive(Clone, Debug)]
enum Content {
    Leaf(Box<Leaf>),
    Branch(Box<[Option<Cell>; 8]>),
}

#[derive(Clone, Debug)]
struct Cell {
    center: Vector3<f64>,
    half: f64,
    layer: usize,
    content: Content,
}

impl Cell {
    fn new(center: Vector3<f64>, half: f64, layer: usize) -> Self {
        Self {
            center,
            half,
            layer,
            content: Content::Leaf(Box::default()),
        }
    }

    fn octant(&self, point: &Vector3<f64>) -> usize {
        usize::from(point.x > self.center.x) * 4
            + usize::from(point.y > self.center.y) * 2
            + usize::from(point.z > self.center.z)
    }

    fn child_center(&self, octant: usize) -> Vector3<f64> {
        let q = self.half / 2.0;
        let sign = |bit: usize| if octant & bit != 0 { q } else { -q };
        self.center + Vector3::new(sign(4), sign(2), sign(1))
    }

    /// The leaf containing `world`, creating missing children on the way.
    fn leaf_mut(&mut self, world: &Vector3<f64>) -> Option<&mut Leaf> {
        let octant = self.octant(world);
        let child_center = self.child_center(octant);
        let (half, layer) = (self.half / 2.0, self.layer + 1);
        match &mut self.content {
            Content::Leaf(leaf) => Some(leaf),
            Content::Branch(children) => children
                .get_mut(octant)?
                .get_or_insert_with(|| Cell::new(child_center, half, layer))
                .leaf_mut(world),
        }
    }

    fn leaf(&self, world: &Vector3<f64>) -> Option<&Leaf> {
        match &self.content {
            Content::Leaf(leaf) => Some(leaf),
            Content::Branch(children) => children.get(self.octant(world))?.as_ref()?.leaf(world),
        }
    }

    fn recut(&mut self, config: &WindowVoxelConfig, poses: &BTreeMap<u64, Isometry3<f64>>) {
        if let Content::Leaf(leaf) = &mut self.content {
            let total = leaf.total(poses);
            if total.count <= config.min_points as f64 {
                leaf.is_plane = false;
                return;
            }
            let Some(values) = total.eigenvalues() else {
                return;
            };
            leaf.eigenvalues = values;
            leaf.is_plane = values[0] < config.plane_eigen;
            if leaf.is_plane || self.layer >= config.max_layer || leaf.window.is_empty() {
                return;
            }
            let leaf = std::mem::take(leaf.as_mut());
            let mut children: [Option<Cell>; 8] = Default::default();
            let parent = Cell::new(self.center, self.half, self.layer);
            for fixed in &leaf.fixed {
                if let Some(child) = child_leaf(&mut children, &parent, &fixed.point) {
                    child.fixed_moments.push(&fixed.point);
                    child.fixed.push(*fixed);
                }
            }
            for (frame, points) in &leaf.window {
                let Some(pose) = poses.get(frame) else {
                    continue;
                };
                for p in &points.points {
                    let world = pose.transform_point(&p.point.into()).coords;
                    if let Some(child) = child_leaf(&mut children, &parent, &world) {
                        child.window.entry(*frame).or_default().push(*p);
                    }
                }
            }
            self.content = Content::Branch(Box::new(children));
        }
        if let Content::Branch(children) = &mut self.content {
            for child in children.iter_mut().flatten() {
                child.recut(config, poses);
            }
        }
    }

    fn bundles(&self, config: &WindowVoxelConfig, out: &mut Vec<PlaneBundle>) {
        match &self.content {
            Content::Leaf(leaf) => {
                let ratio = leaf.eigenvalues[0] / leaf.eigenvalues[1].max(f64::MIN_POSITIVE);
                if !leaf.is_plane || leaf.window.is_empty() || ratio > config.bundle_ratio {
                    return;
                }
                let frames = leaf
                    .window
                    .iter()
                    .filter(|(_, points)| !points.points.is_empty())
                    .map(|(frame, points)| (*frame, points.moments))
                    .collect();
                out.push(PlaneBundle {
                    frames,
                    fixed: leaf.fixed_moments,
                });
            }
            Content::Branch(children) => {
                for child in children.iter().flatten() {
                    child.bundles(config, out);
                }
            }
        }
    }

    /// Refit planes at `poses`; move `oldest`'s points to the fixed set.
    /// Returns whether any leaf still holds window points.
    fn marginalize(
        &mut self,
        config: &WindowVoxelConfig,
        poses: &BTreeMap<u64, Isometry3<f64>>,
        oldest: Option<u64>,
    ) -> bool {
        match &mut self.content {
            Content::Leaf(leaf) => {
                if leaf.window.is_empty() {
                    return false;
                }
                let count = leaf.fixed_moments.count
                    + leaf.window.values().map(|f| f.moments.count).sum::<f64>();
                let room = leaf.fixed.len() < config.max_fixed;
                if leaf.is_plane
                    && room
                    && (count - leaf.last_count >= 5.0 || leaf.last_count <= 10.0)
                {
                    let (points, covariances) = leaf.world_points(poses);
                    if let Ok(fit) = fit_plane(&points, &covariances) {
                        leaf.plane = Some(MapPlane {
                            normal: fit.normal,
                            center: fit.centroid,
                            covariance: fit.covariance,
                            radius: fit.eigenvalues[2],
                        });
                        leaf.last_count = count;
                    }
                }
                if let Some(frame) = oldest
                    && let Some(points) = leaf.window.remove(&frame)
                    && room
                    && let Some(pose) = poses.get(&frame)
                {
                    let r = pose.rotation.to_rotation_matrix().into_inner();
                    for p in points.points {
                        let world = pose.transform_point(&p.point.into()).coords;
                        leaf.fixed_moments.push(&world);
                        leaf.fixed.push(ScanPoint {
                            point: world,
                            covariance: r * p.covariance * r.transpose(),
                        });
                    }
                }
                !leaf.window.is_empty()
            }
            Content::Branch(children) => {
                let mut active = false;
                for child in children.iter_mut().flatten() {
                    active |= child.marginalize(config, poses, oldest);
                }
                active
            }
        }
    }

    fn leaves(&self) -> usize {
        match &self.content {
            Content::Leaf(_) => 1,
            Content::Branch(children) => children.iter().flatten().map(Cell::leaves).sum(),
        }
    }
}

/// The leaf child of `parent` (a cell being split into `children`) that
/// contains `world`, created if missing.
fn child_leaf<'a>(
    children: &'a mut [Option<Cell>; 8],
    parent: &Cell,
    world: &Vector3<f64>,
) -> Option<&'a mut Leaf> {
    let octant = parent.octant(world);
    let child = children.get_mut(octant)?.get_or_insert_with(|| {
        Cell::new(
            parent.child_center(octant),
            parent.half / 2.0,
            parent.layer + 1,
        )
    });
    match &mut child.content {
        Content::Leaf(leaf) => Some(leaf),
        Content::Branch(_) => None,
    }
}

/// The roots in `active`, mutable at once: each is independent of the
/// others.
fn active_roots<'a>(
    roots: &'a mut BTreeMap<[i64; 3], Cell>,
    active: &BTreeSet<[i64; 3]>,
) -> Vec<([i64; 3], &'a mut Cell)> {
    roots
        .iter_mut()
        .filter(|(key, _)| active.contains(*key))
        .map(|(key, root)| (*key, root))
        .collect()
}

/// The map; see the module docs.
#[derive(Clone, Debug)]
pub struct WindowVoxelMap {
    config: WindowVoxelConfig,
    roots: BTreeMap<[i64; 3], Cell>,
    /// Roots holding window points.
    active: BTreeSet<[i64; 3]>,
}

impl WindowVoxelMap {
    /// An empty map.
    ///
    /// # Errors
    ///
    /// A voxel size that is not finite and positive.
    pub fn new(config: WindowVoxelConfig) -> LidarResult<Self> {
        validate_voxel_size(config.voxel_size)?;
        Ok(Self {
            config,
            roots: BTreeMap::new(),
            active: BTreeSet::new(),
        })
    }

    /// The configuration.
    pub fn config(&self) -> &WindowVoxelConfig {
        &self.config
    }

    /// Whether the map has no points.
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Number of leaves.
    pub fn leaves(&self) -> usize {
        self.roots.values().map(Cell::leaves).sum()
    }

    fn key(&self, world: &Vector3<f64>) -> [i64; 3] {
        let k = |v: f64| (v / self.config.voxel_size).floor() as i64;
        [k(world.x), k(world.y), k(world.z)]
    }

    /// Add frame `frame`'s points (body frame) at `pose`.
    pub fn insert(&mut self, frame: u64, pose: &Isometry3<f64>, points: &[ScanPoint]) {
        let size = self.config.voxel_size;
        for p in points {
            let world = pose.transform_point(&p.point.into()).coords;
            let key = self.key(&world);
            let root = self.roots.entry(key).or_insert_with(|| {
                let center = Vector3::new(key[0] as f64, key[1] as f64, key[2] as f64)
                    .add_scalar(0.5)
                    * size;
                Cell::new(center, size / 2.0, 0)
            });
            if let Some(leaf) = root.leaf_mut(&world) {
                leaf.window.entry(frame).or_default().push(*p);
                self.active.insert(key);
            }
        }
    }

    /// Re-judge the planarity of every active leaf at `poses`, splitting
    /// those that are not planar.
    pub fn recut(&mut self, poses: &BTreeMap<u64, Isometry3<f64>>) {
        let config = &self.config;
        active_roots(&mut self.roots, &self.active)
            .into_par_iter()
            .for_each(|(_, root)| root.recut(config, poses));
    }

    /// The planes for the window adjustment, from the last [`Self::recut`].
    pub fn bundles(&self) -> Vec<PlaneBundle> {
        let mut out = Vec::new();
        for key in &self.active {
            if let Some(root) = self.roots.get(key) {
                root.bundles(&self.config, &mut out);
            }
        }
        out
    }

    /// Refit the active planes at `poses` and, with `oldest`, move that
    /// frame's points into the fixed sets.
    pub fn marginalize(&mut self, poses: &BTreeMap<u64, Isometry3<f64>>, oldest: Option<u64>) {
        let config = &self.config;
        let still: Vec<[i64; 3]> = active_roots(&mut self.roots, &self.active)
            .into_par_iter()
            .filter_map(|(key, root)| root.marginalize(config, poses, oldest).then_some(key))
            .collect();
        self.active = still.into_iter().collect();
    }

    /// The plane a world point lies on, within three sigma, with the
    /// distance variance — the Voxel-SLAM match. `covariance` is the point's
    /// world covariance.
    pub fn match_point(
        &self,
        world: &Vector3<f64>,
        covariance: &Matrix3<f64>,
    ) -> Option<WindowPlaneMatch> {
        let leaf = self.roots.get(&self.key(world))?.leaf(world)?;
        if !leaf.is_plane {
            return None;
        }
        let plane = leaf.plane.as_ref()?;
        let along = plane.normal.dot(&(world - plane.center));
        let across = (world - plane.center).norm_squared() - along * along;
        if across > 9.0 * plane.radius {
            return None;
        }
        let mut j = SMatrix::<f64, 1, 6>::zeros();
        j.fixed_view_mut::<1, 3>(0, 0)
            .copy_from(&(world - plane.center).transpose());
        j.fixed_view_mut::<1, 3>(0, 3)
            .copy_from(&(-plane.normal.transpose()));
        let variance = (j * plane.covariance * j.transpose())[(0, 0)]
            + (plane.normal.transpose() * covariance * plane.normal)[(0, 0)];
        (variance.is_finite() && along.abs() < 3.0 * variance.sqrt()).then(|| WindowPlaneMatch {
            plane: plane.clone(),
            variance,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lidar::LidarError;
    use nalgebra::{Translation3, UnitQuaternion};

    fn noise() -> Matrix3<f64> {
        Matrix3::identity() * 1e-6
    }

    /// Floor (z = 0) and one wall (x = 3) of a room, as world points.
    fn room() -> Vec<Vector3<f64>> {
        let mut points = Vec::new();
        for i in 0..40 {
            for j in 0..40 {
                let (u, v) = (f64::from(i) * 0.1 - 1.0, f64::from(j) * 0.1 - 1.0);
                points.push(Vector3::new(u, v, 0.0));
                points.push(Vector3::new(3.0, u, v + 1.5));
            }
        }
        points
    }

    fn scan(pose: &Isometry3<f64>) -> Vec<ScanPoint> {
        room()
            .iter()
            .map(|w| ScanPoint {
                point: pose.inverse_transform_point(&(*w).into()).coords,
                covariance: noise(),
            })
            .collect()
    }

    fn pose(x: f64, yaw: f64) -> Isometry3<f64> {
        Isometry3::from_parts(
            Translation3::new(x, 0.1, 1.2),
            UnitQuaternion::from_euler_angles(0.01, -0.02, yaw),
        )
    }

    /// A leaf's cached frame moments are those of its points, and its total
    /// at the poses is that of the points carried to the world.
    #[test]
    fn cached_frame_moments_match_the_points() -> Result<(), Box<dyn std::error::Error>> {
        let mut map = WindowVoxelMap::new(WindowVoxelConfig::default())?;
        let (a, b) = (pose(0.0, 0.0), pose(0.3, 0.1));
        map.insert(1, &a, &scan(&a));
        map.insert(2, &b, &scan(&b));
        let poses: BTreeMap<u64, Isometry3<f64>> = [(1, a), (2, b)].into_iter().collect();
        let mut leaves = 0;
        for root in map.roots.values() {
            let Content::Leaf(leaf) = &root.content else {
                continue;
            };
            leaves += 1;
            let mut world = leaf.fixed_moments;
            for (frame, points) in &leaf.window {
                let mut summed = Moments::default();
                for p in &points.points {
                    summed.push(&p.point);
                    world.push(&poses[frame].transform_point(&p.point.into()).coords);
                }
                assert_eq!(points.moments, summed);
            }
            let total = leaf.total(&poses);
            assert_eq!(total.count, world.count);
            assert!((total.sum - world.sum).norm() < 1e-9 * (1.0 + world.sum.norm()));
            assert!((total.outer - world.outer).norm() < 1e-9 * (1.0 + world.outer.norm()));
        }
        assert!(leaves > 0);
        Ok(())
    }

    #[test]
    fn moments_follow_rigid_motion() -> Result<(), Box<dyn std::error::Error>> {
        let points = room();
        let p = pose(0.4, 0.3);
        let mut direct = Moments::default();
        let mut local = Moments::default();
        for w in &points {
            direct.push(&p.transform_point(&(*w).into()).coords);
            local.push(w);
        }
        let carried = local.transformed(&p);
        assert!((direct.sum - carried.sum).norm() < 1e-9);
        assert!((direct.outer - carried.outer).norm() < 1e-7);
        let values = Moments::default().eigenvalues();
        assert!(values.is_none());
        Ok(())
    }

    /// Two frames of a room: planes form, both frames appear in the bundles,
    /// marginalizing the first fixes its points and the planes match points
    /// on the walls and refuse points off them.
    #[test]
    fn window_map_bundles_marginalizes_and_matches() -> Result<(), Box<dyn std::error::Error>> {
        let mut map = WindowVoxelMap::new(WindowVoxelConfig::default())?;
        let poses: BTreeMap<u64, Isometry3<f64>> =
            [(0, pose(0.0, 0.0)), (1, pose(0.3, 0.1))].into();
        for (frame, p) in &poses {
            map.insert(*frame, p, &scan(p));
        }
        map.recut(&poses);
        let bundles = map.bundles();
        assert!(bundles.len() >= 10, "{} bundles", bundles.len());
        assert!(bundles.iter().any(|b| b.frames.len() == 2));
        assert!(
            map.match_point(&Vector3::new(0.05, 0.05, 0.0), &noise())
                .is_none(),
            "no plane before refit"
        );

        map.marginalize(&poses, Some(0));
        let on_floor = map
            .match_point(&Vector3::new(0.05, 0.05, 0.001), &noise())
            .ok_or("no floor match")?;
        assert!(on_floor.plane.normal.z.abs() > 0.999);
        assert!(on_floor.variance > 0.0);
        assert!(
            map.match_point(&Vector3::new(0.05, 0.05, 0.3), &noise())
                .is_none()
        );
        assert!(
            map.match_point(&Vector3::new(3.001, 0.2, 1.4), &noise())
                .is_some()
        );

        map.recut(&poses);
        let bundles = map.bundles();
        assert!(
            bundles
                .iter()
                .all(|b| b.frames.iter().all(|(f, _)| *f == 1))
        );
        assert!(bundles.iter().any(|b| b.fixed.count > 0.0));
        map.marginalize(&poses, Some(1));
        assert!(map.bundles().is_empty());
        assert!(map.leaves() >= 10);
        Ok(())
    }

    /// A non-planar root (a corner) splits into planar children.
    #[test]
    fn a_corner_splits_into_planes() -> Result<(), Box<dyn std::error::Error>> {
        let mut map = WindowVoxelMap::new(WindowVoxelConfig {
            voxel_size: 8.0,
            ..WindowVoxelConfig::default()
        })?;
        let p = pose(0.0, 0.0);
        let poses: BTreeMap<u64, Isometry3<f64>> = [(0, p)].into();
        map.insert(0, &p, &scan(&p));
        let roots = map.leaves();
        map.recut(&poses);
        assert!(
            map.leaves() > roots,
            "{} leaves from {roots} roots",
            map.leaves()
        );
        assert!(!map.bundles().is_empty());
        assert!(
            WindowVoxelMap::new(WindowVoxelConfig {
                voxel_size: 0.0,
                ..WindowVoxelConfig::default()
            })
            .is_err()
        );
        let rejected = WindowVoxelMap::new(WindowVoxelConfig {
            voxel_size: f64::NAN,
            ..WindowVoxelConfig::default()
        })
        .err();
        assert!(matches!(
            rejected,
            Some(LidarError::InvalidVoxelSize { .. })
        ));
        Ok(())
    }
}

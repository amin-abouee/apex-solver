//! Plane fitting with uncertainty: PCA over a point set, and the covariance of
//! the fitted plane propagated from the points' own covariances (VoxelMap,
//! Yuan et al., RA-L 2022; the map plane model of FAST-LIVO2).
//!
//! The plane is `(n, q)`: unit normal `n` (the eigenvector of the smallest
//! scatter eigenvalue) and centroid `q`, so `nᵀ·x + d = 0` with `d = −nᵀ·q`.
//! With `A = (1/N)·Σ (pᵢ − q)(pᵢ − q)ᵀ = Σₖ λₖ uₖ uₖᵀ`, `λ₀ ≤ λ₁ ≤ λ₂`,
//! first-order eigenvector perturbation gives, per point,
//!
//! ```text
//! ∂n/∂pᵢ = Σ_{m=1,2} uₘ·[((pᵢ−q)·u₀)·uₘᵀ + ((pᵢ−q)·uₘ)·u₀ᵀ] / (N·(λ₀ − λₘ))
//! ∂q/∂pᵢ = I/N
//! Σ_(n,q) = Σᵢ Jᵢ·Σᵢ·Jᵢᵀ,       Jᵢ = [∂n/∂pᵢ ; ∂q/∂pᵢ]   (6 × 3)
//! ```

use nalgebra::{Matrix3, SMatrix, SymmetricEigen, Vector2, Vector3};

/// Smallest accepted gap between the two smallest eigenvalues: below it the
/// normal is undefined (a line or a blob, not a plane).
const MIN_EIGEN_GAP: f64 = 1e-12;

/// Result of a plane fit.
pub type PlaneResult<T> = Result<T, PlaneError>;

/// Errors from [`fit_plane`].
///
/// A fit runs once per voxel, so these are expected per-element outcomes:
/// returned unlogged, the caller decides.
#[derive(Debug, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum PlaneError {
    /// A plane needs at least three points.
    #[error("a plane needs at least 3 points, got {count}")]
    TooFewPoints { count: usize },
    /// One covariance per point is required.
    #[error("{points} points but {covariances} covariances")]
    CovarianceCountMismatch { points: usize, covariances: usize },
    /// A point or covariance holds a non-finite value.
    #[error("non-finite point or covariance")]
    NonFinite,
    /// The two smallest scatter eigenvalues coincide: no unique normal.
    #[error("degenerate point set: no unique normal")]
    Degenerate,
}

/// A fitted plane with its uncertainty.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneFit {
    /// Unit normal (sign arbitrary).
    pub normal: Vector3<f64>,
    /// Centroid of the points.
    pub centroid: Vector3<f64>,
    /// Scatter eigenvalues, ascending; `√λ₀` is the RMS thickness.
    pub eigenvalues: [f64; 3],
    /// Covariance of `(n, q)`: normal block first, then centroid.
    pub covariance: SMatrix<f64, 6, 6>,
    /// Number of points fitted.
    pub count: usize,
}

impl PlaneFit {
    /// The plane offset `d` in `nᵀ·x + d = 0`.
    pub fn offset(&self) -> f64 {
        -self.normal.dot(&self.centroid)
    }

    /// Signed distance of `point` from the plane.
    pub fn signed_distance(&self, point: &Vector3<f64>) -> f64 {
        self.normal.dot(&(point - self.centroid))
    }

    /// RMS distance of the fitted points from the plane, `√λ₀`.
    pub fn thickness(&self) -> f64 {
        self.eigenvalues[0].max(0.0).sqrt()
    }

    /// Whether the points are thin across the plane: RMS thickness at most
    /// `max_thickness`, and spread in both in-plane directions at least
    /// `ratio` times the thickness.
    pub fn is_planar(&self, max_thickness: f64, ratio: f64) -> bool {
        let thickness = self.thickness();
        thickness <= max_thickness && self.eigenvalues[1].max(0.0).sqrt() >= ratio * thickness
    }
}

/// Fit a plane to `points`, each with its `3×3` covariance, and propagate the
/// point covariances to the plane's `(n, q)` covariance.
///
/// # Errors
///
/// Fewer than three points, a covariance count that does not match, non-finite
/// input, or a degenerate (line- or blob-like) point set.
pub fn fit_plane(
    points: &[Vector3<f64>],
    covariances: &[Matrix3<f64>],
) -> Result<PlaneFit, PlaneError> {
    let count = points.len();
    if count < 3 {
        return Err(PlaneError::TooFewPoints { count });
    }
    if covariances.len() != count {
        return Err(PlaneError::CovarianceCountMismatch {
            points: count,
            covariances: covariances.len(),
        });
    }
    let finite = points.iter().all(|p| p.iter().all(|v| v.is_finite()))
        && covariances.iter().all(|c| c.iter().all(|v| v.is_finite()));
    if !finite {
        return Err(PlaneError::NonFinite);
    }

    let n = count as f64;
    let Some((centroid, eigenvalues, axes)) = pca(points) else {
        return Err(PlaneError::Degenerate);
    };
    let normal = axes[0];
    let mut covariance = SMatrix::<f64, 6, 6>::zeros();
    for (point, point_covariance) in points.iter().zip(covariances) {
        let jacobian = point_jacobian(point, &centroid, &axes, &eigenvalues, n);
        covariance += jacobian * point_covariance * jacobian.transpose();
    }
    Ok(PlaneFit {
        normal,
        centroid,
        eigenvalues,
        covariance,
        count,
    })
}

/// Centroid, ascending scatter eigenvalues and their unit eigenvectors.
type Pca = (Vector3<f64>, [f64; 3], [Vector3<f64>; 3]);

/// PCA core shared by [`fit_plane`] and [`fit_plane_pca`]: the centroid, the
/// scatter eigenvalues in ascending order and their unit eigenvectors.
/// `None` when the two smallest eigenvalues are closer than `MIN_EIGEN_GAP`
/// (no unique normal). The caller guarantees at least three points.
fn pca(points: &[Vector3<f64>]) -> Option<Pca> {
    let n = points.len() as f64;
    let centroid = points.iter().sum::<Vector3<f64>>() / n;
    let scatter = points
        .iter()
        .map(|p| (p - centroid) * (p - centroid).transpose())
        .sum::<Matrix3<f64>>()
        / n;
    if !centroid.iter().all(|v| v.is_finite()) || !scatter.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eigen = SymmetricEigen::new(scatter);
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    let eigenvalues = order.map(|k| eigen.eigenvalues[k]);
    let axes: [Vector3<f64>; 3] = order.map(|k| eigen.eigenvectors.column(k).into_owned());
    let gap = eigenvalues[1] - eigenvalues[0];
    if !gap.is_finite() || gap < MIN_EIGEN_GAP {
        return None;
    }
    Some((centroid, eigenvalues, axes))
}

/// The best-fit plane `(n, q)` of `points`: unit normal of the least scatter
/// and the centroid, without uncertainty and without the finiteness checks of
/// [`fit_plane`] (same PCA core, so the normal and centroid are identical
/// whenever both succeed). `None` for fewer than three points or no unique
/// normal.
pub fn fit_plane_pca(points: &[Vector3<f64>]) -> Option<(Vector3<f64>, Vector3<f64>)> {
    if points.len() < 3 {
        return None;
    }
    let (centroid, _, axes) = pca(points)?;
    Some((axes[0], centroid))
}

/// `[∂n/∂p ; ∂q/∂p]` for one point of the fit.
fn point_jacobian(
    point: &Vector3<f64>,
    centroid: &Vector3<f64>,
    axes: &[Vector3<f64>; 3],
    eigenvalues: &[f64; 3],
    n: f64,
) -> SMatrix<f64, 6, 3> {
    let offset = point - centroid;
    let u0 = axes[0];
    let d_normal = (1..3)
        .map(|m| {
            let um = axes[m];
            um * (offset.dot(&u0) * um.transpose() + offset.dot(&um) * u0.transpose())
                / (n * (eigenvalues[0] - eigenvalues[m]))
        })
        .sum::<Matrix3<f64>>();
    let mut jacobian = SMatrix::<f64, 6, 3>::zeros();
    jacobian.fixed_view_mut::<3, 3>(0, 0).copy_from(&d_normal);
    jacobian
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&(Matrix3::identity() / n));
    jacobian
}

/// An oriented 3D plane `normal · p + offset_m = 0` (`||normal|| = 1`, oriented
/// toward the origin so `normal · centroid <= 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientedPlane {
    /// Unit plane normal.
    pub normal: Vector3<f64>,
    /// Plane offset `d` in `n · p + d = 0`, metres.
    pub offset_m: f64,
}

impl OrientedPlane {
    /// Build a unit-normal plane oriented toward the sensor origin (`normal · point <= 0`).
    pub fn from_point_and_normal(point: Vector3<f64>, normal: Vector3<f64>) -> Option<Self> {
        let norm = normal.norm();
        if !(norm.is_finite() && norm > 1e-12) || !point.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut n = normal / norm;
        if n.dot(&point) > 0.0 {
            n = -n;
        }
        let offset_m = -n.dot(&point);
        Some(Self {
            normal: n,
            offset_m,
        })
    }

    /// Signed point-to-plane distance `n · p + d`, metres.
    pub fn signed_distance(&self, point: &Vector3<f64>) -> f64 {
        self.normal.dot(point) + self.offset_m
    }
}

/// A 3D line represented by one point on the line and an oriented unit direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientedLine3D {
    /// Any point on the line.
    pub point: Vector3<f64>,
    /// Unit direction vector along the line.
    pub direction: Vector3<f64>,
}

impl OrientedLine3D {
    /// Build a normalized oriented line from two distinct points `a -> b`.
    pub fn from_segment(a: Vector3<f64>, b: Vector3<f64>) -> Option<Self> {
        let d = b - a;
        let norm = d.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return None;
        }
        Some(Self {
            point: (a + b) * 0.5,
            direction: d / norm,
        })
    }

    /// Euclidean point-to-line distance, metres.
    pub fn distance(&self, p: &Vector3<f64>) -> f64 {
        let diff = p - self.point;
        let proj = diff - self.direction * diff.dot(&self.direction);
        proj.norm()
    }
}

/// Fit an [`OrientedPlane`] to `points` via PCA with two IRLS trimming rounds.
pub fn fit_plane_irls(
    points: &[Vector3<f64>],
    inlier_m: f64,
) -> Option<(OrientedPlane, Vec<Vector3<f64>>)> {
    if points.len() < 3 || !inlier_m.is_finite() || inlier_m <= 0.0 {
        return None;
    }
    let mut buf: Vec<Vector3<f64>> = Vec::new();
    let mut next: Vec<Vector3<f64>> = Vec::with_capacity(points.len());
    let mut best_plane = None;
    for round in 0..3 {
        let active = if round == 0 { points } else { &buf };
        if active.len() < 3 {
            break;
        }
        let (mean, eigenvalues, axes) = pca(active)?;
        let _ = eigenvalues;
        let plane = OrientedPlane::from_point_and_normal(mean, axes[0])?;
        next.clear();
        next.extend(
            points
                .iter()
                .copied()
                .filter(|p| plane.signed_distance(p).abs() <= inlier_m),
        );
        if next.len() < 3 {
            break;
        }
        best_plane = Some(plane);
        let unchanged = next.len() == active.len();
        std::mem::swap(&mut buf, &mut next);
        if unchanged {
            break;
        }
    }
    best_plane.filter(|_| buf.len() >= 3).map(|p| (p, buf))
}

/// Minimum-area enclosing 2D axis-aligned rectangle after rotating by `angle_rad`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnclosingRect2D {
    /// Rotation angle minimizing enclosed box area, radians.
    pub angle_rad: f64,
    /// Minimum rotated `u` coordinate.
    pub u_min: f64,
    /// Maximum rotated `u` coordinate.
    pub u_max: f64,
    /// Minimum rotated `v` coordinate.
    pub v_min: f64,
    /// Maximum rotated `v` coordinate.
    pub v_max: f64,
}

/// Search `[-max_angle_rad, +max_angle_rad]` across `2 * half_steps + 1` steps
/// for the rectangle orientation minimizing bounding-box area.
pub fn fit_enclosing_rectangle_2d(
    points_2d: &[Vector2<f64>],
    max_angle_rad: f64,
    half_steps: usize,
) -> Option<EnclosingRect2D> {
    if points_2d.is_empty() || half_steps == 0 || !max_angle_rad.is_finite() || max_angle_rad <= 0.0
    {
        return None;
    }
    let half = half_steps as isize;
    let step_rad = max_angle_rad / half_steps as f64;
    let mut best_angle = 0.0_f64;
    let mut best_area = f64::INFINITY;
    let mut best_bounds = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for step in -half..=half {
        let ang = step as f64 * step_rad;
        let (sa, ca) = ang.sin_cos();
        let (mut u_min, mut u_max, mut v_min, mut v_max) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for p in points_2d {
            let u = ca * p.x + sa * p.y;
            let v = -sa * p.x + ca * p.y;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        let area = (u_max - u_min) * (v_max - v_min);
        if area < best_area {
            best_area = area;
            best_angle = ang;
            best_bounds = (u_min, u_max, v_min, v_max);
        }
    }
    if !best_area.is_finite() {
        return None;
    }
    Some(EnclosingRect2D {
        angle_rad: best_angle,
        u_min: best_bounds.0,
        u_max: best_bounds.1,
        v_min: best_bounds.2,
        v_max: best_bounds.3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tilted, slightly bumpy 5 × 4 grid around `(1, 2, 3)`.
    fn patch() -> Vec<Vector3<f64>> {
        let normal = Vector3::new(0.2, -0.3, 0.93).normalize();
        let a = normal.cross(&Vector3::x()).normalize();
        let b = normal.cross(&a);
        (0..5)
            .flat_map(|i| (0..4).map(move |j| (i, j)))
            .map(|(i, j)| {
                let bump = 0.01 * f64::from((i * 7 + j * 3) % 5) - 0.02;
                Vector3::new(1.0, 2.0, 3.0)
                    + a * (0.2 * f64::from(i) - 0.4)
                    + b * (0.25 * f64::from(j) - 0.35)
                    + normal * bump
            })
            .collect()
    }

    fn isotropic(count: usize, variance: f64) -> Vec<Matrix3<f64>> {
        vec![Matrix3::identity() * variance; count]
    }

    #[test]
    fn a_noise_free_plane_is_recovered() -> Result<(), PlaneError> {
        let normal = Vector3::new(0.0, 0.6, 0.8);
        let points: Vec<Vector3<f64>> = (0..12)
            .map(|k| {
                let (x, y) = (f64::from(k % 4), f64::from(k / 4));
                Vector3::new(x, 0.8 * y, -0.6 * y) + normal * 2.0
            })
            .collect();
        let fit = fit_plane(&points, &isotropic(12, 1e-4))?;
        assert!(fit.normal.dot(&normal).abs() > 1.0 - 1e-12);
        assert!((fit.offset().abs() - 2.0).abs() < 1e-12);
        assert!(points.iter().all(|p| fit.signed_distance(p).abs() < 1e-12));
        assert!(fit.thickness() < 1e-7);
        assert!(fit.is_planar(0.01, 3.0));
        assert_eq!(fit.count, 12);
        Ok(())
    }

    /// The propagated normal Jacobian matches finite differences of the fit.
    #[test]
    fn the_normal_jacobian_matches_finite_differences() -> Result<(), PlaneError> {
        const EPS: f64 = 1e-7;
        let points = patch();
        let fit = fit_plane(&points, &isotropic(points.len(), 1e-4))?;
        let axes = {
            let eigen = SymmetricEigen::new(
                points
                    .iter()
                    .map(|p| (p - fit.centroid) * (p - fit.centroid).transpose())
                    .sum::<Matrix3<f64>>()
                    / points.len() as f64,
            );
            let mut order = [0, 1, 2];
            order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
            order.map(|k| eigen.eigenvectors.column(k).into_owned())
        };
        for index in [0, 7, 19] {
            let analytic = point_jacobian(
                &points[index],
                &fit.centroid,
                &axes,
                &fit.eigenvalues,
                points.len() as f64,
            );
            for axis in 0..3 {
                let moved = |sign: f64| -> Result<PlaneFit, PlaneError> {
                    let mut p = points.clone();
                    p[index][axis] += sign * EPS;
                    fit_plane(&p, &isotropic(p.len(), 1e-4))
                };
                let (plus, minus) = (moved(1.0)?, moved(-1.0)?);
                // Align eigenvector signs with the reference fit.
                let align = |v: Vector3<f64>| if v.dot(&axes[0]) < 0.0 { -v } else { v };
                let fd_normal = (align(plus.normal) - align(minus.normal)) / (2.0 * EPS);
                let fd_centroid = (plus.centroid - minus.centroid) / (2.0 * EPS);
                for row in 0..3 {
                    let a = analytic[(row, axis)];
                    assert!(
                        (fd_normal[row] - a).abs() < 1e-5,
                        "∂n{row}/∂p{axis}: {} vs {a}",
                        fd_normal[row]
                    );
                    assert!((fd_centroid[row] - analytic[(3 + row, axis)]).abs() < 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn plane_uncertainty_shrinks_with_more_points_and_grows_with_noise() -> Result<(), PlaneError> {
        let points = patch();
        let quiet = fit_plane(&points, &isotropic(points.len(), 1e-4))?;
        let noisy = fit_plane(&points, &isotropic(points.len(), 1e-2))?;
        assert!(noisy.covariance.trace() > quiet.covariance.trace());
        let dense: Vec<Vector3<f64>> = points.iter().chain(points.iter()).copied().collect();
        let more = fit_plane(&dense, &isotropic(dense.len(), 1e-4))?;
        let centroid_var = |f: &PlaneFit| f.covariance.fixed_view::<3, 3>(3, 3).trace();
        assert!(centroid_var(&more) < centroid_var(&quiet));
        // Symmetric and positive semi-definite.
        assert!((quiet.covariance - quiet.covariance.transpose()).norm() < 1e-15);
        assert!(SymmetricEigen::new(quiet.covariance).eigenvalues.min() > -1e-15);
        Ok(())
    }

    #[test]
    fn thick_or_elongated_sets_are_not_planar() -> Result<(), PlaneError> {
        let fit = fit_plane(&patch(), &isotropic(20, 1e-4))?;
        assert!(fit.is_planar(0.05, 3.0));
        assert!(!fit.is_planar(0.001, 3.0));
        assert!(!fit.is_planar(0.05, 1e6));
        Ok(())
    }

    #[test]
    fn bad_inputs_are_rejected() {
        let p = patch();
        assert_eq!(
            fit_plane(&p[..2], &isotropic(2, 1e-4)),
            Err(PlaneError::TooFewPoints { count: 2 })
        );
        assert_eq!(
            fit_plane(&p, &isotropic(3, 1e-4)),
            Err(PlaneError::CovarianceCountMismatch {
                points: 20,
                covariances: 3
            })
        );
        let mut nan = p.clone();
        nan[4].x = f64::NAN;
        assert_eq!(
            fit_plane(&nan, &isotropic(20, 1e-4)),
            Err(PlaneError::NonFinite)
        );
        let line: Vec<Vector3<f64>> = (0..6).map(|k| Vector3::x() * f64::from(k)).collect();
        assert_eq!(
            fit_plane(&line, &isotropic(6, 1e-4)),
            Err(PlaneError::Degenerate)
        );
    }

    #[test]
    fn irls_plane_rejects_outliers_and_enclosing_rect_recovers_angle() {
        let mut pts = patch();
        // Inject two off-plane outliers beyond `0.05` m that do not dominate initial PCA.
        let n = Vector3::new(0.2, -0.3, 0.93).normalize();
        pts.push(Vector3::new(1.0, 2.0, 3.0) + n * 0.25);
        pts.push(Vector3::new(1.0, 2.0, 3.0) - n * 0.25);
        let fit = fit_plane_irls(&pts, 0.05);
        assert!(fit.is_some());
        if let Some((plane, inliers)) = fit {
            assert_eq!(inliers.len(), 20);
            assert!(
                inliers
                    .iter()
                    .all(|p| plane.signed_distance(p).abs() <= 0.05)
            );
        }

        let angle = 12.0_f64.to_radians();
        let (sa, ca) = angle.sin_cos();
        let mut rect_pts = Vec::new();
        for ix in 0..8 {
            for iy in 0..5 {
                let u = -0.4 + 0.1 * f64::from(ix);
                let v = -0.2 + 0.1 * f64::from(iy);
                rect_pts.push(Vector2::new(ca * u - sa * v, sa * u + ca * v));
            }
        }
        let rect = fit_enclosing_rectangle_2d(&rect_pts, 25.0_f64.to_radians(), 100);
        assert!(rect.is_some());
        if let Some(r) = rect {
            assert!((r.angle_rad - angle).abs() < 0.5_f64.to_radians());
            assert!((r.u_max - r.u_min - 0.7).abs() < 0.05);
            assert!((r.v_max - r.v_min - 0.4).abs() < 0.05);
        }
    }

    #[test]
    fn pca_fit_shares_the_core_of_fit_plane() -> Result<(), PlaneError> {
        let points: Vec<Vector3<f64>> = (0..40)
            .map(|k| {
                let (a, b) = (f64::from(k % 8) * 0.13, f64::from(k / 8) * 0.21);
                Vector3::new(a, b, 0.4 + 0.01 * f64::from(k % 3))
            })
            .collect();
        let covariances = vec![Matrix3::identity() * 1e-4; points.len()];
        let fit = fit_plane(&points, &covariances)?;
        let (normal, centroid) = fit_plane_pca(&points).ok_or(PlaneError::Degenerate)?;
        assert_eq!(normal, fit.normal);
        assert_eq!(centroid, fit.centroid);
        assert!(fit_plane_pca(&points[..2]).is_none());
        Ok(())
    }

    #[test]
    fn non_finite_and_degenerate_inputs_are_rejected_across_fitters() {
        let nan_pts = vec![
            Vector3::new(f64::NAN, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ];
        assert!(fit_plane_pca(&nan_pts).is_none());
        assert!(fit_plane_irls(&nan_pts, 0.05).is_none());

        let line: Vec<Vector3<f64>> = (0..5).map(|k| Vector3::x() * f64::from(k)).collect();
        assert!(fit_plane_irls(&line, 0.05).is_none());

        // Scattered points with no 3-point inlier slab must yield None, not <3 inliers.
        let scattered = vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(10.0, 0.0, 0.0),
            Vector3::new(0.0, 10.0, 0.0),
            Vector3::new(0.0, 0.0, 10.0),
        ];
        assert!(fit_plane_irls(&scattered, 0.01).is_none());

        assert!(fit_enclosing_rectangle_2d(&[Vector2::new(f64::NAN, 0.0)], 0.5, 10).is_none());
    }
}

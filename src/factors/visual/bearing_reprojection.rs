//! Angular (bearing-vector) reprojection of fixed world points, over a single
//! camera-from-world pose.
//!
//! Every `(point, bearing)` correspondence contributes the 3-D cross-product
//! residual
//!
//! ```text
//! e_i(T) = b_i × normalize(R p_i + t)          ∈ R³
//! ```
//!
//! with `T = (R, t)` the **camera-from-world** pose and `b_i` the measured unit
//! bearing in the camera frame. All `N` residuals form one `3N`-row block over
//! one `SE3` variable.
//!
//! This is a new type rather than a configuration of existing ones:
//! [`BearingFactor`](crate::factors::ranging::BearingFactor) and
//! [`InverseDepthBearingFactor`](super::InverseDepthBearingFactor) both
//! measure a 2-D difference `Eᵀ(n_est − n_meas)` in the tangent plane at the
//! measurement, with a landmark (or inverse-range) variable and a
//! square-root information. This factor has fixed points, a pose-only
//! variable, no weighting and an unprojected 3-D residual that is zero when the
//! bearing and the point direction are parallel, and does not depend on the
//! sign convention of a tangent basis.
//!
//! # Jacobian
//!
//! Analytic. With `q = R p + t`, `n = q/|q|` and the right perturbation
//! `T' = T ∘ Exp(ρ, θ)` (first order `q' = q + Rρ − R[p]ₓθ`):
//!
//! ```text
//! ∂e/∂ξ = [b]ₓ · (I − n nᵀ)/|q| · [ R , −R [p]ₓ ]        (3 × 6)
//! ```
//!
//! # Cheirality is not enforced
//!
//! The residual `b × n` is zero when the point direction `n` is parallel *or
//! antiparallel* to the bearing: a point behind the camera that lies on the
//! bearing's line, on the wrong side, has zero residual too. Nothing here
//! penalises a negative depth, so keep the initial pose close enough that the
//! points start in front of the camera, or check depths afterwards.
//!
//! A point at the camera centre (`|q|` below `1e-12`) has no ray to compare:
//! its residual and Jacobian are both zero.

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, SMatrix, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::math::skew;
use crate::factors::{Factor, FactorError, FactorResult};

/// A point closer to the camera centre than this has no defined ray.
const NEAR_ZERO: f64 = 1e-12;

/// Residual `b × normalize(R·p + t)` and its `3 × 6` Jacobian; `None` for a
/// point at the camera centre.
fn point_residual(
    r: &Matrix3<f64>,
    t: &Vector3<f64>,
    point: &Vector3<f64>,
    bearing: &Vector3<f64>,
) -> Option<(Vector3<f64>, SMatrix<f64, 3, 6>)> {
    let q = r * point + t;
    let norm = q.norm();
    if norm < NEAR_ZERO {
        return None;
    }
    let n = q / norm;
    let de_dq = skew(bearing) * ((Matrix3::identity() - n * n.transpose()) / norm);
    let mut jac = SMatrix::<f64, 3, 6>::zeros();
    jac.fixed_view_mut::<3, 3>(0, 0).copy_from(&(de_dq * r));
    jac.fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(-(de_dq * r * skew(point))));
    Some((bearing.cross(&n), jac))
}

/// Angular reprojection of fixed world points under one camera-from-world
/// `SE3` pose; `3 · N` residual rows.
///
/// The residual is zero when a point is parallel **or antiparallel** to its
/// bearing; cheirality is not enforced (see the module docs). Read the data
/// back through [`points`](Self::points) and [`bearings`](Self::bearings).
#[derive(Clone)]
pub struct BearingReprojectionFactor {
    points: Vec<Vector3<f64>>,
    bearings: Vec<Vector3<f64>>,
}

impl BearingReprojectionFactor {
    /// Create the factor from `(point, bearing)` correspondences.
    ///
    /// # Errors
    ///
    /// The lists are empty or differ in length.
    pub fn new(points: Vec<Vector3<f64>>, bearings: Vec<Vector3<f64>>) -> FactorResult<Self> {
        const FACTOR: &str = "BearingReprojectionFactor";
        crate::factors::common::validate::expect_at_least(FACTOR, "point list", points.len(), 1)?;
        if points.len() != bearings.len() {
            return Err(FactorError::DimensionMismatch {
                factor: FACTOR,
                what: "bearing list",
                expected: points.len(),
                actual: bearings.len(),
            }
            .log());
        }
        Ok(Self { points, bearings })
    }

    /// Number of correspondences.
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// The world points.
    pub fn points(&self) -> &[Vector3<f64>] {
        &self.points
    }

    /// The measured unit bearings in the camera frame, one per point.
    pub fn bearings(&self) -> &[Vector3<f64>] {
        &self.bearings
    }
}

impl Factor for BearingReprojectionFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 1, "BearingReprojectionFactor expects 1 pose");
        debug_assert_eq!(params[0].len(), 7, "params[0] must be SE3 (7D)");

        let pose = SE3::from_param_slice(params[0]);
        let r = pose.rotation_so3().rotation_matrix();
        let t = pose.translation();
        for (i, (point, bearing)) in self.points.iter().zip(&self.bearings).enumerate() {
            let (e, block) = point_residual(&r, &t, point, bearing)
                .unwrap_or_else(|| (Vector3::zeros(), SMatrix::zeros()));
            residual[3 * i..3 * i + 3].copy_from_slice(e.as_slice());
            if let Some(jac) = jacobian.as_mut() {
                for row in 0..3 {
                    for col in 0..6 {
                        *jac.rb_mut().get_mut(3 * i + row, col) = block[(row, col)];
                    }
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3 * self.points.len()
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3 * self.points.len(), 6)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        crate::factors::common::validate::expect_block_sizes(
            variables,
            &[SE3::REP_SIZE],
            "BearingReprojectionFactor",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{
        Block, bit_parity, evaluate, finite_diff_jacobian_parity,
    };
    use nalgebra::UnitQuaternion;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn pose(t: Vector3<f64>, angles: (f64, f64, f64)) -> SE3 {
        SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::from(t),
            UnitQuaternion::from_euler_angles(angles.0, angles.1, angles.2),
        ))
    }

    fn cube_points() -> Vec<Vector3<f64>> {
        let mut out = Vec::new();
        for x in [-1.0, 1.0] {
            for y in [-1.0, 1.0] {
                for z in [-1.0, 1.0] {
                    out.push(Vector3::new(x, y, z));
                }
            }
        }
        out
    }

    fn bearings_of(pose: &SE3, points: &[Vector3<f64>]) -> Vec<Vector3<f64>> {
        let r = pose.rotation_so3().rotation_matrix();
        let t = pose.translation();
        points.iter().map(|p| (r * p + t).normalize()).collect()
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences() -> TestResult {
        let bearing = Vector3::new(0.3, -0.2, 1.0).normalize();
        let cases = [
            pose(Vector3::new(0.1, -0.2, 8.0), (0.2, 0.5, 0.1)),
            pose(Vector3::new(-1.0, 0.5, 3.0), (-0.7, 0.1, 0.4)),
            pose(Vector3::new(0.3, 0.3, 0.5), (0.0, 0.0, -0.6)),
        ];
        let points = cube_points();
        let factor = BearingReprojectionFactor::new(points.clone(), vec![bearing; points.len()])?;
        for probe in &cases {
            finite_diff_jacobian_parity(&factor, &[Block::lie::<SE3>(probe)], 1e-6)?;
        }
        Ok(())
    }

    #[test]
    fn zero_residual_at_the_true_pose() -> TestResult {
        let truth = pose(Vector3::new(0.1, -0.2, 6.0), (0.2, 0.5, 0.1));
        let points = cube_points();
        let factor = BearingReprojectionFactor::new(points.clone(), bearings_of(&truth, &points))?;
        let (residual, _) = evaluate(&factor, &[truth.as_param_slice()]);
        assert_eq!(residual.len(), 3 * points.len());
        assert!(residual.iter().all(|v| v.abs() < 1e-14));
        Ok(())
    }

    #[test]
    fn camera_centre_gives_zero_residual_and_jacobian() -> TestResult {
        // The camera sits at the world point: R p + t = 0.
        let cam = pose(Vector3::new(0.0, 0.0, -2.0), (0.0, 0.0, 0.0));
        let factor = BearingReprojectionFactor::new(
            vec![Vector3::new(0.0, 0.0, 2.0)],
            vec![Vector3::new(0.0, 0.0, 1.0)],
        )?;
        let (residual, jacobian) = evaluate(&factor, &[cam.as_param_slice()]);
        assert!(residual.iter().all(|v| *v == 0.0));
        assert!(jacobian.iter().all(|v| *v == 0.0));
        Ok(())
    }

    #[test]
    fn constructor_rejects_empty_and_mismatched_lists() {
        assert!(BearingReprojectionFactor::new(vec![], vec![]).is_err());
        assert!(BearingReprojectionFactor::new(vec![Vector3::z()], vec![]).is_err());
    }

    /// The pre-move apex-cv `point_residual`, kept verbatim (apex-cv guarded
    /// with `tol::NEAR_ZERO`, which is `1e-12`).
    fn original_point_residual(
        r: &Matrix3<f64>,
        t: &Vector3<f64>,
        point: &Vector3<f64>,
        bearing: &Vector3<f64>,
    ) -> Option<(Vector3<f64>, SMatrix<f64, 3, 6>)> {
        let q = r * point + t;
        let norm = q.norm();
        if norm < 1e-12 {
            return None;
        }
        let n = q / norm;
        let de_dq = skew(bearing) * ((Matrix3::identity() - n * n.transpose()) / norm);
        let mut jac = SMatrix::<f64, 3, 6>::zeros();
        jac.fixed_view_mut::<3, 3>(0, 0).copy_from(&(de_dq * r));
        jac.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-(de_dq * r * skew(point))));
        Some((bearing.cross(&n), jac))
    }

    /// The pre-move apex-cv factor, kept verbatim for bit parity.
    struct Original {
        points: Vec<Vector3<f64>>,
        bearings: Vec<Vector3<f64>>,
    }

    impl Factor for Original {
        fn linearize(
            &self,
            params: &[&[f64]],
            residual: &mut [f64],
            mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
        ) {
            let pose = SE3::from_param_slice(params[0]);
            let r = pose.rotation_so3().rotation_matrix();
            let t = pose.translation();
            for (i, (point, bearing)) in self.points.iter().zip(&self.bearings).enumerate() {
                let (e, block) = original_point_residual(&r, &t, point, bearing)
                    .unwrap_or_else(|| (Vector3::zeros(), SMatrix::zeros()));
                residual[3 * i..3 * i + 3].copy_from_slice(e.as_slice());
                if let Some(jac) = jacobian.as_mut() {
                    for row in 0..3 {
                        for col in 0..6 {
                            *jac.rb_mut().get_mut(3 * i + row, col) = block[(row, col)];
                        }
                    }
                }
            }
        }
        fn residual_dim(&self) -> usize {
            3 * self.points.len()
        }
        fn jacobian_shape(&self) -> (usize, usize) {
            (3 * self.points.len(), 6)
        }
    }

    /// Residual and Jacobian equal the apex-cv original bit for bit, including
    /// the camera-centre fallback.
    #[test]
    fn bit_equal_to_the_apex_cv_original() -> TestResult {
        let truth = pose(Vector3::new(0.1, -0.2, 6.0), (0.2, 0.5, 0.1));
        let mut points = cube_points();
        points.push(Vector3::new(0.0, 0.0, 0.0));
        let mut bearings = bearings_of(&truth, &points);
        bearings.rotate_left(1);
        let probe = pose(Vector3::new(0.15, -0.1, 6.2), (0.18, 0.48, 0.12));
        let old = Original {
            points: points.clone(),
            bearings: bearings.clone(),
        };
        let new = BearingReprojectionFactor::new(points, bearings)?;
        bit_parity(&old, &new, &[probe.as_param_slice()])?;
        Ok(())
    }
}

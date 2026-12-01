//! Angular (bearing-vector) reprojection of fixed world points, over a single
//! camera-in-world pose.
//!
//! Every `(point, bearing)` correspondence contributes the 3-D cross-product
//! residual
//!
//! ```text
//! q_i     = T_wc⁻¹ ⊙ p_i                        (the point in the camera frame)
//! e_i(T)  = b_i × normalize(q_i)                ∈ R³
//! ```
//!
//! with `T_wc` the **camera-in-world** pose (the repository convention for
//! poses, `p_world = T_wc ⊙ p_camera`) and `b_i` the measured unit bearing in
//! the camera frame. All `N` residuals form one `3N`-row block over one `SE3`
//! variable.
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
//! Analytic, in `SE3`'s right-perturbation tangent `[δρ, δθ]` (`T' = T · Exp(δξ)`).
//! With `q = R_wcᵀ(p − t_wc)`, `n = q/|q|`, under `T_wc' = T_wc · Exp(δρ, δθ)`
//! we have `∂q/∂δρ = −I₃` and `∂q/∂δθ = [q]×`, so
//!
//! ```text
//! ∂e/∂q  = [b]× (I₃ − n nᵀ) / |q|
//! ∂e/∂δρ = −∂e/∂q,     ∂e/∂δθ = (∂e/∂q) [q]×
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
//! # Degenerate point
//!
//! A point at the camera centre (`|q|` below `1e-12`) has no ray to compare.
//! Its residual is the constant [`DEGENERATE_RESIDUAL`], a unit-norm vector
//! (the largest value `|b × n|` can take), with a zero Jacobian: the optimiser
//! gains nothing by moving the camera onto a point, unlike a zero residual
//! that would make the camera centre a free minimum.

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::math::skew;
use crate::factors::common::validate::{
    expect_at_least, expect_block_sizes, expect_finite, expect_unit_bearings,
};
use crate::factors::{Factor, FactorError, FactorResult};

/// A point closer to the camera centre than this has no defined ray.
const NEAR_ZERO: f64 = 1e-12;

/// Constant residual of a point at the camera centre: unit norm, the bound of
/// `|b × n|`, so a degenerate point never costs less than a valid one.
pub const DEGENERATE_RESIDUAL: [f64; 3] = [
    std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
    0.0,
];

/// Angular reprojection of fixed world points under one camera-in-world
/// `SE3` pose `T_wc`; `3 · N` residual rows.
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
    /// Create the factor from `(world point, camera-frame unit bearing)`
    /// correspondences. The variable it is registered with is the
    /// camera-in-world pose `T_wc` (`SE3`).
    ///
    /// # Errors
    ///
    /// The lists are empty or differ in length, a point has a non-finite
    /// coordinate, or a bearing is non-finite or not of unit norm within
    /// `1e-9` (a zero bearing included).
    pub fn new(points: Vec<Vector3<f64>>, bearings: Vec<Vector3<f64>>) -> FactorResult<Self> {
        const FACTOR: &str = "BearingReprojectionFactor";
        expect_at_least(FACTOR, "point list", points.len(), 1)?;
        if points.len() != bearings.len() {
            return Err(FactorError::DimensionMismatch {
                factor: FACTOR,
                what: "bearing list",
                expected: points.len(),
                actual: bearings.len(),
            }
            .log());
        }
        expect_finite(FACTOR, "point", points.iter().flat_map(|p| p.iter()))?;
        expect_unit_bearings(FACTOR, &bearings)?;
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
        let r_cw = pose.rotation_so3().rotation_matrix().transpose();
        let t_wc = pose.translation();

        for (i, (point, bearing)) in self.points.iter().zip(&self.bearings).enumerate() {
            let q = r_cw * (point - t_wc);
            let norm = q.norm();
            if norm < NEAR_ZERO {
                residual[3 * i..3 * i + 3].copy_from_slice(&DEGENERATE_RESIDUAL);
                if let Some(jac) = jacobian.as_mut() {
                    for col in 0..6 {
                        for row in 0..3 {
                            *jac.rb_mut().get_mut(3 * i + row, col) = 0.0;
                        }
                    }
                }
                continue;
            }
            let inv_norm = 1.0 / norm;
            let n = q * inv_norm;
            let e = bearing.cross(&n);
            residual[3 * i..3 * i + 3].copy_from_slice(e.as_slice());

            let Some(jac) = jacobian.as_mut() else {
                continue;
            };
            // Under SE3 right perturbation T_wc' = T_wc · Exp(δρ, δθ):
            // ∂q/∂δρ = -I₃, ∂q/∂δθ = [q]×; ∂e/∂q = [b]× · (I₃ - n nᵀ) / ‖q‖.
            let de_dq = skew(bearing) * (Matrix3::identity() - n * n.transpose()) * inv_norm;
            let d_rho = -de_dq;
            let d_theta = de_dq * skew(&q);
            for col in 0..3 {
                for row in 0..3 {
                    *jac.rb_mut().get_mut(3 * i + row, col) = d_rho[(row, col)];
                    *jac.rb_mut().get_mut(3 * i + row, 3 + col) = d_theta[(row, col)];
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
        expect_block_sizes(variables, &[SE3::REP_SIZE], "BearingReprojectionFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, evaluate, finite_diff_jacobian_parity};
    use nalgebra::UnitQuaternion;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// A camera-in-world pose.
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

    /// Exact camera-frame bearings of world points seen from `t_wc`.
    fn bearings_of(t_wc: &SE3, points: &[Vector3<f64>]) -> Vec<Vector3<f64>> {
        let t_cw = t_wc.inverse(None);
        points
            .iter()
            .map(|p| t_cw.act(p, None, None).normalize())
            .collect()
    }

    /// A camera at `(0, 0, -6)` looking down world `+z`, the cube in front.
    fn truth() -> SE3 {
        pose(Vector3::new(0.1, -0.2, -6.0), (0.2, 0.3, 0.1))
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences() -> TestResult {
        let mut points = cube_points();
        // A point behind the camera.
        points.push(Vector3::new(0.3, 0.2, -9.0));
        // Bearings of the true pose, so each point has its own bearing; the
        // probes are away from it, so the residuals are not zero.
        let factor =
            BearingReprojectionFactor::new(points.clone(), bearings_of(&truth(), &points))?;
        let t_cw = truth().inverse(None);
        let behind = t_cw.act(&points[8], None, None);
        assert!(behind.z < 0.0, "the extra point must lie behind the camera");
        for probe in [
            pose(Vector3::new(0.3, -0.1, -5.5), (0.25, 0.2, 0.15)),
            pose(Vector3::new(-1.0, 0.5, -3.0), (-0.4, 0.1, 0.4)),
            pose(Vector3::new(0.3, 0.3, -2.5), (0.1, -0.2, -0.6)),
        ] {
            let (residual, _) = evaluate(&factor, &[probe.as_param_slice()]);
            assert!(residual.iter().any(|v| v.abs() > 1e-3));
            finite_diff_jacobian_parity(&factor, &[Block::lie::<SE3>(&probe)], 1e-6)?;
        }
        Ok(())
    }

    #[test]
    fn zero_residual_at_the_true_pose() -> TestResult {
        let points = cube_points();
        let factor =
            BearingReprojectionFactor::new(points.clone(), bearings_of(&truth(), &points))?;
        let (residual, _) = evaluate(&factor, &[truth().as_param_slice()]);
        assert_eq!(residual.len(), 3 * points.len());
        assert!(residual.iter().all(|v| v.abs() < 1e-14));
        Ok(())
    }

    /// The variable is camera-in-world: the residual vanishes at `T_wc`, not
    /// at its inverse.
    #[test]
    fn variable_is_camera_in_world() -> TestResult {
        let points = cube_points();
        let factor =
            BearingReprojectionFactor::new(points.clone(), bearings_of(&truth(), &points))?;
        let (residual, _) = evaluate(&factor, &[truth().inverse(None).as_param_slice()]);
        assert!(residual.iter().any(|v| v.abs() > 1e-2));
        Ok(())
    }

    #[test]
    fn camera_centre_gives_constant_penalty_and_zero_jacobian() -> TestResult {
        // The camera sits at the world point.
        let cam = pose(Vector3::new(0.0, 0.0, 2.0), (0.1, 0.2, 0.3));
        let factor = BearingReprojectionFactor::new(
            vec![Vector3::new(0.0, 0.0, 2.0), Vector3::new(0.0, 0.0, 5.0)],
            vec![Vector3::z(), Vector3::z()],
        )?;
        let (residual, jacobian) = evaluate(&factor, &[cam.as_param_slice()]);
        assert_eq!(&residual[..3], &DEGENERATE_RESIDUAL);
        let penalty: f64 = residual[..3].iter().map(|v| v * v).sum();
        assert!((penalty - 1.0).abs() < 1e-15);
        // Rows of the degenerate point are zero; the other point is unaffected.
        let rows = 6;
        for col in 0..6 {
            for row in 0..3 {
                assert_eq!(jacobian[col * rows + row], 0.0);
            }
        }
        assert!((0..6).any(|col| (3..6).any(|row| jacobian[col * rows + row] != 0.0)));
        Ok(())
    }

    #[test]
    fn constructor_rejects_empty_and_mismatched_lists() {
        assert!(BearingReprojectionFactor::new(vec![], vec![]).is_err());
        assert!(BearingReprojectionFactor::new(vec![Vector3::z()], vec![]).is_err());
    }

    #[test]
    fn constructor_rejects_bad_bearings() {
        let point = Vector3::new(0.0, 0.0, 4.0);
        for bad in [
            Vector3::zeros(),
            Vector3::new(0.0, 0.0, 2.0),
            Vector3::new(0.0, 0.0, 1.001),
            Vector3::new(f64::NAN, 0.0, 1.0),
            Vector3::new(f64::INFINITY, 0.0, 0.0),
        ] {
            assert!(
                BearingReprojectionFactor::new(vec![point, point], vec![Vector3::z(), bad])
                    .is_err(),
                "bearing {bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn constructor_rejects_non_finite_points() {
        for bad in [
            Vector3::new(f64::NAN, 0.0, 4.0),
            Vector3::new(0.0, f64::INFINITY, 4.0),
        ] {
            assert!(BearingReprojectionFactor::new(vec![bad], vec![Vector3::z()]).is_err());
        }
    }
}

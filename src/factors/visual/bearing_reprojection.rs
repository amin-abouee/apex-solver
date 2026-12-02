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
//! with `T_wc` the **camera-in-world** state ([`ActsOnPoints3`], defaulting to
//! [`SE3`]) and `b_i` the measured unit bearing in the camera frame. All `N`
//! residuals form one `3N`-row block over one `G` variable.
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

use std::marker::PhantomData;

use apex_manifolds::capability::ActsOnPoints3;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::group_point::into_anchor;
use crate::factors::common::math::skew;
use crate::factors::common::validate::{
    expect_at_least, expect_finite, expect_manifolds, expect_unit_bearings,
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
/// [`ActsOnPoints3`] state `T_wc` (defaulting to [`SE3`]); `3 · N` residual rows.
///
/// The residual is zero when a point is parallel **or antiparallel** to its
/// bearing; cheirality is not enforced (see the module docs). Read the data
/// back through [`points`](Self::points) and [`bearings`](Self::bearings).
#[derive(Clone, Debug)]
pub struct BearingReprojectionFactor<G: ActsOnPoints3 = SE3> {
    points: Vec<Vector3<f64>>,
    bearings: Vec<Vector3<f64>>,
    _group: PhantomData<fn() -> G>,
}

impl<G: ActsOnPoints3> BearingReprojectionFactor<G> {
    /// Create the factor from `(world point, camera-frame unit bearing)`
    /// correspondences. The variable it is registered with is the
    /// camera-in-world state `T_wc` (`G`).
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
        Ok(Self {
            points,
            bearings,
            _group: PhantomData,
        })
    }

    /// Number of correspondences.
    #[must_use]
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// The world points.
    #[must_use]
    pub fn points(&self) -> &[Vector3<f64>] {
        &self.points
    }

    /// The measured unit bearings in the camera frame, one per point.
    #[must_use]
    pub fn bearings(&self) -> &[Vector3<f64>] {
        &self.bearings
    }
}

impl<G: ActsOnPoints3> Factor for BearingReprojectionFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 1, "BearingReprojectionFactor expects 1 pose");

        let pose = G::from_param_slice(params[0]);
        let pose_inv = pose.inverse(None);

        for (i, (point, bearing)) in self.points.iter().zip(&self.bearings).enumerate() {
            let (q, d_anchor) = if jacobian.is_some() {
                let chain = into_anchor(&pose, point);
                (chain.point, Some(chain.d_anchor))
            } else {
                (pose_inv.act(point, None, None), None)
            };
            let norm = q.norm();
            if norm < NEAR_ZERO {
                residual[3 * i..3 * i + 3].copy_from_slice(&DEGENERATE_RESIDUAL);
                if let Some(jac) = jacobian.as_mut() {
                    for col in 0..G::DOF {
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

            let (Some(jac), Some(d_q_d_anchor)) = (jacobian.as_mut(), d_anchor) else {
                continue;
            };
            // ∂e/∂q = [b]× · (I₃ - n nᵀ) / ‖q‖; ∂q/∂X from group's inverse action.
            let de_dq = skew(bearing) * (Matrix3::identity() - n * n.transpose()) * inv_norm;
            for (col, d_q_col) in d_q_d_anchor.iter().enumerate() {
                let col_vec = Vector3::from(*d_q_col);
                let out = de_dq * col_vec;
                for row in 0..3 {
                    *jac.rb_mut().get_mut(3 * i + row, col) = out[row];
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3 * self.points.len()
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3 * self.points.len(), G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "BearingReprojectionFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, evaluate, finite_diff_jacobian_parity};
    use apex_manifolds::LieGroup;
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
            BearingReprojectionFactor::<SE3>::new(points.clone(), bearings_of(&truth(), &points))?;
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
    fn matches_fd_across_point_acting_manifolds() -> TestResult {
        use apex_manifolds::se23::SE23;
        use apex_manifolds::sim3::Sim3;
        use apex_manifolds::so3::SO3;

        let points = cube_points();
        let bearings = bearings_of(&truth(), &points);
        let rot = UnitQuaternion::from_euler_angles(0.25, 0.15, -0.1);

        let se23 = SE23::new(
            Vector3::new(0.2, -0.1, -5.2),
            Vector3::new(0.4, -0.2, 0.1),
            rot,
        );
        finite_diff_jacobian_parity(
            &BearingReprojectionFactor::<SE23>::new(points.clone(), bearings.clone())?,
            &[Block::lie(&se23)],
            1e-5,
        )?;

        let sim3 = Sim3::new(Vector3::new(0.2, -0.1, -5.2), rot, 1.25);
        finite_diff_jacobian_parity(
            &BearingReprojectionFactor::<Sim3>::new(points.clone(), bearings.clone())?,
            &[Block::lie(&sim3)],
            1e-5,
        )?;

        let so3_bearings: Vec<Vector3<f64>> = points.iter().map(|p| p.normalize()).collect();
        let so3 = SO3::new(rot);
        finite_diff_jacobian_parity(
            &BearingReprojectionFactor::<SO3>::new(points, so3_bearings)?,
            &[Block::lie(&so3)],
            1e-5,
        )?;
        Ok(())
    }

    #[test]
    fn zero_residual_at_the_true_pose() -> TestResult {
        let points = cube_points();
        let factor =
            BearingReprojectionFactor::<SE3>::new(points.clone(), bearings_of(&truth(), &points))?;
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
            BearingReprojectionFactor::<SE3>::new(points.clone(), bearings_of(&truth(), &points))?;
        let (residual, _) = evaluate(&factor, &[truth().inverse(None).as_param_slice()]);
        assert!(residual.iter().any(|v| v.abs() > 1e-2));
        Ok(())
    }

    #[test]
    fn camera_centre_gives_constant_penalty_and_zero_jacobian() -> TestResult {
        // The camera sits at the world point.
        let cam = pose(Vector3::new(0.0, 0.0, 2.0), (0.1, 0.2, 0.3));
        let factor = BearingReprojectionFactor::<SE3>::new(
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
        assert!(BearingReprojectionFactor::<SE3>::new(vec![], vec![]).is_err());
        assert!(BearingReprojectionFactor::<SE3>::new(vec![Vector3::z()], vec![]).is_err());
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
                BearingReprojectionFactor::<SE3>::new(vec![point, point], vec![Vector3::z(), bad])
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
            assert!(BearingReprojectionFactor::<SE3>::new(vec![bad], vec![Vector3::z()]).is_err());
        }
    }
}

//! Epipolar factors on the essential matrix (GTSAM `EssentialMatrixFactor` /
//! `EssentialMatrixConstraint` analogues).
//!
//! Two factors for 2D–2D matching:
//!
//! - [`EssentialMatrixFactor`]: scalar epipolar residual per point pair,
//!   over the **relative pose** variable `T_21` (`p₂ = R·p₁ + t`):
//!   `r = p₂ᵀ [t/‖t‖]× R p₁`. Scale-free by construction — only the
//!   translation *direction* is observable from epipolar geometry.
//! - [`EssentialMatrixConstraint`]: converts a measured essential matrix
//!   `(R_E, u_E)` into a 6D constraint on a relative pose: rotation rows
//!   `Log(R_Eᵀ R)` plus translation-direction rows `t/‖t‖ − u_E`
//!   (effectively rank-5: the direction difference is rank-2).

use std::marker::PhantomData;

use apex_manifolds::capability::{HasRotation, HasTranslation3};
use apex_manifolds::se3::SE3;
use apex_manifolds::so3::{SO3, SO3Tangent};
use apex_manifolds::{LieGroup, Tangent};
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::math::skew;
use crate::factors::common::validate::expect_manifolds;
use crate::factors::{Factor, FactorError, FactorResult};

const MAX_DOF: usize = 10;

/// Scalar epipolar residual per 2D–2D point pair, over the relative pose
/// (`HasRotation + HasTranslation3`, defaulting to [`SE3`]).
///
/// The point pairs are **normalized** camera coordinates (from
/// `CameraModel::unproject`), fixed at construction; the only variable is
/// the relative pose `T_21` with `p₂ = R·p₁ + t`.
#[derive(Clone)]
pub struct EssentialMatrixFactor<G: HasRotation + HasTranslation3 = SE3> {
    /// Normalized coordinates of points in camera 1.
    pub points_1: Vec<Vector3<f64>>,
    /// Normalized coordinates of the matched points in camera 2.
    pub points_2: Vec<Vector3<f64>>,
    group: PhantomData<fn() -> G>,
}

impl<G: HasRotation + HasTranslation3> EssentialMatrixFactor<G> {
    /// Create the factor from matched normalized point pairs.
    ///
    /// Returns an error when the pair lists disagree or are empty.
    pub fn new(points_1: Vec<Vector3<f64>>, points_2: Vec<Vector3<f64>>) -> FactorResult<Self> {
        const FACTOR: &str = "EssentialMatrixFactor";
        crate::factors::common::validate::expect_at_least(FACTOR, "point list", points_1.len(), 1)?;
        if points_1.len() != points_2.len() {
            return Err(FactorError::DimensionMismatch {
                factor: FACTOR,
                what: "second point list",
                expected: points_1.len(),
                actual: points_2.len(),
            }
            .log());
        }
        Ok(Self {
            points_1,
            points_2,
            group: PhantomData,
        })
    }

    /// Number of point pairs.
    pub fn num_points(&self) -> usize {
        self.points_1.len()
    }
}

impl<G: HasRotation + HasTranslation3 + Send + Sync + 'static> Factor for EssentialMatrixFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_DOF) };
        debug_assert_eq!(
            params.len(),
            1,
            "EssentialMatrixFactor expects 1 pose block"
        );

        let pose = G::from_param_slice(params[0]);
        let rotation = pose.rotation_matrix();
        let translation = pose.translation_vec();
        let t_norm = translation.norm();

        let mut t_cols = [[0.0; 3]; MAX_DOF];
        if jacobian.is_some() && t_norm >= f64::EPSILON {
            pose.write_translation_jacobian(&mut t_cols[..G::DOF]);
        }

        for (i, (p1, p2)) in self.points_1.iter().zip(&self.points_2).enumerate() {
            if t_norm < f64::EPSILON {
                // Degenerate zero translation: the essential matrix is
                // undefined; bounded constant residual keeps the factor from
                // becoming a free cost reduction.
                residual[i] = 1.0;
                if let Some(jac) = jacobian.as_mut() {
                    for c in 0..G::DOF {
                        *jac.rb_mut().get_mut(i, c) = 0.0;
                    }
                }
                continue;
            }
            let u = translation / t_norm;
            let u_x = skew(&u);
            let m = rotation * p1;
            let e_row = p2.transpose() * u_x * rotation; // 1×3, = p2ᵀ[u]×R
            residual[i] = (e_row * p1)[(0, 0)];

            let Some(jac) = jacobian.as_mut() else {
                continue;
            };

            // ∂r/∂t = ((I − uuᵀ)(m × p2)) / ‖t‖, then compose with ∂t/∂δ.
            let cross_mp2 = m.cross(p2);
            let proj = (cross_mp2 - u * cross_mp2.dot(&u)) / t_norm;

            // ∂r/∂δθ = −(p2ᵀ[u]×R)·p̂₁
            let d_theta = -(e_row * skew(p1));

            for (c, axis) in t_cols[..G::DOF].iter().enumerate() {
                *jac.rb_mut().get_mut(i, c) =
                    proj.x * axis[0] + proj.y * axis[1] + proj.z * axis[2];
            }
            let ra = G::ROTATION_OFFSET;
            for k in 0..3 {
                *jac.rb_mut().get_mut(i, ra + k) += d_theta[(0, k)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        self.points_1.len()
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.points_1.len(), G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "EssentialMatrixFactor")
    }
}

/// Measured-essential-matrix constraint on a relative pose
/// (`HasRotation + HasTranslation3`, defaulting to [`SE3`]).
///
/// Residual (6D): `[Log(R_Eᵀ·R); t/‖t‖ − u_E]` — zero when the pose realizes
/// the measured essential matrix up to translation scale.
#[derive(Clone)]
pub struct EssentialMatrixConstraint<G: HasRotation + HasTranslation3 = SE3> {
    /// Measured rotation between the frames.
    pub rotation_e: SO3,
    /// Measured unit translation direction.
    pub direction_e: Vector3<f64>,
    group: PhantomData<fn() -> G>,
}

impl<G: HasRotation + HasTranslation3> EssentialMatrixConstraint<G> {
    /// Create the constraint from a measured rotation and translation
    /// direction. The direction is normalized; a near-zero direction is
    /// rejected.
    pub fn new(rotation_e: SO3, direction_e: Vector3<f64>) -> FactorResult<Self> {
        let norm = direction_e.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(FactorError::Degenerate {
                factor: "EssentialMatrixConstraint",
                what: "translation direction",
            }
            .log());
        }
        Ok(Self {
            rotation_e,
            direction_e: direction_e / norm,
            group: PhantomData,
        })
    }
}

impl<G: HasRotation + HasTranslation3 + Send + Sync + 'static> Factor
    for EssentialMatrixConstraint<G>
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_DOF) };
        debug_assert_eq!(
            params.len(),
            1,
            "EssentialMatrixConstraint expects 1 pose block"
        );

        let pose = G::from_param_slice(params[0]);
        let rotation = pose.rotation_so3();
        let translation = pose.translation_vec();
        let t_norm = translation.norm();

        // Rotation rows: Log(R_Eᵀ R)
        let rel = self.rotation_e.inverse(None).compose(&rotation, None, None);
        let theta = rel.log(None);
        for (i, v) in theta.coeffs().iter().enumerate() {
            residual[i] = *v;
        }

        // Direction rows: t/‖t‖ − u_E
        if t_norm > f64::EPSILON {
            let u = translation / t_norm;
            let diff = u - self.direction_e;
            for (i, v) in diff.iter().enumerate() {
                residual[3 + i] = *v;
            }
        } else {
            for i in 0..3 {
                residual[3 + i] = 1.0;
            }
        }

        let Some(mut jac) = jacobian else { return };
        jac.rb_mut().fill(0.0);

        // ∂Log(R_Eᵀ R exp(δθ))/∂δθ = Jr⁻¹(θ)
        let jr_inv = SO3Tangent::new(theta.coeffs()).right_jacobian_inv();
        let ra = G::ROTATION_OFFSET;
        for r in 0..3 {
            for c in 0..3 {
                *jac.rb_mut().get_mut(r, ra + c) = jr_inv[(r, c)];
            }
        }

        // ∂(t/‖t‖)/∂t = (I − uuᵀ)/‖t‖, composed with ∂t/∂δ.
        if t_norm > f64::EPSILON {
            let u = translation / t_norm;
            let proj_over_norm = (Matrix3::identity() - u * u.transpose()) / t_norm;
            let mut t_cols = [[0.0; 3]; MAX_DOF];
            pose.write_translation_jacobian(&mut t_cols[..G::DOF]);
            for (c, axis) in t_cols[..G::DOF].iter().enumerate() {
                let d_dir = proj_over_norm * Vector3::new(axis[0], axis[1], axis[2]);
                for r in 0..3 {
                    *jac.rb_mut().get_mut(3 + r, c) = d_dir[r];
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        6
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (6, G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "EssentialMatrixConstraint")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::LieGroup;
    use apex_manifolds::se3::SE3Tangent;

    type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

    fn truth_pose() -> SE3 {
        SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(1.0, 0.2, -0.1),
            nalgebra::UnitQuaternion::from_euler_angles(0.02, 0.05, -0.03),
        ))
    }

    fn sample_points() -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>, SE3) {
        let pose = truth_pose();
        let p1s: Vec<Vector3<f64>> = (0..4)
            .map(|i| {
                Vector3::new(
                    0.1 + 0.2 * i as f64,
                    -0.1 + 0.1 * i as f64,
                    2.0 + 0.5 * i as f64,
                )
            })
            .collect();
        let p2s = p1s.iter().map(|p| pose.act(p, None, None)).collect();
        (p1s, p2s, pose)
    }

    #[test]
    fn zero_residual_at_truth_pose() -> TestResult<()> {
        let (p1s, p2s, pose) = sample_points();
        let factor = EssentialMatrixFactor::<SE3>::new(p1s, p2s)?;
        let mut residual = vec![0.0; factor.residual_dim()];
        factor.linearize(&[pose.as_param_slice()], &mut residual, None);
        for (i, r) in residual.iter().enumerate() {
            assert!(r.abs() < 1e-10, "residual[{i}] = {r}");
        }
        Ok(())
    }

    #[test]
    fn scale_invariance() -> TestResult<()> {
        // Doubling the translation must not change the residual.
        let (p1s, p2s, pose) = sample_points();
        let factor = EssentialMatrixFactor::<SE3>::new(p1s, p2s)?;
        let t = pose.translation();
        let scaled = SE3::new(t * 2.0, pose.rotation_quaternion());
        let mut r1 = vec![0.0; factor.residual_dim()];
        let mut r2 = vec![0.0; factor.residual_dim()];
        factor.linearize(&[pose.as_param_slice()], &mut r1, None);
        factor.linearize(&[scaled.as_param_slice()], &mut r2, None);
        for i in 0..r1.len() {
            assert!(
                (r1[i] - r2[i]).abs() < 1e-9,
                "row {i}: {} vs {}",
                r1[i],
                r2[i]
            );
        }
        Ok(())
    }

    #[test]
    fn finite_difference_jacobians() -> TestResult<()> {
        let (p1s, p2s, pose) = sample_points();
        let factor = EssentialMatrixFactor::<SE3>::new(p1s, p2s)?;
        let pose_vec: Vec<f64> = pose.as_param_slice().to_vec();

        let (rows, cols) = factor.jacobian_shape();
        let mut r0 = vec![0.0; rows];
        let mut jac_buf = vec![0.0; rows * cols];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[&pose_vec], &mut r0, Some(jac_mut));

        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-4;
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let perturbed: Vec<f64> = pose
                .right_plus(&SE3Tangent::from_slice(&tan), None, None)
                .as_param_slice()
                .to_vec();
            let mut r_pert = vec![0.0; rows];
            factor.linearize(&[&perturbed], &mut r_pert, None);
            for row in 0..rows {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let ana = jac_buf[col * rows + row];
                assert!(
                    (fd - ana).abs() < TOL,
                    "J[{row},{col}]: analytical={ana:.6} fd={fd:.6}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn constraint_zero_residual_at_truth() -> TestResult<()> {
        let pose = truth_pose();
        let r_e = pose.rotation_so3();
        let u_e = pose.translation().normalize();
        let constraint = EssentialMatrixConstraint::<SE3>::new(r_e, u_e)?;

        let mut residual = vec![0.0; 6];
        constraint.linearize(&[pose.as_param_slice()], &mut residual, None);
        for (i, r) in residual.iter().enumerate() {
            assert!(r.abs() < 1e-9, "residual[{i}] = {r}");
        }
        Ok(())
    }

    #[test]
    fn constraint_fd_jacobians() -> TestResult<()> {
        let pose = truth_pose();
        let r_e = pose.rotation_so3();
        let u_e = pose.translation().normalize();
        let constraint = EssentialMatrixConstraint::<SE3>::new(r_e, u_e)?;
        let pose_vec: Vec<f64> = pose.as_param_slice().to_vec();

        let mut r0 = vec![0.0; 6];
        let mut jac_buf = vec![0.0; 36];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, 6, 6);
        constraint.linearize(&[&pose_vec], &mut r0, Some(jac_mut));

        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-4;
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let perturbed: Vec<f64> = pose
                .right_plus(&SE3Tangent::from_slice(&tan), None, None)
                .as_param_slice()
                .to_vec();
            let mut r_pert = vec![0.0; 6];
            constraint.linearize(&[&perturbed], &mut r_pert, None);
            for row in 0..6 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let ana = jac_buf[col * 6 + row];
                assert!(
                    (fd - ana).abs() < TOL,
                    "J[{row},{col}]: analytical={ana:.6} fd={fd:.6}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_bad_construction() -> TestResult<()> {
        assert!(EssentialMatrixFactor::<SE3>::new(vec![], vec![]).is_err());
        assert!(EssentialMatrixFactor::<SE3>::new(vec![Vector3::zeros()], vec![]).is_err());
        assert!(EssentialMatrixConstraint::<SE3>::new(SO3::identity(), Vector3::zeros()).is_err());

        let factor = EssentialMatrixFactor::<SE3>::new(vec![Vector3::z()], vec![Vector3::z()])?;
        let mut r = [0.0; 1];
        let mut j_buf = [999.0; 6];
        let j = faer::mat::MatMut::from_column_major_slice_mut(&mut j_buf, 1, 6);
        factor.linearize(&[SE3::identity().as_param_slice()], &mut r, Some(j));
        assert!(j_buf.iter().all(|v| *v == 0.0));

        let constraint = EssentialMatrixConstraint::<SE3>::new(SO3::identity(), Vector3::z())?;
        let mut rc = [0.0; 6];
        let mut jc_buf = [999.0; 36];
        let jc = faer::mat::MatMut::from_column_major_slice_mut(&mut jc_buf, 6, 6);
        constraint.linearize(&[SE3::identity().as_param_slice()], &mut rc, Some(jc));
        for row in 0..3 {
            for col in 0..3 {
                assert_eq!(jc_buf[col * 6 + row], 0.0);
            }
        }
        for row in 3..6 {
            for col in 0..6 {
                assert_eq!(jc_buf[col * 6 + row], 0.0);
            }
        }
        Ok(())
    }
}

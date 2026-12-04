//! Partial pose priors (GTSAM `PoseRotationPrior` / `PoseTranslationPrior`
//! analogues) — constrain one component of a pose/navigation state, leaving the
//! other free. Used for loop-closure initialization (rotation-only loop edges)
//! and yaw anchoring.
//!
//! - [`PoseRotationPrior<G>`] accepts any [`HasRotation`] manifold (`SO3`,
//!   `SE3`, `SE23`, `Sim3`, `SGal3`).
//! - [`PoseTranslationPrior<G>`] accepts any [`HasTranslation3`] manifold (`SE3`,
//!   `SE23`, `Sim3`, `SGal3`).

use std::marker::PhantomData;

use apex_manifolds::capability::{HasRotation, HasTranslation3};
use apex_manifolds::se3::SE3;
use apex_manifolds::so3::{SO3, SO3Tangent};
use apex_manifolds::{LieGroup, Tangent};
use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::validate::expect_manifolds;

/// Maximum tangent dimension supported by stack translation-Jacobian buffers.
const MAX_TRANSLATION_DOF: usize = 12;

/// Rotation-only prior on any [`HasRotation`] manifold (`SO3`, `SE3`, `SE23`,
/// `Sim3`, `SGal3`).
///
/// Residual (3D): `Log(R_meas⁻¹·R)` — the tangent-space rotation error;
/// translation, velocity, scale, and time remain unconstrained.
#[derive(Clone, Debug)]
pub struct PoseRotationPrior<G: HasRotation = SE3> {
    /// Prior rotation `R_meas`.
    pub measured_rotation: SO3,
    _group: PhantomData<fn() -> G>,
}

impl<G: HasRotation> PoseRotationPrior<G> {
    /// Create a rotation prior directly from an [`SO3`] measurement.
    #[must_use]
    pub fn new(measured_rotation: SO3) -> Self {
        Self {
            measured_rotation,
            _group: PhantomData,
        }
    }

    /// Extract the rotation component from a reference group element `pose`.
    #[must_use]
    pub fn from_pose(pose: &G) -> Self {
        Self::new(pose.rotation_so3())
    }
}

impl<G: HasRotation> Factor for PoseRotationPrior<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::ROTATION_OFFSET + 3 <= G::DOF) };
        debug_assert_eq!(params.len(), 1, "PoseRotationPrior expects one variable");

        let state = G::from_param_slice(params[0]);
        let r_cur = state.rotation_so3();
        let rel = self
            .measured_rotation
            .inverse(None)
            .compose(&r_cur, None, None);
        let theta = rel.log(None);
        residual[0..3].copy_from_slice(theta.coeffs().as_slice());

        let Some(mut jac) = jacobian else { return };
        jac.rb_mut().fill(0.0);
        // d Log(R₀ᵀ R exp(δθ))/dδθ = Jr⁻¹(θ) at G::ROTATION_OFFSET..+3.
        let jr_inv = SO3Tangent::new(theta.coeffs()).right_jacobian_inv();
        for row in 0..3 {
            for col in 0..3 {
                *jac.rb_mut().get_mut(row, G::ROTATION_OFFSET + col) = jr_inv[(row, col)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "PoseRotationPrior")
    }
}

/// Translation-only prior on any [`HasTranslation3`] manifold (`SE3`, `SE23`,
/// `Sim3`, `SGal3`).
///
/// Residual (3D): `t − t_measured`; orientation and other state components are
/// unconstrained (note: for `Sim3`, `t` scales with `scale * R` under right-plus;
/// for `SGal3`, `t` couples to time `s` via `velocity`).
#[derive(Clone, Debug)]
pub struct PoseTranslationPrior<G: HasTranslation3 = SE3> {
    /// Prior translation \[m\].
    pub measured_translation: Vector3<f64>,
    _group: PhantomData<fn() -> G>,
}

impl<G: HasTranslation3> PoseTranslationPrior<G> {
    /// Create a translation prior from a 3D position vector.
    #[must_use]
    pub fn new(measured_translation: Vector3<f64>) -> Self {
        Self {
            measured_translation,
            _group: PhantomData,
        }
    }

    /// Extract the translation component from a reference group element `pose`.
    #[must_use]
    pub fn from_pose(pose: &G) -> Self {
        Self::new(pose.translation_vec())
    }
}

impl<G: HasTranslation3> Factor for PoseTranslationPrior<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_TRANSLATION_DOF) };
        debug_assert_eq!(params.len(), 1, "PoseTranslationPrior expects one variable");

        let state = G::from_param_slice(params[0]);
        let r = state.translation_vec() - self.measured_translation;
        residual[..3].copy_from_slice(r.as_slice());

        let Some(mut jac) = jacobian else { return };
        let mut cols = [[0.0_f64; 3]; MAX_TRANSLATION_DOF];
        state.write_translation_jacobian(&mut cols[..G::DOF]);
        for (col, column) in cols[..G::DOF].iter().enumerate() {
            for (row, &val) in column.iter().enumerate() {
                *jac.rb_mut().get_mut(row, col) = val;
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "PoseTranslationPrior")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::se3::SE3Tangent;
    use apex_manifolds::se23::SE23;
    use apex_manifolds::sgal3::SGal3;
    use apex_manifolds::sim3::Sim3;
    use nalgebra::UnitQuaternion;

    type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

    fn sample_pose() -> SE3 {
        SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(0.4, -0.7, 1.1),
            nalgebra::UnitQuaternion::from_euler_angles(0.06, -0.03, 0.12),
        ))
    }

    #[test]
    fn rotation_prior_zero_residual_at_prior() -> TestResult<()> {
        let pose = sample_pose();
        let factor = PoseRotationPrior::<SE3>::from_pose(&pose);
        let mut residual = vec![0.0; 3];
        factor.linearize(&[pose.as_param_slice()], &mut residual, None);
        for (i, r) in residual.iter().enumerate() {
            assert!(r.abs() < 1e-12, "residual[{i}] = {r}");
        }
        Ok(())
    }

    #[test]
    fn rotation_prior_fd_jacobians() -> TestResult<()> {
        let pose = sample_pose();
        let prior = SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(9.0, 9.0, 9.0), // position must be ignored
            nalgebra::UnitQuaternion::from_euler_angles(-0.02, 0.05, 0.1),
        ));
        let factor = PoseRotationPrior::<SE3>::from_pose(&prior);
        finite_diff_jacobian_parity(&factor, &[Block::lie(&pose)], 1e-4)
            .map_err(|e| format!("PoseRotationPrior<SE3> parity failed: {e}"))?;
        Ok(())
    }

    #[test]
    fn rotation_prior_matches_fd_across_manifolds() -> TestResult<()> {
        let target = SO3::from_axis_angle(&Vector3::y_axis(), 0.25);
        let rot = UnitQuaternion::from_euler_angles(0.15, -0.22, 0.35);

        let so3 = SO3::new(rot);
        let se3 = SE3::new(Vector3::new(1.0, -2.0, 0.5), rot);
        let se23 = SE23::new(
            Vector3::new(1.0, -2.0, 0.5),
            Vector3::new(0.3, -0.4, 0.8),
            rot,
        );
        let sim3 = Sim3::new(Vector3::new(1.0, -2.0, 0.5), rot, 1.35);
        let sgal3 = SGal3::new(
            Vector3::new(1.0, -2.0, 0.5),
            Vector3::new(0.3, -0.4, 0.8),
            rot,
            0.2,
        );

        finite_diff_jacobian_parity(
            &PoseRotationPrior::<SO3>::new(target.clone()),
            &[Block::lie(&so3)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseRotationPrior::<SE3>::new(target.clone()),
            &[Block::lie(&se3)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseRotationPrior::<SE23>::new(target.clone()),
            &[Block::lie(&se23)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseRotationPrior::<Sim3>::new(target.clone()),
            &[Block::lie(&sim3)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseRotationPrior::<SGal3>::new(target),
            &[Block::lie(&sgal3)],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn translation_prior_zero_residual_and_fd() -> TestResult<()> {
        let pose = sample_pose();
        let factor = PoseTranslationPrior::<SE3>::new(pose.translation());
        let mut residual = vec![0.0; 3];
        factor.linearize(&[pose.as_param_slice()], &mut residual, None);
        for (i, r) in residual.iter().enumerate() {
            assert!(r.abs() < 1e-12, "residual[{i}] = {r}");
        }
        finite_diff_jacobian_parity(
            &PoseTranslationPrior::<SE3>::new(Vector3::new(0.1, 0.2, 0.3)),
            &[Block::lie(&pose)],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn translation_prior_matches_fd_across_manifolds() -> TestResult<()> {
        let target = Vector3::new(-0.3, 0.7, 1.4);
        let rot = UnitQuaternion::from_euler_angles(0.2, -0.1, 0.4);

        let se3 = SE3::new(Vector3::new(1.0, -2.0, 0.5), rot);
        let se23 = SE23::new(
            Vector3::new(1.0, -2.0, 0.5),
            Vector3::new(0.3, -0.4, 0.8),
            rot,
        );
        let sim3 = Sim3::new(Vector3::new(1.0, -2.0, 0.5), rot, 1.35);
        let sgal3 = SGal3::new(
            Vector3::new(1.0, -2.0, 0.5),
            Vector3::new(0.3, -0.4, 0.8),
            rot,
            0.2,
        );

        finite_diff_jacobian_parity(
            &PoseTranslationPrior::<SE3>::new(target),
            &[Block::lie(&se3)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseTranslationPrior::<SE23>::new(target),
            &[Block::lie(&se23)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseTranslationPrior::<Sim3>::new(target),
            &[Block::lie(&sim3)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PoseTranslationPrior::<SGal3>::new(target),
            &[Block::lie(&sgal3)],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn translation_prior_ignores_rotation_change() {
        // Rotating the pose about its own origin must not change the
        // translation residual.
        let pose = sample_pose();
        let factor = PoseTranslationPrior::<SE3>::new(pose.translation());
        let mut r1 = vec![0.0; 3];
        factor.linearize(&[pose.as_param_slice()], &mut r1, None);

        let mut tan = [0.0f64; 6];
        tan[4] = 0.1;
        let rotated = pose.right_plus(&SE3Tangent::from_slice(&tan), None, None);
        let mut r2 = vec![0.0; 3];
        factor.linearize(&[rotated.as_param_slice()], &mut r2, None);
        for i in 0..3 {
            assert!((r1[i] - r2[i]).abs() < 1e-9);
        }
    }
}

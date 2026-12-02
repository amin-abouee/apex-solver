//! Hand-eye closure factor for `A X = X B` calibration over any [`ConstDoF`]
//! Lie group (defaulting to [`SE3`]).
//!
//! Constrains `X = T_a_b` from relative motion pairs `(A_k, B_k)` via the
//! internally whitened `DOF`-dimensional residual
//!
//! ```text
//! r(X) = W · log(B⁻¹ · X⁻¹ · A · X).
//! ```
//!
//! For [`SE3`], [`HandEyeClosureFactor::new`] uses `W = diag(1/σ_trans · I₃,
//! 1/σ_rot · I₃)` matching `apex-manifolds` tangent order `[ρ; θ]`. Any
//! [`ConstDoF`] group can use [`HandEyeClosureFactor::new_isotropic`] or
//! [`HandEyeClosureFactor::with_weights`].

use apex_manifolds::capability::ConstDoF;
use apex_manifolds::se3::SE3;
use apex_manifolds::{LieGroup, Tangent};
use faer::prelude::ReborrowMut;
use nalgebra::Vector6;
use smallvec::{SmallVec, smallvec};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{expect_finite, expect_manifolds, expect_positive};
use crate::factors::{Factor, FactorError, FactorResult};

const MAX_DOF: usize = 10;

/// Whitened closure residual of one hand-eye motion pair `(A, B)` over `X ∈ G`.
///
/// Variable layout: `[X (G)]`. Zero heap allocations per [`Factor::linearize`].
#[derive(Clone, Debug)]
pub struct HandEyeClosureFactor<G: ConstDoF = SE3> {
    a: G,
    b_inverse: G,
    weights: SmallVec<[f64; MAX_DOF]>,
}

impl HandEyeClosureFactor<SE3> {
    /// Construct a hand-eye closure factor for `SE(3)` pairs `(A, B)` whitened
    /// by `sigma_rot_rad` and `sigma_trans_m`.
    ///
    /// # Errors
    ///
    /// Non-finite poses or non-positive/non-finite standard deviations.
    pub fn new(a: SE3, b: SE3, sigma_rot_rad: f64, sigma_trans_m: f64) -> FactorResult<Self> {
        expect_finite("HandEyeClosureFactor", "pose A", a.as_param_slice().iter())?;
        expect_finite("HandEyeClosureFactor", "pose B", b.as_param_slice().iter())?;
        let sigma_rot_rad =
            expect_positive("HandEyeClosureFactor", "sigma_rot_rad", sigma_rot_rad)?;
        let sigma_trans_m =
            expect_positive("HandEyeClosureFactor", "sigma_trans_m", sigma_trans_m)?;
        let wt = 1.0 / sigma_trans_m;
        let wr = 1.0 / sigma_rot_rad;
        Ok(Self {
            a,
            b_inverse: b.inverse(None),
            weights: smallvec![wt, wt, wt, wr, wr, wr],
        })
    }

    /// Unwhitened closure `C = X⁻¹ · A · X` and `SE(3)` log-residual `log(B⁻¹ · C)`.
    #[must_use]
    pub fn closure(&self, x: &SE3) -> (SE3, Vector6<f64>) {
        let (c, tangent) = self.closure_tangent(x);
        (c, Vector6::from_column_slice(tangent.as_slice()))
    }
}

impl<G: ConstDoF> HandEyeClosureFactor<G> {
    /// Construct an isotropically whitened closure factor over any [`ConstDoF`] group.
    pub fn new_isotropic(a: G, b: G, sigma: f64) -> FactorResult<Self> {
        const { assert!(G::DOF <= MAX_DOF) };
        expect_finite("HandEyeClosureFactor", "pose A", a.as_param_slice().iter())?;
        expect_finite("HandEyeClosureFactor", "pose B", b.as_param_slice().iter())?;
        let sigma = expect_positive("HandEyeClosureFactor", "sigma", sigma)?;
        let w = 1.0 / sigma;
        Ok(Self {
            a,
            b_inverse: b.inverse(None),
            weights: smallvec![w; G::DOF],
        })
    }

    /// Construct a per-axis whitened closure factor over any [`ConstDoF`] group.
    pub fn with_weights(a: G, b: G, sigmas: &[f64]) -> FactorResult<Self> {
        const FACTOR: &str = "HandEyeClosureFactor";
        const { assert!(G::DOF <= MAX_DOF) };
        if sigmas.len() != G::DOF {
            return Err(FactorError::DimensionMismatch {
                factor: FACTOR,
                what: "sigmas",
                expected: G::DOF,
                actual: sigmas.len(),
            }
            .log());
        }
        expect_finite(FACTOR, "pose A", a.as_param_slice().iter())?;
        expect_finite(FACTOR, "pose B", b.as_param_slice().iter())?;
        let mut weights = SmallVec::with_capacity(G::DOF);
        for &sigma in sigmas {
            let s = expect_positive(FACTOR, "sigma", sigma)?;
            weights.push(1.0 / s);
        }
        Ok(Self {
            a,
            b_inverse: b.inverse(None),
            weights,
        })
    }

    /// Unwhitened closure `C = X⁻¹ · A · X` and log-residual `log(B⁻¹ · C)`.
    #[must_use]
    pub fn closure_tangent(&self, x: &G) -> (G, G::TangentVector) {
        let c = x
            .inverse(None)
            .compose(&self.a, None, None)
            .compose(x, None, None);
        let tangent = self.b_inverse.compose(&c, None, None).log(None);
        (c, tangent)
    }
}

impl<G: ConstDoF + Send + Sync> Factor for HandEyeClosureFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let x = G::from_param_slice(params[0]);
        let (c, r) = self.closure_tangent(&x);
        for (slot, (&val, &w)) in residual
            .iter_mut()
            .zip(r.as_slice().iter().zip(&self.weights))
        {
            *slot = val * w;
        }
        if let Some(mut jac) = jacobian {
            let jr_inv = r.right_jacobian_inv();
            let adj = c.inverse(None).adjoint();
            for row in 0..G::DOF {
                let w = self.weights[row];
                for col in 0..G::DOF {
                    // Jr⁻¹(r) · (I - Ad(C⁻¹)) = Jr⁻¹(r) - Jr⁻¹(r) · Ad(C⁻¹)
                    let dot: f64 = (0..G::DOF).map(|k| jr_inv[(row, k)] * adj[(k, col)]).sum();
                    *jac.rb_mut().get_mut(row, col) = (jr_inv[(row, col)] - dot) * w;
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        G::DOF
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (G::DOF, G::DOF)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "HandEyeClosureFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::rn::Rn;
    use apex_manifolds::se2::SE2;
    use apex_manifolds::se23::SE23;
    use apex_manifolds::sim3::Sim3;
    use apex_manifolds::so3::SO3;
    use nalgebra::{DVector, UnitQuaternion, Vector3};

    #[test]
    fn jacobian_matches_finite_differences() -> Result<(), Box<dyn std::error::Error>> {
        let a = SE3::new(
            Vector3::new(0.25, -0.14, 0.19),
            UnitQuaternion::from_euler_angles(0.12, -0.09, 0.28),
        );
        let b = SE3::new(
            Vector3::new(-0.18, 0.21, 0.08),
            UnitQuaternion::from_euler_angles(-0.07, 0.15, 0.22),
        );
        let factor = HandEyeClosureFactor::new(a, b, 0.02, 0.01)?;
        let x = SE3::new(
            Vector3::new(0.11, -0.05, 0.32),
            UnitQuaternion::from_euler_angles(0.2, -0.15, 0.4),
        );
        finite_diff_jacobian_parity(&factor, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("HandEyeClosureFactor parity failed: {e}"))?;
        Ok(())
    }

    #[test]
    fn matches_fd_across_const_dof_groups() -> Result<(), Box<dyn std::error::Error>> {
        let se2_a = SE2::from_xy_angle(0.4, -0.2, 0.3);
        let se2_b = SE2::from_xy_angle(0.2, 0.35, 0.28);
        let se2_x = SE2::from_xy_angle(-0.1, 0.25, -0.4);
        finite_diff_jacobian_parity(
            &HandEyeClosureFactor::with_weights(se2_a, se2_b, &[0.05, 0.05, 0.02])?,
            &[Block::lie(&se2_x)],
            1e-4,
        )?;

        let so3_a = SO3::from_axis_angle(&Vector3::z_axis(), 0.4);
        let so3_b = SO3::from_axis_angle(&Vector3::y_axis(), 0.35);
        let so3_x = SO3::new(UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1));
        finite_diff_jacobian_parity(
            &HandEyeClosureFactor::new_isotropic(so3_a, so3_b, 0.03)?,
            &[Block::lie(&so3_x)],
            1e-4,
        )?;

        let sim3_a = Sim3::new(
            Vector3::new(0.2, -0.1, 0.3),
            UnitQuaternion::from_euler_angles(0.1, -0.15, 0.2),
            1.2,
        );
        let sim3_b = Sim3::new(
            Vector3::new(-0.15, 0.25, 0.1),
            UnitQuaternion::from_euler_angles(-0.05, 0.12, 0.18),
            1.15,
        );
        let sim3_x = Sim3::new(
            Vector3::new(0.1, 0.05, -0.2),
            UnitQuaternion::from_euler_angles(0.2, 0.1, -0.15),
            0.9,
        );
        finite_diff_jacobian_parity(
            &HandEyeClosureFactor::new_isotropic(sim3_a, sim3_b, 0.05)?,
            &[Block::lie(&sim3_x)],
            1e-4,
        )?;

        let se23_a = SE23::new(
            Vector3::new(0.3, -0.1, 0.2),
            Vector3::new(0.1, 0.2, -0.05),
            UnitQuaternion::from_euler_angles(0.12, -0.08, 0.2),
        );
        let se23_b = SE23::new(
            Vector3::new(-0.2, 0.15, 0.1),
            Vector3::new(-0.05, 0.15, 0.1),
            UnitQuaternion::from_euler_angles(-0.06, 0.14, 0.15),
        );
        let se23_x = SE23::new(
            Vector3::new(0.12, -0.04, 0.22),
            Vector3::new(0.05, -0.08, 0.03),
            UnitQuaternion::from_euler_angles(0.15, -0.1, 0.25),
        );
        finite_diff_jacobian_parity(
            &HandEyeClosureFactor::new_isotropic(se23_a, se23_b, 0.04)?,
            &[Block::lie(&se23_x)],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn rejects_invalid_noise_and_variables() -> FactorResult<()> {
        assert!(HandEyeClosureFactor::new(SE3::identity(), SE3::identity(), 0.0, 0.01).is_err());
        assert!(HandEyeClosureFactor::new(SE3::identity(), SE3::identity(), 0.01, -1.0).is_err());
        assert!(
            HandEyeClosureFactor::<SE2>::with_weights(SE2::identity(), SE2::identity(), &[1.0])
                .is_err()
        );

        let factor = HandEyeClosureFactor::new(SE3::identity(), SE3::identity(), 0.01, 0.01)?;
        assert!(factor.whitens_internally());
        let ok_var = Variable::new(SE3::identity());
        factor.validate_variables(&[&ok_var])?;

        let wrong_manifold = Variable::new(SO3::identity());
        assert!(matches!(
            factor.validate_variables(&[&wrong_manifold]),
            Err(FactorError::VariableManifold { .. })
        ));
        let wrong_size = Variable::new(Rn::new(DVector::zeros(7)));
        assert!(matches!(
            factor.validate_variables(&[&wrong_size]),
            Err(FactorError::VariableManifold { .. })
        ));
        Ok(())
    }
}

//! Hand-eye SE(3) closure factor for `A X = X B` calibration.
//!
//! Constrains `X = T_a_b` from relative motion pairs `(A_k, B_k)` via the
//! internally whitened 6D residual
//!
//! ```text
//! r(X) = W · log(B⁻¹ · X⁻¹ · A · X),
//! ```
//!
//! where `W = diag(1/σ_trans · I₃, 1/σ_rot · I₃)` and `r` uses `apex-manifolds`
//! tangent order `[ρ; θ]`.

use apex_manifolds::se3::{SE3, SE3Tangent};
use apex_manifolds::{LieGroup, Tangent};
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix6, Vector6};

use crate::core::variable::ManifoldVariable;
use crate::factors::common::validate::{expect_finite, expect_manifolds, expect_positive};
use crate::factors::{Factor, FactorResult};

/// Whitened closure residual of one hand-eye motion pair `(A, B)` over `X ∈ SE(3)`.
///
/// Variable layout: `[X (SE3)]`.
/// Residual order: `[trans (3), rot (3)]`, scaled by `[1/σ_trans, 1/σ_rot]`.
/// Zero heap allocations per [`Factor::linearize`].
#[derive(Clone)]
pub struct HandEyeClosureFactor {
    a: SE3,
    b_inverse: SE3,
    weight_rot: f64,
    weight_trans: f64,
}

impl HandEyeClosureFactor {
    /// Construct a hand-eye closure factor for `(A, B)` whitened by
    /// `sigma_rot_rad` and `sigma_trans_m`.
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
        Ok(Self {
            a,
            b_inverse: b.inverse(None),
            weight_rot: 1.0 / sigma_rot_rad,
            weight_trans: 1.0 / sigma_trans_m,
        })
    }

    /// Unwhitened closure `C = X⁻¹ · A · X` and log-residual `log(B⁻¹ · C)`.
    pub fn closure(&self, x: &SE3) -> (SE3, Vector6<f64>) {
        let c = x
            .inverse(None)
            .compose(&self.a, None, None)
            .compose(x, None, None);
        let residual = self.b_inverse.compose(&c, None, None).log(None);
        (c, Vector6::from_column_slice(residual.as_slice()))
    }

    fn weights(&self) -> Vector6<f64> {
        Vector6::new(
            self.weight_trans,
            self.weight_trans,
            self.weight_trans,
            self.weight_rot,
            self.weight_rot,
            self.weight_rot,
        )
    }
}

impl Factor for HandEyeClosureFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let x = SE3::from_param_slice(params[0]);
        let (c, r) = self.closure(&x);
        let weights = self.weights();
        for (slot, value) in residual.iter_mut().zip(r.component_mul(&weights).iter()) {
            *slot = *value;
        }
        if let Some(mut jac) = jacobian {
            let tangent = SE3Tangent::from_components(r[0], r[1], r[2], r[3], r[4], r[5]);
            let step = Matrix6::identity() - c.inverse(None).adjoint();
            let j = tangent.right_jacobian_inv() * step;
            for row in 0..6 {
                for col in 0..6 {
                    *jac.rb_mut().get_mut(row, col) = j[(row, col)] * weights[row];
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        6
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (6, 6)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &["SE3"], "HandEyeClosureFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::FactorError;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::rn::Rn;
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
    fn rejects_invalid_noise_and_variables() -> FactorResult<()> {
        assert!(HandEyeClosureFactor::new(SE3::identity(), SE3::identity(), 0.0, 0.01).is_err());
        assert!(HandEyeClosureFactor::new(SE3::identity(), SE3::identity(), 0.01, -1.0).is_err());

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

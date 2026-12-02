//! Barometric altimeter factor (GTSAM `BarometricFactor` analogue).
//!
//! Constrains a pose's altitude against a pressure-derived height,
//! together with a slowly-varying R¹ altimeter bias:
//!
//! ```text
//! r = (z_pose + bias) − z_measured
//! ```

use std::marker::PhantomData;

use apex_manifolds::capability::HasTranslation3;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;

use crate::core::variable::ManifoldVariable;
use crate::factors::{Factor, FactorResult};

const MAX_DOF: usize = 10;

/// Barometric altitude factor over `[pose (HasTranslation3), baro bias (Rn(1))]`
/// (GTSAM `BarometricFactor` layout, defaulting to [`SE3`]).
///
/// Residual: `r = z + bias − h_measured` — the bias absorbs slow drift of
/// the pressure reference so consecutive height measurements stay unbiased.
#[derive(Clone)]
pub struct BarometricFactor<G: HasTranslation3 = SE3> {
    /// Measured altitude \[m\].
    pub measured_height: f64,
    group: PhantomData<fn() -> G>,
}

impl<G: HasTranslation3> BarometricFactor<G> {
    /// Create the factor from the pressure-derived altitude.
    #[must_use]
    pub fn new(measured_height: f64) -> Self {
        Self {
            measured_height,
            group: PhantomData,
        }
    }
}

impl<G: HasTranslation3 + Send + Sync + 'static> Factor for BarometricFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_DOF) };
        let state = G::from_param_slice(params[0]);
        let bias = params[1][0];
        residual[0] = state.translation_vec().z + bias - self.measured_height;

        let Some(mut jac) = jacobian else { return };
        let mut cols = [[0.0; 3]; MAX_DOF];
        state.write_translation_jacobian(&mut cols[..G::DOF]);
        for (col, axis) in cols[..G::DOF].iter().enumerate() {
            *jac.rb_mut().get_mut(0, col) = axis[2];
        }
        *jac.rb_mut().get_mut(0, G::DOF) = 1.0;
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, G::DOF + 1)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
        const FACTOR: &str = "BarometricFactor";
        expect_count(variables, 2, FACTOR)?;
        expect_manifold(variables[0], 0, G::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, "Rn", FACTOR)?;
        expect_size(variables[1], 1, 1, FACTOR)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::LieGroup;
    use apex_manifolds::se3::SE3;
    use nalgebra::UnitQuaternion as UQ;

    #[test]
    fn barometric_residual_and_jacobian() {
        use apex_manifolds::Tangent;
        use apex_manifolds::se3::SE3Tangent;

        let pose = SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(1.0, 2.0, 48.5),
            UQ::from_euler_angles(0.05, -0.03, 0.02),
        ));
        let pose_v: Vec<f64> = pose.as_param_slice().to_vec();
        let bias = vec![1.0];
        let factor = BarometricFactor::<SE3>::new(50.0);

        let mut residual = vec![0.0; 1];
        let mut jac_buf = vec![0.0; 7];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, 1, 7);
        factor.linearize(&[&pose_v, &bias], &mut residual, Some(jac_mut));

        assert!((residual[0] - (-0.5)).abs() < 1e-12);
        assert!((jac_buf[6] - 1.0).abs() < 1e-12); // ∂r/∂bias

        // FD check over the pose tangent.
        const EPS: f64 = 1e-6;
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let perturbed: Vec<f64> = pose
                .right_plus(&SE3Tangent::from_slice(&tan), None, None)
                .as_param_slice()
                .to_vec();
            let mut r_pert = vec![0.0; 1];
            factor.linearize(&[&perturbed, &bias], &mut r_pert, None);
            let fd = (r_pert[0] - residual[0]) / EPS;
            let ana = jac_buf[col];
            assert!(
                (fd - ana).abs() < 1e-4,
                "baro J[{col}]: analytical={ana:.6} fd={fd:.6}"
            );
        }
    }
}

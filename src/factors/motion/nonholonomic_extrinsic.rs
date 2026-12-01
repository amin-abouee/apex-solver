//! Non-holonomic sensor-to-vehicle extrinsic calibration factor.
//!
//! For a wheeled vehicle constrained to forward `+x` motion and yaw rotation
//! about `+z`, a sensor-frame linear velocity `v_s` and angular rate `ω_s`
//! rotated into the vehicle frame via `R_vs ∈ SO(3)` (`v = R_vs v_s`,
//! `ω = R_vs ω_s`) satisfy:
//!
//! ```text
//! r[0] = (v.y − ω.z · l) / σ_v
//! r[1] =  v.z            / σ_v
//! r[2] =  ω.x            / σ_ω
//! r[3] =  ω.y            / σ_ω
//! ```
//!
//! where `l ∈ ℝ¹` is a scalar rear-axle lever-arm nuisance parameter.

use apex_manifolds::LieGroup;
use apex_manifolds::so3::SO3;
use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use crate::core::variable::ManifoldVariable;
use crate::factors::common::math::skew;
use crate::factors::common::validate::{
    expect_count, expect_finite, expect_manifold, expect_positive, expect_size,
};
use crate::factors::{Factor, FactorResult};

/// Zero-allocation non-holonomic residual factor over `[R_vs (SO3) | l (R¹)]`.
#[derive(Clone, Copy, Debug)]
pub struct NonholonomicExtrinsicFactor {
    vel_s: Vector3<f64>,
    omega_s: Vector3<f64>,
    inv_sigma_v: f64,
    inv_sigma_w: f64,
}

impl NonholonomicExtrinsicFactor {
    /// Construct a whitened non-holonomic extrinsic residual factor.
    ///
    /// # Errors
    ///
    /// Non-finite velocity/rate vectors or non-positive/non-finite sigmas.
    pub fn new(
        velocity_sensor: Vector3<f64>,
        omega_sensor: Vector3<f64>,
        sigma_velocity_mps: f64,
        sigma_rate_rps: f64,
    ) -> FactorResult<Self> {
        expect_finite(
            "NonholonomicExtrinsicFactor",
            "velocity_sensor",
            velocity_sensor.iter(),
        )?;
        expect_finite(
            "NonholonomicExtrinsicFactor",
            "omega_sensor",
            omega_sensor.iter(),
        )?;
        let sigma_velocity_mps = expect_positive(
            "NonholonomicExtrinsicFactor",
            "sigma_velocity_mps",
            sigma_velocity_mps,
        )?;
        let sigma_rate_rps = expect_positive(
            "NonholonomicExtrinsicFactor",
            "sigma_rate_rps",
            sigma_rate_rps,
        )?;
        Ok(Self {
            vel_s: velocity_sensor,
            omega_s: omega_sensor,
            inv_sigma_v: 1.0 / sigma_velocity_mps,
            inv_sigma_w: 1.0 / sigma_rate_rps,
        })
    }
}

impl Factor for NonholonomicExtrinsicFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let r_vs = SO3::from_param_slice(params[0]).rotation_matrix();
        let lever = params[1][0];
        let v = r_vs * self.vel_s;
        let w = r_vs * self.omega_s;

        residual[0] = (v.y - w.z * lever) * self.inv_sigma_v;
        residual[1] = v.z * self.inv_sigma_v;
        residual[2] = w.x * self.inv_sigma_w;
        residual[3] = w.y * self.inv_sigma_w;

        if let Some(mut jac) = jacobian {
            // Under right-plus R <- R Exp(theta): d(R x)/d(theta) = -R [x]_x.
            let dv = -r_vs * skew(&self.vel_s);
            let dw = -r_vs * skew(&self.omega_s);
            for c in 0..3 {
                *jac.rb_mut().get_mut(0, c) = (dv[(1, c)] - dw[(2, c)] * lever) * self.inv_sigma_v;
                *jac.rb_mut().get_mut(1, c) = dv[(2, c)] * self.inv_sigma_v;
                *jac.rb_mut().get_mut(2, c) = dw[(0, c)] * self.inv_sigma_w;
                *jac.rb_mut().get_mut(3, c) = dw[(1, c)] * self.inv_sigma_w;
            }
            *jac.rb_mut().get_mut(0, 3) = -w.z * self.inv_sigma_v;
            *jac.rb_mut().get_mut(1, 3) = 0.0;
            *jac.rb_mut().get_mut(2, 3) = 0.0;
            *jac.rb_mut().get_mut(3, 3) = 0.0;
        }
    }

    fn residual_dim(&self) -> usize {
        4
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (4, 4)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 2, "NonholonomicExtrinsicFactor")?;
        expect_manifold(variables[0], 0, "SO3", "NonholonomicExtrinsicFactor")?;
        expect_size(variables[1], 1, 1, "NonholonomicExtrinsicFactor")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::rn::Rn;
    use nalgebra::{DVector, UnitQuaternion};

    #[test]
    fn jacobian_matches_finite_differences() -> Result<(), Box<dyn std::error::Error>> {
        let factor = NonholonomicExtrinsicFactor::new(
            Vector3::new(3.2, -0.4, 0.2),
            Vector3::new(0.05, -0.08, 0.35),
            0.05,
            0.01,
        )?;
        let r_vs = SO3::new(UnitQuaternion::from_euler_angles(0.08, -0.12, 0.31));
        finite_diff_jacobian_parity(
            &factor,
            &[Block::lie(&r_vs), Block::euclidean(&[0.75])],
            1e-4,
        )
        .map_err(|e| format!("NonholonomicExtrinsicFactor parity failed: {e}"))?;
        Ok(())
    }

    #[test]
    fn rejects_bad_inputs_and_validates_variables() -> FactorResult<()> {
        assert!(
            NonholonomicExtrinsicFactor::new(
                Vector3::new(f64::NAN, 0.0, 0.0),
                Vector3::zeros(),
                0.05,
                0.01
            )
            .is_err()
        );
        assert!(NonholonomicExtrinsicFactor::new(Vector3::x(), Vector3::z(), 0.0, 0.01).is_err());

        let factor = NonholonomicExtrinsicFactor::new(Vector3::x(), Vector3::z(), 0.05, 0.01)?;
        let r_var = Variable::new(SO3::identity());
        let l_var = Variable::new(Rn::new(DVector::zeros(1)));
        factor.validate_variables(&[&r_var, &l_var])?;
        assert!(factor.validate_variables(&[&r_var]).is_err());
        assert!(factor.validate_variables(&[&l_var, &l_var]).is_err());
        Ok(())
    }
}

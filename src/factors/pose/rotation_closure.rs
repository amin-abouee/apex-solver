//! Rotation-only sensor-to-gyroscope alignment factor with bias and time offset.
//!
//! Compares an external sensor's relative rotation `R_s0_s1` over `[t0_s, t1_s]`
//! against the integrated gyroscope increment `G(t0_s + t_d, t1_s + t_d; b_g)`
//! from a [`GyroSeries`]:
//!
//! ```text
//! r = (1 / σ_rot) · log(R_s0_s1⁻¹ · R_sg · G(b_g, t_d) · R_sgᵀ)  ∈ ℝ³
//! ```
//!
//! where `R_sg` (`SO3`) maps gyroscope-frame vectors into the other sensor's
//! frame, `b_g` (`ℝ³`) is constant gyroscope bias, and `t_d` (`ℝ¹`) is the
//! clock offset (`t_gyro = t_sensor + t_d`).

use std::marker::PhantomData;
use std::sync::Arc;

use apex_manifolds::Tangent;
use apex_manifolds::capability::HasRotation;
use apex_manifolds::so3::{SO3, SO3Tangent};
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, UnitQuaternion, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{
    expect_count, expect_finite, expect_manifold, expect_positive, expect_size,
};
use crate::factors::imu::gyro_series::GyroSeries;
use crate::factors::{Factor, FactorError, FactorResult};

/// Whitened 3D rotation-closure factor over `[R_sg (HasRotation, default SO3), b_g (R³), t_d (R¹)]`.
///
/// An interval that falls outside the gyroscope recording or crosses a gap at
/// the current `t_d` evaluates to zero residual and zero Jacobian so it drops
/// out smoothly without poisoning the optimization.
///
/// Zero heap allocations per [`Factor::linearize`].
#[derive(Clone)]
pub struct RotationClosureFactor<G: HasRotation = SO3> {
    gyro: Arc<GyroSeries>,
    t0_s: f64,
    t1_s: f64,
    measured_inverse: UnitQuaternion<f64>,
    weight: f64,
    group: PhantomData<fn() -> G>,
}

impl<G: HasRotation> RotationClosureFactor<G> {
    /// Construct a rotation closure factor over `[t0_s, t1_s]` comparing `gyro`
    /// against `measured_rotation`, whitened by `sigma_rot_rad`.
    ///
    /// # Errors
    ///
    /// Non-finite inputs, `t1_s <= t0_s`, or non-positive `sigma_rot_rad`.
    pub fn new(
        gyro: Arc<GyroSeries>,
        t0_s: f64,
        t1_s: f64,
        measured_rotation: UnitQuaternion<f64>,
        sigma_rot_rad: f64,
    ) -> FactorResult<Self> {
        expect_finite("RotationClosureFactor", "interval endpoint", &[t0_s, t1_s])?;
        if t1_s <= t0_s {
            return Err(FactorError::InvalidValue {
                factor: "RotationClosureFactor",
                what: "interval duration",
                requirement: "finite and positive",
                value: t1_s - t0_s,
            }
            .log());
        }
        expect_finite(
            "RotationClosureFactor",
            "measured_rotation",
            measured_rotation.coords.iter(),
        )?;
        let sigma_rot_rad =
            expect_positive("RotationClosureFactor", "sigma_rot_rad", sigma_rot_rad)?;
        Ok(Self {
            gyro,
            t0_s,
            t1_s,
            measured_inverse: measured_rotation.inverse(),
            weight: 1.0 / sigma_rot_rad,
            group: PhantomData,
        })
    }
}

impl<G: HasRotation + Send + Sync + 'static> Factor for RotationClosureFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let r_sg = G::from_param_slice(params[0]).rotation_so3().quaternion();
        let bias = Vector3::new(params[1][0], params[1][1], params[1][2]);
        let t_d = params[2][0];

        let Some(delta) = self.gyro.delta(self.t0_s + t_d, self.t1_s + t_d) else {
            residual.iter_mut().for_each(|r| *r = 0.0);
            if let Some(mut jac) = jacobian {
                jac.rb_mut().fill(0.0);
            }
            return;
        };

        let increment = delta.rotation_with_bias(&bias);
        let predicted = r_sg * increment * r_sg.inverse();
        let res_vec = (self.measured_inverse * predicted).scaled_axis();
        for (slot, value) in residual.iter_mut().zip(res_vec.iter()) {
            *slot = value * self.weight;
        }

        if let Some(mut jac) = jacobian {
            jac.rb_mut().fill(0.0);
            let rotation = r_sg.to_rotation_matrix().into_inner();
            let g = increment.to_rotation_matrix().into_inner();
            let jr_inv = SO3Tangent::new(res_vec).right_jacobian_inv();
            let base = jr_inv * rotation;
            let d_theta = base * (g.transpose() - Matrix3::identity());
            // G = G0 Exp(phi), phi = -S b => step in b moves G by Jr(phi) (-S db).
            let phi = -(delta.bias_jacobian * bias);
            let d_bias = -(base * SO3Tangent::new(phi).right_jacobian() * delta.bias_jacobian);
            let w0 = delta.rate_start - bias;
            let w1 = delta.rate_end - bias;
            let d_td = base * (w1 - g.transpose() * w0);
            for row in 0..3 {
                for col in 0..3 {
                    *jac.rb_mut().get_mut(row, G::ROTATION_OFFSET + col) =
                        d_theta[(row, col)] * self.weight;
                    *jac.rb_mut().get_mut(row, G::DOF + col) = d_bias[(row, col)] * self.weight;
                }
                *jac.rb_mut().get_mut(row, G::DOF + 3) = d_td[row] * self.weight;
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF + 4)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 3, "RotationClosureFactor")?;
        expect_manifold(variables[0], 0, G::NAME, "RotationClosureFactor")?;
        expect_manifold(variables[1], 1, "Rn", "RotationClosureFactor")?;
        expect_size(variables[1], 1, 3, "RotationClosureFactor")?;
        expect_manifold(variables[2], 2, "Rn", "RotationClosureFactor")?;
        expect_size(variables[2], 2, 1, "RotationClosureFactor")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::imu::gyro_series::GyroOptions;
    use apex_manifolds::LieGroup;
    use apex_manifolds::rn::Rn;
    use nalgebra::{DVector, SMatrix};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn test_gyro(bias: &Vector3<f64>) -> Result<GyroSeries, Box<dyn std::error::Error>> {
        let hz = 200.0;
        let n = (hz * 5.0) as usize;
        let times: Vec<f64> = (0..n).map(|k| k as f64 / hz).collect();
        let rates: Vec<Vector3<f64>> = times
            .iter()
            .map(|&t| {
                Vector3::new(
                    0.9 * (1.3 * t).sin(),
                    0.8 * (0.9 * t + 1.0).cos(),
                    0.6 * (2.1 * t + 0.4).sin() + 0.1,
                ) + bias
            })
            .collect();
        Ok(GyroSeries::from_rates(
            &times,
            &rates,
            GyroOptions::default(),
        )?)
    }

    #[test]
    fn jacobian_matches_central_differences() -> TestResult {
        let truth_bias = Vector3::new(0.01, -0.02, 0.015);
        let clean = Arc::new(test_gyro(&Vector3::zeros())?);
        let gyro = Arc::new(test_gyro(&truth_bias)?);
        let r_truth = UnitQuaternion::from_scaled_axis(Vector3::new(1.2, -0.7, 0.4));
        let t_d_true = 0.013;
        let (t0, t1) = (1.5, 1.55);
        let delta = clean
            .delta(t0 + t_d_true, t1 + t_d_true)
            .ok_or("delta inside range")?;
        let measured = r_truth * delta.rotation * r_truth.inverse();

        let factor = RotationClosureFactor::<SO3>::new(gyro, t0, t1, measured, 0.002)?;
        let r_sg = r_truth * UnitQuaternion::from_scaled_axis(Vector3::new(0.02, 0.01, -0.03));
        let bias = Vector3::new(0.02, 0.01, -0.01);
        let t_d = 0.011;

        let eval = |rot: &UnitQuaternion<f64>, b: &Vector3<f64>, td: f64| -> Vector3<f64> {
            let mut res = [0.0; 3];
            factor.linearize(
                &[SO3::new(*rot).as_param_slice(), b.as_slice(), &[td]],
                &mut res,
                None,
            );
            Vector3::from_column_slice(&res)
        };
        let mut jac_buf = [0.0; 21];
        let mut res0 = [0.0; 3];
        factor.linearize(
            &[SO3::new(r_sg).as_param_slice(), bias.as_slice(), &[t_d]],
            &mut res0,
            Some(faer::mat::MatMut::from_column_major_slice_mut(
                &mut jac_buf,
                3,
                7,
            )),
        );
        let analytic = SMatrix::<f64, 3, 7>::from_column_slice(&jac_buf);
        let h = 1e-6;
        for col in 0..7 {
            let step = |sign: f64| -> Vector3<f64> {
                let amount = sign * h;
                match col {
                    0..=2 => {
                        let mut xi = Vector3::zeros();
                        xi[col] = amount;
                        eval(&(r_sg * UnitQuaternion::from_scaled_axis(xi)), &bias, t_d)
                    }
                    3..=5 => {
                        let mut b = bias;
                        b[col - 3] += amount;
                        eval(&r_sg, &b, t_d)
                    }
                    _ => eval(&r_sg, &bias, t_d + amount),
                }
            };
            let numeric = (step(1.0) - step(-1.0)) / (2.0 * h);
            let error = (analytic.column(col) - numeric).norm() / numeric.norm().max(1.0);
            let tol = if col == 6 { 5e-3 } else { 1e-4 };
            assert!(error < tol, "col {col}: relative error {error}");
        }
        Ok(())
    }

    #[test]
    fn rejects_bad_inputs_and_validates_variables() -> TestResult {
        let gyro = Arc::new(test_gyro(&Vector3::zeros())?);
        assert!(
            RotationClosureFactor::<SO3>::new(
                Arc::clone(&gyro),
                1.0,
                1.0,
                UnitQuaternion::identity(),
                0.01
            )
            .is_err()
        );
        assert!(
            RotationClosureFactor::<SO3>::new(
                Arc::clone(&gyro),
                1.0,
                1.1,
                UnitQuaternion::identity(),
                0.0
            )
            .is_err()
        );

        let factor =
            RotationClosureFactor::<SO3>::new(gyro, 1.0, 1.1, UnitQuaternion::identity(), 0.01)?;
        let v0 = Variable::new(SO3::identity());
        let v1 = Variable::new(Rn::new(DVector::zeros(3)));
        let v2 = Variable::new(Rn::new(DVector::zeros(1)));
        factor.validate_variables(&[&v0, &v1, &v2])?;
        assert!(factor.validate_variables(&[&v0, &v1]).is_err());
        assert!(factor.validate_variables(&[&v1, &v1, &v2]).is_err());
        Ok(())
    }
}

//! Continuous-time IMU factors: gyroscope and accelerometer residuals
//! against an `SE3` B-spline's angular velocity and acceleration, and the
//! gravity-magnitude prior.

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use super::{SplineTiming, hat, unevaluable, window_at};
use crate::core::variable::ManifoldVariable;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
use crate::factors::{Factor, FactorResult};

/// Variable order: `[knot₀..knot₃ (6 each) | b_g (3)]`; residual is 3-vector.
const GYRO_BIAS_COL: usize = 24;

/// Gyroscope residual `r = (ω_b(t) − (measured − b_g)) ∘ w`, weighted per
/// axis by the inverse discrete-time noise sigma.
#[derive(Clone, Copy, Debug)]
pub struct GyroFactor {
    timing: SplineTiming,
    t_imu_ns: i64,
    measurement: Vector3<f64>,
    weight: Vector3<f64>,
}

impl GyroFactor {
    /// A gyroscope residual at IMU time `t_imu_ns` for `measurement`, weighted per
    /// axis by `weight` (`1/σ`).
    pub fn new(
        timing: SplineTiming,
        t_imu_ns: i64,
        measurement: Vector3<f64>,
        weight: Vector3<f64>,
    ) -> Self {
        Self {
            timing,
            t_imu_ns,
            measurement,
            weight,
        }
    }
}

impl Factor for GyroFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let knots: [SE3; 4] = std::array::from_fn(|k| SE3::from_param_slice(params[k]));
        let bias = Vector3::new(params[4][0], params[4][1], params[4][2]);
        let (_, u) = self.timing.segment(self.t_imu_ns, 0.0);
        let Some(win) = window_at(knots.each_ref(), self.timing.dt_ns, u.clamp(0.0, 1.0)) else {
            return unevaluable(residual);
        };
        let (omega, blocks) = win.gyro_prediction_jacobian();

        let r = (omega - (self.measurement - bias)).component_mul(&self.weight);
        residual[0] = r[0];
        residual[1] = r[1];
        residual[2] = r[2];

        let Some(mut jac) = jacobian else {
            return;
        };
        // Zero all columns first so translation/unused slots remain exact zero.
        for row in 0..3 {
            for col in 0..(GYRO_BIAS_COL + 3) {
                *jac.rb_mut().get_mut(row, col) = 0.0;
            }
        }
        // Knot blocks: only rotation columns are nonzero.
        for (k, jk) in blocks.iter().enumerate() {
            for r in 0..3 {
                for c in 0..3 {
                    *jac.rb_mut().get_mut(r, k * 6 + 3 + c) = jk[(r, c)] * self.weight[r];
                }
            }
        }
        // Bias: ∂r/∂b = +diag(w).
        for r in 0..3 {
            *jac.rb_mut().get_mut(r, GYRO_BIAS_COL + r) = self.weight[r];
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, GYRO_BIAS_COL + 3)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 5, "GyroFactor")?;
        for (i, v) in variables[..4].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "GyroFactor")?;
        }
        expect_size(variables[4], 4, 3, "GyroFactor")
    }
}

/// Variable order: `[knot₀..knot₃ (6 each) | b_a (3) | g (3)]`; residual 3.
const ACCEL_BIAS_COL: usize = 24;
const GRAVITY_COL: usize = 27;

/// Accelerometer residual `r = (R(t)ᵀ·(a_w(t) + g) − (measured − b_a)) ∘ w`.
#[derive(Clone, Copy, Debug)]
pub struct AccelFactor {
    timing: SplineTiming,
    t_imu_ns: i64,
    measurement: Vector3<f64>,
    weight: Vector3<f64>,
}

impl AccelFactor {
    /// An accelerometer residual at IMU time `t_imu_ns` for `measurement`,
    /// weighted per axis by `weight` (`1/σ`).
    pub fn new(
        timing: SplineTiming,
        t_imu_ns: i64,
        measurement: Vector3<f64>,
        weight: Vector3<f64>,
    ) -> Self {
        Self {
            timing,
            t_imu_ns,
            measurement,
            weight,
        }
    }
}

impl Factor for AccelFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let knots: [SE3; 4] = std::array::from_fn(|k| SE3::from_param_slice(params[k]));
        let bias = Vector3::new(params[4][0], params[4][1], params[4][2]);
        let g = Vector3::new(params[5][0], params[5][1], params[5][2]);
        let (_, u) = self.timing.segment(self.t_imu_ns, 0.0);
        let Some(win) = window_at(knots.each_ref(), self.timing.dt_ns, u.clamp(0.0, 1.0)) else {
            return unevaluable(residual);
        };
        let (pose, blocks) = if jacobian.is_some() {
            let (pose, blocks) = win.pose_jacobian_apex();
            (pose, Some(blocks))
        } else {
            (win.pose(), None)
        };
        let r_inv = pose.rotation_so3().inverse(None);
        let (a_w, accel_jac) = win.position(2);

        let x = a_w + g;
        let r_t_x = r_inv.act(&x, None, None);
        let r = (r_t_x - (self.measurement - bias)).component_mul(&self.weight);
        residual[0] = r[0];
        residual[1] = r[1];
        residual[2] = r[2];

        let (Some(mut jac), Some(blocks)) = (jacobian, blocks) else {
            return;
        };
        let r_t_x_hat = hat(&r_t_x);
        let rt = r_inv.rotation_matrix();

        for (k, mk) in blocks.iter().enumerate() {
            let r_knot = knots[k].rotation_so3().rotation_matrix();
            let c_ddot = accel_jac.d_val_d_knot[k];
            let d_a = r_knot * c_ddot;
            let d_r_drho = rt * d_a;
            let j_rot = mk.fixed_view::<3, 3>(3, 3).into_owned();
            let d_r_dtheta = r_t_x_hat * j_rot;
            for r in 0..3 {
                for c in 0..3 {
                    *jac.rb_mut().get_mut(r, k * 6 + c) = d_r_drho[(r, c)] * self.weight[r];
                    *jac.rb_mut().get_mut(r, k * 6 + 3 + c) = d_r_dtheta[(r, c)] * self.weight[r];
                }
            }
        }
        for r in 0..3 {
            *jac.rb_mut().get_mut(r, ACCEL_BIAS_COL + r) = self.weight[r];
            for c in 0..3 {
                *jac.rb_mut().get_mut(r, GRAVITY_COL + c) = rt[(r, c)] * self.weight[r];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, GRAVITY_COL + 3)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 6, "AccelFactor")?;
        for (i, v) in variables[..4].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "AccelFactor")?;
        }
        expect_size(variables[4], 4, 3, "AccelFactor")?;
        expect_size(variables[5], 5, 3, "AccelFactor")
    }
}

/// Prior pinning the gravity magnitude to `g0`.
///
/// Variable order: `[g (3)]`; residual: `(‖g‖ − g0) / σ`.
#[derive(Clone, Copy, Debug)]
pub struct GravityNormFactor {
    /// Target gravity magnitude (m/s²).
    pub g0: f64,
    /// 1σ standard deviation of the prior (m/s²).
    pub sigma: f64,
}

impl Factor for GravityNormFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let g = Vector3::new(params[0][0], params[0][1], params[0][2]);
        let norm = g.norm();
        residual[0] = (norm - self.g0) / self.sigma;
        if let Some(mut jac) = jacobian {
            let unit = if norm > 1e-9 { g / norm } else { Vector3::z() };
            for c in 0..3 {
                *jac.rb_mut().get_mut(0, c) = unit[c] / self.sigma;
            }
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, 3)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 1, "GravityNormFactor")?;
        expect_size(variables[0], 0, 3, "GravityNormFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::spline::test_support::{
        Col, DT_NS, TestResult, XorShift, check_factor, fixture_knots,
    };
    use apex_manifolds::rn::Rn;
    use apex_manifolds::spline::Se3Spline;
    use nalgebra::DVector;

    fn col_layout_with_imu(n_rn: usize) -> Vec<Col> {
        let mut cols = Vec::new();
        for k in 0..4 {
            for local in 0..6 {
                cols.push(Col::Se3(k, local));
            }
        }
        for i in 0..n_rn {
            for local in 0..3 {
                cols.push(Col::Rn(4 + i, local));
            }
        }
        cols
    }

    #[test]
    fn fd_gyro_factor() -> TestResult {
        let mut rng = XorShift(0x777_123);
        let knots: [SE3; 4] = fixture_knots(&mut rng);
        let timing = SplineTiming {
            start_t_ns: 0,
            dt_ns: DT_NS,
        };
        let t_imu = 5 * DT_NS + DT_NS / 2;

        let omega_true = {
            let u = (t_imu as f64 - 5.0 * DT_NS as f64) / DT_NS as f64;
            let mut spline = Se3Spline::<4>::new(DT_NS, 0, 8)?;
            for (k, knot) in knots.iter().enumerate() {
                spline.set_knot(4 + k, knot)?;
            }
            spline
                .gyro_prediction_jacobian(4 * DT_NS + (u * DT_NS as f64) as i64)?
                .0
        };

        let b_true = Vector3::new(0.001, -0.002, 0.0005);
        let measurement = omega_true - b_true + Vector3::new(0.01, -0.008, 0.004);
        let weight = Vector3::new(1.0 / 0.0007, 1.0 / 0.0007, 1.0 / 0.0007);

        let factor = GyroFactor::new(timing, t_imu, measurement, weight);
        let mut params: Vec<Vec<f64>> = knots
            .iter()
            .map(|k| {
                k.compose(&rng.se3(0.01, 0.01), None, None)
                    .as_param_slice()
                    .to_vec()
            })
            .collect();
        params.push(vec![b_true[0] - 0.0004, b_true[1] + 0.0003, b_true[2]]);
        check_factor(&factor, &params, &col_layout_with_imu(1), 1e-4, |_| 1e-6);
        Ok(())
    }

    #[test]
    fn fd_accel_factor() -> TestResult {
        let mut rng = XorShift(0x888_456);
        let knots: [SE3; 4] = fixture_knots(&mut rng);
        let timing = SplineTiming {
            start_t_ns: 0,
            dt_ns: DT_NS,
        };
        let t_imu = 5 * DT_NS + DT_NS * 7 / 10;

        let mut spline = Se3Spline::<4>::new(DT_NS, 0, 8)?;
        for (k, knot) in knots.iter().enumerate() {
            spline.set_knot(4 + k, knot)?;
        }
        let t_scratch = 4 * DT_NS + (0.7 * DT_NS as f64) as i64;
        let (pose_true, _) = spline.pose_jacobian_apex(t_scratch)?;
        let (a_w_true, _) = spline.pos_acceleration(t_scratch)?;

        let b_true = Vector3::new(0.01, -0.02, 0.005);
        let g_true = Vector3::new(0.2, -0.4, 9.79);
        let rotation = pose_true.rotation_so3();
        let specific = rotation.act(&(a_w_true + g_true), None, None);
        let measurement = specific - b_true + Vector3::new(0.02, -0.01, 0.03);
        let weight = Vector3::new(1.0 / 0.05, 1.0 / 0.05, 1.0 / 0.05);

        let factor = AccelFactor::new(timing, t_imu, measurement, weight);
        let mut params: Vec<Vec<f64>> = knots
            .iter()
            .map(|k| {
                k.compose(&rng.se3(0.01, 0.01), None, None)
                    .as_param_slice()
                    .to_vec()
            })
            .collect();
        params.push(vec![b_true[0] + 0.002, b_true[1] - 0.001, b_true[2]]);
        params.push(vec![g_true[0] - 0.05, g_true[1] + 0.05, g_true[2] + 0.1]);
        check_factor(&factor, &params, &col_layout_with_imu(2), 1e-4, |_| 1e-6);
        Ok(())
    }

    #[test]
    fn imu_factors_that_cannot_evaluate_write_nan() {
        let broken = SplineTiming {
            start_t_ns: 0,
            dt_ns: 0,
        };
        let knots: [SE3; 4] = fixture_knots(&mut XorShift(0x99));
        let mut params: Vec<Vec<f64>> = knots.iter().map(|k| k.as_param_slice().to_vec()).collect();
        params.push(vec![0.0; 3]);
        params.push(vec![0.0, 0.0, 9.81]);
        let slices: Vec<&[f64]> = params.iter().map(Vec::as_slice).collect();

        let gyro = GyroFactor::new(broken, 0, Vector3::zeros(), Vector3::repeat(1.0));
        let mut residual = [0.0; 3];
        gyro.linearize(&slices[..5], &mut residual, None);
        assert!(residual.iter().all(|r| r.is_nan()), "{residual:?}");

        let accel = AccelFactor::new(broken, 0, Vector3::zeros(), Vector3::repeat(1.0));
        let mut residual = [0.0; 3];
        accel.linearize(&slices, &mut residual, None);
        assert!(residual.iter().all(|r| r.is_nan()), "{residual:?}");
    }

    #[test]
    fn validates_imu_factor_variables() -> FactorResult<()> {
        let timing = SplineTiming {
            start_t_ns: 0,
            dt_ns: DT_NS,
        };
        let k = Variable::new(SE3::identity());
        let v3 = Variable::new(Rn::new(DVector::zeros(3)));
        let v1 = Variable::new(Rn::new(DVector::zeros(1)));

        let gyro = GyroFactor::new(timing, 0, Vector3::zeros(), Vector3::repeat(1.0));
        gyro.validate_variables(&[&k, &k, &k, &k, &v3])?;
        assert!(gyro.validate_variables(&[&k, &k, &k, &k]).is_err());

        let accel = AccelFactor::new(timing, 0, Vector3::zeros(), Vector3::repeat(1.0));
        accel.validate_variables(&[&k, &k, &k, &k, &v3, &v3])?;
        assert!(
            accel
                .validate_variables(&[&k, &k, &k, &k, &v3, &v1])
                .is_err()
        );

        let g = GravityNormFactor {
            g0: 9.81,
            sigma: 0.02,
        };
        g.validate_variables(&[&v3])?;
        assert!(g.validate_variables(&[&v1]).is_err());
        Ok(())
    }
}

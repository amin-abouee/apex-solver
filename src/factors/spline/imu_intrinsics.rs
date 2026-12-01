//! IMU factors with scale, misalignment and gyro g-sensitivity.

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use super::{SplineTiming, hat, unevaluable, window_at};
use crate::core::variable::ManifoldVariable;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
use crate::factors::{Factor, FactorResult};

/// Coordinates of the gyroscope scale matrix `S_g` (3×3, row-major).
pub const GYRO_SCALE_DIM: usize = 9;
/// Coordinates of the accelerometer scale matrix `S_a` (lower triangular).
pub const ACCEL_SCALE_DIM: usize = 6;
/// Coordinates of the gyroscope g-sensitivity matrix `A_g` (3×3, row-major).
pub const GYRO_GSENS_DIM: usize = 9;

/// The `(row, column)` of each coordinate of the lower-triangular `S_a`, in
/// storage order.
pub const ACCEL_SCALE_ENTRIES: [(usize, usize); ACCEL_SCALE_DIM] =
    [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)];

/// A 3×3 matrix from nine row-major values.
fn matrix_from_row_major(values: &[f64]) -> Matrix3<f64> {
    Matrix3::from_row_slice(values)
}

/// The lower-triangular `S_a` from its six coordinates.
pub fn accel_scale_matrix(values: &[f64]) -> Matrix3<f64> {
    let mut s = Matrix3::zeros();
    for (k, &(r, c)) in ACCEL_SCALE_ENTRIES.iter().enumerate() {
        s[(r, c)] = values[k];
    }
    s
}

/// Variable order: `[knot₀..knot₃ (6 each) | b_g (3) | S_g (9) | A_g (9)]`,
/// the last only with g-sensitivity; residual is a 3-vector.
const GYRO_BIAS_COL: usize = 24;
const GYRO_SCALE_COL: usize = 27;
const GYRO_GSENS_COL: usize = 36;

/// Gyroscope residual in raw sample space with scale, misalignment, bias,
/// and optional g-sensitivity.
#[derive(Clone, Copy, Debug)]
pub struct GyroIntrinsicsFactor {
    timing: SplineTiming,
    t_imu_ns: i64,
    gyro_raw: Vector3<f64>,
    accel_raw: Vector3<f64>,
    weight: Vector3<f64>,
    g_sensitivity: bool,
}

impl GyroIntrinsicsFactor {
    /// A gyroscope residual at IMU time `t_imu_ns` for the raw samples
    /// `gyro_raw` and `accel_raw` (the latter only enters through `A_g`),
    /// weighted per axis by `weight` (`1/σ`).
    pub fn new(
        timing: SplineTiming,
        t_imu_ns: i64,
        gyro_raw: Vector3<f64>,
        accel_raw: Vector3<f64>,
        weight: Vector3<f64>,
        g_sensitivity: bool,
    ) -> Self {
        Self {
            timing,
            t_imu_ns,
            gyro_raw,
            accel_raw,
            weight,
            g_sensitivity,
        }
    }
}

impl Factor for GyroIntrinsicsFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let knots: [SE3; 4] = std::array::from_fn(|k| SE3::from_param_slice(params[k]));
        let bias = Vector3::new(params[4][0], params[4][1], params[4][2]);
        let m = Matrix3::identity() + matrix_from_row_major(params[5]);
        let Some(m_inv) = m.try_inverse() else {
            return unevaluable(residual);
        };
        let (_, u) = self.timing.segment(self.t_imu_ns, 0.0);
        let Some(win) = window_at(knots.each_ref(), self.timing.dt_ns, u.clamp(0.0, 1.0)) else {
            return unevaluable(residual);
        };
        let (omega, blocks) = win.gyro_prediction_jacobian();

        let mut y = omega + bias;
        if self.g_sensitivity {
            y += matrix_from_row_major(params[6]) * self.accel_raw;
        }
        let predicted = m_inv * y;
        let r = (predicted - self.gyro_raw).component_mul(&self.weight);
        residual[0] = r[0];
        residual[1] = r[1];
        residual[2] = r[2];

        let Some(mut jac) = jacobian else {
            return;
        };
        let w_m_inv = Matrix3::from_diagonal(&self.weight) * m_inv;
        for (k, jk) in blocks.iter().enumerate() {
            let d = w_m_inv * jk;
            for r in 0..3 {
                for c in 0..3 {
                    *jac.rb_mut().get_mut(r, k * 6 + 3 + c) = d[(r, c)];
                }
            }
        }
        for r in 0..3 {
            for c in 0..3 {
                *jac.rb_mut().get_mut(r, GYRO_BIAS_COL + c) = w_m_inv[(r, c)];
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                for r in 0..3 {
                    let w_m = self.weight[r] * m_inv[(r, i)];
                    *jac.rb_mut().get_mut(r, GYRO_SCALE_COL + 3 * i + j) = -w_m * predicted[j];
                    if self.g_sensitivity {
                        *jac.rb_mut().get_mut(r, GYRO_GSENS_COL + 3 * i + j) =
                            w_m * self.accel_raw[j];
                    }
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        let width = if self.g_sensitivity {
            GYRO_GSENS_COL + GYRO_GSENS_DIM
        } else {
            GYRO_SCALE_COL + GYRO_SCALE_DIM
        };
        (3, width)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        let expected = if self.g_sensitivity { 7 } else { 6 };
        expect_count(variables, expected, "GyroIntrinsicsFactor")?;
        for (i, v) in variables[..4].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "GyroIntrinsicsFactor")?;
        }
        expect_size(variables[4], 4, 3, "GyroIntrinsicsFactor")?;
        expect_size(variables[5], 5, GYRO_SCALE_DIM, "GyroIntrinsicsFactor")?;
        if self.g_sensitivity {
            expect_size(variables[6], 6, GYRO_GSENS_DIM, "GyroIntrinsicsFactor")?;
        }
        Ok(())
    }
}

/// Variable order: `[knot₀..knot₃ (6 each) | b_a (3) | g (3) | S_a (6)]`.
const ACCEL_BIAS_COL: usize = 24;
const ACCEL_GRAVITY_COL: usize = 27;
const ACCEL_SCALE_COL: usize = 30;

/// Accelerometer residual in raw sample space with scale, misalignment and bias.
#[derive(Clone, Copy, Debug)]
pub struct AccelIntrinsicsFactor {
    timing: SplineTiming,
    t_imu_ns: i64,
    accel_raw: Vector3<f64>,
    weight: Vector3<f64>,
}

impl AccelIntrinsicsFactor {
    /// An accelerometer residual at IMU time `t_imu_ns` for `accel_raw`,
    /// weighted per axis by `weight` (`1/σ`).
    pub fn new(
        timing: SplineTiming,
        t_imu_ns: i64,
        accel_raw: Vector3<f64>,
        weight: Vector3<f64>,
    ) -> Self {
        Self {
            timing,
            t_imu_ns,
            accel_raw,
            weight,
        }
    }
}

impl Factor for AccelIntrinsicsFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let knots: [SE3; 4] = std::array::from_fn(|k| SE3::from_param_slice(params[k]));
        let bias = Vector3::new(params[4][0], params[4][1], params[4][2]);
        let g = Vector3::new(params[5][0], params[5][1], params[5][2]);
        let m = Matrix3::identity() + accel_scale_matrix(params[6]);
        let Some(m_inv) = m.try_inverse() else {
            return unevaluable(residual);
        };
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
        let predicted = m_inv * (r_t_x + bias);
        let r = (predicted - self.accel_raw).component_mul(&self.weight);
        residual[0] = r[0];
        residual[1] = r[1];
        residual[2] = r[2];

        let (Some(mut jac), Some(blocks)) = (jacobian, blocks) else {
            return;
        };
        let r_t_x_hat = hat(&r_t_x);
        let rt = r_inv.rotation_matrix();
        let w_m_inv = Matrix3::from_diagonal(&self.weight) * m_inv;

        for (k, mk) in blocks.iter().enumerate() {
            let r_knot = knots[k].rotation_so3().rotation_matrix();
            let c_ddot = accel_jac.d_val_d_knot[k];
            let d_a = r_knot * c_ddot;
            let d_r_drho = w_m_inv * (rt * d_a);
            let j_rot = mk.fixed_view::<3, 3>(3, 3).into_owned();
            let d_r_dtheta = w_m_inv * (r_t_x_hat * j_rot);
            for r in 0..3 {
                for c in 0..3 {
                    *jac.rb_mut().get_mut(r, k * 6 + c) = d_r_drho[(r, c)];
                    *jac.rb_mut().get_mut(r, k * 6 + 3 + c) = d_r_dtheta[(r, c)];
                }
            }
        }
        let d_gravity = w_m_inv * rt;
        for r in 0..3 {
            for c in 0..3 {
                *jac.rb_mut().get_mut(r, ACCEL_BIAS_COL + c) = w_m_inv[(r, c)];
                *jac.rb_mut().get_mut(r, ACCEL_GRAVITY_COL + c) = d_gravity[(r, c)];
            }
        }
        for (k, &(i, j)) in ACCEL_SCALE_ENTRIES.iter().enumerate() {
            for r in 0..3 {
                *jac.rb_mut().get_mut(r, ACCEL_SCALE_COL + k) =
                    -self.weight[r] * m_inv[(r, i)] * predicted[j];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, ACCEL_SCALE_COL + ACCEL_SCALE_DIM)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 7, "AccelIntrinsicsFactor")?;
        for (i, v) in variables[..4].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "AccelIntrinsicsFactor")?;
        }
        expect_size(variables[4], 4, 3, "AccelIntrinsicsFactor")?;
        expect_size(variables[5], 5, 3, "AccelIntrinsicsFactor")?;
        expect_size(variables[6], 6, ACCEL_SCALE_DIM, "AccelIntrinsicsFactor")
    }
}

/// Zero-mean Gaussian prior on an `n`-coordinate intrinsics variable: `x / σ`.
#[derive(Clone, Copy, Debug)]
pub struct IntrinsicsPriorFactor {
    dim: usize,
    sigma: f64,
}

impl IntrinsicsPriorFactor {
    /// A prior of standard deviation `sigma` on a variable of `dim` coordinates.
    pub fn new(dim: usize, sigma: f64) -> Self {
        Self { dim, sigma }
    }
}

impl Factor for IntrinsicsPriorFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        for (i, r) in residual.iter_mut().take(self.dim).enumerate() {
            *r = params[0][i] / self.sigma;
        }
        if let Some(mut jac) = jacobian {
            for i in 0..self.dim {
                *jac.rb_mut().get_mut(i, i) = 1.0 / self.sigma;
            }
        }
    }

    fn residual_dim(&self) -> usize {
        self.dim
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.dim, self.dim)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 1, "IntrinsicsPriorFactor")?;
        expect_size(variables[0], 0, self.dim, "IntrinsicsPriorFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AccelFactor, GyroFactor};
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::spline::test_support::{
        Col, DT_NS, TestResult, XorShift, check_factor, fixture_knots,
    };
    use apex_manifolds::rn::Rn;
    use nalgebra::DVector;

    fn layout(rn_sizes: &[usize]) -> Vec<Col> {
        let mut cols = Vec::new();
        for k in 0..4 {
            for local in 0..6 {
                cols.push(Col::Se3(k, local));
            }
        }
        for (i, &size) in rn_sizes.iter().enumerate() {
            for local in 0..size {
                cols.push(Col::Rn(4 + i, local));
            }
        }
        cols
    }

    fn timing() -> SplineTiming {
        SplineTiming {
            start_t_ns: 0,
            dt_ns: DT_NS,
        }
    }

    fn knot_params(knots: &[SE3; 4], rng: &mut XorShift) -> Vec<Vec<f64>> {
        knots
            .iter()
            .map(|k| {
                k.compose(&rng.se3(0.01, 0.01), None, None)
                    .as_param_slice()
                    .to_vec()
            })
            .collect()
    }

    fn random_values(rng: &mut XorShift, n: usize, amplitude: f64) -> Vec<f64> {
        (0..n).map(|_| rng.next_unit() * amplitude).collect()
    }

    fn check_gyro(g_sensitivity: bool) -> TestResult {
        let mut rng = XorShift(0x5151_0001);
        let knots: [SE3; 4] = fixture_knots(&mut rng);
        let t_imu = 5 * DT_NS + DT_NS / 3;
        let weight = Vector3::new(1.0 / 0.004, 1.0 / 0.005, 1.0 / 0.003);
        let factor = GyroIntrinsicsFactor::new(
            timing(),
            t_imu,
            Vector3::new(0.31, -0.22, 0.47),
            Vector3::new(1.2, -0.7, 9.7),
            weight,
            g_sensitivity,
        );
        let mut params = knot_params(&knots, &mut rng);
        params.push(random_values(&mut rng, 3, 0.002));
        params.push(random_values(&mut rng, GYRO_SCALE_DIM, 0.03));
        let mut sizes = vec![3, GYRO_SCALE_DIM];
        if g_sensitivity {
            params.push(random_values(&mut rng, GYRO_GSENS_DIM, 0.001));
            sizes.push(GYRO_GSENS_DIM);
        }
        check_factor(&factor, &params, &layout(&sizes), 1e-4, |_| 1e-6);
        Ok(())
    }

    #[test]
    fn fd_gyro_intrinsics_factor() -> TestResult {
        check_gyro(false)
    }

    #[test]
    fn fd_gyro_intrinsics_factor_with_g_sensitivity() -> TestResult {
        check_gyro(true)
    }

    #[test]
    fn fd_accel_intrinsics_factor() -> TestResult {
        let mut rng = XorShift(0x5151_0002);
        let knots: [SE3; 4] = fixture_knots(&mut rng);
        let t_imu = 5 * DT_NS + DT_NS * 7 / 10;
        let weight = Vector3::new(1.0 / 0.2, 1.0 / 0.25, 1.0 / 0.2);
        let factor =
            AccelIntrinsicsFactor::new(timing(), t_imu, Vector3::new(1.1, -2.3, 9.4), weight);
        let mut params = knot_params(&knots, &mut rng);
        params.push(random_values(&mut rng, 3, 0.02));
        params.push(vec![0.15, -0.35, 9.8]);
        params.push(random_values(&mut rng, ACCEL_SCALE_DIM, 0.03));
        check_factor(
            &factor,
            &params,
            &layout(&[3, 3, ACCEL_SCALE_DIM]),
            1e-4,
            |_| 1e-6,
        );
        Ok(())
    }

    #[test]
    fn zero_intrinsics_reproduce_the_bias_only_residuals() {
        let mut rng = XorShift(0x5151_0003);
        let knots: [SE3; 4] = fixture_knots(&mut rng);
        let t_imu = 5 * DT_NS + DT_NS / 2;
        let weight = Vector3::new(100.0, 120.0, 90.0);
        let gyro_raw = Vector3::new(0.31, -0.22, 0.47);
        let accel_raw = Vector3::new(1.2, -0.7, 9.7);
        let knot_values: Vec<Vec<f64>> =
            knots.iter().map(|k| k.as_param_slice().to_vec()).collect();
        let bias = vec![0.001, -0.002, 0.0005];
        let gravity = vec![0.1, -0.2, 9.8];

        let mut params: Vec<&[f64]> = knot_values.iter().map(Vec::as_slice).collect();
        params.push(&bias);
        let zeros9 = [0.0; 9];
        let zeros6 = [0.0; 6];

        let mut old = [0.0; 3];
        GyroFactor::new(timing(), t_imu, gyro_raw, weight).linearize(&params, &mut old, None);
        let mut with_scale = params.clone();
        with_scale.push(&zeros9);
        with_scale.push(&zeros9);
        let mut new = [0.0; 3];
        GyroIntrinsicsFactor::new(timing(), t_imu, gyro_raw, accel_raw, weight, true).linearize(
            &with_scale,
            &mut new,
            None,
        );
        assert_close(&old, &new);

        params.push(&gravity);
        let mut old = [0.0; 3];
        AccelFactor::new(timing(), t_imu, accel_raw, weight).linearize(&params, &mut old, None);
        params.push(&zeros6);
        let mut new = [0.0; 3];
        AccelIntrinsicsFactor::new(timing(), t_imu, accel_raw, weight)
            .linearize(&params, &mut new, None);
        assert_close(&old, &new);
    }

    fn assert_close(a: &[f64; 3], b: &[f64; 3]) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-9 * (1.0 + x.abs()), "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn validates_intrinsics_factor_variables() -> FactorResult<()> {
        let k = Variable::new(SE3::identity());
        let v3 = Variable::new(Rn::new(DVector::zeros(3)));
        let v6 = Variable::new(Rn::new(DVector::zeros(6)));
        let v9 = Variable::new(Rn::new(DVector::zeros(9)));

        let g_no = GyroIntrinsicsFactor::new(
            timing(),
            0,
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::repeat(1.0),
            false,
        );
        g_no.validate_variables(&[&k, &k, &k, &k, &v3, &v9])?;
        assert!(
            g_no.validate_variables(&[&k, &k, &k, &k, &v3, &v9, &v9])
                .is_err()
        );

        let g_yes = GyroIntrinsicsFactor::new(
            timing(),
            0,
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::repeat(1.0),
            true,
        );
        g_yes.validate_variables(&[&k, &k, &k, &k, &v3, &v9, &v9])?;
        assert!(
            g_yes
                .validate_variables(&[&k, &k, &k, &k, &v3, &v9])
                .is_err()
        );

        let a = AccelIntrinsicsFactor::new(timing(), 0, Vector3::zeros(), Vector3::repeat(1.0));
        a.validate_variables(&[&k, &k, &k, &k, &v3, &v3, &v6])?;
        assert!(
            a.validate_variables(&[&k, &k, &k, &k, &v3, &v3, &v9])
                .is_err()
        );

        let p = IntrinsicsPriorFactor::new(6, 0.1);
        p.validate_variables(&[&v6])?;
        assert!(p.validate_variables(&[&v3]).is_err());
        Ok(())
    }
}

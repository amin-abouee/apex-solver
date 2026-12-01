//! IMU preintegration using midpoint integration.
//!
//! Accumulates IMU measurements between two keyframes into compact relative-motion
//! constraints, following the OKVIS2-X formulation.  The output is an SE_2(3)
//! group element (via `delta_se23()`) used by `ImuFactor` and `CombinedImuFactor`.
//!
//! All accumulated quantities are expressed in the **body frame at `t0`**.
//! Covariance is propagated in the 4-component form
//! `P = σ_g²·P₀ + σ_a²·P₁ + σ_gw²·P₂ + σ_aw²·P₃`,
//! matching the `dPdsigma_` decomposition of OKVIS2-X exactly.
//!
//! The numerics are those of `apex_solver::factors::imu::preintegration` at the
//! source-of-truth revision, ported unchanged (see `preintegration/golden.rs`).

use std::sync::Arc;

use apex_manifolds::Tangent;
use apex_manifolds::so3::SO3Tangent;
use nalgebra::{Matrix3, SMatrix, UnitQuaternion, Vector3};

use super::calibration::{ImuCalibrationRef, sym_cross, sym_cross_design};
use super::error::LogError;
use super::math::{add_block_diagonals, sinc, skew, symm_sqrt_inverse, symmetrize};
use super::types::{
    ImuMeasurement, ImuParameters, PreintegrationError, SpeedAndBias, SpeedAndBiasExt,
};

mod accessors;
mod propagation;

#[cfg(test)]
mod calibration_tests;
#[cfg(test)]
mod golden;
#[cfg(test)]
mod golden_data;
#[cfg(test)]
mod tests;

/// The span checks shared by the `try_new*` constructors: a finite, forward
/// interval, and samples that overlap it (an empty buffer is accepted).
#[track_caller]
fn check_span(
    measurements: &[ImuMeasurement],
    t0: f64,
    t1: f64,
) -> Result<(), PreintegrationError> {
    if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
        return Err(PreintegrationError::NonPositiveInterval { t0, t1 }.log());
    }
    if let (Some(first), Some(last)) = (measurements.first(), measurements.last())
        && (last.timestamp < t0 || first.timestamp > t1)
    {
        return Err(PreintegrationError::EmptyIntegration {
            got: measurements.len(),
            first: first.timestamp,
            last: last.timestamp,
            t0,
            t1,
        }
        .log());
    }
    Ok(())
}

/// Accumulated preintegration state between two keyframes.
#[derive(Clone)]
pub struct ImuPreintegration {
    // Configuration
    imu_params: ImuParameters,
    measurements: Arc<[ImuMeasurement]>,
    temperatures: Option<Arc<[f64]>>,
    t0: f64,
    t1: f64,
    delta_temp: f64,

    // Preintegrated increments (body frame at t0)
    /// ΔR: preintegrated rotation
    delta_q: UnitQuaternion<f64>,
    /// ∫ R(τ) dτ
    c_integral: Matrix3<f64>,
    /// ∫∫ R(τ) dτ²
    c_doubleintegral: Matrix3<f64>,
    /// Δv: ∫ R(τ) a(τ) dτ
    acc_integral: Vector3<f64>,
    /// Δp: ∫∫ R(τ) a(τ) dτ²
    acc_doubleintegral: Vector3<f64>,

    // Cross-term for bias Jacobians
    cross: Matrix3<f64>,

    // First-order bias correction sub-Jacobians
    dalpha_db_g: Matrix3<f64>,
    dv_db_g: Matrix3<f64>,
    dp_db_g: Matrix3<f64>,

    // First-order calibration sub-Jacobians (26-DoF hardware calibration model)
    calib_ref: ImuCalibrationRef,
    cross_gm: SMatrix<f64, 3, 9>,
    dv_dgm: SMatrix<f64, 3, 9>,
    dp_dgm: SMatrix<f64, 3, 9>,
    dv_dsa: Matrix3<f64>,
    dp_dsa: Matrix3<f64>,
    dv_dacc_cross: Matrix3<f64>,
    dp_dacc_cross: Matrix3<f64>,
    dv_dacc_align: Matrix3<f64>,
    dp_dacc_align: Matrix3<f64>,
    cross_gt: Matrix3<f64>,
    dv_dgt: Matrix3<f64>,
    dp_dgt: Matrix3<f64>,
    dtheta_dtm: SMatrix<f64, 3, 2>,
    dv_dtm: SMatrix<f64, 3, 2>,
    dp_dtm: SMatrix<f64, 3, 2>,
    /// `(w_start, a_start, temp_start)` at `t0`, preserved across `append`.
    start_boundary: Option<(Vector3<f64>, Vector3<f64>, f64)>,

    // 4-component covariance decomposition (OKVIS dPdsigma_)
    dp_dsigma: [SMatrix<f64, 15, 15>; 4],

    // Derived
    p_delta: SMatrix<f64, 15, 15>,
    square_root_information: SMatrix<f64, 15, 15>,
    kinematic_square_root_information: SMatrix<f64, 9, 9>,

    // Linearization point
    speed_and_biases_ref: SpeedAndBias,
}

impl ImuPreintegration {
    /// Create and immediately integrate measurements over `[t0, t1]`.
    /// Create and integrate, rejecting inputs that would integrate to a
    /// misleading result rather than to an error.
    ///
    /// Two conditions are checked, and neither is implied by the other:
    ///
    /// * the interval must be finite and run forwards, because the IMU factors
    ///   apply a gravity correction over `delta_t()` and a non-positive span
    ///   silently flips or zeroes it;
    /// * the samples must overlap the interval, because both boundaries
    ///   zero-order-hold the nearest reading, and a buffer lying wholly outside
    ///   `[t0, t1]` would be extrapolated across the whole span and returned as
    ///   though it had been measured.
    ///
    /// # Errors
    ///
    /// [`PreintegrationError::NonPositiveInterval`] or
    /// [`PreintegrationError::EmptyIntegration`].
    ///
    /// The samples are stored behind a shared `Arc<[ImuMeasurement]>`: a
    /// caller that already holds the samples in a shared buffer can pass it
    /// by refcount instead of cloning the collection.
    pub fn try_new(
        measurements: impl Into<Arc<[ImuMeasurement]>>,
        imu_params: ImuParameters,
        t0: f64,
        t1: f64,
        speed_and_biases: &SpeedAndBias,
    ) -> Result<Self, PreintegrationError> {
        let measurements: Arc<[ImuMeasurement]> = measurements.into();
        check_span(&measurements, t0, t1)?;
        Ok(Self::new(
            measurements,
            imu_params,
            t0,
            t1,
            speed_and_biases,
        ))
    }

    /// Create and immediately integrate measurements over `[t0, t1]` with an
    /// explicit gyroscope scale/misalignment perturbation `gyro_matrix` (`G` in
    /// `ω_cal = (I + G)·ω_raw − b_g`) and accelerometer scale perturbation
    /// `accel_scale` (`s` in `a_cal = (1 + s) ⊙ a_raw − b_a`).
    ///
    /// # Errors
    ///
    /// [`PreintegrationError::NonPositiveInterval`] or
    /// [`PreintegrationError::EmptyIntegration`].
    pub fn try_new_calibrated(
        measurements: impl Into<Arc<[ImuMeasurement]>>,
        imu_params: ImuParameters,
        t0: f64,
        t1: f64,
        speed_and_biases: &SpeedAndBias,
        gyro_matrix: Matrix3<f64>,
        accel_scale: Vector3<f64>,
    ) -> Result<Self, PreintegrationError> {
        let measurements: Arc<[ImuMeasurement]> = measurements.into();
        check_span(&measurements, t0, t1)?;
        Ok(Self::new_calibrated(
            measurements,
            imu_params,
            t0,
            t1,
            speed_and_biases,
            gyro_matrix,
            accel_scale,
        ))
    }

    /// Create and integrate with zero calibration perturbation (`G = 0`, `s = 0`).
    pub fn new(
        measurements: Arc<[ImuMeasurement]>,
        imu_params: ImuParameters,
        t0: f64,
        t1: f64,
        speed_and_biases: &SpeedAndBias,
    ) -> Self {
        Self::new_calibrated(
            measurements,
            imu_params,
            t0,
            t1,
            speed_and_biases,
            Matrix3::zeros(),
            Vector3::zeros(),
        )
    }

    /// Create and integrate with explicit `(gyro_matrix, accel_scale)`
    /// linearization points.
    pub fn new_calibrated(
        measurements: Arc<[ImuMeasurement]>,
        imu_params: ImuParameters,
        t0: f64,
        t1: f64,
        speed_and_biases: &SpeedAndBias,
        gyro_matrix: Matrix3<f64>,
        accel_scale: Vector3<f64>,
    ) -> Self {
        Self::new_full_calibrated(
            measurements,
            None,
            imu_params,
            t0,
            t1,
            speed_and_biases,
            ImuCalibrationRef {
                gyro_matrix,
                accel_scale,
                ..ImuCalibrationRef::default()
            },
        )
    }

    /// Create and integrate measurements over `[t0, t1]` with optional
    /// relative IMU temperatures `temperatures` (`T - T_ref` aligned with
    /// `measurements`) and full 26-DoF [`ImuCalibrationRef`].
    ///
    /// # Errors
    ///
    /// [`PreintegrationError::NonPositiveInterval`] or
    /// [`PreintegrationError::EmptyIntegration`].
    pub fn try_new_full_calibrated(
        measurements: impl Into<Arc<[ImuMeasurement]>>,
        temperatures: Option<Arc<[f64]>>,
        imu_params: ImuParameters,
        t0: f64,
        t1: f64,
        speed_and_biases: &SpeedAndBias,
        calib: ImuCalibrationRef,
    ) -> Result<Self, PreintegrationError> {
        let measurements: Arc<[ImuMeasurement]> = measurements.into();
        check_span(&measurements, t0, t1)?;
        Ok(Self::new_full_calibrated(
            measurements,
            temperatures,
            imu_params,
            t0,
            t1,
            speed_and_biases,
            calib,
        ))
    }

    /// Create and integrate with optional temperatures and explicit 26-DoF
    /// [`ImuCalibrationRef`] linearization point.
    pub fn new_full_calibrated(
        measurements: Arc<[ImuMeasurement]>,
        temperatures: Option<Arc<[f64]>>,
        imu_params: ImuParameters,
        t0: f64,
        t1: f64,
        speed_and_biases: &SpeedAndBias,
        calib: ImuCalibrationRef,
    ) -> Self {
        let mut preint = Self {
            imu_params,
            measurements,
            temperatures,
            t0,
            t1,
            delta_temp: 0.0,
            delta_q: UnitQuaternion::identity(),
            c_integral: Matrix3::zeros(),
            c_doubleintegral: Matrix3::zeros(),
            acc_integral: Vector3::zeros(),
            acc_doubleintegral: Vector3::zeros(),
            cross: Matrix3::zeros(),
            dalpha_db_g: Matrix3::zeros(),
            dv_db_g: Matrix3::zeros(),
            dp_db_g: Matrix3::zeros(),
            calib_ref: calib,
            cross_gm: SMatrix::zeros(),
            dv_dgm: SMatrix::zeros(),
            dp_dgm: SMatrix::zeros(),
            dv_dsa: Matrix3::zeros(),
            dp_dsa: Matrix3::zeros(),
            dv_dacc_cross: Matrix3::zeros(),
            dp_dacc_cross: Matrix3::zeros(),
            dv_dacc_align: Matrix3::zeros(),
            dp_dacc_align: Matrix3::zeros(),
            cross_gt: Matrix3::zeros(),
            dv_dgt: Matrix3::zeros(),
            dp_dgt: Matrix3::zeros(),
            dtheta_dtm: SMatrix::zeros(),
            dv_dtm: SMatrix::zeros(),
            dp_dtm: SMatrix::zeros(),
            start_boundary: None,
            dp_dsigma: [SMatrix::zeros(); 4],
            p_delta: SMatrix::zeros(),
            square_root_information: SMatrix::zeros(),
            kinematic_square_root_information: SMatrix::zeros(),
            speed_and_biases_ref: *speed_and_biases,
        };
        preint.redo_preintegration(speed_and_biases);
        preint
    }

    /// Full re-integration from scratch at the given bias linearization point.
    pub fn redo_preintegration(&mut self, speed_and_biases: &SpeedAndBias) -> usize {
        self.delta_temp = 0.0;
        self.delta_q = UnitQuaternion::identity();
        self.c_integral = Matrix3::zeros();
        self.c_doubleintegral = Matrix3::zeros();
        self.acc_integral = Vector3::zeros();
        self.acc_doubleintegral = Vector3::zeros();
        self.cross = Matrix3::zeros();
        self.dalpha_db_g = Matrix3::zeros();
        self.dv_db_g = Matrix3::zeros();
        self.dp_db_g = Matrix3::zeros();
        self.cross_gm = SMatrix::zeros();
        self.dv_dgm = SMatrix::zeros();
        self.dp_dgm = SMatrix::zeros();
        self.dv_dsa = Matrix3::zeros();
        self.dp_dsa = Matrix3::zeros();
        self.dv_dacc_cross = Matrix3::zeros();
        self.dp_dacc_cross = Matrix3::zeros();
        self.dv_dacc_align = Matrix3::zeros();
        self.dp_dacc_align = Matrix3::zeros();
        self.cross_gt = Matrix3::zeros();
        self.dv_dgt = Matrix3::zeros();
        self.dp_dgt = Matrix3::zeros();
        self.dtheta_dtm = SMatrix::zeros();
        self.dv_dtm = SMatrix::zeros();
        self.dp_dtm = SMatrix::zeros();
        self.start_boundary = None;
        self.dp_dsigma = [SMatrix::zeros(); 4];
        self.speed_and_biases_ref = *speed_and_biases;
        self.integrate_from(0, self.t0, speed_and_biases)
    }

    /// Append new measurements and extend to `t1_new` without resetting.
    pub fn append(
        &mut self,
        new_measurements: &[ImuMeasurement],
        t1_new: f64,
        speed_and_biases: &SpeedAndBias,
    ) -> usize {
        let prev_t1 = self.t1;
        let last_ts = self
            .measurements
            .last()
            .map_or(f64::NEG_INFINITY, |m| m.timestamp);
        if new_measurements
            .iter()
            .any(|m| m.timestamp > last_ts + 1e-12)
        {
            let mut updated = Vec::with_capacity(self.measurements.len() + new_measurements.len());
            updated.extend_from_slice(&self.measurements);
            updated.extend(
                new_measurements
                    .iter()
                    .copied()
                    .filter(|m| m.timestamp > last_ts + 1e-12),
            );
            self.measurements = updated.into();
        }
        self.t1 = t1_new;
        if t1_new <= prev_t1 || self.measurements.len() < 2 {
            return 0;
        }
        let start_idx = self
            .measurements
            .partition_point(|m| m.timestamp <= prev_t1)
            .saturating_sub(1);
        self.integrate_from(start_idx, prev_t1, speed_and_biases)
    }

    /// Core integration loop starting from measurement-pair index `start_idx`
    /// at interval start `window_start`.
    ///
    /// Formulas match `ImuError::redoPreintegration` in OKVIS2-X.
    fn integrate_from(
        &mut self,
        start_idx: usize,
        window_start: f64,
        speed_and_biases: &SpeedAndBias,
    ) -> usize {
        let b_g = speed_and_biases.gyro_bias();
        let b_a = speed_and_biases.accel_bias();

        let sigma_g_c = self.imu_params.sigma_g_c;
        let sigma_a_c = self.imu_params.sigma_a_c;
        let g_max = self.imu_params.g_max;
        let a_max = self.imu_params.a_max;
        let r_bs = self.imu_params.rotation_body_from_sensor();
        let s_a = self.imu_params.s_a;
        let acc_to_body =
            r_bs * Matrix3::from_diagonal(&Vector3::new(1.0 / s_a.x, 1.0 / s_a.y, 1.0 / s_a.z));

        let n = self.measurements.len();
        if n < 2 {
            return 0;
        }

        let mut num_steps = 0;
        let mut has_started = false;
        let mut time = window_start;
        let mut w_end = Vector3::zeros();
        let mut a_end = Vector3::zeros();
        let mut temp_end = 0.0_f64;

        for i in start_idx..(n - 1) {
            let raw_omega_0 = self.measurements[i].measurement.gyroscopes;
            let raw_acc_0 = self.measurements[i].measurement.accelerometers;
            let orig_acc_1 = self.measurements[i + 1].measurement.accelerometers;
            let mut omega_s_0 = raw_omega_0;
            let mut omega_s_1 = self.measurements[i + 1].measurement.gyroscopes;
            let mut acc_s_0 = raw_acc_0;
            let mut acc_s_1 = orig_acc_1;
            let (raw_temp_0, mut temp_1) = match &self.temperatures {
                Some(temps) => (
                    temps.get(i).copied().unwrap_or(0.0),
                    temps.get(i + 1).copied().unwrap_or(0.0),
                ),
                None => (0.0, 0.0),
            };
            let mut temp_0 = raw_temp_0;

            let t0_meas = self.measurements[i].timestamp;
            let t1_meas = self.measurements[i + 1].timestamp;

            if t1_meas <= window_start {
                continue;
            }

            // Interpolate at start boundary
            if !has_started {
                let interval = t1_meas - t0_meas;
                if interval > 1e-12 {
                    let r = (window_start - t0_meas) / interval;
                    if r > 0.0 {
                        omega_s_0 = (1.0 - r) * raw_omega_0 + r * omega_s_1;
                        acc_s_0 = (1.0 - r) * raw_acc_0 + r * acc_s_1;
                        temp_0 = (1.0 - r) * raw_temp_0 + r * temp_1;
                    }
                }
                time = if t0_meas > window_start {
                    t0_meas
                } else {
                    window_start
                };
            }

            // Interpolate at end boundary using the raw sample at `t0_meas`.
            let next_time = t1_meas;
            let end = self.t1;
            let dt = if next_time > end {
                let interval = next_time - t0_meas;
                if interval > 1e-12 {
                    let r = (end - t0_meas) / interval;
                    omega_s_1 = (1.0 - r) * raw_omega_0 + r * omega_s_1;
                    acc_s_1 = (1.0 - r) * raw_acc_0 + r * acc_s_1;
                    temp_1 = (1.0 - r) * raw_temp_0 + r * temp_1;
                }
                end - time
            } else {
                next_time - time
            };

            if dt < 1e-12 {
                time = next_time;
                continue;
            }

            let gyr_sat_mult = if omega_s_0
                .iter()
                .chain(omega_s_1.iter())
                .any(|&v| v.abs() > g_max)
            {
                100.0_f64
            } else {
                1.0_f64
            };
            let acc_sat_mult = if acc_s_0
                .iter()
                .chain(acc_s_1.iter())
                .any(|&v| v.abs() > a_max)
            {
                100.0_f64
            } else {
                1.0_f64
            };

            let calib = self.calib_ref;
            let eval_omega = |w_raw: &Vector3<f64>, t_rel: f64| -> Vector3<f64> {
                r_bs * ((Matrix3::identity() + calib.gyro_matrix) * w_raw
                    + t_rel * calib.gyro_temp.component_mul(w_raw)
                    - b_g)
            };
            let eval_acc = |a_raw: &Vector3<f64>| -> Vector3<f64> {
                let delta = calib.accel_scale.component_mul(a_raw)
                    + sym_cross(&calib.accel_cross, a_raw)
                    + calib.accel_align.cross(a_raw);
                r_bs * (a_raw + delta - b_a).component_div(&s_a)
            };

            if !has_started {
                let w0 = eval_omega(&omega_s_0, temp_0);
                let a0 = eval_acc(&acc_s_0);
                if self.start_boundary.is_none() {
                    self.start_boundary = Some((w0, a0, temp_0));
                }
                has_started = true;
            }
            w_end = eval_omega(&omega_s_1, temp_1);
            a_end = eval_acc(&acc_s_1);
            temp_end = temp_1;

            let omega_meas = 0.5 * (omega_s_0 + omega_s_1);
            let acc_meas = 0.5 * (acc_s_0 + acc_s_1);
            let temp_rel = 0.5 * (temp_0 + temp_1);
            let omega_true = eval_omega(&omega_meas, temp_rel);
            let acc_true = eval_acc(&acc_meas);

            // ── Quaternion propagation ──────────────────────────────────────
            let theta_half = omega_true.norm() * 0.5 * dt;
            let dq = {
                let w = theta_half.cos();
                let s = sinc(theta_half);
                let v = s * omega_true * 0.5 * dt;
                UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, v.x, v.y, v.z))
            };
            let c_before = self.delta_q.to_rotation_matrix().into_inner();
            let delta_q_new = self.delta_q * dq;
            let c_after = delta_q_new.to_rotation_matrix().into_inner();
            let c_mid = 0.5 * (c_before + c_after);

            // Save old state (OKVIS memory-shift pattern)
            let acc_integral_old = self.acc_integral;
            let c_integral_old = self.c_integral;
            let dv_db_g_old = self.dv_db_g;
            let cross_old = self.cross;

            // ── Accumulate integrals ───────────────────────────────────────
            let c_integral_1 = c_integral_old + c_mid * dt;
            let acc_integral_1 = acc_integral_old + c_mid * acc_true * dt;

            // 0.5, not OKVIS's 0.25. `redoPreintegration` writes
            //
            //     acc_doubleintegral += acc_integral*dt
            //                         + 0.25*(C*a + C_1*a_1)*dt*dt
            //
            // where the bracket is a **sum** of the two rotated accelerations,
            // so its 0.25 is 0.5 (the trapezoid) times 0.5 (the `½at²`).
            // `c_mid` above is already the average, so carrying 0.25 across
            // halves the quadratic term. The consequence is not noise: the
            // position increment comes out short by 0.25*a*dt per second of
            // integration — 5 % of Δp at 200 Hz over a 20 Hz frame interval —
            // in the same direction every interval, which the estimator can
            // only absorb by inflating the accelerometer bias.
            self.c_doubleintegral += c_integral_old * dt + 0.5 * c_mid * dt * dt;
            self.acc_doubleintegral += acc_integral_old * dt + 0.5 * c_mid * acc_true * dt * dt;
            self.c_integral = c_integral_1;
            self.acc_integral = acc_integral_1;

            // ── Sub-Jacobian propagation ───────────────────────────────────
            let omega_dt = omega_true * dt;
            let jr = SO3Tangent::new(omega_dt).right_jacobian();

            let dq_inv_rot = dq.inverse().to_rotation_matrix().into_inner();
            let cross_new = dq_inv_rot * cross_old + jr * r_bs * dt;

            self.dalpha_db_g += c_after * jr * r_bs * dt;

            let acc_skew = skew(&acc_true);
            let dv_db_g_step =
                0.5 * dt * (c_before * acc_skew * cross_old + c_after * acc_skew * cross_new);
            let dv_db_g_1 = dv_db_g_old + dv_db_g_step;

            let dp_db_g_step = dv_db_g_old * dt + 0.5 * dt * dv_db_g_step;
            self.dp_db_g += dp_db_g_step;
            self.dv_db_g = dv_db_g_1;
            self.cross = cross_new;

            // Calibration sub-Jacobians for 3x3 gyro perturbation `G` (row-major
            // 9-vector) and 3D accelerometer scale perturbation `s_a`.
            let mut kw = SMatrix::<f64, 3, 9>::zeros();
            for row in 0..3 {
                kw[(row, 3 * row)] = omega_meas.x;
                kw[(row, 3 * row + 1)] = omega_meas.y;
                kw[(row, 3 * row + 2)] = omega_meas.z;
            }
            let cross_gm_old = self.cross_gm;
            let dv_dgm_old = self.dv_dgm;
            let cross_gm_new = dq_inv_rot * cross_gm_old + jr * r_bs * kw * dt;
            let dv_dgm_step = -0.5
                * dt
                * (c_before * acc_skew * cross_gm_old + c_after * acc_skew * cross_gm_new);
            let dp_dgm_step = dv_dgm_old * dt + 0.5 * dt * dv_dgm_step;
            self.dp_dgm += dp_dgm_step;
            self.dv_dgm = dv_dgm_old + dv_dgm_step;
            self.cross_gm = cross_gm_new;

            // Helper closure equivalent for a 3-col gyro-like perturbation `k_col` (3x3).
            let propagate_gyro_calib =
                |cross_state: &mut Matrix3<f64>,
                 dv_state: &mut Matrix3<f64>,
                 dp_state: &mut Matrix3<f64>,
                 k_mat: &Matrix3<f64>| {
                    let old_c = *cross_state;
                    let old_v = *dv_state;
                    let new_c = dq_inv_rot * old_c + jr * r_bs * k_mat * dt;
                    let dv_step =
                        -0.5 * dt * (c_before * acc_skew * old_c + c_after * acc_skew * new_c);
                    *dp_state += old_v * dt + 0.5 * dt * dv_step;
                    *dv_state = old_v + dv_step;
                    *cross_state = new_c;
                };

            let da_dsa = acc_to_body * Matrix3::from_diagonal(&acc_meas);
            let dv_dsa_old = self.dv_dsa;
            self.dp_dsa += dv_dsa_old * dt + 0.5 * c_mid * da_dsa * dt * dt;
            self.dv_dsa = dv_dsa_old + c_mid * da_dsa * dt;

            let da_dcross = acc_to_body * sym_cross_design(&acc_meas);
            let dv_dcross_old = self.dv_dacc_cross;
            self.dp_dacc_cross += dv_dcross_old * dt + 0.5 * c_mid * da_dcross * dt * dt;
            self.dv_dacc_cross = dv_dcross_old + c_mid * da_dcross * dt;

            let da_dalign = acc_to_body * (-skew(&acc_meas));
            let dv_dalign_old = self.dv_dacc_align;
            self.dp_dacc_align += dv_dalign_old * dt + 0.5 * c_mid * da_dalign * dt * dt;
            self.dv_dacc_align = dv_dalign_old + c_mid * da_dalign * dt;

            let k_gt = temp_rel * Matrix3::from_diagonal(&omega_meas);
            propagate_gyro_calib(
                &mut self.cross_gt,
                &mut self.dv_dgt,
                &mut self.dp_dgt,
                &k_gt,
            );

            // Time offset column 1 (`dt_acc_gyro`): sample derivative of raw accel.
            let sample_span = t1_meas - t0_meas;
            if sample_span > 1e-12 {
                let raw_adot = (orig_acc_1 - raw_acc_0) / sample_span;
                let delta_adot = calib.accel_scale.component_mul(&raw_adot)
                    + sym_cross(&calib.accel_cross, &raw_adot)
                    + calib.accel_align.cross(&raw_adot);
                let adot_true = acc_to_body * (raw_adot + delta_adot);
                let dv_tm1_old = self.dv_dtm.column(1).into_owned();
                let dp_tm1_old = self.dp_dtm.column(1).into_owned();
                let dv_tm1_step = c_mid * adot_true * dt;
                self.dp_dtm
                    .column_mut(1)
                    .copy_from(&(dp_tm1_old + dv_tm1_old * dt + 0.5 * dv_tm1_step * dt));
                self.dv_dtm
                    .column_mut(1)
                    .copy_from(&(dv_tm1_old + dv_tm1_step));
            }

            // ── Covariance propagation (frame-t0 error state [δp, δα, δv, δb_g, δb_a]) ──
            // Each step propagates the incremental error without double-counting
            // prior velocity/bias integrals that already propagate through `dt · δv_k`
            // and `δα_k`.
            let acc_integral_step = c_mid * acc_true * dt;

            let mut f_delta = SMatrix::<f64, 15, 15>::identity();
            f_delta
                .fixed_view_mut::<3, 3>(0, 3)
                .copy_from(&(-0.5 * dt * skew(&acc_integral_step)));
            f_delta
                .fixed_view_mut::<3, 3>(0, 6)
                .copy_from(&(dt * Matrix3::identity()));
            f_delta
                .fixed_view_mut::<3, 3>(0, 12)
                .copy_from(&(-0.5 * c_mid * dt * dt));
            f_delta
                .fixed_view_mut::<3, 3>(3, 9)
                .copy_from(&(-dt * c_after));
            f_delta
                .fixed_view_mut::<3, 3>(6, 3)
                .copy_from(&(-skew(&acc_integral_step)));
            f_delta
                .fixed_view_mut::<3, 3>(6, 12)
                .copy_from(&(-c_mid * dt));

            // Per-sigma² discrete step process noise (continuous-time white noise
            // integrated over `dt`, including the exact `½ dt²` position–velocity
            // cross-covariance of accelerometer noise).
            let k_diagonals: [&[(usize, f64)]; 4] = [
                &[(3, gyr_sat_mult * dt)],
                &[
                    (0, (dt * dt * dt / 3.0) * acc_sat_mult.powi(3)),
                    (6, acc_sat_mult * dt),
                ],
                &[(9, dt)],
                &[(12, dt)],
            ];

            let f_t = f_delta.transpose();
            for (idx, (dp, blocks)) in self.dp_dsigma.iter_mut().zip(k_diagonals).enumerate() {
                *dp = f_delta * *dp * f_t;
                add_block_diagonals(dp, blocks);
                if idx == 1 {
                    let pv = 0.5 * dt * dt * acc_sat_mult * acc_sat_mult;
                    for axis in 0..3 {
                        dp[(axis, 6 + axis)] += pv;
                        dp[(6 + axis, axis)] += pv;
                    }
                }
                symmetrize(dp);
            }

            self.delta_q = delta_q_new;
            time = next_time;
            num_steps += 1;

            if next_time >= end {
                break;
            }
        }

        // Camera-to-IMU clock shift (`dt_cam_imu`, col 0 of `d*_dtm`) shifts
        // both integration boundaries by `d_tm0`: `w_start, a_start` leave the
        // front and `w_end, a_end` enter the back (`preintegration.hpp:94-96`).
        if num_steps > 0
            && let Some((w_start, a_start, temp_start)) = self.start_boundary
        {
            self.delta_temp = temp_end - temp_start;
            let dt_total = self.t1 - self.t0;
            let r_t = self.delta_q.inverse().to_rotation_matrix().into_inner();
            let rot = self.delta_q.to_rotation_matrix().into_inner();
            self.dtheta_dtm
                .column_mut(0)
                .copy_from(&(w_end - r_t * w_start));
            self.dv_dtm
                .column_mut(0)
                .copy_from(&(-w_start.cross(&self.acc_integral) - a_start + rot * a_end));
            self.dp_dtm.column_mut(0).copy_from(
                &(-w_start.cross(&self.acc_doubleintegral) - a_start * dt_total
                    + self.acc_integral),
            );
        }

        // Combine covariance components
        let sg2 = sigma_g_c * sigma_g_c;
        let sa2 = sigma_a_c * sigma_a_c;
        let sgw2 = self.imu_params.sigma_gw_c * self.imu_params.sigma_gw_c;
        let saw2 = self.imu_params.sigma_aw_c * self.imu_params.sigma_aw_c;

        self.p_delta = sg2 * self.dp_dsigma[0]
            + sa2 * self.dp_dsigma[1]
            + sgw2 * self.dp_dsigma[2]
            + saw2 * self.dp_dsigma[3];
        self.p_delta = 0.5 * (self.p_delta + self.p_delta.transpose());
        self.square_root_information = symm_sqrt_inverse(&self.p_delta);

        // Kinematic-only weighting for the non-combined factors: measurement
        // noise alone, with the two random-walk terms deliberately excluded.
        let p_measurement = sg2 * self.dp_dsigma[0] + sa2 * self.dp_dsigma[1];
        let kinematic = p_measurement.fixed_view::<9, 9>(0, 0).into_owned();
        let kinematic = 0.5 * (kinematic + kinematic.transpose());
        self.kinematic_square_root_information = symm_sqrt_inverse(&kinematic);

        num_steps
    }

    /// Add diagonal position (`[m]`) and rotation (`[rad]`) noise floors to
    /// the preintegrated covariance and recompute square-root information
    /// matrices (matching SLAM Dunk's `+0.001 m` / `+0.0001 rad` floor).
    pub fn add_covariance_floor(&mut self, pos_sigma_m: f64, rot_sigma_rad: f64) {
        let pos_var = pos_sigma_m.max(0.0).powi(2);
        let rot_var = rot_sigma_rad.max(0.0).powi(2);
        if pos_var == 0.0 && rot_var == 0.0 {
            return;
        }
        for k in 0..3 {
            self.p_delta[(k, k)] += pos_var;
            self.p_delta[(3 + k, 3 + k)] += rot_var;
        }
        self.p_delta = 0.5 * (self.p_delta + self.p_delta.transpose());
        self.square_root_information = symm_sqrt_inverse(&self.p_delta);

        let sg2 = self.imu_params.sigma_g_c * self.imu_params.sigma_g_c;
        let sa2 = self.imu_params.sigma_a_c * self.imu_params.sigma_a_c;
        let p_measurement = sg2 * self.dp_dsigma[0] + sa2 * self.dp_dsigma[1];
        let mut kinematic = p_measurement.fixed_view::<9, 9>(0, 0).into_owned();
        for k in 0..3 {
            kinematic[(k, k)] += pos_var;
            kinematic[(3 + k, 3 + k)] += rot_var;
        }
        let kinematic = 0.5 * (kinematic + kinematic.transpose());
        self.kinematic_square_root_information = symm_sqrt_inverse(&kinematic);
    }
}

//! Read-only accessors of [`ImuPreintegration`].

use apex_manifolds::se23::SE23;
use apex_manifolds::sgal3::SGal3;
use nalgebra::{Matrix3, SMatrix, UnitQuaternion, Vector3};

use super::ImuPreintegration;
use crate::imu::calibration::ImuCalibrationRef;
use crate::imu::types::{ImuParameters, SpeedAndBias};

impl ImuPreintegration {
    // ── Accessors ─────────────────────────────────────────────────────────────

    /// Total integration time span `t1 − t0`.
    pub fn delta_t(&self) -> f64 {
        self.t1 - self.t0
    }

    /// Start time.
    pub fn t0(&self) -> f64 {
        self.t0
    }

    /// End time.
    pub fn t1(&self) -> f64 {
        self.t1
    }

    /// Preintegrated rotation ΔR as unit quaternion.
    pub fn delta_q(&self) -> &UnitQuaternion<f64> {
        &self.delta_q
    }

    /// Δv — velocity increment (acc_integral).
    pub fn acc_integral(&self) -> &Vector3<f64> {
        &self.acc_integral
    }

    /// Δp — position increment (acc_doubleintegral).
    pub fn acc_doubleintegral(&self) -> &Vector3<f64> {
        &self.acc_doubleintegral
    }

    /// ∫ R(τ) dτ — for accel bias correction.
    pub fn c_integral(&self) -> &Matrix3<f64> {
        &self.c_integral
    }

    /// ∫∫ R(τ) dτ² — for accel bias correction.
    pub fn c_doubleintegral(&self) -> &Matrix3<f64> {
        &self.c_doubleintegral
    }

    /// d(Δα)/d(b_g).
    /// `R_bs · diag(1/s_a)` — the map from a sensor-frame accelerometer bias
    /// to its effect on the integrated, body-frame specific force.
    ///
    /// `acc_true = R_bs · ((a_meas − b_a) ⊘ s_a)`, so `∂acc_true/∂b_a` is
    /// `−R_bs · diag(1/s_a)`; the sign lives at the call site.
    fn bias_to_target(&self) -> Matrix3<f64> {
        let inverse_scale = Matrix3::from_diagonal(&Vector3::new(
            1.0 / self.imu_params.s_a.x,
            1.0 / self.imu_params.s_a.y,
            1.0 / self.imu_params.s_a.z,
        ));
        self.imu_params.rotation_body_from_sensor() * inverse_scale
    }

    /// `∂Δv/∂b_a`, up to sign.
    pub fn dv_db_a(&self) -> Matrix3<f64> {
        self.c_integral * self.bias_to_target()
    }

    /// `∂Δp/∂b_a`, up to sign. See [`Self::dv_db_a`].
    pub fn dp_db_a(&self) -> Matrix3<f64> {
        self.c_doubleintegral * self.bias_to_target()
    }

    pub fn dalpha_db_g(&self) -> &Matrix3<f64> {
        &self.dalpha_db_g
    }

    /// Right-tangent `∂Δθ / ∂b_g` (3×3), satisfying
    /// `ΔR(b_g + δb_g) ≈ ΔR(b_g) · Exp(dtheta_db_g · δb_g)`.
    ///
    /// Equal to `−ΔRᵀ · dalpha_db_g`, because `dalpha_db_g` is accumulated in
    /// the frame at `t0` (left tangent of `ΔR`), while `cross` is accumulated
    /// in the frame at `t1` (right tangent of `ΔR`).
    pub fn dtheta_db_g(&self) -> Matrix3<f64> {
        -self.cross
    }

    /// d(Δv)/d(b_g).
    pub fn dv_db_g(&self) -> &Matrix3<f64> {
        &self.dv_db_g
    }

    /// d(Δp)/d(b_g).
    pub fn dp_db_g(&self) -> &Matrix3<f64> {
        &self.dp_db_g
    }

    /// Reference gyroscope scale/misalignment perturbation `G` used during preintegration.
    pub fn gyro_matrix_ref(&self) -> &Matrix3<f64> {
        &self.calib_ref.gyro_matrix
    }

    /// Reference accelerometer scale perturbation `s_a` used during preintegration.
    pub fn accel_scale_ref(&self) -> &Vector3<f64> {
        &self.calib_ref.accel_scale
    }

    /// Full 26-DoF hardware calibration linearization point used during preintegration.
    pub fn calib_ref(&self) -> &ImuCalibrationRef {
        &self.calib_ref
    }

    /// Net IMU temperature change `T(t1) − T(t0)` over the integrated span [°C].
    pub fn delta_temp(&self) -> f64 {
        self.delta_temp
    }

    /// Right-tangent `∂Δθ / ∂vec_row_major(G)` (3×9).
    pub fn dtheta_dgm(&self) -> &SMatrix<f64, 3, 9> {
        &self.cross_gm
    }

    /// `∂Δv / ∂vec_row_major(G)` (3×9).
    pub fn dv_dgm(&self) -> &SMatrix<f64, 3, 9> {
        &self.dv_dgm
    }

    /// `∂Δp / ∂vec_row_major(G)` (3×9).
    pub fn dp_dgm(&self) -> &SMatrix<f64, 3, 9> {
        &self.dp_dgm
    }

    /// `∂Δv / ∂s_a` (3×3).
    pub fn dv_dsa(&self) -> &Matrix3<f64> {
        &self.dv_dsa
    }

    /// `∂Δp / ∂s_a` (3×3).
    pub fn dp_dsa(&self) -> &Matrix3<f64> {
        &self.dp_dsa
    }

    /// `∂Δv / ∂acc_cross` (3×3).
    pub fn dv_dacc_cross(&self) -> &Matrix3<f64> {
        &self.dv_dacc_cross
    }

    /// `∂Δp / ∂acc_cross` (3×3).
    pub fn dp_dacc_cross(&self) -> &Matrix3<f64> {
        &self.dp_dacc_cross
    }

    /// `∂Δv / ∂acc_align` (3×3).
    pub fn dv_dacc_align(&self) -> &Matrix3<f64> {
        &self.dv_dacc_align
    }

    /// `∂Δp / ∂acc_align` (3×3).
    pub fn dp_dacc_align(&self) -> &Matrix3<f64> {
        &self.dp_dacc_align
    }

    /// Right-tangent `∂Δθ / ∂gyro_temp` (3×3).
    pub fn dtheta_dgt(&self) -> &Matrix3<f64> {
        &self.cross_gt
    }

    /// `∂Δv / ∂gyro_temp` (3×3).
    pub fn dv_dgt(&self) -> &Matrix3<f64> {
        &self.dv_dgt
    }

    /// `∂Δp / ∂gyro_temp` (3×3).
    pub fn dp_dgt(&self) -> &Matrix3<f64> {
        &self.dp_dgt
    }

    /// Right-tangent `∂Δθ / ∂bias_temp` (3×3).
    pub fn dtheta_dbt(&self) -> &Matrix3<f64> {
        &self.cross_bt
    }

    /// `∂Δv / ∂bias_temp` (3×3).
    pub fn dv_dbt(&self) -> &Matrix3<f64> {
        &self.dv_dbt
    }

    /// `∂Δp / ∂bias_temp` (3×3).
    pub fn dp_dbt(&self) -> &Matrix3<f64> {
        &self.dp_dbt
    }

    /// Right-tangent `∂Δθ / ∂[dt_cam_imu, dt_acc_gyro]` (3×2).
    pub fn dtheta_dtm(&self) -> &SMatrix<f64, 3, 2> {
        &self.dtheta_dtm
    }

    /// `∂Δv / ∂[dt_cam_imu, dt_acc_gyro]` (3×2).
    pub fn dv_dtm(&self) -> &SMatrix<f64, 3, 2> {
        &self.dv_dtm
    }

    /// `∂Δp / ∂[dt_cam_imu, dt_acc_gyro]` (3×2).
    pub fn dp_dtm(&self) -> &SMatrix<f64, 3, 2> {
        &self.dp_dtm
    }

    /// 9×9 square-root information for the **kinematic** residual `[p, q, v]`,
    /// used by the non-combined factors.
    ///
    /// Built from measurement noise only. The gyro/accel random-walk terms that
    /// [`square_root_information`](Self::square_root_information) includes are
    /// deliberately left out: the non-combined factors model bias evolution
    /// with an explicit bias edge
    /// (see [`bias_random_walk_sigmas`](crate::imu::bias::bias_random_walk_sigmas)), so folding that
    /// uncertainty into the kinematic weighting too would count it twice. This
    /// mirrors GTSAM's split between `PreintegratedImuMeasurements` (9×9) and
    /// `PreintegratedCombinedMeasurements` (15×15).
    pub fn kinematic_square_root_information(&self) -> &SMatrix<f64, 9, 9> {
        &self.kinematic_square_root_information
    }

    /// 15×15 square-root information matrix (Cholesky of P_delta⁻¹).
    ///
    /// Includes the bias random walk, matching the combined factors' 15D
    /// residual.
    pub fn square_root_information(&self) -> &SMatrix<f64, 15, 15> {
        &self.square_root_information
    }

    /// Full 15×15 covariance P_delta.
    pub fn p_delta(&self) -> &SMatrix<f64, 15, 15> {
        &self.p_delta
    }

    /// Bias linearization point.
    pub fn speed_and_biases_ref(&self) -> &SpeedAndBias {
        &self.speed_and_biases_ref
    }

    /// IMU sensor parameters.
    pub fn imu_params(&self) -> &ImuParameters {
        &self.imu_params
    }

    /// Number of stored measurements.
    pub fn num_measurements(&self) -> usize {
        self.measurements.len()
    }

    /// Preintegrated delta as an SE_2(3) element: `SE23(Δp, Δv, ΔR)`.
    pub fn delta_se23(&self) -> SE23 {
        SE23::new(self.acc_doubleintegral, self.acc_integral, self.delta_q)
    }

    /// Preintegrated delta as an SGal(3) element: `SGal3(Δp, Δv, ΔR, Δt)`.
    ///
    /// With frame-i states carried at `s = 0` and frame-j states at
    /// `s = Δt`, the composition `gc_state_i ∘ delta_sgal3()` reproduces the
    /// propagated frame-j state exactly (see [`SGal3`]).
    pub fn delta_sgal3(&self) -> SGal3 {
        SGal3::new(
            self.acc_doubleintegral,
            self.acc_integral,
            self.delta_q,
            self.t1 - self.t0,
        )
    }
}

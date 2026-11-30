//! The 26-DoF hardware calibration linearization point of IMU preintegration
//! and the accelerometer shear helpers it uses.

use nalgebra::{Matrix3, Vector2, Vector3};

/// Total scalar DOF of [`ImuCalibrationRef`].
pub const IMU_CALIBRATION_DIM: usize = 26;

/// Full 26-DoF hardware calibration linearization point for [`ImuPreintegration`](super::ImuPreintegration):
///
/// ```text
///   [0..9]   gyro_matrix   3x3 row-major G in ω_cal += G · ω_raw
///   [9..12]  accel_scale   3D diagonal s_a in a_cal += s_a ⊙ a_raw
///   [12..15] accel_cross   3D symmetric off-diagonal shear [c_xy, c_xz, c_yz]
///   [15..18] accel_align   3D skew-symmetric misalignment ar in a_cal += ar × a_raw
///   [18..21] gyro_temp     3D thermal gyro scale slope gt in ω_cal += ΔT · (gt ⊙ ω_raw)
///   [21..24] bias_temp     3D thermal gyro bias RW slope bt in r_bg = b_g_j - b_g_i - ΔT · bt
///   [24..26] time_offset   2D [dt_cam_imu, dt_acc_gyro] [s]
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ImuCalibrationRef {
    /// 3×3 gyroscope scale and misalignment perturbation `G`.
    pub gyro_matrix: Matrix3<f64>,
    /// 3D diagonal accelerometer scale perturbation `s_a`.
    pub accel_scale: Vector3<f64>,
    /// 3D symmetric off-diagonal accelerometer shear `[c_xy, c_xz, c_yz]`.
    pub accel_cross: Vector3<f64>,
    /// 3D skew-symmetric accelerometer-to-gyroscope misalignment `ar`.
    pub accel_align: Vector3<f64>,
    /// 3D thermal gyroscope scale slope `gt` \[1/°C\].
    pub gyro_temp: Vector3<f64>,
    /// 3D thermal gyroscope bias slope `bt` \[rad/s/°C\].
    pub bias_temp: Vector3<f64>,
    /// 2D clock offsets `[dt_cam_imu, dt_acc_gyro]` \[s\].
    pub time_offset: Vector2<f64>,
}

/// Apply symmetric off-diagonal shear `[c_xy, c_xz, c_yz]` to `a`.
#[inline]
pub(crate) fn sym_cross(c: &Vector3<f64>, a: &Vector3<f64>) -> Vector3<f64> {
    Vector3::new(
        c.x * a.y + c.y * a.z,
        c.x * a.x + c.z * a.z,
        c.y * a.x + c.z * a.y,
    )
}

/// Design matrix `∂(sym_cross(c, a))/∂c` (3×3).
#[inline]
pub(crate) fn sym_cross_design(a: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(a.y, a.z, 0.0, a.x, 0.0, a.z, 0.0, a.x, a.y)
}

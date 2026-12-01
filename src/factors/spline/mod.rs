//! Continuous-time SE(3) B-spline factors for multi-sensor calibration.
//!
//! All factors consume knot poses as ordinary `SE3` variables (stepped with
//! apex-solver's right-plus retraction `T ⊞ δ = T·Exp(δ)`, tangent order
//! `[ρ; θ]`). Local evaluation Jacobians are computed on the stack from
//! [`apex_manifolds::spline::SegmentWindow`] without allocating a scratch
//! spline.
//!
//! Conventions:
//!
//! - Reprojection ([`SplineReprojectionFactor`],
//!   [`RollingShutterReprojectionFactor`]): `uv(T_c_w(t + t_d)·p_world) − observed`.
//! - Gyroscope ([`GyroFactor`], [`GyroIntrinsicsFactor`]): `ω_b(t)` vs.
//!   bias/scale/g-sensitivity-corrected angular rate.
//! - Accelerometer ([`AccelFactor`], [`AccelIntrinsicsFactor`]):
//!   `R(t)ᵀ·(a_w(t) + g)` vs. bias/scale-corrected specific force.
//! - LiDAR point-to-plane ([`PointToPlaneSplineFactor`]):
//!   `w · (n_wᵀ · (T_w_i(t_pt + t_d) · T_i_l · p_l) + d_w)`.

pub mod imu;
pub mod imu_intrinsics;
pub mod lidar;
pub mod reprojection;
#[cfg(test)]
pub(crate) mod test_support;

pub use imu::{AccelFactor, GravityNormFactor, GyroFactor};
pub use imu_intrinsics::{
    ACCEL_SCALE_DIM, ACCEL_SCALE_ENTRIES, AccelIntrinsicsFactor, GYRO_GSENS_DIM, GYRO_SCALE_DIM,
    GyroIntrinsicsFactor, IntrinsicsPriorFactor, accel_scale_matrix,
};
pub use lidar::{LIDAR_SPLINE_WINDOW_KNOTS, PointToPlaneSplineFactor};
pub use reprojection::{
    REPROJ_WINDOW_KNOTS, RollingShutterReprojectionFactor, SplineReprojectionFactor,
};

use apex_manifolds::se3::SE3;
use apex_manifolds::spline::SegmentWindow;
use nalgebra::Vector3;

/// Spline timing metadata (knot values live in the problem's variables).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplineTiming {
    /// Timestamp of knot 0, nanoseconds.
    pub start_t_ns: i64,
    /// Uniform knot spacing, nanoseconds.
    pub dt_ns: i64,
}

impl SplineTiming {
    /// `t_ns + t_d` in segment units from knot 0 (`t_d` in seconds,
    /// timestamps in nanoseconds): the integer part is the segment, the
    /// fraction the local coordinate.
    pub(crate) fn position(&self, t_ns: i64, t_d: f64) -> f64 {
        // Difference integer timestamps first: an epoch-nanosecond f64
        // resolves only 256 ns.
        let t_eval = (t_ns - self.start_t_ns) as f64 + t_d * 1e9;
        t_eval / self.dt_ns as f64
    }

    /// Index of the segment holding `t_ns + t_d`; negative before knot 0.
    pub fn segment_index(&self, t_ns: i64, t_d: f64) -> i64 {
        self.position(t_ns, t_d).floor() as i64
    }

    /// Segment index and local coordinate of `t_ns + t_d`.
    pub(crate) fn segment(&self, t_ns: i64, t_d: f64) -> (usize, f64) {
        let st = self.position(t_ns, t_d);
        let s = st.floor();
        (s.max(0.0) as usize, st - s)
    }
}

/// The window over four connected knots at local time `u` (already clamped
/// by the caller), resolved to the integer nanosecond the trajectory is
/// evaluated at; `None` for a non-positive interval or a `u` that reaches
/// the next segment.
pub(crate) fn window_at(knots: [&SE3; 4], dt_ns: i64, u: f64) -> Option<SegmentWindow<4>> {
    SegmentWindow::from_knots(knots, dt_ns, (u * dt_ns as f64) as i64)
}

/// A factor that cannot evaluate writes NaN rather than leaving its residual
/// as it found it: the solver's non-finite-residual check then rejects the
/// step or stops the solve instead of optimising against stale values.
pub(crate) fn unevaluable(residual: &mut [f64]) {
    residual.fill(f64::NAN);
}

/// `[v]ₓ`.
pub(crate) fn hat(v: &Vector3<f64>) -> nalgebra::Matrix3<f64> {
    nalgebra::Matrix3::new(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_support::DT_NS;

    /// Epoch-nanosecond timestamps are differenced as integers before the
    /// conversion to `f64`, which resolves only 256 ns at that magnitude.
    #[test]
    fn segment_lookup_keeps_nanoseconds_at_epoch_timestamps() {
        const EPOCH_NS: i64 = 1_700_000_000_123_456_789;
        let timing = SplineTiming {
            start_t_ns: EPOCH_NS,
            dt_ns: DT_NS,
        };
        let (s, u) = timing.segment(EPOCH_NS + 3 * DT_NS + 1_000, 0.0);
        assert_eq!(s, 3);
        assert!((u - 1e-4).abs() < 1e-12, "{u}");
    }
}

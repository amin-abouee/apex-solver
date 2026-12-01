//! [`Se3Spline`]: the knot storage and its evaluation entry points, each
//! through the [`SegmentWindow`] of the segment the time falls in.

use nalgebra::{Matrix3, Matrix6, Vector3};

#[cfg(test)]
use crate::{LieGroup, Tangent, so3::SO3Tangent};
use crate::{se3::SE3, so3::SO3};

use super::{PoseJacobian, RdJacobian, Result, SegmentWindow, So3Jacobian, SplineError};
use crate::error::ErrorLogging;

/// Uniform cumulative B-spline trajectory on SE(3).
///
/// The rotation is a cumulative B-spline on SO(3), the translation an
/// ordinary B-spline on ℝ³, sharing knot times. This is the trajectory model
/// `T_w_i(t)` for continuous-time camera–IMU calibration; the default order
/// is cubic (`ORDER = 4`), matching the apex camera–IMU design.
///
/// Every evaluation goes through the [`SegmentWindow`] of the segment the
/// time falls in.
#[derive(Clone)]
pub struct Se3Spline<const ORDER: usize = 4> {
    dt_ns: i64,
    start_t_ns: i64,
    so3_knots: Vec<SO3>,
    pos_knots: Vec<Vector3<f64>>,
}

impl<const ORDER: usize> Se3Spline<ORDER> {
    /// Spline over `[start_t_ns, start_t_ns + num_knots·dt_ns)` with every
    /// knot initialized to the identity.
    ///
    /// # Errors
    /// [`SplineError::NonPositiveInterval`] for a non-positive knot interval,
    /// [`SplineError::TooFewKnots`] for fewer knots than the order.
    pub fn new(dt_ns: i64, start_t_ns: i64, num_knots: usize) -> Result<Self> {
        if dt_ns <= 0 {
            return Err(SplineError::NonPositiveInterval { dt_ns }.log());
        }
        if num_knots < ORDER {
            return Err(SplineError::TooFewKnots {
                num_knots,
                order: ORDER,
            }
            .log());
        }
        Ok(Self {
            dt_ns,
            start_t_ns,
            so3_knots: vec![SO3::identity(); num_knots],
            pos_knots: vec![Vector3::zeros(); num_knots],
        })
    }

    /// Knot interval (ns).
    pub fn dt_ns(&self) -> i64 {
        self.dt_ns
    }

    /// Time of knot 0 (ns).
    pub fn start_t_ns(&self) -> i64 {
        self.start_t_ns
    }

    /// Earliest evaluable timestamp.
    pub fn min_time_ns(&self) -> i64 {
        self.start_t_ns
    }

    /// One past the latest evaluable timestamp.
    pub fn max_time_ns(&self) -> i64 {
        self.start_t_ns + (self.num_knots() - ORDER) as i64 * self.dt_ns
    }

    /// Number of knots.
    pub fn num_knots(&self) -> usize {
        self.pos_knots.len()
    }

    /// Overwrite knot `i`.
    ///
    /// # Errors
    /// [`SplineError::KnotOutOfRange`] past the last knot.
    pub fn set_knot(&mut self, i: usize, pose: &SE3) -> Result<()> {
        let num_knots = self.num_knots();
        let (Some(rotation), Some(position)) =
            (self.so3_knots.get_mut(i), self.pos_knots.get_mut(i))
        else {
            return Err(SplineError::KnotOutOfRange {
                index: i,
                num_knots,
            }
            .log());
        };
        *rotation = pose.rotation_so3();
        *position = pose.translation();
        Ok(())
    }

    /// Read knot `i`.
    ///
    /// # Errors
    /// [`SplineError::KnotOutOfRange`] past the last knot.
    pub fn knot(&self, i: usize) -> Result<SE3> {
        match (self.pos_knots.get(i), self.so3_knots.get(i)) {
            (Some(position), Some(rotation)) => {
                Ok(SE3::from_translation_so3(*position, rotation.clone()))
            }
            _ => Err(SplineError::KnotOutOfRange {
                index: i,
                num_knots: self.num_knots(),
            }
            .log()),
        }
    }

    /// Reset every knot to `pose` (basalt `setKnots(pose, n)`).
    pub fn set_constant_knots(&mut self, start_t_ns: i64, pose: &SE3) {
        self.start_t_ns = start_t_ns;
        for knot in self.so3_knots.iter_mut() {
            *knot = pose.rotation_so3();
        }
        for knot in self.pos_knots.iter_mut() {
            *knot = pose.translation();
        }
    }

    /// Apply a basalt-internal left-decoupled increment `δ_b = [υ; ω]` to
    /// knot `i` (`p += υ`, `R ← exp(ω̂)R`).
    #[cfg(test)]
    pub(crate) fn knot_plus_basalt(&mut self, i: usize, delta_b: &[f64; 6]) {
        self.pos_knots[i] += Vector3::new(delta_b[0], delta_b[1], delta_b[2]);
        let omega = SO3Tangent::new(Vector3::new(delta_b[3], delta_b[4], delta_b[5]));
        let exp_omega = omega.exp(None);
        self.so3_knots[i] = exp_omega.compose(&self.so3_knots[i], None, None);
    }

    /// The window of the segment holding `t_ns`: `t ∈ [t_s, t_{s+1})`,
    /// `u ∈ [0, 1)`.
    fn window(&self, t_ns: i64) -> Result<SegmentWindow<ORDER>> {
        let st = t_ns - self.start_t_ns;
        let out_of_range = || SplineError::TimeOutOfRange {
            t_ns,
            min_ns: self.min_time_ns(),
            max_ns: self.max_time_ns(),
        };
        if st < 0 {
            return Err(out_of_range());
        }
        let s = (st / self.dt_ns) as usize;
        let (Some(so3), Some(pos)) = (
            self.so3_knots.get(s..s + ORDER),
            self.pos_knots.get(s..s + ORDER),
        ) else {
            return Err(out_of_range());
        };
        Ok(SegmentWindow::new(
            s,
            st % self.dt_ns,
            self.dt_ns,
            std::array::from_fn(|k| so3[k].clone()),
            std::array::from_fn(|k| pos[k]),
        ))
    }

    /// Rotation `R_w_i(t)` (no Jacobian).
    pub fn so3_evaluate(&self, t_ns: i64) -> Result<SO3> {
        Ok(self.window(t_ns)?.rotation())
    }

    /// Rotation with the basalt-internal Jacobian: `δ_b` is the left-decoupled
    /// knot increment and the result perturbation is left-multiplied,
    /// `R' = exp((Σ_k J_k δ_{b,k})^)·R` — both verified by
    /// the `fd_so3_evaluate_jacobian` test.
    pub fn so3_evaluate_jacobian(&self, t_ns: i64) -> Result<(SO3, So3Jacobian<ORDER>)> {
        Ok(self.window(t_ns)?.rotation_jacobian())
    }

    /// Body-frame angular velocity `ω_b = (RᵀṘ)∨` (no Jacobian).
    pub fn so3_velocity_body(&self, t_ns: i64) -> Result<Vector3<f64>> {
        Ok(self.window(t_ns)?.angular_velocity())
    }

    /// Body-frame angular velocity with the basalt-internal Jacobian
    /// (left-decoupled knot increments). The output is a plain body-frame
    /// vector, so only the input side carries a convention.
    pub fn so3_velocity_body_jacobian(
        &self,
        t_ns: i64,
    ) -> Result<(Vector3<f64>, So3Jacobian<ORDER>)> {
        Ok(self.window(t_ns)?.angular_velocity_jacobian())
    }

    /// Position `p_w_i(t)`.
    pub fn pos_evaluate(&self, t_ns: i64) -> Result<Vector3<f64>> {
        Ok(self.window(t_ns)?.position(0).0)
    }

    /// World-frame linear velocity `v_w(t)`.
    pub fn pos_velocity(&self, t_ns: i64) -> Result<Vector3<f64>> {
        Ok(self.window(t_ns)?.position(1).0)
    }

    /// World-frame linear acceleration with its knot weights.
    pub fn pos_acceleration(&self, t_ns: i64) -> Result<(Vector3<f64>, RdJacobian<ORDER>)> {
        Ok(self.window(t_ns)?.position(2))
    }

    /// Pose `T_w_i(t)` (no Jacobian).
    pub fn pose(&self, t_ns: i64) -> Result<SE3> {
        Ok(self.window(t_ns)?.pose())
    }

    /// Pose with the basalt-internal Jacobian blocks (see [`PoseJacobian`]).
    pub fn pose_jacobian_basalt(&self, t_ns: i64) -> Result<(SE3, PoseJacobian<ORDER>)> {
        Ok(self.window(t_ns)?.pose_jacobian_basalt())
    }

    /// Pose with Jacobian blocks in the **apex right-plus convention**:
    /// perturbing knot `start+k` as `T_k ⊞ δ = T_k·Exp(δ)` (`δ = [ρ; θ]`)
    /// changes the evaluated pose by `T_w_i ⊞ ε = T_w_i·Exp(ε)` with
    /// `ε = Σ_k blocks[k]·δ_k`. Verified against central differences by
    /// the `fd_pose_jacobian_apex` test.
    pub fn pose_jacobian_apex(&self, t_ns: i64) -> Result<(SE3, [Matrix6<f64>; ORDER])> {
        Ok(self.window(t_ns)?.pose_jacobian_apex())
    }

    /// Body-frame angular velocity with Jacobian blocks w.r.t. the
    /// **apex right-plus knot rotation increments**. The velocity depends on
    /// knot rotations only; translation columns are zero.
    pub fn gyro_prediction_jacobian(
        &self,
        t_ns: i64,
    ) -> Result<(Vector3<f64>, [Matrix3<f64>; ORDER])> {
        Ok(self.window(t_ns)?.gyro_prediction_jacobian())
    }

    /// Time derivative of the pose as an apex right-plus tangent of a unit
    /// time shift: `T_w_i(t + Δt) ≈ T_w_i(t)·Exp(ε·Δt)` with
    /// `ε = [R⁻¹v_w; ω_b]` (apex tangent order `[ρ; θ]`): the translation
    /// advances by `v_w·Δt` and the rotation by `exp(ω̂_b·Δt)` right-multiplied.
    pub fn d_pose_d_t_apex(&self, t_ns: i64) -> Result<[f64; 6]> {
        Ok(self.window(t_ns)?.d_pose_d_t_apex())
    }
}

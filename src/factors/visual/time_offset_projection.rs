//! Reprojection with the camera-to-IMU **time offset** as a variable.
//!
//! Camera and IMU timestamps are rarely aligned: the two run off different
//! clocks, and the image timestamp usually lags the true exposure instant by a
//! constant `t_d` that no calibration file records reliably. Left unmodelled it
//! is indistinguishable from an extrinsic rotation error at constant angular
//! rate, and it corrupts every reprojection on a moving platform — a 20 ms
//! offset at 1 m/s is 2 cm of position error, and at 1 rad/s it is 0.02 rad of
//! orientation error.
//!
//! The state is an [`SE23`] navigation state, which already carries the
//! velocity this correction needs. The angular rate comes from the gyro sample
//! at that instant and is treated as a measurement, not a variable — the graph
//! has no `ω` to estimate:
//!
//! ```text
//! p(t+t_d) = p + v·t_d
//! R(t+t_d) = R · Exp(ω·t_d)
//! ```
//!
//! a first-order expansion about the state, which is what makes `t_d`
//! observable at all: the correction is proportional to how fast the platform
//! is moving, so a stationary platform determines nothing.

use std::marker::PhantomData;

use apex_manifolds::capability::{HasVelocity, RigidPose};
use apex_manifolds::se3::SE3;
use apex_manifolds::se23::SE23;
use apex_manifolds::so3::SO3Tangent;
use apex_manifolds::{LieGroup, Tangent};
use apex_sensor_models::camera::{CameraModel, ProjectionError};
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, SMatrix, UnitQuaternion, Vector2, Vector3};
use tracing::warn;

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::cheirality::{CHEIRALITY_BASE_PENALTY, CHEIRALITY_DEPTH_SCALE};
use crate::factors::common::group_point::into_anchor;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};

const MAX_STATE_DOF: usize = 10;

/// Monocular reprojection over `[state (RigidPose + HasVelocity), T_BC (SE3), landmark (Rn(3)), time offset (Rn(1))]`.
///
/// Defaults `G = SE23`.
#[derive(Clone, Debug)]
pub struct TimeOffsetProjectionFactor<CAM: CameraModel, G: RigidPose + HasVelocity = SE23> {
    camera: CAM,
    measurement: Vector2<f64>,
    angular_velocity: Vector3<f64>,
    verbose_cheirality: bool,
    _group: PhantomData<fn() -> G>,
}

impl<CAM: CameraModel, G: RigidPose + HasVelocity> TimeOffsetProjectionFactor<CAM, G> {
    /// Create the factor.
    ///
    /// `angular_velocity` is the bias-corrected body rate at the state's
    /// timestamp, in the body frame [rad/s].
    #[must_use]
    pub fn new(camera: CAM, measurement: Vector2<f64>, angular_velocity: Vector3<f64>) -> Self {
        Self {
            camera,
            measurement,
            angular_velocity,
            verbose_cheirality: false,
            _group: PhantomData,
        }
    }

    /// Log a warning whenever the landmark falls behind the camera.
    #[must_use]
    pub fn with_verbose_cheirality(mut self) -> Self {
        self.verbose_cheirality = true;
        self
    }

    /// The body pose at exposure time, and the derivatives of its right tangent
    /// with respect to `state` (`6 × G::DOF`) and `t_d` (`6 × 1`).
    fn body_pose_at_exposure(
        &self,
        state: &G,
        t_d: f64,
    ) -> (SE3, SMatrix<f64, 6, MAX_STATE_DOF>, SMatrix<f64, 6, 1>) {
        const { assert!(G::DOF <= MAX_STATE_DOF) };
        let rotation = state.rotation();
        let vel = state.world_velocity();
        let delta_rot = SO3Tangent::new(self.angular_velocity * t_d).exp(None);
        let r_d = delta_rot.rotation_matrix();

        let rot_at_exposure = UnitQuaternion::from_matrix(&(rotation * r_d));
        let pose = SE3::new(state.position() + vel * t_d, rot_at_exposure);

        // RigidPose puts [δρ(3), δθ(3), ...] at cols 0..6; HasVelocity puts δν at G::VELOCITY_AT..+3.
        let r_d_t = r_d.transpose();
        let mut d_state = SMatrix::<f64, 6, MAX_STATE_DOF>::zeros();
        d_state.fixed_view_mut::<3, 3>(0, 0).copy_from(&r_d_t);
        d_state
            .fixed_view_mut::<3, 3>(0, G::VELOCITY_AT)
            .copy_from(&(r_d_t * t_d));
        d_state.fixed_view_mut::<3, 3>(3, 3).copy_from(&r_d_t);

        let mut d_offset = SMatrix::<f64, 6, 1>::zeros();
        let r_c_t: Matrix3<f64> = (rotation * r_d).transpose();
        d_offset
            .fixed_view_mut::<3, 1>(0, 0)
            .copy_from(&(r_c_t * vel));
        d_offset
            .fixed_view_mut::<3, 1>(3, 0)
            .copy_from(&self.angular_velocity);

        (pose, d_state, d_offset)
    }
}

impl<CAM: CameraModel + Send + Sync + 'static, G: RigidPose + HasVelocity> Factor
    for TimeOffsetProjectionFactor<CAM, G>
{
    /// Columns: `[state(G::DOF) | T_BC(6) | landmark(3) | t_d(1)]`.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let state = G::from_param_slice(params[0]);
        let t_bc = SE3::from_param_slice(params[1]);
        let p_world = Vector3::new(params[2][0], params[2][1], params[2][2]);
        let t_d = params[3][0];

        let (t_wb, d_body_d_state, d_body_d_offset) = self.body_pose_at_exposure(&state, t_d);

        let mut d_wc_d_wb = SE3::zero_jacobian();
        let t_wc = t_wb.compose(&t_bc, Some(&mut d_wc_d_wb), None);
        let cam_chain = into_anchor(&t_wc, &p_world);
        let p_cam = cam_chain.point;
        let d_cam_d_wc = SMatrix::<f64, 3, 6>::from_fn(|r, c| cam_chain.d_anchor[c][r]);

        let projection = match self.camera.project(&p_cam) {
            Ok(uv) => uv,
            Err(ProjectionError::PointBehindCamera { z, min_z }) => {
                if self.verbose_cheirality {
                    warn!("TimeOffsetProjectionFactor: point behind camera (z={z}, min_z={min_z})");
                }
                let penalty =
                    CHEIRALITY_BASE_PENALTY + CHEIRALITY_DEPTH_SCALE * (min_z - z).max(0.0);
                residual[0] = penalty;
                residual[1] = penalty;
                if let Some(mut jac) = jacobian {
                    jac.rb_mut().fill(0.0);
                }
                return;
            }
            Err(err) => {
                if self.verbose_cheirality {
                    warn!("TimeOffsetProjectionFactor: invalid projection: {err}");
                }
                residual[0] = CHEIRALITY_BASE_PENALTY;
                residual[1] = CHEIRALITY_BASE_PENALTY;
                if let Some(mut jac) = jacobian {
                    jac.rb_mut().fill(0.0);
                }
                return;
            }
        };

        residual[0] = projection.x - self.measurement.x;
        residual[1] = projection.y - self.measurement.y;

        let Some(mut jac) = jacobian else { return };

        let d_uv_d_cam = self.camera.jacobian_point(&p_cam);
        let d_uv_d_wc = d_uv_d_cam.clone() * d_cam_d_wc;
        let d_uv_d_wb = d_uv_d_wc * d_wc_d_wb;

        let d_uv_d_state = d_uv_d_wb * d_body_d_state;
        let d_uv_d_offset = d_uv_d_wb * d_body_d_offset;
        let d_uv_d_point = d_uv_d_cam * cam_chain.d_world;

        for row in 0..2 {
            for col in 0..G::DOF {
                *jac.rb_mut().get_mut(row, col) = d_uv_d_state[(row, col)];
            }
            for col in 0..6 {
                *jac.rb_mut().get_mut(row, G::DOF + col) = d_uv_d_wc[(row, col)];
            }
            for col in 0..3 {
                *jac.rb_mut().get_mut(row, G::DOF + 6 + col) = d_uv_d_point[(row, col)];
            }
            *jac.rb_mut().get_mut(row, G::DOF + 9) = d_uv_d_offset[(row, 0)];
        }
    }

    fn residual_dim(&self) -> usize {
        2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (2, G::DOF + 10)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "TimeOffsetProjectionFactor";
        expect_count(variables, 4, FACTOR)?;
        expect_manifold(variables[0], 0, G::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, "SE3", FACTOR)?;
        expect_manifold(variables[2], 2, "Rn", FACTOR)?;
        expect_size(variables[2], 2, 3, FACTOR)?;
        expect_manifold(variables[3], 3, "Rn", FACTOR)?;
        expect_size(variables[3], 3, 1, FACTOR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_sensor_models::camera::PinholeCamera;
    use nalgebra::DVector;

    #[test]
    fn matches_fd_and_zeros_dirty_jacobian_on_error() -> Result<(), Box<dyn std::error::Error>> {
        let cam = PinholeCamera::from([500.0, 500.0, 320.0, 240.0]);
        let state = SE23::new(
            Vector3::new(0.1, -0.05, 0.2),
            Vector3::new(0.6, -0.2, 0.1),
            UnitQuaternion::from_euler_angles(0.03, -0.02, 0.04),
        );
        let t_bc = SE3::new(
            Vector3::new(0.05, 0.01, -0.02),
            UnitQuaternion::from_euler_angles(0.01, 0.02, -0.01),
        );
        let p_world = Vector3::new(0.3, -0.1, 5.0);
        let t_d = DVector::from_vec(vec![0.015]);
        let factor = TimeOffsetProjectionFactor::<PinholeCamera, SE23>::new(
            cam,
            Vector2::new(340.0, 230.0),
            Vector3::new(0.2, -0.3, 0.1),
        );
        finite_diff_jacobian_parity(
            &factor,
            &[
                Block::lie(&state),
                Block::lie(&t_bc),
                Block::euclidean(p_world.as_slice()),
                Block::euclidean(t_d.as_slice()),
            ],
            1e-4,
        )?;
        Ok(())
    }
}

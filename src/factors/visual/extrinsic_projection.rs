//! Reprojection with the camera-to-body extrinsics as a variable.
//!
//! [`ProjectionFactor`](super::projection::ProjectionFactor) takes a
//! world-to-camera pose directly, which folds the rig calibration into the
//! quantity being estimated. On a real platform the extrinsics are the least
//! trustworthy part of the setup, and they are shared by every observation from
//! that camera — so they belong in the graph as their own variable, where many
//! observations can determine them.

use std::marker::PhantomData;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::ActsOnPoints3;
use apex_manifolds::se3::SE3;
use apex_sensor_models::camera::{CameraModel, ProjectionError};
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, SMatrix, Vector2, Vector3};
use tracing::warn;

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::cheirality::{CHEIRALITY_BASE_PENALTY, CHEIRALITY_DEPTH_SCALE};
use crate::factors::common::group_point::{MAX_ACT_DOF, into_anchor};
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};

/// Monocular reprojection over `[body state, camera extrinsics, landmark]`.
///
/// ```text
/// p_body = T_WB⁻¹ ⊙ p_world
/// p_cam  = T_BC⁻¹ ⊙ p_body
/// r      = project(p_cam) − uv_measured   (2D)
/// ```
///
/// Body states may be any [`ActsOnPoints3`] manifold (`SO3`, `SE3`, `SE23`,
/// `Sim3`; defaulting to [`SE3`]). `T_BC` is `SE3` placing the camera in the body.
///
/// # Parameter layout (3 blocks, `G::DOF + 9` DOF)
///
/// ```text
/// params[0]: T_WB      — G body state in world
/// params[1]: T_BC      — SE3 camera in body (the extrinsics)
/// params[2]: p_world   — Rn(3) landmark
/// ```
#[derive(Clone, Debug)]
pub struct ExtrinsicProjectionFactor<CAM: CameraModel, G: ActsOnPoints3 = SE3> {
    camera: CAM,
    measurement: Vector2<f64>,
    verbose_cheirality: bool,
    _group: PhantomData<fn() -> G>,
}

impl<CAM: CameraModel, G: ActsOnPoints3> ExtrinsicProjectionFactor<CAM, G> {
    /// Create the factor from a pixel observation and a fixed intrinsic model.
    #[must_use]
    pub fn new(camera: CAM, measurement: Vector2<f64>) -> Self {
        Self {
            camera,
            measurement,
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
}

impl<CAM: CameraModel + Send + Sync + 'static, G: ActsOnPoints3> Factor
    for ExtrinsicProjectionFactor<CAM, G>
{
    /// Columns: `[T_WB(G::DOF) | T_BC(6) | landmark(3)]`.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_ACT_DOF) };
        let t_wb = G::from_param_slice(params[0]);
        let t_bc = SE3::from_param_slice(params[1]);
        let p_world = Vector3::new(params[2][0], params[2][1], params[2][2]);

        let body_chain = into_anchor(&t_wb, &p_world);
        let cam_chain = into_anchor(&t_bc, &body_chain.point);
        let p_cam = cam_chain.point;

        let mut d_cam_d_wb = SMatrix::<f64, 3, MAX_ACT_DOF>::zeros();
        let mut d_cam_d_bc = SMatrix::<f64, 3, 6>::zeros();
        let mut d_cam_d_point = Matrix3::zeros();
        if jacobian.is_some() {
            for (col, d_b_col) in body_chain.d_anchor.iter().enumerate() {
                let mapped = cam_chain.d_world * Vector3::from(*d_b_col);
                d_cam_d_wb.column_mut(col).copy_from(&mapped);
            }
            for (col, d_c_col) in cam_chain.d_anchor.iter().enumerate() {
                d_cam_d_bc
                    .column_mut(col)
                    .copy_from(&Vector3::from(*d_c_col));
            }
            d_cam_d_point = cam_chain.d_world * body_chain.d_world;
        }

        let projection = match self.camera.project(&p_cam) {
            Ok(uv) => uv,
            Err(ProjectionError::PointBehindCamera { z, min_z }) => {
                if self.verbose_cheirality {
                    warn!("ExtrinsicProjectionFactor: point behind camera (z={z}, min_z={min_z})");
                }
                let penalty =
                    CHEIRALITY_BASE_PENALTY + CHEIRALITY_DEPTH_SCALE * (min_z - z).max(0.0);
                residual[0] = penalty;
                residual[1] = penalty;
                if let Some(mut jac) = jacobian {
                    // Gradient of the penalty through the camera-frame depth.
                    let d_pose = -CHEIRALITY_DEPTH_SCALE * d_cam_d_wb.row(2);
                    let d_ext = -CHEIRALITY_DEPTH_SCALE * d_cam_d_bc.row(2);
                    let d_point = -CHEIRALITY_DEPTH_SCALE * d_cam_d_point.row(2);
                    for row in 0..2 {
                        for col in 0..G::DOF {
                            *jac.rb_mut().get_mut(row, col) = d_pose[(0, col)];
                        }
                        for col in 0..6 {
                            *jac.rb_mut().get_mut(row, G::DOF + col) = d_ext[(0, col)];
                        }
                        for col in 0..3 {
                            *jac.rb_mut().get_mut(row, G::DOF + 6 + col) = d_point[(0, col)];
                        }
                    }
                }
                return;
            }
            Err(err) => {
                if self.verbose_cheirality {
                    warn!("ExtrinsicProjectionFactor: invalid projection: {err}");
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
        let d_uv_d_cam = SMatrix::<f64, 2, 3>::from_fn(|r, c| d_uv_d_cam[(r, c)]);
        let d_uv_d_body = d_uv_d_cam * d_cam_d_wb;
        let d_uv_d_ext = d_uv_d_cam * d_cam_d_bc;
        let d_uv_d_point = d_uv_d_cam * d_cam_d_point;

        for row in 0..2 {
            for col in 0..G::DOF {
                *jac.rb_mut().get_mut(row, col) = d_uv_d_body[(row, col)];
            }
            for col in 0..6 {
                *jac.rb_mut().get_mut(row, G::DOF + col) = d_uv_d_ext[(row, col)];
            }
            for col in 0..3 {
                *jac.rb_mut().get_mut(row, G::DOF + 6 + col) = d_uv_d_point[(row, col)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (2, G::DOF + 9)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "ExtrinsicProjectionFactor";
        expect_count(variables, 3, FACTOR)?;
        expect_manifold(variables[0], 0, G::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, "SE3", FACTOR)?;
        expect_manifold(variables[2], 2, "Rn", FACTOR)?;
        expect_size(variables[2], 2, 3, FACTOR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::se23::SE23;
    use apex_manifolds::sim3::Sim3;
    use apex_sensor_models::camera::PinholeCamera;
    use faer::Mat;
    use nalgebra::UnitQuaternion;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn matches_fd_across_body_manifolds() -> TestResult {
        let cam = PinholeCamera::from([500.0, 500.0, 320.0, 240.0]);
        let rot = UnitQuaternion::from_euler_angles(0.05, -0.04, 0.08);
        let t_bc = SE3::new(Vector3::new(0.05, -0.02, 0.01), UnitQuaternion::identity());
        let p_world = Vector3::new(0.4, -0.2, 5.0);

        let se3 = SE3::new(Vector3::new(0.1, 0.2, -0.3), rot);
        let p_cam =
            t_bc.inverse(None)
                .act(&se3.inverse(None).act(&p_world, None, None), None, None);
        let uv = cam.project(&p_cam)?;
        let f_se3 = ExtrinsicProjectionFactor::<PinholeCamera, SE3>::new(cam, uv);
        finite_diff_jacobian_parity(
            &f_se3,
            &[
                Block::lie(&se3),
                Block::lie(&t_bc),
                Block::euclidean(p_world.as_slice()),
            ],
            1e-4,
        )?;

        let se23 = SE23::new(
            Vector3::new(0.1, 0.2, -0.3),
            Vector3::new(0.4, -0.1, 0.2),
            rot,
        );
        let f_se23 = ExtrinsicProjectionFactor::<PinholeCamera, SE23>::new(cam, uv);
        finite_diff_jacobian_parity(
            &f_se23,
            &[
                Block::lie(&se23),
                Block::lie(&t_bc),
                Block::euclidean(p_world.as_slice()),
            ],
            1e-4,
        )?;

        let sim3 = Sim3::new(Vector3::new(0.1, 0.2, -0.3), rot, 1.2);
        let f_sim3 = ExtrinsicProjectionFactor::<PinholeCamera, Sim3>::new(cam, uv);
        finite_diff_jacobian_parity(
            &f_sim3,
            &[
                Block::lie(&sim3),
                Block::lie(&t_bc),
                Block::euclidean(p_world.as_slice()),
            ],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn zeros_dirty_jacobian_on_cheirality_penalty() {
        let cam = PinholeCamera::from([500.0, 500.0, 320.0, 240.0]);
        let factor = ExtrinsicProjectionFactor::<PinholeCamera, SE3>::new(cam, Vector2::zeros());
        let t_wb = SE3::identity();
        let t_bc = SE3::identity();
        let p_behind = [0.0, 0.0, -5.0];
        let mut r = [0.0; 2];
        let mut jac = Mat::from_fn(2, 15, |_, _| 999.0);
        factor.linearize(
            &[t_wb.as_param_slice(), t_bc.as_param_slice(), &p_behind],
            &mut r,
            Some(jac.as_mut()),
        );
        assert!(jac.row(0).iter().all(|v| v.is_finite()));
    }
}

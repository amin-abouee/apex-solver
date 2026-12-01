//! Reprojection factors for multi-camera bundle adjustment with a fixed
//! calibration target: a non-reference rig camera ([`RigProjectionFactor`]) and
//! the rig's reference camera ([`ReferenceProjectionFactor`]).
//!
//! The reference camera's residual depends on the view pose `T_c0_w` and its
//! own intrinsics, nothing else. Every other camera's pose is derived:
//!
//! ```text
//! T_ci_w = T_ci_c0 · T_c0_w
//! ```
//!
//! Both factors reject an intrinsics vector their camera model does not accept
//! with NaN residuals (so the optimizer rejects the trial step cleanly rather
//! than scoring a fallback model).

use std::convert::TryFrom;
use std::marker::PhantomData;

use apex_manifolds::{LieGroup, se3::SE3};
use apex_sensor_models::camera::CameraModel;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix2xX, Matrix3, Matrix3xX, Matrix6};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{expect_count, expect_finite, expect_manifold, expect_size};
use crate::factors::{Factor, FactorError, FactorResult};

/// Reprojection of fixed 3D landmarks into a non-reference rig camera.
///
/// Variable order — matching the block-Jacobian column order — is
/// `[T_c0_w (6) | T_ci_c0 (6) | intrinsics (INTRINSIC_DIM)]`.
#[derive(Clone)]
pub struct RigProjectionFactor<CAM: CameraModel> {
    observations: Matrix2xX<f64>,
    landmarks: Matrix3xX<f64>,
    _phantom: PhantomData<CAM>,
}

impl<CAM: CameraModel> RigProjectionFactor<CAM> {
    /// A factor over `observations` (2×N) of `landmarks` (3×N), column `i`
    /// observing column `i`.
    ///
    /// # Errors
    ///
    /// [`FactorError::DimensionMismatch`] when `observations` and `landmarks`
    /// have different column counts, or [`FactorError::NonFinite`] for non-finite
    /// coordinates.
    pub fn new(observations: Matrix2xX<f64>, landmarks: Matrix3xX<f64>) -> FactorResult<Self> {
        if observations.ncols() != landmarks.ncols() {
            return Err(FactorError::DimensionMismatch {
                factor: "RigProjectionFactor",
                what: "observation columns",
                expected: landmarks.ncols(),
                actual: observations.ncols(),
            }
            .log());
        }
        expect_finite("RigProjectionFactor", "observations", observations.iter())?;
        expect_finite("RigProjectionFactor", "landmarks", landmarks.iter())?;
        Ok(Self {
            observations,
            landmarks,
            _phantom: PhantomData,
        })
    }

    /// Number of observations scored by this factor.
    pub fn num_observations(&self) -> usize {
        self.observations.ncols()
    }

    fn evaluate(
        &self,
        pose_c0_w: &SE3,
        extrinsic: &SE3,
        camera: &CAM,
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const POSE_COL: usize = 0;
        const EXTR_COL: usize = 6;
        let intr_col = EXTR_COL + 6;

        let mut d_q_d_pose = Matrix6::zeros();
        let mut d_pcam_d_extr = Matrix6::zeros();
        let mut d_pcam_d_q = Matrix3::zeros();

        for i in 0..self.observations.ncols() {
            let observation = self.observations.column(i);
            let p_world = self.landmarks.column(i).into_owned();

            let p_cam = if jacobian.is_some() {
                let q = pose_c0_w.act(&p_world, Some(&mut d_q_d_pose), None);
                extrinsic.act(&q, Some(&mut d_pcam_d_extr), Some(&mut d_pcam_d_q))
            } else {
                extrinsic.act(&pose_c0_w.act(&p_world, None, None), None, None)
            };

            let uv = match camera.project(&p_cam) {
                Ok(uv) => uv,
                Err(_) => {
                    residual[i * 2] = 0.0;
                    residual[i * 2 + 1] = 0.0;
                    if let Some(ref mut jac) = jacobian {
                        let cols = intr_col + CAM::INTRINSIC_DIM;
                        for r in 0..2 {
                            for c in 0..cols {
                                *jac.rb_mut().get_mut(i * 2 + r, c) = 0.0;
                            }
                        }
                    }
                    continue;
                }
            };

            residual[i * 2] = uv.x - observation.x;
            residual[i * 2 + 1] = uv.y - observation.y;

            let Some(ref mut jac) = jacobian else {
                continue;
            };

            let d_uv_d_pcam = camera.jacobian_point(&p_cam);
            let d_uv_d_extr =
                d_uv_d_pcam.clone() * d_pcam_d_extr.fixed_view::<3, 6>(0, 0).into_owned();
            let d_uv_d_pose =
                (d_uv_d_pcam * d_pcam_d_q) * d_q_d_pose.fixed_view::<3, 6>(0, 0).into_owned();
            let d_uv_d_intr = camera.jacobian_intrinsics(&p_cam);

            for r in 0..2 {
                for c in 0..6 {
                    *jac.rb_mut().get_mut(i * 2 + r, POSE_COL + c) = d_uv_d_pose[(r, c)];
                    *jac.rb_mut().get_mut(i * 2 + r, EXTR_COL + c) = d_uv_d_extr[(r, c)];
                }
                for c in 0..CAM::INTRINSIC_DIM {
                    *jac.rb_mut().get_mut(i * 2 + r, intr_col + c) = d_uv_d_intr[(r, c)];
                }
            }
        }
    }
}

impl<CAM> Factor for RigProjectionFactor<CAM>
where
    CAM: CameraModel + Send + Sync + 'static,
    for<'a> CAM: TryFrom<&'a [f64]>,
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let pose_c0_w = SE3::from_param_slice(params[0]);
        let extrinsic = SE3::from_param_slice(params[1]);
        let Ok(camera) = CAM::try_from(params[2]) else {
            residual.fill(f64::NAN);
            return;
        };

        self.evaluate(&pose_c0_w, &extrinsic, &camera, residual, jacobian);
    }

    fn residual_dim(&self) -> usize {
        self.observations.ncols() * 2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.residual_dim(), 6 + 6 + CAM::INTRINSIC_DIM)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 3, "RigProjectionFactor")?;
        expect_manifold(variables[0], 0, "SE3", "RigProjectionFactor")?;
        expect_manifold(variables[1], 1, "SE3", "RigProjectionFactor")?;
        expect_size(variables[2], 2, CAM::INTRINSIC_DIM, "RigProjectionFactor")?;
        Ok(())
    }
}

/// Reprojection of fixed 3D landmarks into the reference rig camera (`cam0`).
///
/// Variable order: `[T_c0_w (6) | intrinsics (INTRINSIC_DIM)]`.
#[derive(Clone)]
pub struct ReferenceProjectionFactor<CAM: CameraModel> {
    observations: Matrix2xX<f64>,
    landmarks: Matrix3xX<f64>,
    _phantom: PhantomData<CAM>,
}

impl<CAM: CameraModel> ReferenceProjectionFactor<CAM> {
    /// A factor over `observations` (2×N) of `landmarks` (3×N), column `i`
    /// observing column `i`.
    ///
    /// # Errors
    ///
    /// [`FactorError::DimensionMismatch`] when the column counts differ, or
    /// [`FactorError::NonFinite`] for non-finite coordinates.
    pub fn new(observations: Matrix2xX<f64>, landmarks: Matrix3xX<f64>) -> FactorResult<Self> {
        if observations.ncols() != landmarks.ncols() {
            return Err(FactorError::DimensionMismatch {
                factor: "ReferenceProjectionFactor",
                what: "observation columns",
                expected: landmarks.ncols(),
                actual: observations.ncols(),
            }
            .log());
        }
        expect_finite(
            "ReferenceProjectionFactor",
            "observations",
            observations.iter(),
        )?;
        expect_finite("ReferenceProjectionFactor", "landmarks", landmarks.iter())?;
        Ok(Self {
            observations,
            landmarks,
            _phantom: PhantomData,
        })
    }

    fn evaluate(
        &self,
        pose_c0_w: &SE3,
        camera: &CAM,
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const INTR_COL: usize = 6;

        let mut d_pcam_d_pose = Matrix6::zeros();

        for i in 0..self.observations.ncols() {
            let observation = self.observations.column(i);
            let p_world = self.landmarks.column(i).into_owned();

            let p_cam = if jacobian.is_some() {
                pose_c0_w.act(&p_world, Some(&mut d_pcam_d_pose), None)
            } else {
                pose_c0_w.act(&p_world, None, None)
            };

            let uv = match camera.project(&p_cam) {
                Ok(uv) => uv,
                Err(_) => {
                    residual[i * 2] = 0.0;
                    residual[i * 2 + 1] = 0.0;
                    if let Some(ref mut jac) = jacobian {
                        let cols = INTR_COL + CAM::INTRINSIC_DIM;
                        for r in 0..2 {
                            for c in 0..cols {
                                *jac.rb_mut().get_mut(i * 2 + r, c) = 0.0;
                            }
                        }
                    }
                    continue;
                }
            };

            residual[i * 2] = uv.x - observation.x;
            residual[i * 2 + 1] = uv.y - observation.y;

            let Some(ref mut jac) = jacobian else {
                continue;
            };

            let d_uv_d_pose =
                camera.jacobian_point(&p_cam) * d_pcam_d_pose.fixed_view::<3, 6>(0, 0).into_owned();
            let d_uv_d_intr = camera.jacobian_intrinsics(&p_cam);

            for r in 0..2 {
                for c in 0..6 {
                    *jac.rb_mut().get_mut(i * 2 + r, c) = d_uv_d_pose[(r, c)];
                }
                for c in 0..CAM::INTRINSIC_DIM {
                    *jac.rb_mut().get_mut(i * 2 + r, INTR_COL + c) = d_uv_d_intr[(r, c)];
                }
            }
        }
    }
}

impl<CAM> Factor for ReferenceProjectionFactor<CAM>
where
    CAM: CameraModel + Send + Sync + 'static,
    for<'a> CAM: TryFrom<&'a [f64]>,
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let pose_c0_w = SE3::from_param_slice(params[0]);
        let Ok(camera) = CAM::try_from(params[1]) else {
            residual.fill(f64::NAN);
            return;
        };
        self.evaluate(&pose_c0_w, &camera, residual, jacobian);
    }

    fn residual_dim(&self) -> usize {
        self.observations.ncols() * 2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.residual_dim(), 6 + CAM::INTRINSIC_DIM)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 2, "ReferenceProjectionFactor")?;
        expect_manifold(variables[0], 0, "SE3", "ReferenceProjectionFactor")?;
        expect_size(
            variables[1],
            1,
            CAM::INTRINSIC_DIM,
            "ReferenceProjectionFactor",
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::rn::Rn;
    use apex_sensor_models::camera::{KannalaBrandtCamera, PinholeCamera, UcmCamera};
    use nalgebra::{DVector, Vector2, Vector3};

    fn fixture<CAM: CameraModel + Clone>() -> FactorResult<(RigProjectionFactor<CAM>, SE3, SE3)> {
        let landmarks = Matrix3xX::from_columns(&[
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.12, 0.0, 0.0),
            Vector3::new(0.0, 0.09, 0.0),
            Vector3::new(-0.15, 0.11, 0.0),
        ]);
        let observations = Matrix2xX::from_columns(&[
            Vector2::new(310.0, 250.0),
            Vector2::new(402.0, 238.0),
            Vector2::new(298.0, 331.0),
            Vector2::new(191.0, 344.0),
        ]);
        let pose_c0_w = SE3::from_translation_euler(0.03, -0.02, 0.9, 0.05, -0.04, 0.02);
        let extrinsic = SE3::from_translation_euler(-0.11, 0.004, 0.002, 0.01, -0.015, 0.008);
        Ok((
            RigProjectionFactor::<CAM>::new(observations, landmarks)?,
            pose_c0_w,
            extrinsic,
        ))
    }

    #[test]
    fn jacobian_matches_finite_differences_pinhole_and_kb() -> Result<(), Box<dyn std::error::Error>>
    {
        let intr_pinhole = [420.0, 418.0, 320.0, 240.0];
        let (factor_p, pose, extrinsic) = fixture::<PinholeCamera>()?;
        finite_diff_jacobian_parity(
            &factor_p,
            &[
                Block::lie(&pose),
                Block::lie(&extrinsic),
                Block::euclidean(&intr_pinhole),
            ],
            1e-2,
        )
        .map_err(|e| format!("RigProjectionFactor<Pinhole> failed: {e}"))?;

        let intr_kb = [380.0, 379.0, 320.0, 240.0, -0.01, 0.004, -0.001, 0.0002];
        let (factor_kb, pose, extrinsic) = fixture::<KannalaBrandtCamera>()?;
        finite_diff_jacobian_parity(
            &factor_kb,
            &[
                Block::lie(&pose),
                Block::lie(&extrinsic),
                Block::euclidean(&intr_kb),
            ],
            1e-2,
        )
        .map_err(|e| format!("RigProjectionFactor<KannalaBrandt> failed: {e}"))?;

        let ref_factor = ReferenceProjectionFactor::<PinholeCamera>::new(
            factor_p.observations.clone(),
            factor_p.landmarks.clone(),
        )?;
        finite_diff_jacobian_parity(
            &ref_factor,
            &[Block::lie(&pose), Block::euclidean(&intr_pinhole)],
            1e-2,
        )
        .map_err(|e| format!("ReferenceProjectionFactor<Pinhole> failed: {e}"))?;
        Ok(())
    }

    #[test]
    fn invalid_intrinsics_write_nan() -> FactorResult<()> {
        let (factor, pose, extrinsic) = fixture::<PinholeCamera>()?;
        let mut residual = vec![0.0f64; factor.residual_dim()];
        factor.linearize(
            &[
                pose.as_param_slice(),
                extrinsic.as_param_slice(),
                &[-420.0, 418.0, 320.0, 240.0],
            ],
            &mut residual,
            None,
        );
        assert!(residual.iter().all(|r| r.is_nan()), "{residual:?}");

        let ref_factor = ReferenceProjectionFactor::<UcmCamera>::new(
            factor.observations.clone(),
            factor.landmarks.clone(),
        )?;
        let mut ref_res = vec![0.0f64; ref_factor.residual_dim()];
        ref_factor.linearize(
            &[pose.as_param_slice(), &[420.0, 418.0, 320.0, 240.0, -0.1]],
            &mut ref_res,
            None,
        );
        assert!(ref_res.iter().all(|r| r.is_nan()), "{ref_res:?}");
        Ok(())
    }

    #[test]
    fn rejects_mismatched_dimensions_and_validates_variables() -> FactorResult<()> {
        assert!(matches!(
            RigProjectionFactor::<PinholeCamera>::new(Matrix2xX::zeros(3), Matrix3xX::zeros(4)),
            Err(FactorError::DimensionMismatch {
                expected: 4,
                actual: 3,
                ..
            })
        ));
        let (rig, _, _) = fixture::<PinholeCamera>()?;
        let pose_v = Variable::new(SE3::identity());
        let extr_v = Variable::new(SE3::identity());
        let intr_v = Variable::new(Rn::new(DVector::from_vec(vec![420.0, 418.0, 320.0, 240.0])));
        rig.validate_variables(&[&pose_v, &extr_v, &intr_v])?;
        assert!(rig.validate_variables(&[&pose_v, &extr_v]).is_err());

        let ref_f = ReferenceProjectionFactor::<PinholeCamera>::new(
            rig.observations.clone(),
            rig.landmarks.clone(),
        )?;
        ref_f.validate_variables(&[&pose_v, &intr_v])?;
        assert!(ref_f.validate_variables(&[&pose_v, &extr_v]).is_err());
        Ok(())
    }
}

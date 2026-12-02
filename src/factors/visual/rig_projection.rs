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

use apex_manifolds::LieGroup;
use apex_manifolds::capability::ActsOnPoints3;
use apex_manifolds::se3::SE3;
use apex_sensor_models::camera::CameraModel;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix2xX, Matrix3, Matrix3xX, Matrix6, SMatrix};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::group_point::{MAX_ACT_DOF, act_point};
use crate::factors::common::validate::{expect_count, expect_finite, expect_manifold, expect_size};
use crate::factors::{Factor, FactorError, FactorResult};

fn validate_rig_dims(
    factor: &'static str,
    observations: &Matrix2xX<f64>,
    landmarks: &Matrix3xX<f64>,
) -> FactorResult<()> {
    if observations.ncols() != landmarks.ncols() {
        return Err(FactorError::DimensionMismatch {
            factor,
            what: "observation columns",
            expected: landmarks.ncols(),
            actual: observations.ncols(),
        }
        .log());
    }
    expect_finite(factor, "observations", observations.iter())?;
    expect_finite(factor, "landmarks", landmarks.iter())?;
    Ok(())
}

fn evaluate_rig_observations<CAM: CameraModel, G: ActsOnPoints3>(
    observations: &Matrix2xX<f64>,
    landmarks: &Matrix3xX<f64>,
    pose_c0_w: &G,
    extrinsic: Option<&SE3>,
    camera: &CAM,
    residual: &mut [f64],
    mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
) {
    let extr_col = G::DOF;
    let intr_col = if extrinsic.is_some() {
        G::DOF + 6
    } else {
        G::DOF
    };
    let total_cols = intr_col + CAM::INTRINSIC_DIM;

    let mut d_pcam_d_extr = Matrix6::zeros();
    let mut d_pcam_d_q = Matrix3::zeros();

    for i in 0..observations.ncols() {
        let observation = observations.column(i);
        let p_world = landmarks.column(i).into_owned();

        let (p_cam, d_q_d_pose) = if jacobian.is_some() {
            let moved = act_point(pose_c0_w, &p_world);
            let p_cam = match extrinsic {
                Some(extr) => extr.act(
                    &moved.world,
                    Some(&mut d_pcam_d_extr),
                    Some(&mut d_pcam_d_q),
                ),
                None => moved.world,
            };
            (p_cam, Some(moved.d_state))
        } else {
            let q = pose_c0_w.act(&p_world, None, None);
            let p_cam = match extrinsic {
                Some(extr) => extr.act(&q, None, None),
                None => q,
            };
            (p_cam, None)
        };

        let uv = match camera.project(&p_cam) {
            Ok(uv) => uv,
            Err(_) => {
                residual[i * 2] = 0.0;
                residual[i * 2 + 1] = 0.0;
                if let Some(ref mut jac) = jacobian {
                    for r in 0..2 {
                        for c in 0..total_cols {
                            *jac.rb_mut().get_mut(i * 2 + r, c) = 0.0;
                        }
                    }
                }
                continue;
            }
        };

        residual[i * 2] = uv.x - observation.x;
        residual[i * 2 + 1] = uv.y - observation.y;

        let (Some(jac), Some(d_q_d_pose)) = (jacobian.as_mut(), d_q_d_pose) else {
            continue;
        };

        let d_uv_d_pcam = camera.jacobian_point(&p_cam);
        let d_uv_d_pcam = SMatrix::<f64, 2, 3>::from_fn(|r, c| d_uv_d_pcam[(r, c)]);
        let d_uv_d_intr = camera.jacobian_intrinsics(&p_cam);

        if extrinsic.is_some() {
            let d_uv_d_extr: SMatrix<f64, 2, 6> =
                d_uv_d_pcam * d_pcam_d_extr.fixed_view::<3, 6>(0, 0).into_owned();
            let d_uv_d_pose: SMatrix<f64, 2, MAX_ACT_DOF> = (d_uv_d_pcam * d_pcam_d_q) * d_q_d_pose;
            for r in 0..2 {
                for c in 0..G::DOF {
                    *jac.rb_mut().get_mut(i * 2 + r, c) = d_uv_d_pose[(r, c)];
                }
                for c in 0..6 {
                    *jac.rb_mut().get_mut(i * 2 + r, extr_col + c) = d_uv_d_extr[(r, c)];
                }
                for c in 0..CAM::INTRINSIC_DIM {
                    *jac.rb_mut().get_mut(i * 2 + r, intr_col + c) = d_uv_d_intr[(r, c)];
                }
            }
        } else {
            let d_uv_d_pose: SMatrix<f64, 2, MAX_ACT_DOF> = d_uv_d_pcam * d_q_d_pose;
            for r in 0..2 {
                for c in 0..G::DOF {
                    *jac.rb_mut().get_mut(i * 2 + r, c) = d_uv_d_pose[(r, c)];
                }
                for c in 0..CAM::INTRINSIC_DIM {
                    *jac.rb_mut().get_mut(i * 2 + r, intr_col + c) = d_uv_d_intr[(r, c)];
                }
            }
        }
    }
}

/// Reprojection of fixed 3D landmarks into a non-reference rig camera.
///
/// Variable order — matching the block-Jacobian column order — is
/// `[T_c0_w (G) | T_ci_c0 (SE3) | intrinsics (INTRINSIC_DIM)]`.
#[derive(Clone, Debug)]
pub struct RigProjectionFactor<CAM: CameraModel, G: ActsOnPoints3 = SE3> {
    observations: Matrix2xX<f64>,
    landmarks: Matrix3xX<f64>,
    _phantom: PhantomData<fn() -> (CAM, G)>,
}

impl<CAM: CameraModel, G: ActsOnPoints3> RigProjectionFactor<CAM, G> {
    /// A factor over `observations` (2×N) of `landmarks` (3×N), column `i`
    /// observing column `i`.
    ///
    /// # Errors
    ///
    /// [`FactorError::DimensionMismatch`] when `observations` and `landmarks`
    /// have different column counts, or [`FactorError::NonFinite`] for non-finite
    /// coordinates.
    pub fn new(observations: Matrix2xX<f64>, landmarks: Matrix3xX<f64>) -> FactorResult<Self> {
        validate_rig_dims("RigProjectionFactor", &observations, &landmarks)?;
        Ok(Self {
            observations,
            landmarks,
            _phantom: PhantomData,
        })
    }

    /// Number of observations scored by this factor.
    #[must_use]
    pub fn num_observations(&self) -> usize {
        self.observations.ncols()
    }
}

impl<CAM, G> Factor for RigProjectionFactor<CAM, G>
where
    CAM: CameraModel + Send + Sync + 'static,
    G: ActsOnPoints3,
    for<'a> CAM: TryFrom<&'a [f64]>,
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let pose_c0_w = G::from_param_slice(params[0]);
        let extrinsic = SE3::from_param_slice(params[1]);
        let Ok(camera) = CAM::try_from(params[2]) else {
            residual.fill(f64::NAN);
            if let Some(mut jac) = jacobian {
                jac.rb_mut().fill(0.0);
            }
            return;
        };

        evaluate_rig_observations(
            &self.observations,
            &self.landmarks,
            &pose_c0_w,
            Some(&extrinsic),
            &camera,
            residual,
            jacobian,
        );
    }

    fn residual_dim(&self) -> usize {
        self.observations.ncols() * 2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.residual_dim(), G::DOF + 6 + CAM::INTRINSIC_DIM)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "RigProjectionFactor";
        expect_count(variables, 3, FACTOR)?;
        expect_manifold(variables[0], 0, G::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, "SE3", FACTOR)?;
        expect_manifold(variables[2], 2, "Rn", FACTOR)?;
        expect_size(variables[2], 2, CAM::INTRINSIC_DIM, FACTOR)?;
        Ok(())
    }
}

/// Reprojection of fixed 3D landmarks into the reference rig camera (`cam0`).
///
/// Variable order: `[T_c0_w (G) | intrinsics (INTRINSIC_DIM)]`.
#[derive(Clone, Debug)]
pub struct ReferenceProjectionFactor<CAM: CameraModel, G: ActsOnPoints3 = SE3> {
    observations: Matrix2xX<f64>,
    landmarks: Matrix3xX<f64>,
    _phantom: PhantomData<fn() -> (CAM, G)>,
}

impl<CAM: CameraModel, G: ActsOnPoints3> ReferenceProjectionFactor<CAM, G> {
    /// A factor over `observations` (2×N) of `landmarks` (3×N), column `i`
    /// observing column `i`.
    ///
    /// # Errors
    ///
    /// [`FactorError::DimensionMismatch`] when the column counts differ, or
    /// [`FactorError::NonFinite`] for non-finite coordinates.
    pub fn new(observations: Matrix2xX<f64>, landmarks: Matrix3xX<f64>) -> FactorResult<Self> {
        validate_rig_dims("ReferenceProjectionFactor", &observations, &landmarks)?;
        Ok(Self {
            observations,
            landmarks,
            _phantom: PhantomData,
        })
    }
}

impl<CAM, G> Factor for ReferenceProjectionFactor<CAM, G>
where
    CAM: CameraModel + Send + Sync + 'static,
    G: ActsOnPoints3,
    for<'a> CAM: TryFrom<&'a [f64]>,
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let pose_c0_w = G::from_param_slice(params[0]);
        let Ok(camera) = CAM::try_from(params[1]) else {
            residual.fill(f64::NAN);
            if let Some(mut jac) = jacobian {
                jac.rb_mut().fill(0.0);
            }
            return;
        };
        evaluate_rig_observations(
            &self.observations,
            &self.landmarks,
            &pose_c0_w,
            None,
            &camera,
            residual,
            jacobian,
        );
    }

    fn residual_dim(&self) -> usize {
        self.observations.ncols() * 2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.residual_dim(), G::DOF + CAM::INTRINSIC_DIM)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "ReferenceProjectionFactor";
        expect_count(variables, 2, FACTOR)?;
        expect_manifold(variables[0], 0, G::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, "Rn", FACTOR)?;
        expect_size(variables[1], 1, CAM::INTRINSIC_DIM, FACTOR)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::rn::Rn;
    use apex_manifolds::{LieGroup, Tangent};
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
    fn rejects_mismatched_dimensions_and_validates_variables()
    -> Result<(), Box<dyn std::error::Error>> {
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

        // Multi-manifold SE23 parity check
        use apex_manifolds::se23::SE23;
        use nalgebra::UnitQuaternion;
        let pose_se23 = SE23::new(
            Vector3::new(0.03, -0.02, 0.9),
            Vector3::new(0.2, -0.1, 0.05),
            UnitQuaternion::from_euler_angles(0.05, -0.04, 0.02),
        );
        let extr = SE3::from_translation_euler(-0.11, 0.004, 0.002, 0.01, -0.015, 0.008);
        let intr = DVector::from_vec(vec![420.0, 418.0, 320.0, 240.0]);
        let rig_se23 = RigProjectionFactor::<PinholeCamera, SE23>::new(
            rig.observations.clone(),
            rig.landmarks.clone(),
        )?;
        finite_diff_jacobian_parity(
            &rig_se23,
            &[
                Block::lie(&pose_se23),
                Block::lie(&extr),
                Block::euclidean(intr.as_slice()),
            ],
            1e-3,
        )?;
        let ref_se23 =
            ReferenceProjectionFactor::<PinholeCamera, SE23>::new(rig.observations, rig.landmarks)?;
        finite_diff_jacobian_parity(
            &ref_se23,
            &[Block::lie(&pose_se23), Block::euclidean(intr.as_slice())],
            1e-3,
        )?;
        Ok(())
    }

    #[test]
    fn matches_fd_for_sim3_rig_and_reference() -> Result<(), Box<dyn std::error::Error>> {
        use apex_manifolds::sim3::{Sim3, Sim3Tangent};

        let (rig, _, extrinsic) = fixture::<PinholeCamera>()?;
        let pose = Sim3Tangent::from_slice(&[0.03, -0.02, 0.9, 0.05, -0.04, 0.02, 0.1]).exp(None);
        let intrinsics = [420.0, 418.0, 320.0, 240.0];
        let rig_sim3 = RigProjectionFactor::<PinholeCamera, Sim3>::new(
            rig.observations.clone(),
            rig.landmarks.clone(),
        )?;
        finite_diff_jacobian_parity(
            &rig_sim3,
            &[
                Block::lie(&pose),
                Block::lie(&extrinsic),
                Block::euclidean(&intrinsics),
            ],
            1e-2,
        )?;
        let reference =
            ReferenceProjectionFactor::<PinholeCamera, Sim3>::new(rig.observations, rig.landmarks)?;
        finite_diff_jacobian_parity(
            &reference,
            &[Block::lie(&pose), Block::euclidean(&intrinsics)],
            1e-2,
        )?;
        Ok(())
    }
}

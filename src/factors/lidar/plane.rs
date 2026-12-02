//! Point-to-plane LiDAR factors — two graph topologies over the same geometry.
//!
//! [`PointToPlaneFactor`] treats the body-frame point as a **variable** and the
//! target plane as the measurement (LIO-SAM `PoseToPlane` analogue), while
//! [`LidarPlaneFactor`] registers two **poses** with the query point baked into
//! the factor. Pick the one matching how your front end parameterizes the scan.
//!
//! # `PointToPlaneFactor`
//!
//! Constrains a body-to-world pose `T_wr` against a matched plane in the
//! target frame:
//!
//! ```text
//! r = nᵀ·(T_wr · p_body) + d        (1D)
//! ```
//!
//! with the target plane `nᵀ·x + d = 0` measured upstream from the target
//! cloud (plane fitting is data association, not optimization). This is the
//! standard lidar-odometry residual that needs no distance field — unlike
//! [`IcpFactor`](crate::factors::lidar::distance_field::IcpFactor) it evaluates a single
//! matched correspondence.

use std::marker::PhantomData;

use apex_manifolds::capability::ActsOnPoints3;
use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::group_point::{act_point, expect_state_and_point};
use crate::factors::lidar::distance_field::{DistanceField, IcpFactor};
use crate::factors::{Factor, FactorError, FactorResult};

/// A plane `nᵀ·x + d = 0` with a unit normal.
#[derive(Clone, Debug)]
pub struct Plane {
    /// Unit normal.
    pub normal: Vector3<f64>,
    /// Offset: points on the plane satisfy `normalᵀ·x + offset = 0`.
    pub offset: f64,
}

impl Plane {
    /// A plane `nᵀ·x + d = 0` with a unit normal.
    ///
    /// # Errors
    ///
    /// A near-zero or non-finite normal.
    pub fn new(normal: Vector3<f64>, offset: f64) -> FactorResult<Self> {
        let norm = normal.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(FactorError::Degenerate {
                factor: "Plane",
                what: "normal",
            }
            .log());
        }
        Ok(Self {
            normal: normal / norm,
            offset: offset / norm,
        })
    }
}

/// Point-to-plane factor over `[T_wr, p_body]`.
///
/// The source point is a variable block (it may be refined or held fixed by
/// giving the optimizer a non-optimized variable), matching the LIO-SAM
/// formulation where scan points are treated as measurements with fixed
/// position but the factor still exposes the block for flexibility.
#[derive(Clone)]
pub struct PointToPlaneFactor<G: ActsOnPoints3> {
    /// Target-frame plane.
    pub plane: Plane,
    group: PhantomData<fn() -> G>,
}

impl<G: ActsOnPoints3> PointToPlaneFactor<G> {
    /// Create the factor from the target plane.
    #[must_use]
    pub fn new(plane: Plane) -> Self {
        Self {
            plane,
            group: PhantomData,
        }
    }
}

impl<G: ActsOnPoints3 + Send + Sync + 'static> Factor for PointToPlaneFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let pose = G::from_param_slice(params[0]);
        let p_body = Vector3::new(params[1][0], params[1][1], params[1][2]);

        // `act` reports `∂(T·p)/∂T` and `∂(T·p)/∂p` in the group's own right
        // convention; the plane residual is then just `nᵀ` applied to those.
        let acted = act_point(&pose, &p_body);
        residual[0] = self.plane.normal.dot(&acted.world) + self.plane.offset;

        let Some(mut jac) = jacobian else { return };

        let n_t = self.plane.normal.transpose();
        let d_pose = n_t * acted.d_state;
        let d_point = n_t * acted.d_point;
        for col in 0..G::DOF {
            *jac.rb_mut().get_mut(0, col) = d_pose[(0, col)];
        }
        for col in 0..3 {
            *jac.rb_mut().get_mut(0, G::DOF + col) = d_point[(0, col)];
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, G::DOF + 3)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_state_and_point::<G>(variables, "PointToPlaneFactor")
    }
}

/// A precomputed plane correspondence (point + unit normal), usable as a
/// [`DistanceField`] so point-to-plane LOAM alignment can reuse
/// [`IcpFactor`] directly instead of duplicating its Jacobian derivation.
pub struct PrecomputedPlane {
    /// A point on the matched plane, in frame A.
    point: Vector3<f64>,
    /// Unit normal of the matched plane, in frame A.
    normal: Vector3<f64>,
}

impl PrecomputedPlane {
    /// Create a plane correspondence.
    ///
    /// `normal` is normalized internally; need not be unit length on input.
    ///
    /// # Errors
    ///
    /// Returns [`FactorError::Degenerate`] or [`FactorError::NonFinite`] when
    /// `normal` is near-zero / non-finite, or `point` is non-finite.
    pub fn new(point: Vector3<f64>, normal: Vector3<f64>) -> FactorResult<Self> {
        crate::factors::common::validate::expect_finite("PrecomputedPlane", "point", point.iter())?;
        let norm = normal.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(FactorError::Degenerate {
                factor: "PrecomputedPlane",
                what: "normal",
            }
            .log());
        }
        Ok(Self {
            point,
            normal: normal / norm,
        })
    }
}

impl DistanceField for PrecomputedPlane {
    fn query(&self, point: &Vector3<f64>) -> Option<(f64, Vector3<f64>)> {
        let val = self.normal.dot(&(point - self.point));
        Some((val, self.normal))
    }
}

/// Point-to-plane LOAM factor: aligns a query point from frame B against a
/// precomputed plane correspondence (point + normal) in frame A.
///
/// Implemented as [`IcpFactor<PrecomputedPlane>`] — the residual
/// `sqrt_info · n·(p_A − q)` and its Jacobian are exactly `IcpFactor`'s
/// generic field-alignment math evaluated against a plane whose gradient is
/// its (constant) normal everywhere.
pub type LidarPlaneFactor<G> = IcpFactor<G, PrecomputedPlane>;

/// Construct a point-to-plane LOAM factor with isotropic noise.
///
/// # Arguments
/// * `point_b` — query point in frame B
/// * `plane_point` — a point on the matched plane, in frame A
/// * `plane_normal` — normal of the matched plane, in frame A (normalized internally)
/// * `sigma` — measurement noise standard deviation
pub fn lidar_plane_factor_isotropic<G: ActsOnPoints3>(
    point_b: Vector3<f64>,
    plane_point: Vector3<f64>,
    plane_normal: Vector3<f64>,
    sigma: f64,
) -> FactorResult<LidarPlaneFactor<G>> {
    Ok(IcpFactor::new(
        PrecomputedPlane::new(plane_point, plane_normal)?,
        point_b,
        sigma,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::LieGroup;
    use apex_manifolds::Tangent;
    use apex_manifolds::se3::SE3;
    use apex_manifolds::se3::SE3Tangent;

    type TestResult<T> = Result<T, Box<dyn std::error::Error>>;

    #[test]
    fn zero_residual_on_plane() -> TestResult<()> {
        // Plane z = 1  →  n = (0,0,1), d = −1.
        let plane = Plane::new(Vector3::new(0.0, 0.0, 1.0), -1.0)?;
        let p_body = Vector3::new(0.5, -0.4, 0.7);
        // Choose the translation so the transformed point sits exactly on the
        // plane for this rotation.
        let rotation_q = nalgebra::UnitQuaternion::from_euler_angles(0.02, -0.01, 0.03);
        let r = rotation_q.to_rotation_matrix().into_inner();
        let p_world = Vector3::new(0.4, -0.6, 1.0);
        let translation = p_world - r * p_body;
        let pose = SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::from(translation),
            rotation_q,
        ));
        let factor = PointToPlaneFactor::<SE3>::new(plane);

        let mut residual = vec![0.0; 1];
        factor.linearize(
            &[pose.as_param_slice(), &[p_body.x, p_body.y, p_body.z]],
            &mut residual,
            None,
        );
        assert!(residual[0].abs() < 1e-12, "residual = {}", residual[0]);
        Ok(())
    }

    #[test]
    fn finite_difference_jacobians() -> TestResult<()> {
        let plane = Plane::new(Vector3::new(0.3, -0.5, 0.8), 0.2)?;
        let pose = SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(0.4, -0.2, 0.9),
            nalgebra::UnitQuaternion::from_euler_angles(0.03, 0.05, -0.02),
        ));
        let p_body = Vector3::new(0.2, 0.6, -0.3);
        let factor = PointToPlaneFactor::<SE3>::new(plane);
        let pose_vec: Vec<f64> = pose.as_param_slice().to_vec();
        let body_vec = [p_body.x, p_body.y, p_body.z];

        let mut r0 = vec![0.0; 1];
        let mut jac_buf = vec![0.0; 9];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, 1, 9);
        factor.linearize(&[&pose_vec, &body_vec], &mut r0, Some(jac_mut));

        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-4;
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let perturbed: Vec<f64> = pose
                .right_plus(&SE3Tangent::from_slice(&tan), None, None)
                .as_param_slice()
                .to_vec();
            let mut r_pert = vec![0.0; 1];
            factor.linearize(&[&perturbed, &body_vec], &mut r_pert, None);
            let fd = (r_pert[0] - r0[0]) / EPS;
            let ana = jac_buf[col];
            assert!(
                (fd - ana).abs() < TOL,
                "pose[{col}]: analytical={ana:.6} fd={fd:.6}"
            );
        }
        for col in 0..3 {
            let mut plus = body_vec;
            let mut minus = body_vec;
            plus[col] += EPS;
            minus[col] -= EPS;
            let mut r_plus = vec![0.0; 1];
            let mut r_minus = vec![0.0; 1];
            factor.linearize(&[&pose_vec, &plus], &mut r_plus, None);
            factor.linearize(&[&pose_vec, &minus], &mut r_minus, None);
            let fd = (r_plus[0] - r_minus[0]) / (2.0 * EPS);
            let ana = jac_buf[6 + col];
            assert!(
                (fd - ana).abs() < TOL,
                "point[{col}]: analytical={ana:.6} fd={fd:.6}"
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_degenerate_normal() {
        assert!(Plane::new(Vector3::zeros(), 0.0).is_err());
        assert!(Plane::new(Vector3::new(f64::NAN, 0.0, 1.0), 0.0).is_err());
    }

    #[test]
    fn normal_is_normalized_on_construction() -> TestResult<()> {
        let plane = Plane::new(Vector3::new(0.0, 0.0, 2.0), -4.0)?;
        assert!((plane.normal.norm() - 1.0).abs() < 1e-12);
        assert!((plane.offset - (-2.0)).abs() < 1e-12);
        Ok(())
    }

    // ── LidarPlaneFactor / PrecomputedPlane (two-pose LOAM form) ────────────

    use crate::factors::common::test_utils::{
        compute_residual, compute_with_jacobian, identity_pose, make_pose, perturb_se3,
    };
    use nalgebra::UnitQuaternion;

    #[test]
    fn plane_zero_residual_on_plane() -> TestResult<()> {
        let t_wa = identity_pose();
        let t_wb = identity_pose();
        let point_b = Vector3::new(1.0, 2.0, 5.0); // on the z=5 plane

        let factor = lidar_plane_factor_isotropic::<SE3>(
            point_b,
            Vector3::new(0.0, 0.0, 5.0),
            Vector3::z(),
            1.0,
        )?;
        let r = compute_residual(&factor, t_wa.as_slice(), t_wb.as_slice());
        assert!(r[0].abs() < 1e-10, "residual = {} should be zero", r[0]);
        Ok(())
    }

    #[test]
    fn plane_residual_matches_closed_form() -> TestResult<()> {
        let t_wa = identity_pose();
        let t_wb = identity_pose();
        let point_b = Vector3::new(1.0, 2.0, 7.0); // 2m above the z=5 plane

        let factor = lidar_plane_factor_isotropic::<SE3>(
            point_b,
            Vector3::new(0.0, 0.0, 5.0),
            Vector3::z(),
            1.0,
        )?;
        let r = compute_residual(&factor, t_wa.as_slice(), t_wb.as_slice());
        // n·(p - q) = (0,0,1)·(1,2,2) = 2, sqrt_info = 1
        assert!((r[0] - 2.0).abs() < 1e-10, "residual = {}", r[0]);
        Ok(())
    }

    #[test]
    fn plane_finite_difference_jacobians() -> TestResult<()> {
        let q_a = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 1.0, 0.0)),
            0.2,
        );
        let q_b = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 0.0, 1.0)),
            -0.15,
        );
        let t_wa = make_pose(1.0, -0.5, 0.3, q_a);
        let t_wb = make_pose(2.0, 1.0, -0.2, q_b);
        let point_b = Vector3::new(0.5, -0.3, 4.0);

        let normal = Vector3::new(0.0, 0.3, 0.9).normalize();
        let factor =
            lidar_plane_factor_isotropic::<SE3>(point_b, Vector3::new(0.0, 0.0, 3.0), normal, 0.5)?;

        let (r0, jac) = compute_with_jacobian(&factor, t_wa.as_slice(), t_wb.as_slice());

        const EPS: f64 = 1e-7;
        const TOL: f64 = 1e-4;

        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let t_wa_p = perturb_se3(t_wa.as_slice(), &tan);
            let r_pert = compute_residual(&factor, t_wa_p.as_slice(), t_wb.as_slice());
            let fd = (r_pert[0] - r0[0]) / EPS;
            crate::factors::common::test_utils::assert_close(
                jac[(0, col)],
                fd,
                TOL,
                &format!("J_T_WA[0,{col}]"),
            );
        }

        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let t_wb_p = perturb_se3(t_wb.as_slice(), &tan);
            let r_pert = compute_residual(&factor, t_wa.as_slice(), t_wb_p.as_slice());
            let fd = (r_pert[0] - r0[0]) / EPS;
            crate::factors::common::test_utils::assert_close(
                jac[(0, 6 + col)],
                fd,
                TOL,
                &format!("J_T_WB[0,{col}]"),
            );
        }
        Ok(())
    }

    #[test]
    fn plane_dimension_is_one() -> TestResult<()> {
        let factor = lidar_plane_factor_isotropic::<SE3>(
            Vector3::zeros(),
            Vector3::zeros(),
            Vector3::z(),
            1.0,
        )?;
        assert_eq!(factor.residual_dim(), 1);
        assert_eq!(factor.jacobian_shape(), (1, 12));
        assert!(PrecomputedPlane::new(Vector3::zeros(), Vector3::zeros()).is_err());
        Ok(())
    }
}

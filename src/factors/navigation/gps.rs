//! GPS measurement factor for pose-graph optimization.
//!
//! Implements a synchronous GPS error term connecting a robot pose `T_WS`
//! and a GPS-to-world frame transform `T_GW` to a 3D GPS position measurement.
//!
//! # Mathematical Formulation
//!
//! The GPS antenna is displaced from the sensor origin by a known lever arm
//! `r_SA` (sensor-to-antenna in sensor frame). The predicted antenna position
//! in the GPS frame is:
//!
//! ```text
//! t_antenna_W = t_WS + C_WS · r_SA
//! predicted   = C_GW · t_antenna_W + t_GW
//! e           = z_GPS − predicted
//! r           = sqrt_info · e
//! ```
//!
//! # Parameter Layout (2 blocks, 12 DOF total)
//!
//! ```text
//! params[0]: T_WS — robot pose in world frame (7D [tx,ty,tz,qw,qx,qy,qz], 6 DOF)
//! params[1]: T_GW — GPS-to-world frame transform (7D, 6 DOF)
//! ```
//!
//! # Jacobians (3×12)
//!
//! Using **right** SE3 perturbation `T ⊕ [δρ,δθ] → t + C·δρ`, `C → C·Exp(δθ)`:
//!
//! ```text
//! ∂e/∂δρ_WS = −C_GW · C_WS
//! ∂e/∂δθ_WS =  C_GW · C_WS · [r_SA]×
//! ∂e/∂δρ_GW = −C_GW
//! ∂e/∂δθ_GW =  C_GW · [t_antenna_W]×
//! ```

use std::marker::PhantomData;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::{ActsOnPoints3, RigidPose};
use apex_manifolds::rn::Rn;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, SMatrix, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::group_point::act_point;
use crate::factors::common::math::skew;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
use crate::factors::imu::ImuPreintegration;
use crate::factors::imu::{SpeedAndBias, SpeedAndBiasExt};

/// GPS synchronous factor: connects `T_WS` (robot pose on `G`) and `T_GW`
/// (GPS-to-world transform on `F`) to a 3D GPS position measurement.
#[derive(Clone, Debug)]
pub struct GpsFactor<G: ActsOnPoints3 = SE3, F: ActsOnPoints3 = G> {
    /// GPS measurement in the GPS frame [m].
    measurement: Vector3<f64>,
    /// Sensor-to-antenna lever arm in the sensor frame [m].
    antenna_offset: Vector3<f64>,
    /// Square-root information matrix (3×3 upper-triangular, `W` s.t. `Wᵀ W = Σ⁻¹`).
    sqrt_information: SMatrix<f64, 3, 3>,
    _groups: PhantomData<fn() -> (G, F)>,
}

impl<G: ActsOnPoints3, F: ActsOnPoints3> GpsFactor<G, F> {
    /// Create a GPS factor.
    ///
    /// # Arguments
    /// * `measurement` — GPS position in GPS frame \[m\]
    /// * `antenna_offset` — sensor-to-antenna lever arm in sensor frame \[m\]
    /// * `sqrt_information` — 3×3 square-root information matrix `W` so that
    ///   the noise covariance satisfies `W^T W = Σ⁻¹`
    #[must_use]
    pub fn new(
        measurement: Vector3<f64>,
        antenna_offset: Vector3<f64>,
        sqrt_information: SMatrix<f64, 3, 3>,
    ) -> Self {
        Self {
            measurement,
            antenna_offset,
            sqrt_information,
            _groups: PhantomData,
        }
    }

    /// Create a GPS factor with isotropic noise (scalar standard deviation).
    ///
    /// The information matrix is `(1/σ²)·I` and the square-root is `(1/σ)·I`.
    #[must_use]
    pub fn new_isotropic(
        measurement: Vector3<f64>,
        antenna_offset: Vector3<f64>,
        sigma: f64,
    ) -> Self {
        let sqrt_info = SMatrix::<f64, 3, 3>::identity() * (1.0 / sigma);
        Self::new(measurement, antenna_offset, sqrt_info)
    }
}

impl<G: ActsOnPoints3 + Send + Sync + 'static, F: ActsOnPoints3 + Send + Sync + 'static> Factor
    for GpsFactor<G, F>
{
    /// Compute the weighted 3D residual and optional `3 × (G::DOF + F::DOF)` Jacobian.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let t_ws = G::from_param_slice(params[0]);
        let t_gw = F::from_param_slice(params[1]);

        // Antenna position in the world frame, then in the GPS frame.
        let antenna = act_point(&t_ws, &self.antenna_offset);
        let predicted = act_point(&t_gw, &antenna.world);

        let raw_err: Vector3<f64> = self.measurement - predicted.world;
        let weighted_err = self.sqrt_information * raw_err;
        for i in 0..3 {
            residual[i] = weighted_err[i];
        }

        let Some(mut jac) = jacobian else {
            return;
        };

        // e = z − X_GW ⊙ (X_WS ⊙ r_SA), each factor through the group's own
        // `act` Jacobians, then weighted by sqrt_info.
        let de_dws = -(predicted.d_point * antenna.d_state);
        let de_dgw = -predicted.d_state;
        let j_ws = self.sqrt_information * de_dws;
        let j_gw = self.sqrt_information * de_dgw;
        for row in 0..3 {
            for col in 0..G::DOF {
                *jac.rb_mut().get_mut(row, col) = j_ws[(row, col)];
            }
            for col in 0..F::DOF {
                *jac.rb_mut().get_mut(row, G::DOF + col) = j_gw[(row, col)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF + F::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 2, "GpsFactor")?;
        expect_manifold(variables[0], 0, G::NAME, "GpsFactor")?;
        expect_manifold(variables[1], 1, F::NAME, "GpsFactor")
    }

    /// This factor whitens with the 3×3 sqrt-information supplied at construction,
    /// so it must be registered with `NoiseModel::null()`.
    fn whitens_internally(&self) -> bool {
        true
    }
}

// ── GpsAsyncFactor ────────────────────────────────────────────────────────────

/// GPS asynchronous factor: extends [`GpsFactor`] for GPS measurements that
/// arrive at a time `t_g ≠ t_k` from the keyframe.
///
/// An IMU preintegration from `t_k` to `t_g` is used to propagate the robot
/// pose forward before evaluating the same 3D position error.
///
/// # Mathematical Formulation
///
/// ```text
/// Δt           = t_g − t_k
/// p_propagated = p_k + v_k · Δt − ½·g·Δt² + C_WS_k · Δp_body
/// C_WS_g       = C_WS_k · ΔR                          (preintegrated rotation)
/// t_antenna_W  = p_propagated + C_WS_g · r_SA
/// predicted    = C_GW · t_antenna_W + t_GW
/// e            = z_GPS − predicted
/// r            = sqrt_info · e
/// ```
///
/// Velocity `v_k` is in **world frame** (SpeedAndBias layout [0..2]).
/// `Δp_body` = `preintegration.acc_doubleintegral()` (body-frame position
/// increment). It is **gravity-free**, like every preintegrated quantity, so
/// the `−½·g·Δt²` term above reinstates gravity — exactly as the IMU factors do
/// when forming their gravity-corrected state.
///
/// # Parameter Layout (`G: RigidPose`, `SpeedAndBias(9)`, `F: ActsOnPoints3`)
///
/// ```text
/// params[0]: T_WS  — robot pose/state at keyframe t_k
/// params[1]: sb_k  — SpeedAndBias at t_k  (9D Rn, 9 DOF)
/// params[2]: T_GW  — GPS-to-world transform
/// ```
///
/// # Jacobians (`3 × (G::DOF + 9 + F::DOF)`)
///
/// ```text
/// ∂e/∂δρ_WS = −D_point · C_WS_k
/// ∂e/∂δθ_WS =  D_point · C_WS_k · [Δp_body + ΔR · r_SA]×
/// ∂e/∂v_k   = −D_point · Δt · I₃
/// ∂e/∂b_g   = −D_point · C_WS_k · dp_db_g
/// ∂e/∂b_a   = −D_point · C_WS_k · c_doubleintegral
/// ∂e/∂δ_GW  = −D_state(T_GW, t_antenna_W)
/// ```
pub struct GpsAsyncFactor<G: RigidPose = SE3, F: ActsOnPoints3 = SE3> {
    /// GPS measurement in the GPS frame [m].
    measurement: Vector3<f64>,
    /// Sensor-to-antenna lever arm in the sensor frame [m].
    antenna_offset: Vector3<f64>,
    /// Square-root information matrix (3×3, `W` s.t. `Wᵀ W = Σ⁻¹`).
    sqrt_information: SMatrix<f64, 3, 3>,
    /// IMU preintegration from keyframe time `t_k` to GPS timestamp `t_g`.
    preintegration: ImuPreintegration,
    _groups: PhantomData<fn() -> (G, F)>,
}

impl<G: RigidPose, F: ActsOnPoints3> GpsAsyncFactor<G, F> {
    /// Create an asynchronous GPS factor.
    ///
    /// # Arguments
    /// * `measurement`      — GPS position in GPS frame \[m\]
    /// * `antenna_offset`   — sensor-to-antenna lever arm in sensor frame \[m\]
    /// * `sqrt_information` — 3×3 square-root information matrix
    /// * `preintegration`   — IMU preintegration from `t_k` to `t_g`
    #[must_use]
    pub fn new(
        measurement: Vector3<f64>,
        antenna_offset: Vector3<f64>,
        sqrt_information: SMatrix<f64, 3, 3>,
        preintegration: ImuPreintegration,
    ) -> Self {
        Self {
            measurement,
            antenna_offset,
            sqrt_information,
            preintegration,
            _groups: PhantomData,
        }
    }

    /// Create with isotropic noise (scalar standard deviation).
    #[must_use]
    pub fn new_isotropic(
        measurement: Vector3<f64>,
        antenna_offset: Vector3<f64>,
        sigma: f64,
        preintegration: ImuPreintegration,
    ) -> Self {
        let sqrt_info = SMatrix::<f64, 3, 3>::identity() * (1.0 / sigma);
        Self::new(measurement, antenna_offset, sqrt_info, preintegration)
    }
}

impl<G: RigidPose + Send + Sync + 'static, F: ActsOnPoints3 + Send + Sync + 'static> Factor
    for GpsAsyncFactor<G, F>
{
    /// Compute the weighted 3D residual and optional `3 × (G::DOF + 9 + F::DOF)` Jacobian.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 3, "GpsAsyncFactor expects 3 parameter blocks");
        debug_assert_eq!(params[1].len(), 9, "params[1] must be SpeedAndBias (9D)");

        let preint = &self.preintegration;

        let t_ws_k = G::from_param_slice(params[0]);
        let sb_k = SpeedAndBias::from_column_slice(params[1]);
        let t_gw = F::from_param_slice(params[2]);

        let c_ws_k: Matrix3<f64> = t_ws_k.rotation();
        let p_k = t_ws_k.position();

        let v_k = sb_k.velocity(); // world frame

        let delta_t = preint.t1() - preint.t0();
        let delta_r: Matrix3<f64> = preint.delta_q().to_rotation_matrix().into_inner();

        // First-order bias correction: Δp_body ≈ Δp_nom + dp_db_g·δb_g + c_dbl·δb_a
        let b_g_ref = preint.speed_and_biases_ref().gyro_bias();
        let b_a_ref = preint.speed_and_biases_ref().accel_bias();
        let db_g = sb_k.gyro_bias() - b_g_ref;
        let db_a = sb_k.accel_bias() - b_a_ref;
        let delta_p_body = preint.acc_doubleintegral()
            + preint.dp_db_g() * db_g
            + preint.c_doubleintegral() * db_a;

        // Propagate position to GPS time.
        let gravity = Vector3::new(0.0, 0.0, preint.imu_params().g);
        let p_propagated =
            p_k + v_k * delta_t - 0.5 * gravity * delta_t * delta_t + c_ws_k * delta_p_body;

        // Rotation at GPS time (first-order)
        let c_ws_g = c_ws_k * delta_r;

        // Antenna position in world frame, then transformed through F.
        let t_antenna_w = p_propagated + c_ws_g * self.antenna_offset;
        let predicted = act_point(&t_gw, &t_antenna_w);

        let raw_err = self.measurement - predicted.world;
        let weighted_err = self.sqrt_information * raw_err;
        for i in 0..3 {
            residual[i] = weighted_err[i];
        }

        let Some(mut jac) = jacobian else {
            return;
        };
        jac.rb_mut().fill(0.0);

        let d_pt = predicted.d_point;
        let delta_r_r_sa = delta_r * self.antenna_offset;
        let theta_arm = skew(&(delta_p_body + delta_r_r_sa));

        // Block 0: T_WS (leading 6 DOF [δρ, δθ]; remaining cols of SE23 stay zero)
        let w_dpt = self.sqrt_information * d_pt;
        let de_drho_ws = -(w_dpt * c_ws_k);
        let de_dtheta_ws = w_dpt * c_ws_k * theta_arm;
        for row in 0..3 {
            for col in 0..3 {
                *jac.rb_mut().get_mut(row, col) = de_drho_ws[(row, col)];
                *jac.rb_mut().get_mut(row, 3 + col) = de_dtheta_ws[(row, col)];
            }
        }

        // Block 1: sb_k (9 DOF at offset G::DOF) [v(3) | b_g(3) | b_a(3)]
        let sb_off = G::DOF;
        let de_dv = -(w_dpt * delta_t);
        let de_dbg = -(w_dpt * c_ws_k * preint.dp_db_g());
        let de_dba = -(w_dpt * c_ws_k * preint.c_doubleintegral());
        for row in 0..3 {
            for col in 0..3 {
                *jac.rb_mut().get_mut(row, sb_off + col) = de_dv[(row, col)];
                *jac.rb_mut().get_mut(row, sb_off + 3 + col) = de_dbg[(row, col)];
                *jac.rb_mut().get_mut(row, sb_off + 6 + col) = de_dba[(row, col)];
            }
        }

        // Block 2: T_GW (F::DOF at offset G::DOF + 9)
        let gw_off = G::DOF + 9;
        let j_gw = -(self.sqrt_information * predicted.d_state);
        for row in 0..3 {
            for col in 0..F::DOF {
                *jac.rb_mut().get_mut(row, gw_off + col) = j_gw[(row, col)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF + 9 + F::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 3, "GpsAsyncFactor")?;
        expect_manifold(variables[0], 0, G::NAME, "GpsAsyncFactor")?;
        expect_manifold(variables[1], 1, Rn::NAME, "GpsAsyncFactor")?;
        expect_size(variables[1], 1, 9, "GpsAsyncFactor")?;
        expect_manifold(variables[2], 2, F::NAME, "GpsAsyncFactor")
    }

    /// This factor whitens with the 3×3 sqrt-information supplied at construction,
    /// so it must be registered with `NoiseModel::null()`.
    fn whitens_internally(&self) -> bool {
        true
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::LieGroup;
    use apex_manifolds::Tangent;
    use apex_manifolds::se3::{SE3, SE3Tangent};
    use nalgebra::{DMatrix, DVector, UnitQuaternion, Vector3};

    use crate::factors::imu::ImuPreintegration;
    use crate::factors::imu::{ImuMeasurement, ImuParameters, ImuSensorReadings, SpeedAndBias};

    fn identity_pose() -> DVector<f64> {
        DVector::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    }

    fn make_pose(tx: f64, ty: f64, tz: f64, q: UnitQuaternion<f64>) -> DVector<f64> {
        let q = q.quaternion();
        DVector::from_vec(vec![tx, ty, tz, q.w, q.i, q.j, q.k])
    }

    fn perturb_se3(pose: &[f64], tangent: &[f64; 6]) -> DVector<f64> {
        let se3 = SE3::from_param_slice(pose);
        let tan = SE3Tangent::from_slice(tangent);
        DVector::from_column_slice(se3.right_plus(&tan, None, None).as_param_slice())
    }

    fn compute_residual_gps(factor: &GpsFactor<SE3>, pose_ws: &[f64], pose_gw: &[f64]) -> Vec<f64> {
        let mut residual = vec![0.0f64; factor.residual_dim()];
        factor.linearize(&[pose_ws, pose_gw], &mut residual, None);
        residual
    }

    fn compute_with_jacobian_gps(
        factor: &GpsFactor<SE3>,
        pose_ws: &[f64],
        pose_gw: &[f64],
    ) -> (Vec<f64>, DMatrix<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0f64; rows];
        let mut jac_buf = vec![0.0f64; rows * cols];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[pose_ws, pose_gw], &mut residual, Some(jac_mut));
        let jacobian = DMatrix::from_column_slice(rows, cols, &jac_buf);
        (residual, jacobian)
    }

    fn compute_residual_async(
        factor: &GpsAsyncFactor,
        pose_ws: &[f64],
        sb: &[f64],
        pose_gw: &[f64],
    ) -> Vec<f64> {
        let mut residual = vec![0.0f64; factor.residual_dim()];
        factor.linearize(&[pose_ws, sb, pose_gw], &mut residual, None);
        residual
    }

    fn compute_with_jacobian_async(
        factor: &GpsAsyncFactor,
        pose_ws: &[f64],
        sb: &[f64],
        pose_gw: &[f64],
    ) -> (Vec<f64>, DMatrix<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0f64; rows];
        let mut jac_buf = vec![0.0f64; rows * cols];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[pose_ws, sb, pose_gw], &mut residual, Some(jac_mut));
        let jacobian = DMatrix::from_column_slice(rows, cols, &jac_buf);
        (residual, jacobian)
    }

    // ── Test 1: zero residual when measurement equals prediction (no offset) ──

    #[test]
    fn zero_residual_when_antenna_at_origin() {
        // Identity poses, antenna at origin, measure exactly t_WS
        let t_ws_pos = Vector3::new(1.0, 2.0, 3.0);
        let pose_ws = make_pose(
            t_ws_pos.x,
            t_ws_pos.y,
            t_ws_pos.z,
            UnitQuaternion::identity(),
        );
        let pose_gw = identity_pose(); // C_GW=I, t_GW=0 → GPS frame == world frame

        let measurement = t_ws_pos; // No offset, no T_GW rotation
        let factor = GpsFactor::<SE3>::new_isotropic(measurement, Vector3::zeros(), 1.0);
        let r = compute_residual_gps(&factor, pose_ws.as_slice(), pose_gw.as_slice());

        for (i, ri) in r.iter().enumerate().take(3) {
            assert!(ri.abs() < 1e-12, "residual[{i}] = {} should be zero", ri);
        }
    }

    // ── Test 2: zero residual with nonzero antenna offset ─────────────────────

    #[test]
    fn zero_residual_with_antenna_offset() {
        let t_ws = Vector3::new(0.5, -1.0, 2.0);
        let r_sa = Vector3::new(0.1, 0.0, 0.05);

        // Build a small yaw rotation for T_WS
        let q_ws = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 0.0, 1.0)),
            0.3,
        );
        let c_ws = q_ws.to_rotation_matrix().into_inner();

        // T_GW: small rotation + translation
        let q_gw = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(1.0, 0.0, 0.0)),
            0.1,
        );
        let t_gw_pos = Vector3::new(100.0, 200.0, 0.0);
        let c_gw = q_gw.to_rotation_matrix().into_inner();

        let t_antenna_w = t_ws + c_ws * r_sa;
        let measurement = c_gw * t_antenna_w + t_gw_pos;

        let pose_ws = make_pose(t_ws.x, t_ws.y, t_ws.z, q_ws);
        let pose_gw = make_pose(t_gw_pos.x, t_gw_pos.y, t_gw_pos.z, q_gw);

        let factor = GpsFactor::<SE3>::new_isotropic(measurement, r_sa, 1.0);
        let r = compute_residual_gps(&factor, pose_ws.as_slice(), pose_gw.as_slice());

        for (i, ri) in r.iter().enumerate().take(3) {
            assert!(ri.abs() < 1e-10, "residual[{i}] = {} should be zero", ri);
        }
    }

    // ── Test 3: finite-difference Jacobian check ──────────────────────────────

    #[test]
    fn finite_difference_jacobians() {
        let t_ws = Vector3::new(1.0, -0.5, 0.3);
        let r_sa = Vector3::new(0.15, 0.05, -0.02);

        let q_ws = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 1.0, 0.0)),
            0.25,
        );
        let c_ws = q_ws.to_rotation_matrix().into_inner();

        let q_gw = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 0.0, 1.0)),
            -0.15,
        );
        let t_gw_pos = Vector3::new(50.0, 30.0, -5.0);
        let c_gw = q_gw.to_rotation_matrix().into_inner();

        let t_antenna_w = t_ws + c_ws * r_sa;
        let measurement = c_gw * t_antenna_w + t_gw_pos;

        let pose_ws = make_pose(t_ws.x, t_ws.y, t_ws.z, q_ws);
        let pose_gw = make_pose(t_gw_pos.x, t_gw_pos.y, t_gw_pos.z, q_gw);

        let factor = GpsFactor::<SE3>::new_isotropic(measurement, r_sa, 0.5);
        let (r0, jac) = compute_with_jacobian_gps(&factor, pose_ws.as_slice(), pose_gw.as_slice());

        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-4;

        // Block 0: T_WS (6 DOF)
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let pose_ws_p = perturb_se3(pose_ws.as_slice(), &tan);
            let r_pert = compute_residual_gps(&factor, pose_ws_p.as_slice(), pose_gw.as_slice());
            for row in 0..3 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let err = (fd - jac[(row, col)]).abs();
                assert!(
                    err < TOL,
                    "J_T_WS[{row},{col}]: analytical={:.6} fd={:.6} err={err:.2e}",
                    jac[(row, col)],
                    fd
                );
            }
        }

        // Block 1: T_GW (6 DOF)
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let pose_gw_p = perturb_se3(pose_gw.as_slice(), &tan);
            let r_pert = compute_residual_gps(&factor, pose_ws.as_slice(), pose_gw_p.as_slice());
            for row in 0..3 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let err = (fd - jac[(row, 6 + col)]).abs();
                assert!(
                    err < TOL,
                    "J_T_GW[{row},{col}]: analytical={:.6} fd={:.6} err={err:.2e}",
                    jac[(row, 6 + col)],
                    fd
                );
            }
        }
    }

    // ── Helpers for async tests ───────────────────────────────────────────────

    /// Build a trivial preintegration with near-identity IMU (gravity-only accel,
    /// zero gyro) so the bias Jacobians are non-trivial but the result is known.
    /// The gravity-compensated, non-rotating IMU stream these tests integrate.
    fn make_measurements(dt: f64) -> Vec<ImuMeasurement> {
        let g = ImuParameters::default().g;
        let n = 21usize;
        let dt_step = dt / (n - 1) as f64;
        (0..n)
            .map(|i| ImuMeasurement {
                timestamp: i as f64 * dt_step,
                measurement: ImuSensorReadings {
                    gyroscopes: Vector3::zeros(),
                    accelerometers: Vector3::new(0.0, 0.0, g), // gravity compensation
                },
            })
            .collect()
    }

    fn make_preint(dt: f64, v_world: Vector3<f64>) -> ImuPreintegration {
        let params = ImuParameters::default();
        let measurements = make_measurements(dt);

        // Use sb = [v_world, 0, 0] as linearization point
        let mut sb = SpeedAndBias::zeros();
        sb[0] = v_world.x;
        sb[1] = v_world.y;
        sb[2] = v_world.z;

        ImuPreintegration::new(measurements.into(), params, 0.0, dt, &sb)
    }

    fn perturb_sb(sb: &[f64], idx: usize, eps: f64) -> DVector<f64> {
        let mut out = DVector::from_column_slice(sb);
        out[idx] += eps;
        out
    }

    // ── Test 4: zero residual for async factor with trivial preintegration ────

    #[test]
    fn async_zero_residual() {
        let dt = 0.1;
        let v_k = Vector3::new(0.5, -0.2, 0.0);
        let preint = make_preint(dt, v_k);

        let t_ws_pos = Vector3::new(1.0, 2.0, 0.5);
        let q_ws = UnitQuaternion::identity();
        let r_sa = Vector3::zeros(); // no antenna offset for simplicity

        // Where the antenna actually is at the GPS timestamp, obtained by
        // *forward integrating* the same samples rather than by restating the
        // factor's own expression. Deriving the expectation independently is
        // the point: an earlier version of this test copied the prediction
        // formula, so it could not see that the formula was missing gravity.
        let params = ImuParameters::default();
        let mut pose_at_gps = SE3::new(t_ws_pos, q_ws);
        let mut sb_at_gps = {
            let mut sb = SpeedAndBias::zeros();
            sb[0] = v_k.x;
            sb[1] = v_k.y;
            sb[2] = v_k.z;
            sb
        };
        ImuPreintegration::propagation(
            &make_measurements(dt),
            &params,
            &mut pose_at_gps,
            &mut sb_at_gps,
            0.0,
            dt,
        );
        let t_antenna_w =
            pose_at_gps.translation() + pose_at_gps.rotation_so3().rotation_matrix() * r_sa;

        // GPS frame = world frame (identity T_GW)
        let measurement = t_antenna_w; // perfect measurement

        let pose_ws = make_pose(t_ws_pos.x, t_ws_pos.y, t_ws_pos.z, q_ws);
        let pose_gw = identity_pose();
        let mut sb_vec = DVector::zeros(9);
        sb_vec[0] = v_k.x;
        sb_vec[1] = v_k.y;
        sb_vec[2] = v_k.z;

        let factor = GpsAsyncFactor::new_isotropic(measurement, r_sa, 1.0, preint);
        let r = compute_residual_async(
            &factor,
            pose_ws.as_slice(),
            sb_vec.as_slice(),
            pose_gw.as_slice(),
        );

        for (i, ri) in r.iter().enumerate().take(3) {
            assert!(
                ri.abs() < 1e-6,
                "async residual[{i}] = {} should be near zero",
                ri
            );
        }
    }

    // ── Test 5: finite-difference Jacobian check for async factor ─────────────

    #[test]
    fn async_finite_difference_jacobians() {
        let dt = 0.05;
        let v_k = Vector3::new(0.3, -0.1, 0.05);
        let r_sa = Vector3::new(0.1, 0.0, 0.05);

        let q_ws = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 1.0, 0.0)),
            0.2,
        );
        let t_ws_pos = Vector3::new(1.0, -0.5, 0.3);
        let c_ws_k: nalgebra::Matrix3<f64> = q_ws.to_rotation_matrix().into_inner();

        let q_gw = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 0.0, 1.0)),
            -0.1,
        );
        let t_gw_pos = Vector3::new(50.0, 30.0, -2.0);
        let c_gw: nalgebra::Matrix3<f64> = q_gw.to_rotation_matrix().into_inner();

        let preint = make_preint(dt, v_k);

        // Build measurement from ground truth
        let delta_p_body = *preint.acc_doubleintegral();
        let delta_r: nalgebra::Matrix3<f64> = preint.delta_q().to_rotation_matrix().into_inner();
        let p_propagated = t_ws_pos + v_k * dt + c_ws_k * delta_p_body;
        let c_ws_g = c_ws_k * delta_r;
        let t_antenna_w = p_propagated + c_ws_g * r_sa;
        let measurement = c_gw * t_antenna_w + t_gw_pos;

        let pose_ws = make_pose(t_ws_pos.x, t_ws_pos.y, t_ws_pos.z, q_ws);
        let pose_gw = make_pose(t_gw_pos.x, t_gw_pos.y, t_gw_pos.z, q_gw);
        let mut sb_vec = DVector::zeros(9);
        sb_vec[0] = v_k.x;
        sb_vec[1] = v_k.y;
        sb_vec[2] = v_k.z;

        let make_factor =
            || GpsAsyncFactor::new_isotropic(measurement, r_sa, 0.5, make_preint(dt, v_k));

        let factor = make_factor();
        let (r0, jac) = compute_with_jacobian_async(
            &factor,
            pose_ws.as_slice(),
            sb_vec.as_slice(),
            pose_gw.as_slice(),
        );

        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-4;

        // Block 0: T_WS (6 DOF, cols 0–5)
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let pose_ws_p = perturb_se3(pose_ws.as_slice(), &tan);
            let r_pert = compute_residual_async(
                &make_factor(),
                pose_ws_p.as_slice(),
                sb_vec.as_slice(),
                pose_gw.as_slice(),
            );
            for row in 0..3 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let err = (fd - jac[(row, col)]).abs();
                assert!(
                    err < TOL,
                    "async J_T_WS[{row},{col}]: analytical={:.6} fd={:.6} err={err:.2e}",
                    jac[(row, col)],
                    fd
                );
            }
        }

        // Block 1: sb_k (9 DOF, cols 6–14)
        for col in 0..9 {
            let sb_p = perturb_sb(sb_vec.as_slice(), col, EPS);
            let r_pert = compute_residual_async(
                &make_factor(),
                pose_ws.as_slice(),
                sb_p.as_slice(),
                pose_gw.as_slice(),
            );
            for row in 0..3 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let err = (fd - jac[(row, 6 + col)]).abs();
                assert!(
                    err < TOL,
                    "async J_sb[{row},{col}]: analytical={:.6} fd={:.6} err={err:.2e}",
                    jac[(row, 6 + col)],
                    fd
                );
            }
        }

        // Block 2: T_GW (6 DOF, cols 15–20)
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let pose_gw_p = perturb_se3(pose_gw.as_slice(), &tan);
            let r_pert = compute_residual_async(
                &make_factor(),
                pose_ws.as_slice(),
                sb_vec.as_slice(),
                pose_gw_p.as_slice(),
            );
            for row in 0..3 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                let err = (fd - jac[(row, 15 + col)]).abs();
                assert!(
                    err < TOL,
                    "async J_T_GW[{row},{col}]: analytical={:.6} fd={:.6} err={err:.2e}",
                    jac[(row, 15 + col)],
                    fd
                );
            }
        }
    }

    #[test]
    fn gps_and_async_se23_with_se3_frame_fd() {
        use apex_manifolds::se23::{SE23, SE23Tangent};

        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-4;

        let q_ws = UnitQuaternion::from_euler_angles(0.25, -0.35, 0.55);
        let q_gw = UnitQuaternion::from_euler_angles(-0.15, 0.2, -0.4);
        let se23 = SE23::new(
            Vector3::new(3.0, -1.5, 2.0),
            Vector3::new(0.5, -0.2, 0.1),
            q_ws,
        );
        let t_gw = SE3::new(Vector3::new(-4.0, 2.0, 1.0), q_gw);
        let r_sa = Vector3::new(0.3, -0.2, 0.4);
        let dt = 0.2;
        let v_k = se23.velocity();
        let preint = make_preint(dt, v_k);

        // 1. GpsFactor::<SE23, SE3>
        let f_sync = GpsFactor::<SE23, SE3>::new_isotropic(Vector3::new(1.0, 2.0, 3.0), r_sa, 0.5);
        let (r_cols, c_cols) = f_sync.jacobian_shape();
        assert_eq!((r_cols, c_cols), (3, SE23::DOF + SE3::DOF));
        let mut r0 = vec![0.0; 3];
        let mut jac = faer::Mat::<f64>::zeros(3, c_cols);
        f_sync.linearize(
            &[se23.as_param_slice(), t_gw.as_param_slice()],
            &mut r0,
            Some(jac.as_mut()),
        );
        for col in 0..SE23::DOF {
            let mut tan = vec![0.0; SE23::DOF];
            tan[col] = EPS;
            let p = se23.right_plus(&SE23Tangent::from_slice(&tan), None, None);
            let mut rp = vec![0.0; 3];
            f_sync.linearize(&[p.as_param_slice(), t_gw.as_param_slice()], &mut rp, None);
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!((fd - *jac.get(row, col)).abs() < TOL);
            }
        }
        for col in 0..SE3::DOF {
            let mut tan = [0.0; 6];
            tan[col] = EPS;
            let p = t_gw.right_plus(&SE3Tangent::from_slice(&tan), None, None);
            let mut rp = vec![0.0; 3];
            f_sync.linearize(&[se23.as_param_slice(), p.as_param_slice()], &mut rp, None);
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!((fd - *jac.get(row, SE23::DOF + col)).abs() < TOL);
            }
        }

        // 2. GpsAsyncFactor::<SE23, SE3> with dirty Jacobian buffer
        let f_async = GpsAsyncFactor::<SE23, SE3>::new_isotropic(
            Vector3::new(2.0, -1.0, 4.0),
            r_sa,
            0.5,
            preint,
        );
        let mut sb_vec = DVector::zeros(9);
        sb_vec[0] = v_k.x;
        sb_vec[1] = v_k.y;
        sb_vec[2] = v_k.z;
        let (_, total_cols) = f_async.jacobian_shape();
        assert_eq!(total_cols, SE23::DOF + 9 + SE3::DOF);
        let mut r0 = vec![0.0; 3];
        let mut jac =
            faer::Mat::<f64>::from_fn(3, total_cols, |r, c| (r * total_cols + c + 1) as f64);
        f_async.linearize(
            &[
                se23.as_param_slice(),
                sb_vec.as_slice(),
                t_gw.as_param_slice(),
            ],
            &mut r0,
            Some(jac.as_mut()),
        );
        for col in 0..SE23::DOF {
            let mut tan = vec![0.0; SE23::DOF];
            tan[col] = EPS;
            let p = se23.right_plus(&SE23Tangent::from_slice(&tan), None, None);
            let mut rp = vec![0.0; 3];
            f_async.linearize(
                &[p.as_param_slice(), sb_vec.as_slice(), t_gw.as_param_slice()],
                &mut rp,
                None,
            );
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!(
                    (fd - *jac.get(row, col)).abs() < TOL,
                    "async SE23 col {col} row {row}: fd={fd} ana={}",
                    jac.get(row, col)
                );
            }
        }
        for col in 0..9 {
            let sb_p = perturb_sb(sb_vec.as_slice(), col, EPS);
            let mut rp = vec![0.0; 3];
            f_async.linearize(
                &[
                    se23.as_param_slice(),
                    sb_p.as_slice(),
                    t_gw.as_param_slice(),
                ],
                &mut rp,
                None,
            );
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!((fd - *jac.get(row, SE23::DOF + col)).abs() < TOL);
            }
        }
        for col in 0..SE3::DOF {
            let mut tan = [0.0; 6];
            tan[col] = EPS;
            let p = t_gw.right_plus(&SE3Tangent::from_slice(&tan), None, None);
            let mut rp = vec![0.0; 3];
            f_async.linearize(
                &[se23.as_param_slice(), sb_vec.as_slice(), p.as_param_slice()],
                &mut rp,
                None,
            );
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!((fd - *jac.get(row, SE23::DOF + 9 + col)).abs() < TOL);
            }
        }
    }
}

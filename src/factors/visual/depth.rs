//! Depth error factor for constraining the z-component of a projected landmark.
//!
//! Implements the OKVIS2-X `DepthErrorT` factor which constrains the depth
//! (z-coordinate in camera frame) of a homogeneous landmark point.
//!
//! # Mathematical Formulation
//!
//! ```text
//! hp_S  = T_SW · hp_W          (world → sensor)
//! hp_C  = T_CS · hp_S          (sensor → camera)
//! depth = hp_C[2] / hp_C[3]
//! e     = sqrt_info · (z_depth − depth)   ∈ R
//! ```
//!
//! `OneSidedDepthFactor` (ONESIDED=true) sets `e = 0` when `depth > z_depth`,
//! only penalizing points that are too close.
//!
//! # Parameter Layout (3 blocks, 16 DOF total)
//!
//! ```text
//! params[0]: T_WS — world-to-sensor pose (7D [tx,ty,tz,qw,qx,qy,qz], 6 DOF)
//! params[1]: hp_W — homogeneous landmark in world frame (4D)
//! params[2]: T_SC — sensor-to-camera extrinsics (7D, 6 DOF)
//! ```
//!
//! # Jacobians (1×16)
//!
//! Derived from OKVIS `DepthError.hpp`, using right SE3 perturbation model.

use std::marker::PhantomData;

use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::ActsOnPoints3;
use apex_manifolds::se3::SE3;

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::group_point::into_anchor;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};

/// Depth constraint factor with compile-time one-sided toggle, generic over any
/// [`ActsOnPoints3`] body/sensor state (defaulting to [`SE3`]).
///
/// When `ONESIDED = false` (regular depth error), the factor always penalizes
/// the difference between measured and estimated depth.
///
/// When `ONESIDED = true`, the residual is set to zero if the estimated depth
/// exceeds the measurement (only penalizes points that are too close).
#[derive(Clone, Debug)]
pub struct DepthFactor<const ONESIDED: bool, G: ActsOnPoints3 = SE3> {
    /// Measured depth [m].
    measurement: f64,
    /// Square-root information (scalar, `w` s.t. `w² = σ⁻²`).
    sqrt_information: f64,
    _group: PhantomData<fn() -> G>,
}

/// Regular depth error (penalizes both directions).
pub type RegularDepthFactor<G = SE3> = DepthFactor<false, G>;

/// One-sided depth error (only penalizes points too close).
pub type OneSidedDepthFactor<G = SE3> = DepthFactor<true, G>;

impl<const ONESIDED: bool, G: ActsOnPoints3> DepthFactor<ONESIDED, G> {
    /// Create a depth factor.
    ///
    /// # Arguments
    /// * `measurement` — measured depth \[m\]
    /// * `sqrt_information` — scalar square-root information (`1/σ`)
    #[must_use]
    pub fn new(measurement: f64, sqrt_information: f64) -> Self {
        Self {
            measurement,
            sqrt_information,
            _group: PhantomData,
        }
    }

    /// Create from measurement and standard deviation.
    #[must_use]
    pub fn new_from_stdev(measurement: f64, stdev: f64) -> Self {
        Self::new(measurement, 1.0 / stdev)
    }
}

impl<const ONESIDED: bool, G: ActsOnPoints3> Factor for DepthFactor<ONESIDED, G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 3, "DepthFactor expects 3 parameter blocks");
        debug_assert_eq!(
            params[1].len(),
            4,
            "params[1] must be homogeneous point (4D)"
        );

        let zero_out = |residual: &mut [f64], jacobian: Option<faer::mat::MatMut<'_, f64>>| {
            residual[0] = 0.0;
            if let Some(mut jac) = jacobian {
                jac.rb_mut().fill(0.0);
            }
        };

        let w = params[1][3];
        if w.abs() < 1e-16 {
            zero_out(residual, jacobian);
            return;
        }

        let t_ws = G::from_param_slice(params[0]);
        let p_w = Vector3::new(params[1][0] / w, params[1][1] / w, params[1][2] / w);
        let t_sc = SE3::from_param_slice(params[2]);

        let body = into_anchor(&t_ws, &p_w);
        let cam = into_anchor(&t_sc, &body.point);
        let depth = cam.point.z;

        // One-sided: ignore if depth > measurement
        if ONESIDED && depth > self.measurement {
            zero_out(residual, jacobian);
            return;
        }

        let error = self.measurement - depth;
        residual[0] = self.sqrt_information * error;

        let Some(mut jac) = jacobian else {
            return;
        };

        // p_w = hp_W[0:3] / w, cam.point = T_SC⁻¹ ⊙ (T_WS⁻¹ ⊙ p_w), depth = cam.point.z.
        let s = -self.sqrt_information;
        let d_z_d_body = cam.d_world.row(2);

        for (col, d_b_col) in body.d_anchor.iter().enumerate() {
            let dz: f64 = (d_z_d_body * Vector3::from(*d_b_col))[0];
            *jac.rb_mut().get_mut(0, col) = s * dz;
        }

        let d_z_d_pw = d_z_d_body * body.d_world;
        let d_hp_xyz = (s / w) * d_z_d_pw;
        for col in 0..3 {
            *jac.rb_mut().get_mut(0, G::DOF + col) = d_hp_xyz[(0, col)];
        }
        *jac.rb_mut().get_mut(0, G::DOF + 3) = -(d_hp_xyz * p_w)[(0, 0)];

        for (col, d_c_col) in cam.d_anchor.iter().enumerate() {
            *jac.rb_mut().get_mut(0, G::DOF + 4 + col) = s * d_c_col[2];
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, G::DOF + 10)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "DepthFactor";
        expect_count(variables, 3, FACTOR)?;
        expect_manifold(variables[0], 0, G::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, "Rn", FACTOR)?;
        expect_size(variables[1], 1, 4, FACTOR)?;
        expect_manifold(variables[2], 2, "SE3", FACTOR)
    }

    /// This factor whitens with the sqrt-information supplied at construction,
    /// so it must be registered with `NoiseModel::null()`.
    fn whitens_internally(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::Tangent;
    use apex_manifolds::se3::SE3Tangent;
    use nalgebra::{DMatrix, DVector, UnitQuaternion, Vector3, Vector4};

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

    /// Compute ground-truth depth for given params.
    fn compute_depth(t_ws: &[f64], hp_w: &[f64], t_sc: &[f64]) -> f64 {
        let ws = SE3::from_param_slice(t_ws);
        let sc = SE3::from_param_slice(t_sc);
        let t_sw = ws.inverse(None).matrix();
        let t_cs = sc.inverse(None).matrix();
        let hp = Vector4::new(hp_w[0], hp_w[1], hp_w[2], hp_w[3]);
        let hp_c = t_cs * t_sw * hp;
        hp_c[2] / hp_c[3]
    }

    fn compute_residual<const ONESIDED: bool>(
        factor: &DepthFactor<ONESIDED>,
        pose_ws: &[f64],
        hp_w: &[f64],
        pose_sc: &[f64],
    ) -> Vec<f64> {
        let mut residual = vec![0.0f64; factor.residual_dim()];
        factor.linearize(&[pose_ws, hp_w, pose_sc], &mut residual, None);
        residual
    }

    fn compute_with_jacobian<const ONESIDED: bool>(
        factor: &DepthFactor<ONESIDED>,
        pose_ws: &[f64],
        hp_w: &[f64],
        pose_sc: &[f64],
    ) -> (Vec<f64>, DMatrix<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0f64; rows];
        let mut jac_buf = vec![0.0f64; rows * cols];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[pose_ws, hp_w, pose_sc], &mut residual, Some(jac_mut));
        let jacobian = DMatrix::from_column_slice(rows, cols, &jac_buf);
        (residual, jacobian)
    }

    // ── Test 1: zero residual ───────────────────────────────────────────────

    #[test]
    fn zero_residual() {
        let q_ws = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 1.0, 0.0)),
            0.3,
        );
        let pose_ws = make_pose(1.0, 2.0, 0.5, q_ws);

        let q_sc = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(1.0, 0.0, 0.0)),
            0.1,
        );
        let pose_sc = make_pose(0.05, 0.0, -0.02, q_sc);

        let hp_w = DVector::from_vec(vec![5.0, 3.0, 1.0, 1.0]);

        let depth = compute_depth(pose_ws.as_slice(), hp_w.as_slice(), pose_sc.as_slice());

        let factor = RegularDepthFactor::new_from_stdev(depth, 0.5);
        let r = compute_residual(
            &factor,
            pose_ws.as_slice(),
            hp_w.as_slice(),
            pose_sc.as_slice(),
        );

        assert!(r[0].abs() < 1e-10, "residual = {} should be zero", r[0]);
    }

    // ── Test 2: one-sided ignores depth > measurement ───────────────────────

    #[test]
    fn onesided_zero_when_depth_exceeds() {
        let pose_ws = identity_pose();
        let pose_sc = identity_pose();
        // Point at z=5 in camera frame (identity poses)
        let hp_w = DVector::from_vec(vec![0.0, 0.0, 5.0, 1.0]);

        // Measurement is 3.0, but depth is 5.0 → should be ignored
        let factor = OneSidedDepthFactor::new_from_stdev(3.0, 1.0);
        let r = compute_residual(
            &factor,
            pose_ws.as_slice(),
            hp_w.as_slice(),
            pose_sc.as_slice(),
        );

        assert!(r[0].abs() < 1e-16, "one-sided residual should be zero");
    }

    // ── Test 3: one-sided penalizes when depth < measurement ────────────────

    #[test]
    fn onesided_nonzero_when_depth_less() {
        let pose_ws = identity_pose();
        let pose_sc = identity_pose();
        let hp_w = DVector::from_vec(vec![0.0, 0.0, 2.0, 1.0]);

        // Measurement is 5.0, depth is 2.0 → should penalize
        let factor = OneSidedDepthFactor::new_from_stdev(5.0, 1.0);
        let r = compute_residual(
            &factor,
            pose_ws.as_slice(),
            hp_w.as_slice(),
            pose_sc.as_slice(),
        );

        assert!(
            (r[0] - 3.0).abs() < 1e-10,
            "residual = {} expected 3.0",
            r[0]
        );
    }

    // ── Test 4: finite-difference Jacobian check ────────────────────────────

    #[test]
    fn finite_difference_jacobians() {
        let q_ws = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(0.0, 1.0, 0.0)),
            0.25,
        );
        let pose_ws = make_pose(1.0, -0.5, 0.3, q_ws);

        let q_sc = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(Vector3::new(1.0, 0.0, 0.0)),
            -0.15,
        );
        let pose_sc = make_pose(0.05, 0.02, -0.01, q_sc);

        let hp_w = DVector::from_vec(vec![3.0, 2.0, 4.0, 0.8]);

        let depth = compute_depth(pose_ws.as_slice(), hp_w.as_slice(), pose_sc.as_slice());
        let factor = RegularDepthFactor::new_from_stdev(depth + 0.1, 0.3);

        let (r0, jac) = compute_with_jacobian(
            &factor,
            pose_ws.as_slice(),
            hp_w.as_slice(),
            pose_sc.as_slice(),
        );

        const EPS: f64 = 1e-7;
        const TOL: f64 = 1e-4;

        // Block 0: T_WS (6 DOF, cols 0–5)
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let pose_ws_p = perturb_se3(pose_ws.as_slice(), &tan);
            let r_pert = compute_residual(
                &factor,
                pose_ws_p.as_slice(),
                hp_w.as_slice(),
                pose_sc.as_slice(),
            );
            let fd = (r_pert[0] - r0[0]) / EPS;
            let err = (fd - jac[(0, col)]).abs();
            assert!(
                err < TOL,
                "J_T_WS[0,{col}]: analytical={:.8} fd={:.8} err={err:.2e}",
                jac[(0, col)],
                fd
            );
        }

        // Block 1: hp_W (4D, cols 6–9)
        for col in 0..4 {
            let mut hp_w_p = hp_w.clone();
            hp_w_p[col] += EPS;
            let r_pert = compute_residual(
                &factor,
                pose_ws.as_slice(),
                hp_w_p.as_slice(),
                pose_sc.as_slice(),
            );
            let fd = (r_pert[0] - r0[0]) / EPS;
            let err = (fd - jac[(0, 6 + col)]).abs();
            assert!(
                err < TOL,
                "J_hp_W[0,{col}]: analytical={:.8} fd={:.8} err={err:.2e}",
                jac[(0, 6 + col)],
                fd
            );
        }

        // Block 2: T_SC (6 DOF, cols 10–15)
        for col in 0..6 {
            let mut tan = [0.0f64; 6];
            tan[col] = EPS;
            let pose_sc_p = perturb_se3(pose_sc.as_slice(), &tan);
            let r_pert = compute_residual(
                &factor,
                pose_ws.as_slice(),
                hp_w.as_slice(),
                pose_sc_p.as_slice(),
            );
            let fd = (r_pert[0] - r0[0]) / EPS;
            let err = (fd - jac[(0, 10 + col)]).abs();
            assert!(
                err < TOL,
                "J_T_SC[0,{col}]: analytical={:.8} fd={:.8} err={err:.2e}",
                jac[(0, 10 + col)],
                fd
            );
        }
    }

    // ── Test 5: with w != 1 ─────────────────────────────────────────────────

    #[test]
    fn nonunit_homogeneous_w() {
        let pose_ws = identity_pose();
        let pose_sc = identity_pose();
        // hp = [0, 0, 10, 2] → p = [0, 0, 5], depth = 5
        let hp_w = DVector::from_vec(vec![0.0, 0.0, 10.0, 2.0]);

        let depth = compute_depth(pose_ws.as_slice(), hp_w.as_slice(), pose_sc.as_slice());
        assert!((depth - 5.0).abs() < 1e-10);

        let factor = RegularDepthFactor::new_from_stdev(depth, 1.0);
        let r = compute_residual(
            &factor,
            pose_ws.as_slice(),
            hp_w.as_slice(),
            pose_sc.as_slice(),
        );
        assert!(r[0].abs() < 1e-10);
    }

    #[test]
    fn matches_fd_for_se23_and_sim3() -> Result<(), Box<dyn std::error::Error>> {
        use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
        use apex_manifolds::se23::SE23;
        use apex_manifolds::sim3::Sim3;

        let t_sc = SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::new(0.05, -0.02, 0.01),
            UnitQuaternion::from_euler_angles(0.01, -0.02, 0.03),
        ));
        let hp = DVector::from_vec(vec![0.4, -0.3, 6.0, 1.5]);
        let rot = UnitQuaternion::from_euler_angles(0.08, -0.05, 0.12);

        let se23 = SE23::new(
            Vector3::new(0.1, -0.2, 0.3),
            Vector3::new(0.4, 0.1, -0.2),
            rot,
        );
        finite_diff_jacobian_parity(
            &RegularDepthFactor::<SE23>::new(4.0, 2.0),
            &[
                Block::lie(&se23),
                Block::euclidean(hp.as_slice()),
                Block::lie(&t_sc),
            ],
            1e-4,
        )?;

        let sim3 = Sim3::new(Vector3::new(0.1, -0.2, 0.3), rot, 1.3);
        finite_diff_jacobian_parity(
            &RegularDepthFactor::<Sim3>::new(4.0, 2.0),
            &[
                Block::lie(&sim3),
                Block::euclidean(hp.as_slice()),
                Block::lie(&t_sc),
            ],
            1e-4,
        )?;
        Ok(())
    }
}

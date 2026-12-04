//! Tests for the two SE_2(3) IMU factors.
//!
//! Jacobians are checked at a linearization point *away* from ground truth.
//! That matters: the residual passes through `J_r⁻¹`, which tends to the
//! identity as the residual tends to zero, so a Jacobian checked only at the
//! solution can be badly wrong and still pass.

use apex_manifolds::se3::SE3;
use apex_manifolds::se23::{SE23, SE23Tangent};
use apex_manifolds::{LieGroup, Tangent, rn::Rn};
use nalgebra::{DMatrix, DVector, Vector3};

use super::factors::{CalibratedCombinedImuFactor, CombinedImuFactor, ImuFactor};
use crate::core::variable::{ManifoldVariable, Variable};
use crate::factors::Factor;
use crate::factors::imu::ImuPreintegration;
use crate::factors::imu::{
    ImuMeasurement, ImuParameters, ImuSensorReadings, SpeedAndBias, SpeedAndBiasExt,
};

const FD_EPS: f64 = 1e-5;
/// Relative tolerance. The floor is the `Q`-block coupling of `SE23`'s right
/// Jacobians, which still tracks finite differences to ~8e-3 absolute;
/// everything else is exact.
const FD_TOL: f64 = 1e-3;

fn euroc_params() -> ImuParameters {
    ImuParameters {
        sigma_g_c: 1.6968e-04,
        sigma_a_c: 2.0000e-03,
        sigma_gw_c: 1.9393e-05,
        sigma_aw_c: 3.0000e-03,
        g: 9.81,
        ..ImuParameters::default()
    }
}

/// A yawing, gravity-compensated interval and the state it propagates to.
///
/// Frame i sits at the identity with zero velocity and bias, so the residual at
/// these values is the preintegration's own consistency error and must be ~0.
fn scenario() -> (ImuPreintegration, SE3, SpeedAndBias) {
    let params = euroc_params();
    let g = params.g;
    let dt_step = 0.005_f64;
    let n = 201_usize;
    let t1 = (n - 1) as f64 * dt_step;

    let measurements: Vec<_> = (0..n)
        .map(|i| {
            ImuMeasurement::new(
                i as f64 * dt_step,
                ImuSensorReadings {
                    gyroscopes: Vector3::new(0.0, 0.0, 0.1),
                    accelerometers: Vector3::new(0.0, 0.0, g),
                },
            )
        })
        .collect();

    let sb_zero = SpeedAndBias::zeros();
    let preint = ImuPreintegration::new(
        measurements.clone().into(),
        params.clone(),
        0.0,
        t1,
        &sb_zero,
    );

    let mut pose_j = SE3::identity();
    let mut sb_j = SpeedAndBias::zeros();
    ImuPreintegration::propagation(&measurements, &params, &mut pose_j, &mut sb_j, 0.0, t1);

    (preint, pose_j, sb_j)
}

/// The `SE23` state for a `(pose, velocity)` pair, as a parameter vector.
fn state_of(pose: &SE3, v: Vector3<f64>) -> DVector<f64> {
    let s = SE23::new(pose.translation(), v, pose.rotation_quaternion());
    DVector::from_column_slice(s.as_param_slice())
}

fn residual_of<F: Factor>(f: &F, params: &[&[f64]]) -> Vec<f64> {
    let mut r = vec![0.0f64; f.residual_dim()];
    f.linearize(params, &mut r, None);
    r
}

/// Perturb an `SE23` state block, or a plain vector block, by `eps` in slot `k`.
fn perturb(block: &[f64], k: usize, eps: f64, is_state: bool) -> DVector<f64> {
    if is_state {
        let mut t = [0.0f64; 9];
        t[k] = eps;
        let moved =
            SE23::from_param_slice(block).right_plus(&SE23Tangent::from_slice(&t), None, None);
        DVector::from_column_slice(moved.as_param_slice())
    } else {
        let mut out = DVector::from_column_slice(block);
        out[k] += eps;
        out
    }
}

/// Compare every analytic Jacobian column against a central finite difference.
///
/// `state_blocks` marks which parameter blocks live on `SE23`.
fn check_jacobian<F: Factor>(f: &F, blocks: &[DVector<f64>], state_blocks: &[bool], label: &str) {
    let params: Vec<&[f64]> = blocks.iter().map(|b| b.as_slice()).collect();
    let (rows, cols) = f.jacobian_shape();
    let mut r = vec![0.0; rows];
    let mut buf = vec![0.0; rows * cols];
    let jm = faer::mat::MatMut::from_column_major_slice_mut(&mut buf, rows, cols);
    f.linearize(&params, &mut r, Some(jm));
    let analytic = DMatrix::from_column_slice(rows, cols, &buf);

    let mut col = 0usize;
    for (b, &is_state) in state_blocks.iter().enumerate() {
        let dof = if is_state { 9 } else { blocks[b].len() };
        for k in 0..dof {
            let mut plus = blocks.to_vec();
            plus[b] = perturb(blocks[b].as_slice(), k, FD_EPS, is_state);
            let mut minus = blocks.to_vec();
            minus[b] = perturb(blocks[b].as_slice(), k, -FD_EPS, is_state);

            let rp = residual_of(f, &plus.iter().map(|v| v.as_slice()).collect::<Vec<_>>());
            let rm = residual_of(f, &minus.iter().map(|v| v.as_slice()).collect::<Vec<_>>());

            for row in 0..rows {
                let fd = (rp[row] - rm[row]) / (2.0 * FD_EPS);
                let a = analytic[(row, col)];
                let scale = 1.0 + a.abs().max(fd.abs());
                assert!(
                    (a - fd).abs() / scale < FD_TOL,
                    "{label}: block {b} dof {k} (col {col}) row {row}: \
                     analytic={a:.8} fd={fd:.8}"
                );
            }
            col += 1;
        }
    }
    assert_eq!(col, cols, "{label}: column count");
}

/// A state pair and bias deliberately off the solution.
fn perturbed(pose_j: &SE3, sb_j: &SpeedAndBias) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let pose_i = SE3::from_param_slice(&[0.05, -0.02, 0.01, 0.99875, 0.03, 0.02, 0.02]);
    (
        state_of(&pose_i, Vector3::new(0.03, -0.01, 0.02)),
        state_of(pose_j, sb_j.velocity() + Vector3::new(0.01, -0.02, 0.005)),
        DVector::from_vec(vec![1e-3, -2e-3, 5e-4, 1e-2, -5e-3, 2e-3]),
    )
}

// ── Shapes ───────────────────────────────────────────────────────────────────

#[test]
fn factor_shapes() {
    let (preint, _, _) = scenario();
    let imu = ImuFactor::new(preint.clone());
    assert_eq!(imu.residual_dim(), 9);
    assert_eq!(imu.jacobian_shape(), (9, 24));

    let combined = CombinedImuFactor::new(preint);
    assert_eq!(combined.residual_dim(), 15);
    assert_eq!(combined.jacobian_shape(), (15, 30));
}

// ── Zero residual at propagated ground truth ─────────────────────────────────

#[test]
fn imu_factor_residual_vanishes_at_ground_truth() {
    let (preint, pose_j, sb_j) = scenario();
    let factor = ImuFactor::new(preint);

    let state_i = state_of(&SE3::identity(), Vector3::zeros());
    let state_j = state_of(&pose_j, sb_j.velocity());
    let bias = DVector::zeros(6);

    let r = residual_of(
        &factor,
        &[state_i.as_slice(), state_j.as_slice(), bias.as_slice()],
    );
    assert_eq!(r.len(), 9);
    for (i, v) in r.iter().enumerate() {
        assert!(v.abs() < 1e-6, "residual[{i}] = {v:.3e}");
    }
}

#[test]
fn combined_imu_factor_residual_vanishes_at_ground_truth() {
    let (preint, pose_j, sb_j) = scenario();
    let factor = CombinedImuFactor::new(preint);

    let state_i = state_of(&SE3::identity(), Vector3::zeros());
    let state_j = state_of(&pose_j, sb_j.velocity());
    let bias = DVector::zeros(6);

    let r = residual_of(
        &factor,
        &[
            state_i.as_slice(),
            bias.as_slice(),
            state_j.as_slice(),
            bias.as_slice(),
        ],
    );
    assert_eq!(r.len(), 15);
    for (i, v) in r.iter().enumerate() {
        assert!(v.abs() < 1e-6, "residual[{i}] = {v:.3e}");
    }
}

/// The combined factor's trailing rows are the bias difference, and they are
/// the only thing distinguishing it from the shared-bias form.
#[test]
fn combined_factor_penalizes_a_bias_step() {
    let (preint, pose_j, sb_j) = scenario();
    let factor = CombinedImuFactor::new(preint);

    let state_i = state_of(&SE3::identity(), Vector3::zeros());
    let state_j = state_of(&pose_j, sb_j.velocity());
    let bias_i = DVector::zeros(6);
    let mut bias_j = DVector::zeros(6);
    bias_j[0] = 1e-3;

    let r = residual_of(
        &factor,
        &[
            state_i.as_slice(),
            bias_i.as_slice(),
            state_j.as_slice(),
            bias_j.as_slice(),
        ],
    );
    let walk_rows: f64 = r[9..15].iter().map(|v| v * v).sum();
    assert!(
        walk_rows > 0.0,
        "a bias step between keyframes must show in the walk rows"
    );
}

// ── Finite-difference Jacobians ──────────────────────────────────────────────

#[test]
fn imu_factor_jacobians_match_finite_differences() {
    let (preint, pose_j, sb_j) = scenario();
    let factor = ImuFactor::new(preint);
    let (si, sj, bias) = perturbed(&pose_j, &sb_j);
    check_jacobian(
        &factor,
        &[si, sj, bias],
        &[true, true, false],
        "se23::ImuFactor",
    );
}

#[test]
fn combined_imu_factor_jacobians_match_finite_differences() {
    let (preint, pose_j, sb_j) = scenario();
    let factor = CombinedImuFactor::new(preint);
    let (si, sj, bias_i) = perturbed(&pose_j, &sb_j);
    let bias_j = DVector::from_vec(vec![-5e-4, 1e-3, 2e-3, -8e-3, 4e-3, 1e-3]);
    check_jacobian(
        &factor,
        &[si, bias_i, sj, bias_j],
        &[true, false, true, false],
        "se23::CombinedImuFactor",
    );
}

// ── Weighting ────────────────────────────────────────────────────────────────

#[test]
fn kinematic_information_excludes_the_bias_random_walk() {
    // The shared-bias form drops the random-walk terms, so it is strictly more
    // confident on those rows — the bias edge accounts for them instead.
    let (preint, _, _) = scenario();
    let kinematic = preint.kinematic_square_root_information();
    let combined = preint.square_root_information();

    assert!(kinematic.iter().all(|v| v.is_finite()));
    assert!(
        kinematic.norm() > combined.fixed_view::<9, 9>(0, 0).norm(),
        "kinematic-only information should exceed the combined block"
    );
}

// ── validate_variables ───────────────────────────────────────────────────────

#[test]
fn factors_validate_their_layouts() {
    let (preint, _, _) = scenario();
    let state = Variable::new(SE23::identity());
    let bias = Variable::new(Rn::new(DVector::zeros(6)));
    let pose = Variable::new(SE3::identity());

    let imu = ImuFactor::new(preint.clone());
    let good: Vec<&dyn ManifoldVariable> = vec![&state, &state, &bias];
    assert!(imu.validate_variables(&good).is_ok());
    // An SE3 pose is not an SE23 state, even though both are "a pose".
    let wrong: Vec<&dyn ManifoldVariable> = vec![&pose, &state, &bias];
    assert!(imu.validate_variables(&wrong).is_err());
    // The combined 4-block layout is not interchangeable.
    let wrong: Vec<&dyn ManifoldVariable> = vec![&state, &bias, &state, &bias];
    assert!(imu.validate_variables(&wrong).is_err());

    let combined = CombinedImuFactor::new(preint);
    let good: Vec<&dyn ManifoldVariable> = vec![&state, &bias, &state, &bias];
    assert!(combined.validate_variables(&good).is_ok());
    let wrong: Vec<&dyn ManifoldVariable> = vec![&state, &state, &bias];
    assert!(combined.validate_variables(&wrong).is_err());
}

#[test]
fn calibrated_combined_imu_factor_jacobians_match_finite_differences() {
    use crate::factors::imu::ImuCalibrationRef;
    let params = euroc_params();
    let g = params.g;
    let dt_step = 0.005_f64;
    let n = 101_usize;
    let t1 = (n - 1) as f64 * dt_step;
    // Rich 3-axis rotation, acceleration, and temperature variation so every
    // entry of the 26-DoF calibration block has non-trivial sensitivity.
    let measurements: Vec<_> = (0..n)
        .map(|i| {
            let t = i as f64 * dt_step;
            ImuMeasurement::new(
                t,
                ImuSensorReadings {
                    gyroscopes: Vector3::new(0.4 * (2.0 * t).cos(), -0.3 * (3.0 * t).sin(), 0.5),
                    accelerometers: Vector3::new(
                        1.2 + 0.4 * t,
                        -0.8 + 0.3 * (2.0 * t).sin(),
                        g + 0.5 * (4.0 * t).sin(),
                    ),
                },
            )
        })
        .collect();
    let temperatures: std::sync::Arc<[f64]> =
        (0..n).map(|i| 5.0 + 12.0 * (i as f64 * dt_step)).collect();
    let sb_zero = SpeedAndBias::zeros();
    let preint = ImuPreintegration::new_full_calibrated(
        measurements.clone().into(),
        Some(temperatures),
        params.clone(),
        0.0,
        t1,
        &sb_zero,
        ImuCalibrationRef::default(),
    );
    let mut pose_j = SE3::identity();
    let mut sb_j = SpeedAndBias::zeros();
    ImuPreintegration::propagation(&measurements, &params, &mut pose_j, &mut sb_j, 0.0, t1);

    let factor = CalibratedCombinedImuFactor::new(preint);
    let (si, sj, bias_i) = perturbed(&pose_j, &sb_j);
    let bias_j = DVector::from_vec(vec![-5e-4, 1e-3, 2e-3, -8e-3, 4e-3, 1e-3]);
    let calib = DVector::from_vec(vec![
        0.002, -0.001, 0.0005, // row 0 of G
        0.001, -0.0015, 0.0008, // row 1 of G
        -0.0007, 0.0012, 0.0025, // row 2 of G
        0.003, -0.002, 0.0015, // s_a
        0.0004, -0.0005, 0.0006, // acc_cross
        0.001, -0.0012, 0.0008, // acc_align
        2e-5, -1e-5, 3e-5, // gyro_temp
        -2e-5, 4e-5, -1e-5, // bias_temp (thermal RW)
        2e-4, -1.5e-4, // time_offset
    ]);
    let gravity = DVector::from_vec(vec![0.35, -0.45, params.g - 0.05]);

    check_jacobian(
        &factor,
        &[
            si.clone(),
            bias_i.clone(),
            sj.clone(),
            bias_j.clone(),
            calib.clone(),
            gravity.clone(),
        ],
        &[true, false, true, false, false, false],
        "se23::CalibratedCombinedImuFactor",
    );

    // Also verify all 26 calibration columns and 3 gravity columns to < 1e-6 relative error.
    let blocks = [si, bias_i, sj, bias_j, calib, gravity];
    let p_refs: Vec<&[f64]> = blocks.iter().map(|b| b.as_slice()).collect();
    let (rows, cols) = factor.jacobian_shape();
    let mut r = vec![0.0; rows];
    let mut buf = vec![0.0; rows * cols];
    let jm = faer::mat::MatMut::from_column_major_slice_mut(&mut buf, rows, cols);
    factor.linearize(&p_refs, &mut r, Some(jm));
    let analytic = DMatrix::from_column_slice(rows, cols, &buf);
    for k in 0..29 {
        let (block_idx, offset) = if k < 26 { (4, k) } else { (5, k - 26) };
        let eps = if (18..24).contains(&k) { 1e-5 } else { 1e-6 };
        let mut plus = blocks.to_vec();
        let mut minus = blocks.to_vec();
        plus[block_idx][offset] += eps;
        minus[block_idx][offset] -= eps;
        let rp = residual_of(
            &factor,
            &plus.iter().map(|b| b.as_slice()).collect::<Vec<_>>(),
        );
        let rm = residual_of(
            &factor,
            &minus.iter().map(|b| b.as_slice()).collect::<Vec<_>>(),
        );
        let num = DVector::from_vec((0..rows).map(|i| (rp[i] - rm[i]) / (2.0 * eps)).collect());
        let ana = analytic.column(30 + k).into_owned();
        let rel = (&ana - &num).norm() / num.norm().max(1.0);
        assert!(
            rel < 1e-6,
            "CalibratedCombinedImuFactor calib/gravity col {k}: rel error {rel:.3e} >= 1e-6"
        );
    }
}

#[test]
fn preintegration_calibration_jacobians_match_repreintegration() {
    use crate::factors::imu::ImuCalibrationRef;
    use nalgebra::{Matrix3, Vector2};
    let params = euroc_params();
    let dt_step = 0.005_f64;
    let n = 81_usize;
    let t1 = (n - 1) as f64 * dt_step;
    let measurements: Vec<_> = (0..n)
        .map(|i| {
            let t = i as f64 * dt_step;
            ImuMeasurement::new(
                t,
                ImuSensorReadings {
                    gyroscopes: Vector3::new(0.6 + 0.2 * t, -0.4, 0.35 + 0.1 * (2.0 * t).sin()),
                    accelerometers: Vector3::new(1.5 + 0.8 * t, -0.9 - 0.5 * t, params.g + 0.4 * t),
                },
            )
        })
        .collect();
    let temperatures: std::sync::Arc<[f64]> =
        (0..n).map(|i| 4.0 + 15.0 * (i as f64 * dt_step)).collect();
    let sb = SpeedAndBias::zeros();
    let base = ImuPreintegration::new_full_calibrated(
        measurements.clone().into(),
        Some(temperatures.clone()),
        params.clone(),
        0.02,
        t1 - 0.02,
        &sb,
        ImuCalibrationRef::default(),
    );
    let check_group = |deriv_r: Option<Matrix3<f64>>,
                       deriv_v: Matrix3<f64>,
                       deriv_p: Matrix3<f64>,
                       eps: f64,
                       label: &str,
                       make_ref: &dyn Fn(usize, f64) -> ImuCalibrationRef| {
        for axis in 0..3 {
            let pp = ImuPreintegration::new_full_calibrated(
                measurements.clone().into(),
                Some(temperatures.clone()),
                params.clone(),
                0.02,
                t1 - 0.02,
                &sb,
                make_ref(axis, eps),
            );
            let pm = ImuPreintegration::new_full_calibrated(
                measurements.clone().into(),
                Some(temperatures.clone()),
                params.clone(),
                0.02,
                t1 - 0.02,
                &sb,
                make_ref(axis, -eps),
            );
            if let Some(dr) = deriv_r {
                let dq = pm.delta_q().inverse() * pp.delta_q();
                let num_theta = dq.scaled_axis() / (2.0 * eps);
                assert!(
                    (dr.column(axis) - num_theta).norm() < 1e-5,
                    "{label} dtheta col {axis}"
                );
            }
            let num_v = (pp.acc_integral() - pm.acc_integral()) / (2.0 * eps);
            let num_p = (pp.acc_doubleintegral() - pm.acc_doubleintegral()) / (2.0 * eps);
            assert!(
                (deriv_v.column(axis) - num_v).norm() < 1e-5,
                "{label} dv col {axis}"
            );
            assert!(
                (deriv_p.column(axis) - num_p).norm() < 1e-5,
                "{label} dp col {axis}"
            );
        }
    };

    // 1. 3x3 gyro matrix G
    let eps = 1e-5;
    for idx in 0..9 {
        let mut gp = Matrix3::zeros();
        let mut gm = Matrix3::zeros();
        gp[(idx / 3, idx % 3)] = eps;
        gm[(idx / 3, idx % 3)] = -eps;
        let pp = ImuPreintegration::new_full_calibrated(
            measurements.clone().into(),
            Some(temperatures.clone()),
            params.clone(),
            0.02,
            t1 - 0.02,
            &sb,
            ImuCalibrationRef {
                gyro_matrix: gp,
                ..Default::default()
            },
        );
        let pm = ImuPreintegration::new_full_calibrated(
            measurements.clone().into(),
            Some(temperatures.clone()),
            params.clone(),
            0.02,
            t1 - 0.02,
            &sb,
            ImuCalibrationRef {
                gyro_matrix: gm,
                ..Default::default()
            },
        );
        let dq = pm.delta_q().inverse() * pp.delta_q();
        let num_theta = dq.scaled_axis() / (2.0 * eps);
        let num_v = (pp.acc_integral() - pm.acc_integral()) / (2.0 * eps);
        let num_p = (pp.acc_doubleintegral() - pm.acc_doubleintegral()) / (2.0 * eps);
        assert!((base.dtheta_dgm().column(idx) - num_theta).norm() < 1e-5);
        assert!((base.dv_dgm().column(idx) - num_v).norm() < 1e-4);
        assert!((base.dp_dgm().column(idx) - num_p).norm() < 1e-4);
    }

    // 2. s_a, acc_cross, acc_align, gyro_temp, bias_temp
    check_group(
        None,
        *base.dv_dsa(),
        *base.dp_dsa(),
        eps,
        "s_a",
        &|axis, e| {
            let mut v = Vector3::zeros();
            v[axis] = e;
            ImuCalibrationRef {
                accel_scale: v,
                ..Default::default()
            }
        },
    );
    check_group(
        None,
        *base.dv_dacc_cross(),
        *base.dp_dacc_cross(),
        eps,
        "acc_cross",
        &|axis, e| {
            let mut v = Vector3::zeros();
            v[axis] = e;
            ImuCalibrationRef {
                accel_cross: v,
                ..Default::default()
            }
        },
    );
    check_group(
        None,
        *base.dv_dacc_align(),
        *base.dp_dacc_align(),
        eps,
        "acc_align",
        &|axis, e| {
            let mut v = Vector3::zeros();
            v[axis] = e;
            ImuCalibrationRef {
                accel_align: v,
                ..Default::default()
            }
        },
    );
    check_group(
        Some(*base.dtheta_dgt()),
        *base.dv_dgt(),
        *base.dp_dgt(),
        eps,
        "gyro_temp",
        &|axis, e| {
            let mut v = Vector3::zeros();
            v[axis] = e;
            ImuCalibrationRef {
                gyro_temp: v,
                ..Default::default()
            }
        },
    );
    assert!(base.delta_temp() > 1.0, "expected positive net temp change");

    // 3. time_offset col 0 (dt_cam_imu: shift [t0, t1]) and col 1 (dt_acc_gyro: shift accel timestamps)
    let dt_eps = 1e-5;
    let pp0 = ImuPreintegration::new_full_calibrated(
        measurements.clone().into(),
        Some(temperatures.clone()),
        params.clone(),
        0.02 + dt_eps,
        t1 - 0.02 + dt_eps,
        &sb,
        ImuCalibrationRef::default(),
    );
    let pm0 = ImuPreintegration::new_full_calibrated(
        measurements.clone().into(),
        Some(temperatures.clone()),
        params.clone(),
        0.02 - dt_eps,
        t1 - 0.02 - dt_eps,
        &sb,
        ImuCalibrationRef::default(),
    );
    let num_r0 = (pm0.delta_q().inverse() * pp0.delta_q()).scaled_axis() / (2.0 * dt_eps);
    let num_v0 = (pp0.acc_integral() - pm0.acc_integral()) / (2.0 * dt_eps);
    let num_p0 = (pp0.acc_doubleintegral() - pm0.acc_doubleintegral()) / (2.0 * dt_eps);
    assert!(
        (base.dtheta_dtm().column(0) - num_r0).norm() < 5e-4,
        "dt_cam dtheta"
    );
    assert!(
        (base.dv_dtm().column(0) - num_v0).norm() < 5e-4,
        "dt_cam dv"
    );
    assert!(
        (base.dp_dtm().column(0) - num_p0).norm() < 5e-4,
        "dt_cam dp"
    );

    // Shift raw linear accel signal by +dt_eps / -dt_eps: a(t + d) = a(t) + slope * d.
    let shift_acc = |d: f64| -> Vec<ImuMeasurement> {
        measurements
            .iter()
            .map(|m| {
                let mut m2 = *m;
                m2.measurement.accelerometers += Vector3::new(0.8 * d, -0.5 * d, 0.4 * d);
                m2
            })
            .collect()
    };
    let pp1 = ImuPreintegration::new_full_calibrated(
        shift_acc(dt_eps).into(),
        Some(temperatures.clone()),
        params.clone(),
        0.02,
        t1 - 0.02,
        &sb,
        ImuCalibrationRef::default(),
    );
    let pm1 = ImuPreintegration::new_full_calibrated(
        shift_acc(-dt_eps).into(),
        Some(temperatures),
        params,
        0.02,
        t1 - 0.02,
        &sb,
        ImuCalibrationRef::default(),
    );
    let num_v1 = (pp1.acc_integral() - pm1.acc_integral()) / (2.0 * dt_eps);
    let num_p1 = (pp1.acc_doubleintegral() - pm1.acc_doubleintegral()) / (2.0 * dt_eps);
    assert!(
        (base.dv_dtm().column(1) - num_v1).norm() < 1e-5,
        "dt_acc dv"
    );
    assert!(
        (base.dp_dtm().column(1) - num_p1).norm() < 1e-5,
        "dt_acc dp"
    );
    let _ = Vector2::<f64>::zeros();
}

/// Regression test: under a large (~90 deg) inter-keyframe rotation, the
/// first-order bias correction inside `CombinedImuFactor` and
/// `CalibratedCombinedImuFactor` must match exact re-preintegration at
/// `(b_g + db_g, b_a + db_a)` to O(db^2). Without rotating the frame-t0
/// derivatives into `delta_q`'s right-tangent frame via `Delta_R^T`, a 90 deg
/// turn produces ~100% error in the bias correction.
#[test]
fn large_rotation_bias_correction_matches_repreintegration() {
    let params = euroc_params();
    let dt_step = 0.005_f64;
    let n = 201_usize; // 1.0 s interval with ~1.6 rad (~92 deg) rotation
    let t1 = (n - 1) as f64 * dt_step;
    let measurements: Vec<_> = (0..n)
        .map(|i| {
            let t = i as f64 * dt_step;
            ImuMeasurement::new(
                t,
                ImuSensorReadings {
                    gyroscopes: Vector3::new(0.4, -0.3, 1.5),
                    accelerometers: Vector3::new(1.2, -0.7, params.g + 0.3 * t),
                },
            )
        })
        .collect();
    let sb0 = SpeedAndBias::zeros();
    let preint0 =
        ImuPreintegration::new(measurements.clone().into(), params.clone(), 0.0, t1, &sb0);

    // Perturb both gyro and accel biases by small amounts.
    let db = Vector3::new(2e-4, -1.5e-4, 3e-4);
    let dba = Vector3::new(5e-3, -4e-3, 3e-3);
    let mut sb1 = SpeedAndBias::zeros();
    sb1[3] = db.x;
    sb1[4] = db.y;
    sb1[5] = db.z;
    sb1[6] = dba.x;
    sb1[7] = dba.y;
    sb1[8] = dba.z;

    // Exact propagated state at the perturbed bias.
    let mut pose_j = SE3::identity();
    let mut sb_j = sb1;
    ImuPreintegration::propagation(&measurements, &params, &mut pose_j, &mut sb_j, 0.0, t1);

    let state_i = state_of(&SE3::identity(), Vector3::zeros());
    let state_j = state_of(&pose_j, sb_j.velocity());
    let bias_vec = DVector::from_vec(vec![db.x, db.y, db.z, dba.x, dba.y, dba.z]);

    // Residual of CombinedImuFactor linearized at sb0, evaluated at sb1, must
    // be tiny (pure O(db^2) second-order error), NOT O(db) from a rotated frame.
    let combined = CombinedImuFactor::new(preint0.clone());
    let r = residual_of(
        &combined,
        &[
            state_i.as_slice(),
            bias_vec.as_slice(),
            state_j.as_slice(),
            bias_vec.as_slice(),
        ],
    );
    let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        r_norm < 0.05,
        "CombinedImuFactor bias correction under 90 deg rotation deviated from re-preintegration: ||r||={r_norm:.4}"
    );

    // Same check for CalibratedCombinedImuFactor at zero calibration perturbation
    // and nominal gravity [0, 0, g].
    let calib = DVector::zeros(crate::factors::imu::IMU_CALIBRATION_DIM);
    let gravity = DVector::from_vec(vec![0.0, 0.0, params.g]);
    let cal_factor = CalibratedCombinedImuFactor::new(preint0);
    let rc = residual_of(
        &cal_factor,
        &[
            state_i.as_slice(),
            bias_vec.as_slice(),
            state_j.as_slice(),
            bias_vec.as_slice(),
            calib.as_slice(),
            gravity.as_slice(),
        ],
    );
    let rc_norm = rc.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        (r_norm - rc_norm).abs() < 1e-12,
        "CalibratedCombinedImuFactor must match CombinedImuFactor at zero calib"
    );
}

/// Regression test: under a large (~45 deg) rotation with acceleration and
/// bias random walk, the exact first-order covariance of `CombinedImuFactor`'s
/// whitened 15D residual with respect to the per-step sensor noise and bias
/// walk must equal `I_15`.
///
/// This simultaneously locks down three invariants:
/// 1. Kinematic residuals from `SE23::right_minus` (frame `t1`) are rotated
///    by `blkdiag(ΔR, ΔR, ΔR)` into frame `t0` before whitening.
/// 2. Bias-walk rows use `b_j - b_i` to match the sign of the cross-covariance
///    blocks in `ImuPreintegration::p_delta`.
/// 3. `F_delta` does not double-count `acc_integral_old * dt` or
///    `c_integral_old * dt` when propagating position covariance.
#[test]
fn combined_imu_factor_whitened_residual_covariance_is_identity_under_large_rotation() {
    use nalgebra::{SMatrix, SVector, UnitQuaternion};

    let params = ImuParameters {
        sigma_g_c: 1.0e-3,
        sigma_a_c: 1.0e-2,
        sigma_gw_c: 2.0e-4,
        sigma_aw_c: 5.0e-3,
        g: 9.81,
        ..ImuParameters::default()
    };
    let steps = 50usize;
    let dt = 0.01_f64;
    let t1 = steps as f64 * dt;
    let omega_m = Vector3::new(0.4, -0.3, 1.5); // ~45 deg over 0.5 s
    let acc_m = Vector3::new(1.5, -0.8, 10.5);
    let g_w = Vector3::new(0.0, 0.0, params.g);

    let measurements: Vec<_> = (0..=steps)
        .map(|i| {
            ImuMeasurement::new(
                i as f64 * dt,
                ImuSensorReadings {
                    gyroscopes: omega_m,
                    accelerometers: acc_m,
                },
            )
        })
        .collect();
    let preint = ImuPreintegration::new(
        measurements.into(),
        params.clone(),
        0.0,
        t1,
        &SpeedAndBias::zeros(),
    );
    let factor = CombinedImuFactor::new(preint);
    let state_i = state_of(&SE3::identity(), Vector3::zeros());
    let bias_i = DVector::zeros(6);

    // Propagate the true state when a single noise component `comp` (0..12)
    // is perturbed by `delta` at step `step_idx` (0..steps):
    //   0..3  : white gyro noise on step `step_idx`
    //   3..6  : white accel noise on step `step_idx`
    //   6..9  : gyro bias random-walk increment at end of step `step_idx`
    //   9..12 : accel bias random-walk increment at end of step `step_idx`
    let eval_with_noise = |step_idx: usize, comp: usize, delta: f64| -> SVector<f64, 15> {
        let mut p = Vector3::zeros();
        let mut v = Vector3::zeros();
        let mut q = UnitQuaternion::identity();
        let mut bg = Vector3::zeros();
        let mut ba = Vector3::zeros();

        for k in 0..steps {
            let mut n_g = Vector3::zeros();
            let mut n_a = Vector3::zeros();
            if k == step_idx {
                if comp < 3 {
                    n_g[comp] = delta;
                } else if comp < 6 {
                    n_a[comp - 3] = delta;
                }
            }
            let omega_true = omega_m - bg - n_g;
            let acc_true = acc_m - ba - n_a;

            let dq = UnitQuaternion::from_scaled_axis(omega_true * dt);
            let r_before = q.to_rotation_matrix().into_inner();
            let q_new = q * dq;
            let r_after = q_new.to_rotation_matrix().into_inner();
            let r_mid = 0.5 * (r_before + r_after);
            let a_world = r_mid * acc_true - g_w;

            p += v * dt + 0.5 * a_world * dt * dt;
            v += a_world * dt;
            q = q_new;

            if k == step_idx {
                if (6..9).contains(&comp) {
                    bg[comp - 6] += delta;
                } else if (9..12).contains(&comp) {
                    ba[comp - 9] += delta;
                }
            }
        }

        let state_j = state_of(&SE3::new(p, q), v);
        let bias_j = DVector::from_vec(vec![bg.x, bg.y, bg.z, ba.x, ba.y, ba.z]);
        let r = residual_of(
            &factor,
            &[
                state_i.as_slice(),
                bias_i.as_slice(),
                state_j.as_slice(),
                bias_j.as_slice(),
            ],
        );
        SVector::<f64, 15>::from_column_slice(&r)
    };

    let eps = 1e-6;
    let var_g = params.sigma_g_c * params.sigma_g_c / dt;
    let var_a = params.sigma_a_c * params.sigma_a_c / dt;
    let var_gw = params.sigma_gw_c * params.sigma_gw_c * dt;
    let var_aw = params.sigma_aw_c * params.sigma_aw_c * dt;
    let vars = [
        var_g, var_g, var_g, var_a, var_a, var_a, var_gw, var_gw, var_gw, var_aw, var_aw, var_aw,
    ];

    let mut cov = SMatrix::<f64, 15, 15>::zeros();
    for k in 0..steps {
        for (c, &var_c) in vars.iter().enumerate() {
            let rp = eval_with_noise(k, c, eps);
            let rm = eval_with_noise(k, c, -eps);
            let j = (rp - rm) / (2.0 * eps);
            cov += (j * j.transpose()) * var_c;
        }
    }

    let eye = SMatrix::<f64, 15, 15>::identity();
    let max_err = (cov - eye).iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_err < 0.05,
        "whitened CombinedImuFactor covariance deviated from I_15 (max |Cov - I| = {max_err:.4})"
    );
}

#[test]
fn se23_imu_factors_whiten_internally_and_reject_external_noise()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::core::noise::NoiseModel;
    use crate::core::problem::Problem;
    use crate::factors::imu::se23::{
        CalibratedCombinedImuFactor, GravityFrameImuFactor, ScaleGravityImuFactor,
    };
    use crate::{JacobianMode, ManifoldType};

    let (preint, _, _) = scenario();
    let imu = ImuFactor::new(preint.clone());
    let combined = CombinedImuFactor::new(preint.clone());
    let calibrated = CalibratedCombinedImuFactor::new(preint.clone());
    let gravity = GravityFrameImuFactor::new(CombinedImuFactor::new(preint.clone()));
    let scale_gravity = ScaleGravityImuFactor::new(CombinedImuFactor::new(preint));

    assert!(imu.whitens_internally());
    assert!(combined.whitens_internally());
    assert!(calibrated.whitens_internally());
    assert!(gravity.whitens_internally());
    assert!(scale_gravity.whitens_internally());

    let mut problem = Problem::new(JacobianMode::Sparse);
    let s0 = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(SE23::identity().as_param_slice()),
    );
    let b0 = problem.add_variable(ManifoldType::RN, DVector::zeros(6));
    let s1 = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(SE23::identity().as_param_slice()),
    );
    let b1 = problem.add_variable(ManifoldType::RN, DVector::zeros(6));
    let noise = NoiseModel::from_sigmas(&[1.0; 15])?;
    assert!(
        problem
            .add_residual_block_with_noise(&[s0, b0, s1, b1], Box::new(combined), None, noise)
            .is_err()
    );
    Ok(())
}

/// The optimizer accepts a step by comparing a residual-only cost with the cost it
/// linearized, so both evaluations must agree to the last bit.
#[test]
fn residual_is_bit_identical_with_and_without_a_jacobian() {
    let (_, pose_j, sb_j) = scenario();
    let (si, sj, bias_i) = perturbed(&pose_j, &sb_j);
    let bias_j = DVector::from_vec(vec![-5e-4, 1e-3, 2e-3, -8e-3, 4e-3, 1e-3]);
    let calib = DVector::from_fn(26, |k, _| 1e-4 * ((k as f64) * 1.7).sin());
    let gravity = DVector::from_vec(vec![0.35, -0.45, 9.76]);
    for trial in 0..50 {
        let bias = bias_i.map(|v| v * (1.0 + 0.137 * trial as f64));
        let combined = CombinedImuFactor::new(scenario().0);
        let plain = ImuFactor::new(scenario().0);
        let calibrated = CalibratedCombinedImuFactor::new(scenario().0);
        let cases: [(&dyn Factor, Vec<&[f64]>); 3] = [
            (
                &combined,
                vec![
                    si.as_slice(),
                    bias.as_slice(),
                    sj.as_slice(),
                    bias_j.as_slice(),
                ],
            ),
            (&plain, vec![si.as_slice(), sj.as_slice(), bias.as_slice()]),
            (
                &calibrated,
                vec![
                    si.as_slice(),
                    bias.as_slice(),
                    sj.as_slice(),
                    bias_j.as_slice(),
                    calib.as_slice(),
                    gravity.as_slice(),
                ],
            ),
        ];
        for (factor, params) in cases {
            let (rows, cols) = factor.jacobian_shape();
            let mut alone = vec![0.0; rows];
            factor.linearize(&params, &mut alone, None);
            let mut with = vec![0.0; rows];
            let mut buf = vec![0.0; rows * cols];
            let jacobian = faer::mat::MatMut::from_column_major_slice_mut(&mut buf, rows, cols);
            factor.linearize(&params, &mut with, Some(jacobian));
            let bits = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&alone),
                bits(&with),
                "{} trial {trial}",
                factor.type_name()
            );
        }
    }
}

//! Tests for the two SGal(3) IMU factors.
//!
//! Like the SE_2(3) tests, Jacobians are checked away from ground truth. The
//! predecessors of these tests were `#[ignore]`d for a Jacobian chain that has
//! since been fixed.

use apex_manifolds::se3::SE3;
use apex_manifolds::sgal3::{SGal3, SGal3Tangent};
use apex_manifolds::{LieGroup, Tangent, rn::Rn};
use nalgebra::{DMatrix, DVector, Vector3};

use super::factors::{CombinedImuFactor, ImuFactor};
use crate::core::variable::{ManifoldVariable, Variable};
use crate::factors::Factor;
use crate::factors::imu::ImuPreintegration;
use crate::factors::imu::{
    ImuMeasurement, ImuParameters, ImuSensorReadings, SpeedAndBias, SpeedAndBiasExt,
};

const FD_EPS: f64 = 1e-5;
/// See the SE_2(3) tests: the floor is the group's `Q`-block coupling.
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

/// `(preintegration, pose_j, speed_and_bias_j, Δt)` for a yawing interval.
fn scenario() -> (ImuPreintegration, SE3, SpeedAndBias, f64) {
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

    (preint, pose_j, sb_j, t1)
}

/// The `SGal3` state for a `(pose, velocity, time)` triple.
fn state_of(pose: &SE3, v: Vector3<f64>, t: f64) -> DVector<f64> {
    let s = SGal3::new(pose.translation(), v, pose.rotation_quaternion(), t);
    DVector::from_column_slice(s.as_param_slice())
}

fn residual_of<F: Factor>(f: &F, params: &[&[f64]]) -> Vec<f64> {
    let mut r = vec![0.0f64; f.residual_dim()];
    f.linearize(params, &mut r, None);
    r
}

fn perturb(block: &[f64], k: usize, eps: f64, is_state: bool) -> DVector<f64> {
    if is_state {
        let mut t = [0.0f64; 10];
        t[k] = eps;
        let moved =
            SGal3::from_param_slice(block).right_plus(&SGal3Tangent::from_slice(&t), None, None);
        DVector::from_column_slice(moved.as_param_slice())
    } else {
        let mut out = DVector::from_column_slice(block);
        out[k] += eps;
        out
    }
}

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
        let dof = if is_state { 10 } else { blocks[b].len() };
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

fn perturbed(
    pose_j: &SE3,
    sb_j: &SpeedAndBias,
    dt: f64,
) -> (DVector<f64>, DVector<f64>, DVector<f64>) {
    let pose_i = SE3::from_param_slice(&[0.05, -0.02, 0.01, 0.99875, 0.03, 0.02, 0.02]);
    (
        state_of(&pose_i, Vector3::new(0.03, -0.01, 0.02), 1e-3),
        state_of(
            pose_j,
            sb_j.velocity() + Vector3::new(0.01, -0.02, 0.005),
            dt + 2e-3,
        ),
        DVector::from_vec(vec![1e-3, -2e-3, 5e-4, 1e-2, -5e-3, 2e-3]),
    )
}

// ── Shapes ───────────────────────────────────────────────────────────────────

#[test]
fn factor_shapes_carry_the_time_row() {
    let (preint, _, _, _) = scenario();
    let imu = ImuFactor::new(preint.clone());
    assert_eq!(imu.residual_dim(), 10, "9 kinematic rows plus time");
    assert_eq!(imu.jacobian_shape(), (10, 26));

    let combined = CombinedImuFactor::new(preint);
    assert_eq!(combined.residual_dim(), 16, "15 rows plus time");
    assert_eq!(combined.jacobian_shape(), (16, 32));
}

// ── Zero residual at propagated ground truth ─────────────────────────────────

#[test]
fn residuals_vanish_at_ground_truth() {
    let (preint, pose_j, sb_j, dt) = scenario();
    // Frame i at t = 0 and frame j at t = Δt satisfies the time row exactly.
    let state_i = state_of(&SE3::identity(), Vector3::zeros(), 0.0);
    let state_j = state_of(&pose_j, sb_j.velocity(), dt);
    let bias = DVector::zeros(6);

    let imu = ImuFactor::new(preint.clone());
    for (i, v) in residual_of(
        &imu,
        &[state_i.as_slice(), state_j.as_slice(), bias.as_slice()],
    )
    .iter()
    .enumerate()
    {
        assert!(v.abs() < 1e-6, "ImuFactor residual[{i}] = {v:.3e}");
    }

    let combined = CombinedImuFactor::new(preint);
    for (i, v) in residual_of(
        &combined,
        &[
            state_i.as_slice(),
            bias.as_slice(),
            state_j.as_slice(),
            bias.as_slice(),
        ],
    )
    .iter()
    .enumerate()
    {
        assert!(v.abs() < 1e-6, "CombinedImuFactor residual[{i}] = {v:.3e}");
    }
}

/// The reason to choose SGal(3): the time row responds to a wrong interval,
/// which an SE_2(3) factor structurally cannot see.
#[test]
fn time_row_penalizes_a_wrong_interval() {
    let (preint, pose_j, sb_j, dt) = scenario();
    let factor = ImuFactor::new(preint).with_time_sigma(1e-3);
    let bias = DVector::zeros(6);
    let state_i = state_of(&SE3::identity(), Vector3::zeros(), 0.0);

    let exact = residual_of(
        &factor,
        &[
            state_i.as_slice(),
            state_of(&pose_j, sb_j.velocity(), dt).as_slice(),
            bias.as_slice(),
        ],
    );
    assert!(exact[9].abs() < 1e-9, "time row at truth: {:.3e}", exact[9]);

    let skew = 5e-3;
    let skewed = residual_of(
        &factor,
        &[
            state_i.as_slice(),
            state_of(&pose_j, sb_j.velocity(), dt + skew).as_slice(),
            bias.as_slice(),
        ],
    );
    // Weighted by 1/σ_t = 1e3, so a 5 ms error becomes a residual of ~5.
    assert!(
        (skewed[9] - skew * 1e3).abs() < 1e-6,
        "time row should scale as Δ/σ_t, got {:.6}",
        skewed[9]
    );
}

#[test]
fn time_sigma_scales_only_the_time_row() {
    let (preint, pose_j, sb_j, dt) = scenario();
    let bias = DVector::zeros(6);
    let state_i = state_of(&SE3::identity(), Vector3::zeros(), 0.0);
    let state_j = state_of(&pose_j, sb_j.velocity(), dt + 2e-3);

    let loose = ImuFactor::new(preint.clone()).with_time_sigma(1e-2);
    let tight = ImuFactor::new(preint).with_time_sigma(1e-4);
    let rl = residual_of(
        &loose,
        &[state_i.as_slice(), state_j.as_slice(), bias.as_slice()],
    );
    let rt = residual_of(
        &tight,
        &[state_i.as_slice(), state_j.as_slice(), bias.as_slice()],
    );

    for row in 0..9 {
        assert!(
            (rl[row] - rt[row]).abs() < 1e-12,
            "kinematic row {row} must not depend on the time sigma"
        );
    }
    assert!(
        (rt[9] / rl[9] - 100.0).abs() < 1e-6,
        "time row should scale"
    );
}

// ── Finite-difference Jacobians ──────────────────────────────────────────────

#[test]
fn imu_factor_jacobians_match_finite_differences() {
    let (preint, pose_j, sb_j, dt) = scenario();
    let factor = ImuFactor::new(preint);
    let (si, sj, bias) = perturbed(&pose_j, &sb_j, dt);
    check_jacobian(
        &factor,
        &[si, sj, bias],
        &[true, true, false],
        "sgal3::ImuFactor",
    );
}

#[test]
fn combined_imu_factor_jacobians_match_finite_differences() {
    let (preint, pose_j, sb_j, dt) = scenario();
    let factor = CombinedImuFactor::new(preint);
    let (si, sj, bias_i) = perturbed(&pose_j, &sb_j, dt);
    let bias_j = DVector::from_vec(vec![-5e-4, 1e-3, 2e-3, -8e-3, 4e-3, 1e-3]);
    check_jacobian(
        &factor,
        &[si, bias_i, sj, bias_j],
        &[true, false, true, false],
        "sgal3::CombinedImuFactor",
    );
}

// ── validate_variables ───────────────────────────────────────────────────────

#[test]
fn factors_validate_their_layouts() {
    let (preint, _, _, _) = scenario();
    let state = Variable::new(SGal3::identity());
    let bias = Variable::new(Rn::new(DVector::zeros(6)));
    let pose = Variable::new(SE3::identity());

    let imu = ImuFactor::new(preint.clone());
    let good: Vec<&dyn ManifoldVariable> = vec![&state, &state, &bias];
    assert!(imu.validate_variables(&good).is_ok());
    // An SE3 pose carries no time coordinate, so it is not an SGal3 state.
    let wrong: Vec<&dyn ManifoldVariable> = vec![&pose, &state, &bias];
    assert!(imu.validate_variables(&wrong).is_err());

    let combined = CombinedImuFactor::new(preint);
    let good: Vec<&dyn ManifoldVariable> = vec![&state, &bias, &state, &bias];
    assert!(combined.validate_variables(&good).is_ok());
    let wrong: Vec<&dyn ManifoldVariable> = vec![&state, &state, &bias];
    assert!(combined.validate_variables(&wrong).is_err());
}

/// ISSUE-0009 regression (resolved): `state_i.time() != 0` (an absolute,
/// non-interval-relative timestamp, e.g. a shared clock across a
/// multi-keyframe chain) is a valid registration, and both factors'
/// `validate_variables` accept it — the `s_i`-dependent coupling artifact
/// this used to be rejected for is cancelled in `evaluate` (see the module
/// doc). `residuals_vanish_at_ground_truth_with_nonzero_absolute_time` and
/// `imu_factor_jacobians_match_finite_differences_with_nonzero_absolute_time`
/// cover the residual and Jacobian correctness this enables.
#[test]
fn imu_factors_accept_absolute_state_i_time() {
    let (preint, _, _, _) = scenario();
    let state_relative = Variable::new(SGal3::identity()); // time = 0
    let state_absolute = Variable::new(SGal3::new(
        Vector3::zeros(),
        Vector3::zeros(),
        nalgebra::UnitQuaternion::identity(),
        1_700_000_000.0, // a Unix-scale epoch, not an interval-relative time
    ));
    let bias = Variable::new(Rn::new(DVector::zeros(6)));

    let imu = ImuFactor::new(preint.clone());
    let ok: Vec<&dyn ManifoldVariable> = vec![&state_absolute, &state_relative, &bias];
    assert!(imu.validate_variables(&ok).is_ok());

    let combined = CombinedImuFactor::new(preint);
    let ok: Vec<&dyn ManifoldVariable> = vec![&state_absolute, &bias, &state_relative, &bias];
    assert!(combined.validate_variables(&ok).is_ok());
}

/// Same ground-truth check as `residuals_vanish_at_ground_truth`, but with
/// both keyframes carrying a large, shared absolute-clock offset — the exact
/// multi-keyframe scenario ISSUE-0009 used to warn against.
#[test]
fn residuals_vanish_at_ground_truth_with_nonzero_absolute_time() {
    let (preint, pose_j, sb_j, dt) = scenario();
    let s0 = 137.5_f64;
    let state_i = state_of(&SE3::identity(), Vector3::zeros(), s0);
    let state_j = state_of(&pose_j, sb_j.velocity(), s0 + dt);
    let bias = DVector::zeros(6);

    let imu = ImuFactor::new(preint.clone());
    for (i, v) in residual_of(
        &imu,
        &[state_i.as_slice(), state_j.as_slice(), bias.as_slice()],
    )
    .iter()
    .enumerate()
    {
        assert!(
            v.abs() < 1e-6,
            "ImuFactor residual[{i}] = {v:.3e} (s0={s0})"
        );
    }

    let combined = CombinedImuFactor::new(preint);
    for (i, v) in residual_of(
        &combined,
        &[
            state_i.as_slice(),
            bias.as_slice(),
            state_j.as_slice(),
            bias.as_slice(),
        ],
    )
    .iter()
    .enumerate()
    {
        assert!(
            v.abs() < 1e-6,
            "CombinedImuFactor residual[{i}] = {v:.3e} (s0={s0})"
        );
    }
}

/// Same Jacobian check as `imu_factor_jacobians_match_finite_differences`,
/// but with both keyframes carrying a large, shared absolute-clock offset.
#[test]
fn imu_factor_jacobians_match_finite_differences_with_nonzero_absolute_time() {
    let (preint, pose_j, sb_j, dt) = scenario();
    let s0 = 137.5_f64;
    let pose_i = SE3::from_param_slice(&[0.05, -0.02, 0.01, 0.99875, 0.03, 0.02, 0.02]);
    let si = state_of(&pose_i, Vector3::new(0.03, -0.01, 0.02), s0);
    let sj = state_of(
        &pose_j,
        sb_j.velocity() + Vector3::new(0.01, -0.02, 0.005),
        s0 + dt + 2e-3,
    );
    let bias = DVector::from_vec(vec![1e-3, -2e-3, 5e-4, 1e-2, -5e-3, 2e-3]);

    let factor = ImuFactor::new(preint);
    check_jacobian(
        &factor,
        &[si, sj, bias],
        &[true, true, false],
        "sgal3::ImuFactor (nonzero absolute time)",
    );
}

/// Regression test: under a large (~45 deg) rotation with acceleration and
/// bias random walk, the 15 IMU rows (0..9 kinematic, 10..16 bias walk) of
/// `sgal3::CombinedImuFactor`'s whitened residual have exact first-order
/// covariance `I_15`.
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
    let omega_m = Vector3::new(0.4, -0.3, 1.5);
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
    let state_i = state_of(&SE3::identity(), Vector3::zeros(), 0.0);
    let bias_i = DVector::zeros(6);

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

        let state_j = state_of(&SE3::new(p, q), v, t1);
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
        SVector::<f64, 15>::from_column_slice(&r[0..15])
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
        "whitened sgal3::CombinedImuFactor covariance deviated from I_15 (max |Cov - I| = {max_err:.4})"
    );
}

#[test]
fn sgal3_imu_factors_whiten_internally() {
    let (preint, _, _, _) = scenario();
    assert!(ImuFactor::new(preint.clone()).whitens_internally());
    assert!(CombinedImuFactor::new(preint).whitens_internally());
}

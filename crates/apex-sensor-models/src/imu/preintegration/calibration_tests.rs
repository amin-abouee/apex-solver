//! Tests of the preintegration alone, moved from the solver's
//! `factors/imu/se23/tests.rs`: the calibration sub-Jacobians against
//! re-preintegration, and the kinematic-only weighting.

use nalgebra::{Matrix3, Vector3};

use super::ImuPreintegration;
use crate::imu::calibration::ImuCalibrationRef;
use crate::imu::types::{ImuMeasurement, ImuParameters, ImuSensorReadings, SpeedAndBias};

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

/// A yawing, gravity-compensated interval.
fn scenario() -> ImuPreintegration {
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

    ImuPreintegration::new(measurements.into(), params, 0.0, t1, &SpeedAndBias::zeros())
}

#[test]
fn kinematic_information_excludes_the_bias_random_walk() {
    // The shared-bias form drops the random-walk terms, so it is strictly more
    // confident on those rows — the bias edge accounts for them instead.
    let preint = scenario();
    let kinematic = preint.kinematic_square_root_information();
    let combined = preint.square_root_information();

    assert!(kinematic.iter().all(|v| v.is_finite()));
    assert!(
        kinematic.norm() > combined.fixed_view::<9, 9>(0, 0).norm(),
        "kinematic-only information should exceed the combined block"
    );
}

#[test]
fn preintegration_calibration_jacobians_match_repreintegration() {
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
                let mut m2 = m.clone();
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
}

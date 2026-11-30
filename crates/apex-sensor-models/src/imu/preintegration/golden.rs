//! Golden test: this crate's [`ImuPreintegration`] must reproduce, to ~1e-12
//! relative, the values the original `apex_solver::factors::imu` code produced
//! on one fixed synthetic interval (`golden_data.rs`).
//!
//! The scenario exercises every input that reaches the numerics: a
//! non-identity extrinsic, non-unit accelerometer scale, non-zero biases,
//! interval bounds that fall between samples (boundary interpolation), a
//! temperature series and a non-zero 26-DoF calibration reference.

use std::sync::Arc;

use apex_manifolds::se3::SE3;
use nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3};

use super::golden_data::*;
use super::{ImuPreintegration, PreintegrationError};
use crate::imu::calibration::ImuCalibrationRef;
use crate::imu::types::{ImuMeasurement, ImuParameters, ImuSensorReadings, SpeedAndBias};

const T0: f64 = 0.0123;
const T1: f64 = 0.2871;
const SAMPLES: usize = 61;
const STEP: f64 = 0.005;
/// Relative to the largest magnitude of the compared block.
const REL_TOL: f64 = 1e-12;

fn params() -> ImuParameters {
    ImuParameters {
        t_bs: SE3::new(
            Vector3::new(0.01, -0.02, 0.03),
            UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
        ),
        sigma_g_c: 1.6968e-04,
        sigma_a_c: 2.0e-03,
        sigma_gw_c: 1.9393e-05,
        sigma_aw_c: 3.0e-03,
        s_a: Vector3::new(1.01, 0.99, 1.02),
        ..ImuParameters::default()
    }
}

fn measurements() -> Vec<ImuMeasurement> {
    (0..SAMPLES)
        .map(|k| {
            let t = k as f64 * STEP;
            ImuMeasurement::new(
                t,
                ImuSensorReadings {
                    gyroscopes: Vector3::new(
                        0.3 + 0.5 * (3.0 * t).sin(),
                        -0.2 + 0.4 * t,
                        0.8 * (2.0 * t).cos(),
                    ),
                    accelerometers: Vector3::new(
                        1.2 + 0.6 * t,
                        -0.5 + 0.3 * (5.0 * t).sin(),
                        9.81 + 0.2 * (4.0 * t).cos(),
                    ),
                },
            )
        })
        .collect()
}

fn speed_and_bias() -> SpeedAndBias {
    SpeedAndBias::from_row_slice(&[0.1, -0.2, 0.3, 0.002, -0.001, 0.003, 0.02, -0.03, 0.01])
}

fn calibration() -> ImuCalibrationRef {
    ImuCalibrationRef {
        gyro_matrix: Matrix3::new(
            1e-3, -2e-3, 0.5e-3, 1.5e-3, -0.7e-3, 2.2e-3, -1.1e-3, 0.4e-3, 0.9e-3,
        ),
        accel_scale: Vector3::new(2e-3, -1e-3, 3e-3),
        accel_cross: Vector3::new(1e-3, -0.5e-3, 0.8e-3),
        accel_align: Vector3::new(-0.6e-3, 0.9e-3, 0.3e-3),
        gyro_temp: Vector3::new(1e-4, -2e-4, 0.5e-4),
        bias_temp: Vector3::new(1e-5, 2e-5, -1e-5),
        time_offset: Vector2::new(1e-3, -0.5e-3),
    }
}

/// Compare column-major values entry by entry against the golden ones.
fn check<'a>(label: &str, actual: impl IntoIterator<Item = &'a f64>, expected: &[f64]) {
    let actual: Vec<f64> = actual.into_iter().copied().collect();
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let scale = expected
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    for (k, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= REL_TOL * scale,
            "{label}[{k}]: {a:e} against golden {e:e} (scale {scale:e})"
        );
    }
}

/// The checks shared by the plain and the fully calibrated run.
fn check_common(prefix: &str, p: &ImuPreintegration, golden: &CommonGolden) {
    let q = p.delta_q();
    check(
        &format!("{prefix} delta_q"),
        &[q.w, q.i, q.j, q.k],
        golden.delta_q,
    );
    check(
        &format!("{prefix} delta_v"),
        p.acc_integral().iter(),
        golden.delta_v,
    );
    check(
        &format!("{prefix} delta_p"),
        p.acc_doubleintegral().iter(),
        golden.delta_p,
    );
    check(
        &format!("{prefix} c_integral"),
        p.c_integral().iter(),
        golden.c_integral,
    );
    check(
        &format!("{prefix} c_doubleintegral"),
        p.c_doubleintegral().iter(),
        golden.c_doubleintegral,
    );
    check(
        &format!("{prefix} dalpha_db_g"),
        p.dalpha_db_g().iter(),
        golden.dalpha_db_g,
    );
    check(
        &format!("{prefix} dv_db_g"),
        p.dv_db_g().iter(),
        golden.dv_db_g,
    );
    check(
        &format!("{prefix} dp_db_g"),
        p.dp_db_g().iter(),
        golden.dp_db_g,
    );
    check(
        &format!("{prefix} dv_db_a"),
        p.dv_db_a().iter(),
        golden.dv_db_a,
    );
    check(
        &format!("{prefix} dp_db_a"),
        p.dp_db_a().iter(),
        golden.dp_db_a,
    );
    check(
        &format!("{prefix} p_delta"),
        p.p_delta().iter(),
        golden.p_delta,
    );
    check(
        &format!("{prefix} sqrt_info"),
        p.square_root_information().iter(),
        golden.sqrt_info,
    );
    check(
        &format!("{prefix} kinematic_sqrt_info"),
        p.kinematic_square_root_information().iter(),
        golden.kinematic_sqrt_info,
    );
}

struct CommonGolden {
    delta_q: &'static [f64],
    delta_v: &'static [f64],
    delta_p: &'static [f64],
    c_integral: &'static [f64],
    c_doubleintegral: &'static [f64],
    dalpha_db_g: &'static [f64],
    dv_db_g: &'static [f64],
    dp_db_g: &'static [f64],
    dv_db_a: &'static [f64],
    dp_db_a: &'static [f64],
    p_delta: &'static [f64],
    sqrt_info: &'static [f64],
    kinematic_sqrt_info: &'static [f64],
}

#[test]
fn plain_preintegration_matches_the_original_solver() -> Result<(), PreintegrationError> {
    let p = ImuPreintegration::try_new(measurements(), params(), T0, T1, &speed_and_bias())?;
    check_common(
        "plain",
        &p,
        &CommonGolden {
            delta_q: &PLAIN_DELTA_Q,
            delta_v: &PLAIN_DELTA_V,
            delta_p: &PLAIN_DELTA_P,
            c_integral: &PLAIN_C_INTEGRAL,
            c_doubleintegral: &PLAIN_C_DOUBLEINTEGRAL,
            dalpha_db_g: &PLAIN_DALPHA_DB_G,
            dv_db_g: &PLAIN_DV_DB_G,
            dp_db_g: &PLAIN_DP_DB_G,
            dv_db_a: &PLAIN_DV_DB_A,
            dp_db_a: &PLAIN_DP_DB_A,
            p_delta: &PLAIN_P_DELTA,
            sqrt_info: &PLAIN_SQRT_INFO,
            kinematic_sqrt_info: &PLAIN_KINEMATIC_SQRT_INFO,
        },
    );
    Ok(())
}

#[test]
fn calibrated_preintegration_matches_the_original_solver() -> Result<(), PreintegrationError> {
    let temperatures: Arc<[f64]> = (0..SAMPLES)
        .map(|k| 2.0 + 10.0 * (k as f64 * STEP))
        .collect();
    let mut p = ImuPreintegration::try_new_full_calibrated(
        measurements(),
        Some(temperatures),
        params(),
        T0,
        T1,
        &speed_and_bias(),
        calibration(),
    )?;
    check_common(
        "full",
        &p,
        &CommonGolden {
            delta_q: &FULL_DELTA_Q,
            delta_v: &FULL_DELTA_V,
            delta_p: &FULL_DELTA_P,
            c_integral: &FULL_C_INTEGRAL,
            c_doubleintegral: &FULL_C_DOUBLEINTEGRAL,
            dalpha_db_g: &FULL_DALPHA_DB_G,
            dv_db_g: &FULL_DV_DB_G,
            dp_db_g: &FULL_DP_DB_G,
            dv_db_a: &FULL_DV_DB_A,
            dp_db_a: &FULL_DP_DB_A,
            p_delta: &FULL_P_DELTA,
            sqrt_info: &FULL_SQRT_INFO,
            kinematic_sqrt_info: &FULL_KINEMATIC_SQRT_INFO,
        },
    );
    check("delta_temp", &[p.delta_temp()], &FULL_DELTA_TEMP);
    check("dtheta_dgm", p.dtheta_dgm().iter(), &FULL_DTHETA_DGM);
    check("dv_dgm", p.dv_dgm().iter(), &FULL_DV_DGM);
    check("dp_dgm", p.dp_dgm().iter(), &FULL_DP_DGM);
    check("dv_dsa", p.dv_dsa().iter(), &FULL_DV_DSA);
    check("dp_dsa", p.dp_dsa().iter(), &FULL_DP_DSA);
    check(
        "dv_dacc_cross",
        p.dv_dacc_cross().iter(),
        &FULL_DV_DACC_CROSS,
    );
    check(
        "dp_dacc_cross",
        p.dp_dacc_cross().iter(),
        &FULL_DP_DACC_CROSS,
    );
    check(
        "dv_dacc_align",
        p.dv_dacc_align().iter(),
        &FULL_DV_DACC_ALIGN,
    );
    check(
        "dp_dacc_align",
        p.dp_dacc_align().iter(),
        &FULL_DP_DACC_ALIGN,
    );
    check("dtheta_dgt", p.dtheta_dgt().iter(), &FULL_DTHETA_DGT);
    check("dv_dgt", p.dv_dgt().iter(), &FULL_DV_DGT);
    check("dp_dgt", p.dp_dgt().iter(), &FULL_DP_DGT);
    check("dtheta_dtm", p.dtheta_dtm().iter(), &FULL_DTHETA_DTM);
    check("dv_dtm", p.dv_dtm().iter(), &FULL_DV_DTM);
    check("dp_dtm", p.dp_dtm().iter(), &FULL_DP_DTM);

    p.add_covariance_floor(0.001, 0.0001);
    check("floored p_delta", p.p_delta().iter(), &FULL_FLOORED_P_DELTA);
    Ok(())
}

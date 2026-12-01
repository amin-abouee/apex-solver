//! Unit tests of [`ImuPreintegration`](super::ImuPreintegration).

use super::*;
use apex_manifolds::se3::SE3;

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

fn make_meas(t: f64, gyr: Vector3<f64>, acc: Vector3<f64>) -> ImuMeasurement {
    ImuMeasurement::new(
        t,
        crate::imu::types::ImuSensorReadings {
            gyroscopes: gyr,
            accelerometers: acc,
        },
    )
}

/// Constant specific force with no rotation and no gravity: the position
/// increment must be exactly `½aT²` and the velocity increment exactly
/// `aT`.
///
/// This is a closed form, not an approximation. With `C ≡ I` the midpoint
/// scheme is *exact* for a constant integrand — summing
/// `v_k·dt + ½a·dt²` over `n` steps telescopes to `½a·(n·dt)²` — so any
/// disagreement is a coefficient error rather than discretization.
///
/// # The bug this pins
///
/// The double-integral lines carried OKVIS's `0.25*(C + C_1)` coefficient
/// while multiplying by `c_mid`, which is already `½(C + C_1)`. That halves
/// the quadratic term, so `Δp` comes out short by `¼·a·dt·T` — a
/// *systematic* deficit proportional to the sample period, in the same
/// direction on every interval. At 200 Hz over a 20 Hz frame interval it is
/// 5 % of `Δp`, which an estimator can only absorb by inflating the
/// accelerometer bias.
#[test]
fn constant_acceleration_matches_the_closed_form() -> Result<(), PreintegrationError> {
    let params = ImuParameters {
        g: 0.0,
        ..euroc_params()
    };
    let acceleration = Vector3::new(0.3, -0.7, 1.1);
    let dt = 0.005_f64;
    let span = 0.1_f64;
    let steps = (span / dt).round() as usize;

    let measurements: Vec<ImuMeasurement> = (0..=steps)
        .map(|k| make_meas(k as f64 * dt, Vector3::zeros(), acceleration))
        .collect();

    let preint =
        ImuPreintegration::try_new(measurements, params, 0.0, span, &SpeedAndBias::zeros())?;

    let expected_velocity = acceleration * span;
    let expected_position = 0.5 * acceleration * span * span;
    assert!(
        (preint.acc_integral() - expected_velocity).norm() < 1e-12,
        "Δv {} against {expected_velocity}",
        preint.acc_integral()
    );
    assert!(
        (preint.acc_doubleintegral() - expected_position).norm() < 1e-12,
        "Δp {} against {expected_position}; a deficit of ~{:.2e} is the \
         halved quadratic term",
        preint.acc_doubleintegral(),
        0.25 * acceleration.norm() * dt * span
    );
    Ok(())
}

/// The same closed form through the static propagator, which shares the
/// coefficient and therefore shared the bug.
///
/// It matters separately: this is what predicts the next frame's pose, so
/// a deficit here biases every initial guess the estimator hands the
/// solver, and PnP then has to pull it back.
#[test]
fn propagation_matches_the_closed_form() {
    let params = ImuParameters {
        g: 0.0,
        ..euroc_params()
    };
    let acceleration = Vector3::new(0.0, 0.0, 2.0);
    let dt = 0.005_f64;
    let span = 0.2_f64;
    let steps = (span / dt).round() as usize;

    let measurements: Vec<ImuMeasurement> = (0..=steps)
        .map(|k| make_meas(k as f64 * dt, Vector3::zeros(), acceleration))
        .collect();

    let mut pose = SE3::identity();
    let mut sb = SpeedAndBias::zeros();
    ImuPreintegration::propagation(&measurements, &params, &mut pose, &mut sb, 0.0, span);

    let expected_position = 0.5 * acceleration * span * span;
    assert!(
        (pose.translation() - expected_position).norm() < 1e-12,
        "position {} against {expected_position}",
        pose.translation()
    );
    assert!((sb.velocity() - acceleration * span).norm() < 1e-12);
}

/// A stationary, level platform must stay put. Velocity was always right
/// here — position was not, which is what made the defect easy to miss:
/// every velocity-based check passed.
#[test]
fn a_stationary_platform_does_not_drift() {
    let params = euroc_params();
    let dt = 0.005_f64;
    let span = 0.5_f64;
    let steps = (span / dt).round() as usize;
    let reading = Vector3::new(0.0, 0.0, params.g);

    let measurements: Vec<ImuMeasurement> = (0..=steps)
        .map(|k| make_meas(k as f64 * dt, Vector3::zeros(), reading))
        .collect();

    let mut pose = SE3::identity();
    let mut sb = SpeedAndBias::zeros();
    ImuPreintegration::propagation(&measurements, &params, &mut pose, &mut sb, 0.0, span);

    assert!(
        pose.translation().norm() < 1e-12,
        "a stationary platform moved {} m over {span} s",
        pose.translation().norm()
    );
    assert!(sb.velocity().norm() < 1e-12);
}

#[test]
fn zero_motion_identity_rotation() {
    let params = euroc_params();
    let sb = SpeedAndBias::zeros();
    let gyr = Vector3::zeros();
    let acc = Vector3::new(0.0, 0.0, params.g);

    let dt = 0.005_f64;
    let n = 200_usize;
    let measurements: Vec<_> = (0..n).map(|i| make_meas(i as f64 * dt, gyr, acc)).collect();
    let preint = ImuPreintegration::new(measurements.into(), params, 0.0, (n - 1) as f64 * dt, &sb);

    assert!(
        preint.delta_q().angle() < 1e-10,
        "expected identity rotation"
    );
}

#[test]
fn constant_angular_velocity() {
    let params = euroc_params();
    let sb = SpeedAndBias::zeros();
    let omega = 0.1_f64;
    let gyr = Vector3::new(0.0, 0.0, omega);
    let acc = Vector3::new(0.0, 0.0, params.g);

    let dt = 0.005_f64;
    let n = 200_usize;
    let t1 = (n - 1) as f64 * dt;
    let measurements: Vec<_> = (0..n).map(|i| make_meas(i as f64 * dt, gyr, acc)).collect();
    let preint = ImuPreintegration::new(measurements.into(), params, 0.0, t1, &sb);

    let angle = preint.delta_q().angle();
    assert!(
        (angle - omega * t1).abs() < 1e-4,
        "angle mismatch: expected {:.6}, got {:.6}",
        omega * t1,
        angle
    );
}

#[test]
fn propagation_stationary() {
    let params = euroc_params();
    let dt = 0.005_f64;
    let n = 200_usize;
    let t1 = (n - 1) as f64 * dt;
    let gyr = Vector3::zeros();
    let acc = Vector3::new(0.0, 0.0, params.g);
    let measurements: Vec<_> = (0..n).map(|i| make_meas(i as f64 * dt, gyr, acc)).collect();

    let mut t_ws = SE3::identity();
    let mut sb = SpeedAndBias::zeros();
    ImuPreintegration::propagation(&measurements, &params, &mut t_ws, &mut sb, 0.0, t1);

    assert!(t_ws.translation().norm() < 0.02, "position should be ~0");
    assert!(sb.velocity().norm() < 0.02, "velocity should be ~0");
}

#[test]
fn delta_se23_matches_integrals() {
    let params = euroc_params();
    let sb = SpeedAndBias::zeros();
    let gyr = Vector3::new(0.05, 0.0, 0.0);
    let acc = Vector3::new(0.0, 0.0, params.g);

    let dt = 0.005_f64;
    let n = 100_usize;
    let t1 = (n - 1) as f64 * dt;
    let measurements: Vec<_> = (0..n).map(|i| make_meas(i as f64 * dt, gyr, acc)).collect();
    let preint = ImuPreintegration::new(measurements.into(), params, 0.0, t1, &sb);

    let se23 = preint.delta_se23();
    assert!(
        (se23.translation() - preint.acc_doubleintegral()).norm() < 1e-14,
        "SE23 translation should equal acc_doubleintegral"
    );
    assert!(
        (se23.velocity() - preint.acc_integral()).norm() < 1e-14,
        "SE23 velocity should equal acc_integral"
    );
    let q_diff = se23.rotation_quaternion().inverse() * preint.delta_q();
    assert!(q_diff.angle() < 1e-14, "SE23 rotation should equal delta_q");
}

#[test]
fn append_consistency() {
    let params = euroc_params();
    let sb = SpeedAndBias::zeros();
    let gyr = Vector3::new(0.0, 0.05, 0.0);
    let acc = Vector3::new(0.0, 0.0, params.g);

    let dt = 0.005_f64;
    let n = 200_usize;
    let t1 = (n - 1) as f64 * dt;
    let t_mid = (n / 2) as f64 * dt;
    let measurements: Vec<_> = (0..n).map(|i| make_meas(i as f64 * dt, gyr, acc)).collect();

    let one_shot =
        ImuPreintegration::new(measurements.clone().into(), params.clone(), 0.0, t1, &sb);

    let first_half: Vec<_> = measurements.iter().take(n / 2 + 1).cloned().collect();
    let mut split = ImuPreintegration::new(first_half.into(), params.clone(), 0.0, t_mid, &sb);
    let second_half: Vec<_> = measurements.iter().skip(n / 2).cloned().collect();
    split.append(&second_half, t1, &sb);

    let angle_diff = (one_shot.delta_q().inverse() * split.delta_q()).angle();
    assert!(
        angle_diff < 1e-10,
        "rotation mismatch after append: {angle_diff}"
    );

    let p_diff = (one_shot.acc_doubleintegral() - split.acc_doubleintegral()).norm();
    assert!(p_diff < 1e-12, "position integral mismatch: {p_diff}");
}
// ── try_new validation ──────────────────────────────────────────────────

fn steady_samples(t0: f64, t1: f64, n: usize) -> Vec<ImuMeasurement> {
    (0..n)
        .map(|k| {
            let t = t0 + (t1 - t0) * k as f64 / (n - 1).max(1) as f64;
            make_meas(t, Vector3::zeros(), Vector3::new(0.0, 0.0, 9.81))
        })
        .collect()
}

/// The preintegrated covariance must match the closed form it is defined by.
///
/// For a stationary, non-rotating platform the orientation increment is a
/// random walk driven by white gyro noise of continuous density
/// `sigma_g_c` \[rad/s/sqrt(Hz)\], so after `T` seconds
///
/// ```text
/// sigma_theta = sigma_g_c * sqrt(T)
/// ```
///
/// exactly — independent of the sample rate, which is the whole point of a
/// *density*. Likewise the velocity increment integrates white accelerometer
/// noise, giving `sigma_v = sigma_a_c * sqrt(T)`, and position
/// double-integrates it:
///
/// ```text
/// var_p = sigma_a_c^2 * int_0^T (T-s)^2 ds = sigma_a_c^2 * T^3 / 3
/// ```
///
/// This pins the units. Nothing else in the suite checks the covariance's
/// magnitude: every other test reads the mean, and the mean is blind to a
/// noise model that is off by a factor of `dt` or of the sample rate. A
/// covariance that is too small by such a factor does not fail any of them,
/// it just silently over-weights every IMU factor in every graph.
#[test]
fn the_preintegrated_covariance_matches_its_closed_form() -> Result<(), PreintegrationError> {
    let params = euroc_params();
    // Two rates over the same span: a density-based model must agree.
    for (span, samples) in [(0.05, 11usize), (0.05, 21), (0.2, 41)] {
        let preint = ImuPreintegration::try_new(
            steady_samples(0.0, span, samples),
            params.clone(),
            0.0,
            span,
            &SpeedAndBias::zeros(),
        )?;
        let p = preint.p_delta();
        // Tangent order is [position, orientation, velocity, b_g, b_a].
        let sigma_p = p.fixed_view::<3, 3>(0, 0)[(0, 0)].sqrt();
        let sigma_theta = p.fixed_view::<3, 3>(3, 3)[(0, 0)].sqrt();
        let sigma_v = p.fixed_view::<3, 3>(6, 6)[(0, 0)].sqrt();
        let expect_theta = params.sigma_g_c * span.sqrt();
        let expect_v = params.sigma_a_c * span.sqrt();
        // Position double-integrates the same white noise:
        // var = sigma_a^2 * int_0^T (T-s)^2 ds = sigma_a^2 * T^3 / 3.
        let expect_p = params.sigma_a_c * span.powf(1.5) / 3.0_f64.sqrt();
        assert!(
            (sigma_p / expect_p - 1.0).abs() < 0.07,
            "span {span} n {samples}: sigma_p {sigma_p:.6e} \
             should be {expect_p:.6e} (ratio {:.4})",
            sigma_p / expect_p
        );
        assert!(
            (sigma_theta / expect_theta - 1.0).abs() < 0.02,
            "span {span} n {samples}: sigma_theta {sigma_theta:.6e} \
             should be {expect_theta:.6e} (ratio {:.4})",
            sigma_theta / expect_theta
        );
        assert!(
            (sigma_v / expect_v - 1.0).abs() < 0.05,
            "span {span} n {samples}: sigma_v {sigma_v:.6e} \
             should be {expect_v:.6e} (ratio {:.4})",
            sigma_v / expect_v
        );
    }
    Ok(())
}

#[test]
fn try_new_accepts_a_well_formed_interval() -> Result<(), PreintegrationError> {
    let preint = ImuPreintegration::try_new(
        steady_samples(0.0, 0.1, 11),
        euroc_params(),
        0.0,
        0.1,
        &SpeedAndBias::zeros(),
    )?;
    assert!((preint.delta_t() - 0.1).abs() < 1e-12);
    Ok(())
}

#[test]
fn try_new_rejects_a_backwards_interval() {
    let err = ImuPreintegration::try_new(
        steady_samples(0.0, 0.1, 11),
        euroc_params(),
        0.1,
        0.0,
        &SpeedAndBias::zeros(),
    );
    let Err(PreintegrationError::NonPositiveInterval { t0, t1 }) = err else {
        panic!("expected NonPositiveInterval");
    };
    assert_eq!((t0, t1), (0.1, 0.0));
}

/// A buffer sitting wholly outside the interval satisfies every count-based
/// proxy and still integrates nothing but extrapolation.
#[test]
fn try_new_rejects_samples_that_do_not_overlap() {
    let err = ImuPreintegration::try_new(
        steady_samples(1.0, 1.1, 11),
        euroc_params(),
        0.0,
        0.1,
        &SpeedAndBias::zeros(),
    );
    let Err(PreintegrationError::EmptyIntegration { first, last, .. }) = err else {
        panic!("expected EmptyIntegration");
    };
    assert!((first - 1.0).abs() < 1e-12 && (last - 1.1).abs() < 1e-12);
}

#[test]
fn try_new_accepts_an_empty_buffer_like_new_does() -> Result<(), PreintegrationError> {
    // No samples is not the same failure as samples in the wrong place:
    // an empty window integrates to identity, which is a legitimate result
    // for a caller that has not received IMU data yet.
    ImuPreintegration::try_new(Vec::new(), euroc_params(), 0.0, 0.1, &SpeedAndBias::zeros())?;
    Ok(())
}
// ── t_bs and s_a are live parameters ────────────────────────────────────

fn rotating_samples() -> Vec<ImuMeasurement> {
    (0..11)
        .map(|k| {
            make_meas(
                k as f64 * 0.01,
                Vector3::new(0.0, 0.0, 0.7),
                Vector3::new(0.3, -0.2, 9.81),
            )
        })
        .collect()
}

fn integrate(params: ImuParameters) -> ImuPreintegration {
    ImuPreintegration::new(
        rotating_samples().into(),
        params,
        0.0,
        0.1,
        &SpeedAndBias::zeros(),
    )
}

/// `t_bs` and `s_a` were declared, documented and read by nothing: any
/// caller supplying an extrinsic got silently unrotated results. These two
/// tests are what stop that recurring — they fail if either parameter goes
/// back to being ignored.
#[test]
fn a_non_identity_extrinsic_rotates_the_integrated_delta() {
    let identity = integrate(euroc_params());
    let rotated = integrate(ImuParameters {
        t_bs: SE3::new(
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.0, 0.0, std::f64::consts::FRAC_PI_2),
        ),
        ..euroc_params()
    });

    let dv = (identity.acc_integral() - rotated.acc_integral()).norm();
    assert!(
        dv > 1e-3,
        "a 90 degree extrinsic left the velocity integral unchanged ({dv:.3e}); \
         t_bs is being ignored"
    );
}

#[test]
fn accelerometer_scale_changes_the_integrated_velocity() {
    let unit = integrate(euroc_params());
    let scaled = integrate(ImuParameters {
        s_a: Vector3::new(2.0, 2.0, 2.0),
        ..euroc_params()
    });

    let dv = (unit.acc_integral() - scaled.acc_integral()).norm();
    assert!(
        dv > 1e-3,
        "doubling s_a left the velocity integral unchanged ({dv:.3e}); \
         s_a is being ignored"
    );
}

/// The accel-bias Jacobians carry the same sensor-to-body map, so they move
/// with the extrinsic too.
#[test]
fn accel_bias_jacobians_follow_the_extrinsic() {
    let identity = integrate(euroc_params());
    let rotated = integrate(ImuParameters {
        t_bs: SE3::new(
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.0, 0.0, std::f64::consts::FRAC_PI_2),
        ),
        ..euroc_params()
    });
    let diff = (identity.dv_db_a() - rotated.dv_db_a()).norm();
    assert!(diff > 1e-6, "dv_db_a ignored the extrinsic ({diff:.3e})");
}

#[test]
fn add_covariance_floor_adds_diagonal_variance_and_updates_sqrt_information()
-> Result<(), PreintegrationError> {
    let mut preint = ImuPreintegration::try_new(
        steady_samples(0.0, 0.2, 41),
        euroc_params(),
        0.0,
        0.2,
        &SpeedAndBias::zeros(),
    )?;
    let p_before = *preint.p_delta();
    preint.add_covariance_floor(0.001, 0.0001);
    let p_after = *preint.p_delta();
    for k in 0..3 {
        assert!(((p_after[(k, k)] - p_before[(k, k)]) - 1e-6).abs() < 1e-12);
        assert!(((p_after[(3 + k, 3 + k)] - p_before[(3 + k, 3 + k)]) - 1e-8).abs() < 1e-14);
    }
    let s = *preint.square_root_information();
    let prod = s.transpose() * s * p_after;
    let eye = SMatrix::<f64, 15, 15>::identity();
    assert!(
        (prod - eye).norm() < 1e-6,
        "inverse check error {}",
        (prod - eye).norm()
    );
    Ok(())
}

#[test]
fn single_straddling_interval_interpolates_both_ends_from_raw_samples()
-> Result<(), PreintegrationError> {
    let params = ImuParameters {
        g: 0.0,
        ..euroc_params()
    };
    let a0 = Vector3::new(0.0, 0.0, 0.0);
    let a1 = Vector3::new(10.0, -4.0, 2.0);
    let w0 = Vector3::new(0.0, 0.0, 0.0);
    let w1 = Vector3::new(0.0, 0.0, 1.0);
    let measurements = vec![make_meas(0.0, w0, a0), make_meas(0.01, w1, a1)];

    // [t0, t1] = [0.002, 0.007] sits strictly inside the single [0.0, 0.01] sample pair.
    let (t0, t1) = (0.002, 0.007);
    let dt = t1 - t0;
    let w_mid = w0 + (w1 - w0) * (0.5 * (t0 + t1) / 0.01);
    let a_mid = a0 + (a1 - a0) * (0.5 * (t0 + t1) / 0.01);

    let preint = ImuPreintegration::try_new(
        measurements.clone(),
        params.clone(),
        t0,
        t1,
        &SpeedAndBias::zeros(),
    )?;
    let expected_angle = w_mid.norm() * dt;
    assert!((preint.delta_q().angle() - expected_angle).abs() < 1e-12);
    let dq = UnitQuaternion::from_scaled_axis(w_mid * dt);
    let c_mid = 0.5 * (Matrix3::identity() + dq.to_rotation_matrix().into_inner());
    let expected_dv = c_mid * a_mid * dt;
    let expected_dp = 0.5 * expected_dv * dt;
    assert!((preint.acc_integral() - expected_dv).norm() < 1e-12);
    assert!((preint.acc_doubleintegral() - expected_dp).norm() < 1e-12);

    let mut pose = SE3::identity();
    let mut sb = SpeedAndBias::zeros();
    ImuPreintegration::propagation(&measurements, &params, &mut pose, &mut sb, t0, t1);
    assert!((sb.velocity() - expected_dv).norm() < 1e-12);
    assert!((pose.translation() - expected_dp).norm() < 1e-12);
    Ok(())
}

#[test]
fn append_across_non_sample_split_matches_one_shot() -> Result<(), PreintegrationError> {
    let params = euroc_params();
    let sb = SpeedAndBias::zeros();
    let dt = 0.005_f64;
    let n = 81_usize;
    let t0 = 0.0023;
    let t_mid = 0.1537;
    let t1 = 0.3881;
    let measurements: Vec<_> = (0..n)
        .map(|i| {
            let t = i as f64 * dt;
            make_meas(
                t,
                Vector3::new(0.2, -0.1, 0.4),
                Vector3::new(1.0 + 0.5 * t, -0.4, params.g + 0.3 * t),
            )
        })
        .collect();

    let one_shot = ImuPreintegration::try_new(measurements.clone(), params.clone(), t0, t1, &sb)?;

    let split_idx = measurements.partition_point(|m| m.timestamp <= t_mid) + 1;
    let mut split =
        ImuPreintegration::try_new(measurements[..split_idx].to_vec(), params, t0, t_mid, &sb)?;
    split.append(&measurements[split_idx - 2..], t1, &sb);

    assert!(
        (one_shot.delta_q().inverse() * split.delta_q()).angle() < 1e-12,
        "dq diff: {}",
        (one_shot.delta_q().inverse() * split.delta_q()).angle()
    );
    assert!(
        (one_shot.acc_integral() - split.acc_integral()).norm() < 1e-8,
        "dv diff: {}",
        (one_shot.acc_integral() - split.acc_integral()).norm()
    );
    assert!(
        (one_shot.acc_doubleintegral() - split.acc_doubleintegral()).norm() < 1e-7,
        "dp diff: {}",
        (one_shot.acc_doubleintegral() - split.acc_doubleintegral()).norm()
    );
    assert!(
        (one_shot.p_delta() - split.p_delta()).norm() < 1e-9,
        "p_delta diff: {}",
        (one_shot.p_delta() - split.p_delta()).norm()
    );
    assert!(
        (one_shot.dtheta_dtm() - split.dtheta_dtm()).norm() < 1e-12,
        "dtheta_dtm diff: {}",
        (one_shot.dtheta_dtm() - split.dtheta_dtm()).norm()
    );
    assert!(
        (one_shot.dv_dtm() - split.dv_dtm()).norm() < 1e-8,
        "dv_dtm diff: {}",
        (one_shot.dv_dtm() - split.dv_dtm()).norm()
    );
    assert!(
        (one_shot.dp_dtm() - split.dp_dtm()).norm() < 1e-8,
        "dp_dtm diff: {}",
        (one_shot.dp_dtm() - split.dp_dtm()).norm()
    );
    Ok(())
}

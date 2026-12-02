//! Integration coverage for the factors the scenario suite does not reach.
//!
//! `tests/factor_integration.rs` exercises the factors a VIO/SLAM pipeline uses
//! end to end. This file covers the rest, so that **every** exported factor
//! appears in at least one solved graph rather than only in its own unit tests
//! — a unit test checks a residual and its Jacobian in isolation, but it cannot
//! catch a factor that is correct on its own yet cannot be registered, assembled
//! or driven to a solution.
//!
//! `every_exported_factor_is_exercised` at the bottom enforces that claim
//! mechanically, by reading the modules' own re-export lists.
//!
//! Each scenario builds measurements from ground truth, starts the optimizer
//! from a perturbed state, and asserts the truth is recovered.

// `pub` so helpers a given test binary does not call are not reported as dead code.
pub mod common;
use common::{
    Trajectory, anchor_rn, anchor_se3, anchor_se23, build_imu_dataset, imu_params, lm_solver,
};

use apex_solver::JacobianMode;
use apex_solver::apex_manifolds::se3::{SE3, SE3Tangent};
use apex_solver::apex_manifolds::se23::{SE23, SE23Tangent};
use apex_solver::apex_manifolds::sgal3::{SGal3, SGal3Tangent};
use apex_solver::apex_manifolds::{LieGroup, ManifoldType, Tangent};
use apex_solver::core::noise::NoiseModel;
use apex_solver::core::problem::Problem;
use apex_solver::factors::imu::{
    ImuPreintegration, SpeedAndBias, SpeedAndBiasExt, bias_random_walk, bias_random_walk_noise,
    se23, sgal3,
};
use apex_solver::factors::lidar::{
    DistanceField, IcpFactor, LidarEdgeFactor, LidarMapPlaneFactor, LidarMapPlanesFactor,
    LidarPlaneBundleFactor, LidarPlaneMomentFactor, LidarSubmapFieldFactor, Moments, Plane,
    PlaneMatch, PrecomputedPlane, SubmapAlignmentFactor, lidar_plane_factor_isotropic,
};
use apex_solver::factors::navigation::{GpsAsyncFactor, GpsFactor};
use apex_solver::factors::ranging::bearing::BearingFactor;
use apex_solver::factors::ranging::range::PosePoseRangeFactor;
use apex_solver::factors::visual::{BearingReprojectionFactor, SampsonEssentialFactor};
use apex_solver::factors::visual::{
    DepthFactor, EssentialMatrixConstraint, EssentialMatrixFactor, HomogeneousPointFactor,
    OneSidedDepthFactor,
};
use apex_solver::factors::visual::{IntensityImage, PhotometricPatchFactor};
use apex_solver::factors::visual::{InverseDepthBearingFactor, InverseDepthPlaneFactor};
use apex_solver::factors::visual::{
    InverseRangeBarrierFactor, InverseRangeProjectionFactor, StereoInverseRangeFactor,
};
use apex_solver::factors::visual::{PhotometricTwoViewFactor, PlanePoint, ReferenceView};
use nalgebra::{DVector, UnitQuaternion, Vector2, Vector3, Vector4};

/// Perturb an SE3 pose in its tangent so the optimizer has work to do.
fn nudge_se3(pose: &SE3, tangent: [f64; 6]) -> DVector<f64> {
    let moved = pose.right_plus(&SE3Tangent::from_slice(&tangent), None, None);
    DVector::from_column_slice(moved.as_param_slice())
}

fn se3_of(key: &[f64]) -> SE3 {
    SE3::from_param_slice(key)
}

/// The SE23 navigation state for a keyframe.
fn state_of(pose: &SE3, sb: &SpeedAndBias) -> SE23 {
    SE23::new(
        pose.translation(),
        sb.velocity(),
        pose.rotation_quaternion(),
    )
}

// ── 1. IMU: shared-bias form + bias random walk ──────────────────────────────

/// `se23::ImuFactor` shares one bias per interval and needs a companion random
/// walk edge; `se23::CombinedImuFactor` embeds that walk. Both formulations
/// should land on the same trajectory — that equivalence is the whole reason
/// two factors exist, so it is worth asserting rather than documenting.
/// A trajectory expressed in a world tilted against gravity — what a map
/// started with a slightly wrong tilt is. With the states and biases held,
/// the gravity-frame IMU factor recovers gravity's direction in that world.
#[test]
fn gravity_frame_imu_factor_recovers_a_tilted_world() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::apex_manifolds::so3::SO3;
    use apex_solver::factors::imu::{ImuMeasurement, ImuSensorReadings};
    // A rig yawing at 0.4 rad/s while accelerating at a constant rate, in a
    // world whose gravity is tilted: the specific force is `Rᵀ(a − g_w)`.
    let tilt = UnitQuaternion::from_euler_angles(0.015, -0.01, 0.0);
    let gravity = tilt * Vector3::new(0.0, 0.0, -imu_params().g);
    let accel = Vector3::new(0.3, -0.2, 0.05);
    let rate = Vector3::new(0.0, 0.0, 0.4);
    let attitude = |t: f64| UnitQuaternion::from_scaled_axis(rate * t);
    let state_at = |t: f64| SE23::new(accel * (0.5 * t * t), accel * t, attitude(t));
    let key_times: Vec<f64> = (0..=6).map(|k| k as f64 * 0.5).collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let rotation = problem.add_variable(
        ManifoldType::SO3,
        DVector::from_column_slice(SO3::identity().as_param_slice()),
    );
    let keys: Vec<_> = key_times
        .iter()
        .map(|t| {
            let state = problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(state_at(*t).as_param_slice()),
            );
            let bias = problem.add_variable(ManifoldType::RN, DVector::zeros(6));
            for i in 0..9 {
                problem.fix_variable(state, i)?;
            }
            for i in 0..6 {
                problem.fix_variable(bias, i)?;
            }
            Ok((state, bias))
        })
        .collect::<Result<Vec<_>, apex_solver::core::CoreError>>()?;
    for k in 0..keys.len() - 1 {
        let (t0, t1) = (key_times[k], key_times[k + 1]);
        let samples: Vec<ImuMeasurement> = (0..=500)
            .map(|i| {
                let t = t0 + (t1 - t0) * f64::from(i) / 500.0;
                ImuMeasurement::new(
                    t,
                    ImuSensorReadings {
                        gyroscopes: rate,
                        accelerometers: attitude(t).inverse() * (accel - gravity),
                    },
                )
            })
            .collect();
        let preint =
            ImuPreintegration::new(samples.into(), imu_params(), t0, t1, &SpeedAndBias::zeros());
        problem.add_residual_block(
            &[keys[k].0, keys[k].1, keys[k + 1].0, keys[k + 1].1, rotation],
            Box::new(se23::GravityFrameImuFactor::new(
                se23::CombinedImuFactor::new(preint),
            )),
            None,
        )?;
    }
    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("gravity estimation failed: {e}"));
    let estimated = SO3::from_param_slice(result.parameters[rotation].as_param_slice());
    let up = estimated.rotation_matrix() * Vector3::z();
    let error = up.angle(&(tilt * Vector3::z()));
    assert!(error < 2e-5, "gravity direction error {error:.2e} rad");
    Ok(())
}

/// The same tilted world through `se23::CalibratedCombinedImuFactor`: with the
/// states, biases and the 26-DoF calibration held at the truth, the free world
/// gravity block (`+up` specific force, nominally `(0, 0, g)`) comes back.
#[test]
fn calibrated_combined_imu_factor_recovers_world_gravity() -> Result<(), Box<dyn std::error::Error>>
{
    use apex_solver::factors::imu::{IMU_CALIBRATION_DIM, ImuMeasurement, ImuSensorReadings};
    let tilt = UnitQuaternion::from_euler_angles(0.015, -0.01, 0.0);
    let gravity_up = tilt * Vector3::new(0.0, 0.0, imu_params().g);
    let accel = Vector3::new(0.3, -0.2, 0.05);
    let rate = Vector3::new(0.0, 0.0, 0.4);
    let attitude = |t: f64| UnitQuaternion::from_scaled_axis(rate * t);
    let state_at = |t: f64| SE23::new(accel * (0.5 * t * t), accel * t, attitude(t));
    let key_times: Vec<f64> = (0..=6).map(|k| k as f64 * 0.5).collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let calib = problem.add_variable(ManifoldType::RN, DVector::zeros(IMU_CALIBRATION_DIM));
    for i in 0..IMU_CALIBRATION_DIM {
        problem.fix_variable(calib, i)?;
    }
    let gravity = problem.add_variable(
        ManifoldType::RN,
        DVector::from_column_slice(&[0.0, 0.0, imu_params().g]),
    );
    let keys: Vec<_> = key_times
        .iter()
        .map(|t| {
            let state = problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(state_at(*t).as_param_slice()),
            );
            let bias = problem.add_variable(ManifoldType::RN, DVector::zeros(6));
            for i in 0..9 {
                problem.fix_variable(state, i)?;
            }
            for i in 0..6 {
                problem.fix_variable(bias, i)?;
            }
            Ok((state, bias))
        })
        .collect::<Result<Vec<_>, apex_solver::core::CoreError>>()?;
    for k in 0..keys.len() - 1 {
        let (t0, t1) = (key_times[k], key_times[k + 1]);
        let samples: Vec<ImuMeasurement> = (0..=500)
            .map(|i| {
                let t = t0 + (t1 - t0) * f64::from(i) / 500.0;
                ImuMeasurement::new(
                    t,
                    ImuSensorReadings {
                        gyroscopes: rate,
                        accelerometers: attitude(t).inverse() * (accel + gravity_up),
                    },
                )
            })
            .collect();
        let preint =
            ImuPreintegration::new(samples.into(), imu_params(), t0, t1, &SpeedAndBias::zeros());
        problem.add_residual_block(
            &[
                keys[k].0,
                keys[k].1,
                keys[k + 1].0,
                keys[k + 1].1,
                calib,
                gravity,
            ],
            Box::new(se23::CalibratedCombinedImuFactor::new(preint)),
            None,
        )?;
    }
    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("gravity estimation failed: {e}"));
    let estimated = Vector3::from_column_slice(result.parameters[gravity].as_param_slice());
    let direction_error = estimated.angle(&gravity_up);
    let magnitude_error = (estimated.norm() - gravity_up.norm()).abs();
    assert!(
        direction_error < 2e-5,
        "gravity direction error {direction_error:.2e} rad"
    );
    assert!(
        magnitude_error < 1e-4,
        "gravity magnitude error {magnitude_error:.2e} m/s²"
    );
    Ok(())
}

/// Two views of a textured wall through one camera extrinsic: from a nudged
/// start, the current body pose comes back, the extrinsic held.
#[test]
fn photometric_two_view_factor_recovers_a_pose() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::apex_sensor_models::camera::{CameraModel, PinholeCamera};
    use std::sync::Arc;
    let camera = PinholeCamera::from([400.0, 400.0, 320.0, 240.0]);
    let t_sc = SE3::new(
        Vector3::new(0.05, -0.02, 0.03),
        UnitQuaternion::from_euler_angles(0.01, -0.02, 0.015),
    );
    let texture = |x: f64, y: f64| {
        128.0 + 50.0 * (40.0 * x).sin() * (35.0 * y).cos() + 30.0 * (70.0 * x + 50.0 * y).sin()
    };
    let render = |body: &SE23| {
        let pose =
            SE3::new(body.translation(), body.rotation_quaternion()).compose(&t_sc, None, None);
        let rotation = pose.rotation_so3().rotation_matrix();
        Arc::new(
            IntensityImage::from_fn(640, 480, |x, y| {
                let Ok(ray) = camera.unproject(&Vector2::new(x as f64, y as f64)) else {
                    return 0.0;
                };
                let ray = rotation * ray;
                let hit = pose.translation() + ray * ((3.0 - pose.translation().z) / ray.z);
                texture(hit.x, hit.y) as f32
            })
            .unwrap_or_else(|e| panic!("{e}")),
        )
    };
    let reference = SE23::new(
        Vector3::new(0.0, 0.05, 0.0),
        Vector3::zeros(),
        UnitQuaternion::from_euler_angles(0.02, -0.03, 0.0),
    );
    let truth = SE23::new(
        Vector3::new(0.12, 0.05, 0.0),
        Vector3::zeros(),
        UnitQuaternion::from_euler_angles(0.02, -0.03, 0.05),
    );
    let (reference_image, current_image) = (render(&reference), render(&truth));
    let start = truth.right_plus(
        &SE23Tangent::from_slice(&[0.004, -0.003, 0.002, 0.002, -0.001, 0.002, 0.0, 0.0, 0.0]),
        None,
        None,
    );
    let mut problem = Problem::new(JacobianMode::Sparse);
    let x = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(start.as_param_slice()),
    );
    for i in 6..9 {
        problem.fix_variable(x, i)?;
    }
    let e = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_sc.as_param_slice()),
    );
    for i in 0..6 {
        problem.fix_variable(e, i)?;
    }
    for i in 0..6 {
        for j in 0..4 {
            let point = Vector3::new(f64::from(i) * 0.25 - 0.6, f64::from(j) * 0.25 - 0.4, 3.0);
            problem.add_residual_block_with_noise(
                &[x, e],
                Box::new(
                    PhotometricTwoViewFactor::<SE23, PinholeCamera>::new(
                        camera,
                        current_image.clone(),
                        ReferenceView {
                            image: reference_image.clone(),
                            body: reference.clone(),
                        },
                        PlanePoint {
                            point,
                            normal: Vector3::new(0.0, 0.0, -1.0),
                        },
                        PhotometricTwoViewFactor::<SE23, PinholeCamera>::offsets_square(8),
                        1.0,
                        10.0,
                    )
                    .unwrap_or_else(|e| panic!("{e}")),
                ),
                None,
                NoiseModel::null(),
            )?;
        }
    }
    let mut solver = lm_solver(50);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("two-view solve failed: {e}"));
    let hat = SE23::from_param_slice(result.parameters[x].as_param_slice());
    let position_err = (hat.translation() - truth.translation()).norm();
    let rotation_err = (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
    assert!(position_err < 1e-3, "position error {position_err:.2e}");
    assert!(rotation_err < 2e-4, "rotation error {rotation_err:.2e}");
    Ok(())
}

#[test]
fn shared_bias_imu_form_matches_the_combined_form() -> Result<(), Box<dyn std::error::Error>> {
    let key_times: Vec<f64> = (0..=5).map(|k| k as f64 * 0.5).collect();
    let (truth, segments) = build_imu_dataset(&key_times);
    let n = key_times.len();

    let truth_states: Vec<SE23> = truth.iter().map(|(p, sb)| state_of(p, sb)).collect();
    let bias_truth = DVector::from_vec(vec![
        common::BG_TRUE[0],
        common::BG_TRUE[1],
        common::BG_TRUE[2],
        common::BA_TRUE[0],
        common::BA_TRUE[1],
        common::BA_TRUE[2],
    ]);

    /// Build the chain either with the shared-bias form + walk edges, or the
    /// combined form, and return the recovered states.
    fn solve(
        truth_states: &[SE23],
        segments: &[Vec<apex_solver::factors::imu::ImuMeasurement>],
        key_times: &[f64],
        bias_truth: &DVector<f64>,
        shared_bias: bool,
    ) -> Result<Vec<SE23>, Box<dyn std::error::Error>> {
        let n = truth_states.len();
        let mut problem = Problem::new(JacobianMode::Sparse);
        let mut states = Vec::new();
        let mut biases = Vec::new();

        for (k, s) in truth_states.iter().enumerate() {
            let init = if k == 0 {
                s.clone()
            } else {
                let mut t = [0.0f64; 9];
                t[0] = 0.05;
                t[5] = 0.02;
                t[6] = 0.08;
                s.right_plus(&SE23Tangent::from_slice(&t), None, None)
            };
            states.push(problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(init.as_param_slice()),
            ));
            biases.push(problem.add_variable(ManifoldType::RN, DVector::zeros(6)));
        }

        // Anchor the first state and give the biases a prior for observability.
        problem.add_residual_block_with_noise(
            &[states[0]],
            Box::new(apex_solver::factors::pose::PriorFactor::new(
                truth_states[0].clone(),
            )),
            None,
            NoiseModel::from_sigmas(&[1e-4; 9]).unwrap_or_else(|e| panic!("{e}")),
        )?;
        for b in &biases {
            problem.add_residual_block_with_noise(
                &[*b],
                Box::new(apex_solver::factors::pose::EuclideanPriorFactor::new(
                    bias_truth.clone(),
                )),
                None,
                NoiseModel::from_sigmas(&[0.05; 6]).unwrap_or_else(|e| panic!("{e}")),
            )?;
        }

        let params = imu_params();
        for k in 0..n - 1 {
            let mut sb_ref = SpeedAndBias::zeros();
            for i in 0..6 {
                sb_ref[3 + i] = bias_truth[i];
            }
            let preint = ImuPreintegration::new(
                segments[k].clone().into(),
                params.clone(),
                key_times[k],
                key_times[k + 1],
                &sb_ref,
            );
            let dt = key_times[k + 1] - key_times[k];

            if shared_bias {
                problem.add_residual_block(
                    &[states[k], states[k + 1], biases[k]],
                    Box::new(se23::ImuFactor::new(preint)),
                    None,
                )?;
                // The companion edge the shared-bias form requires.
                problem.add_residual_block_with_noise(
                    &[biases[k], biases[k + 1]],
                    Box::new(bias_random_walk()),
                    None,
                    bias_random_walk_noise(&params, dt).unwrap_or_else(|e| panic!("{e}")),
                )?;
            } else {
                problem.add_residual_block(
                    &[states[k], biases[k], states[k + 1], biases[k + 1]],
                    Box::new(se23::CombinedImuFactor::new(preint)),
                    None,
                )?;
            }
        }

        // Loose position/velocity aiding so the chain is observable.
        for (k, key) in states.iter().enumerate() {
            problem.add_residual_block_with_noise(
                &[*key],
                Box::new(apex_solver::factors::pose::PriorFactor::new(
                    truth_states[k].clone(),
                )),
                None,
                NoiseModel::from_sigmas(&[0.1; 9]).unwrap_or_else(|e| panic!("{e}")),
            )?;
        }

        let mut solver = lm_solver(200);
        let result = solver
            .optimize(&mut problem)
            .unwrap_or_else(|e| panic!("IMU chain failed: {e}"));
        Ok(states
            .iter()
            .map(|k| SE23::from_param_slice(result.parameters[*k].as_param_slice()))
            .collect())
    }

    let shared = solve(&truth_states, &segments, &key_times, &bias_truth, true)?;
    let combined = solve(&truth_states, &segments, &key_times, &bias_truth, false)?;

    for k in 0..n {
        let pos_err = (shared[k].translation() - truth_states[k].translation()).norm();
        assert!(
            pos_err < 0.15,
            "shared-bias form: keyframe {k} position error {pos_err:.4}"
        );
        let agree = (shared[k].translation() - combined[k].translation()).norm();
        assert!(
            agree < 0.1,
            "the two bias formulations disagree at keyframe {k} by {agree:.4}"
        );
    }
    Ok(())
}

// ── 2. SGal(3) IMU factors, including the time coordinate ────────────────────

/// The SGal(3) factors estimate a keyframe's timestamp alongside its state, so
/// a wrong interval is corrected by the time residual rather than absorbed.
///
/// Deliberately a **single interval** with `s_i = 0`. SGal(3)'s group law is
/// `t = R₁·(t₂ + s₁·v₂) + t₁`, so the left operand's time coordinate couples the
/// right operand's velocity into translation: `gc_i⁻¹ ∘ state_j` depends on the
/// absolute `s_i`, not only on `s_j − s_i`, while the preintegrated delta
/// corresponds to `s_i = 0`. Chaining these factors over absolute timestamps is
/// therefore not yet correct — see the note in `factors::imu::sgal3`.
#[test]
fn sgal3_imu_factors_recover_state_and_timestamp() -> Result<(), Box<dyn std::error::Error>> {
    run_sgal3_interval(false)?;
    run_sgal3_interval(true)?;
    Ok(())
}

fn run_sgal3_interval(combined: bool) -> Result<(), Box<dyn std::error::Error>> {
    let dt = 0.5_f64;
    let key_times = [0.0_f64, dt];
    let (truth, segments) = build_imu_dataset(&key_times);
    let params = imu_params();

    let bias_truth = DVector::from_vec(vec![
        common::BG_TRUE[0],
        common::BG_TRUE[1],
        common::BG_TRUE[2],
        common::BA_TRUE[0],
        common::BA_TRUE[1],
        common::BA_TRUE[2],
    ]);

    // Interval-relative timestamps: frame i at 0, frame j at Δt.
    let truth_sgal: Vec<SGal3> = truth
        .iter()
        .enumerate()
        .map(|(k, (pose, sb))| {
            SGal3::new(
                pose.translation(),
                sb.velocity(),
                pose.rotation_quaternion(),
                k as f64 * dt,
            )
        })
        .collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let mut states = Vec::new();
    let mut biases = Vec::new();
    for (k, state) in truth_sgal.iter().enumerate() {
        let init = if k == 0 {
            state.clone()
        } else {
            let mut t = [0.0f64; 10];
            t[0] = 0.05; // ρ
            t[3] = 0.08; // ν
            t[9] = 0.01; // a 10 ms timestamp error
            state.right_plus(&SGal3Tangent::from_slice(&t), None, None)
        };
        states.push(problem.add_variable(
            ManifoldType::SGal3,
            DVector::from_column_slice(init.as_param_slice()),
        ));
        biases.push(problem.add_variable(ManifoldType::RN, DVector::zeros(6)));
    }

    problem.add_residual_block_with_noise(
        &[states[0]],
        Box::new(apex_solver::factors::pose::PriorFactor::new(
            truth_sgal[0].clone(),
        )),
        None,
        NoiseModel::from_sigmas(&[1e-4; 10]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    for b in &biases {
        problem.add_residual_block_with_noise(
            &[*b],
            Box::new(apex_solver::factors::pose::EuclideanPriorFactor::new(
                bias_truth.clone(),
            )),
            None,
            NoiseModel::from_sigmas(&[0.02; 6]).unwrap_or_else(|e| panic!("{e}")),
        )?;
    }

    let mut sb_ref = SpeedAndBias::zeros();
    for i in 0..6 {
        sb_ref[3 + i] = bias_truth[i];
    }
    let preint = ImuPreintegration::new(
        segments[0].clone().into(),
        params.clone(),
        key_times[0],
        key_times[1],
        &sb_ref,
    );

    if combined {
        problem.add_residual_block(
            &[states[0], biases[0], states[1], biases[1]],
            Box::new(sgal3::CombinedImuFactor::new(preint)),
            None,
        )?;
    } else {
        problem.add_residual_block(
            &[states[0], states[1], biases[0]],
            Box::new(sgal3::ImuFactor::new(preint)),
            None,
        )?;
        problem.add_residual_block_with_noise(
            &[biases[0], biases[1]],
            Box::new(bias_random_walk()),
            None,
            bias_random_walk_noise(&params, dt).unwrap_or_else(|e| panic!("{e}")),
        )?;
    }

    let mut solver = lm_solver(200);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("SGal3 interval (combined={combined}) failed: {e}"));

    let hat = SGal3::from_param_slice(result.parameters[states[1]].as_param_slice());
    let pos_err = (hat.translation() - truth_sgal[1].translation()).norm();
    assert!(
        pos_err < 0.05,
        "combined={combined}: position error {pos_err:.4}"
    );
    let dt_err = (hat.time() - dt).abs();
    assert!(
        dt_err < 2e-3,
        "combined={combined}: timestamp error {dt_err:.5} s — \
         the time row should pull it back"
    );
    Ok(())
}

// ── 3. GPS in its own frame ──────────────────────────────────────────────────

/// `GpsFactor` estimates the world→GPS frame transform alongside the poses:
/// `z = C_GW·(t_WS + C_WS·r_SA) + t_GW`.
#[test]
fn gps_factor_recovers_poses_and_the_frame_transform() -> Result<(), Box<dyn std::error::Error>> {
    let times: Vec<f64> = (0..6).map(|k| k as f64 * 0.4).collect();
    let poses: Vec<SE3> = times.iter().map(|t| Trajectory::pose(*t)).collect();
    let lever = Vector3::new(0.12, -0.05, 0.30);

    // Ground-truth world → GPS frame transform.
    let t_gw = SE3::new(
        Vector3::new(2.0, -1.0, 0.5),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.35),
    );
    let c_gw = t_gw.rotation_so3().rotation_matrix();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let pose_keys: Vec<_> = poses
        .iter()
        .map(|p| {
            problem.add_variable(
                ManifoldType::SE3,
                nudge_se3(p, [0.2, -0.15, 0.1, 0.02, -0.01, 0.03]),
            )
        })
        .collect();
    let frame_key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&t_gw, [0.1, 0.1, -0.1, 0.0, 0.0, 0.05]),
    );

    // Rotation is not observable from position fixes alone; anchor it.
    for (k, key) in pose_keys.iter().enumerate() {
        problem.add_residual_block_with_noise(
            &[*key],
            Box::new(apex_solver::factors::pose::PoseRotationPrior::<SE3>::from_pose(&poses[k])),
            None,
            NoiseModel::from_sigmas(&[1e-3; 3]).unwrap_or_else(|e| panic!("{e}")),
        )?;
    }
    // Observability: each pose owns 3 translation DOF and receives exactly one
    // 3D fix, so the poses can absorb *any* frame transform — with a free
    // T_GW the graph has a 6-DOF null space and a zero-cost family of
    // solutions. Surveying the frame's rotation (the usual case) and anchoring
    // one pose leaves the frame translation as the only free frame DOF.
    problem.add_residual_block_with_noise(
        &[frame_key],
        Box::new(apex_solver::factors::pose::PoseRotationPrior::<SE3>::from_pose(&t_gw)),
        None,
        NoiseModel::from_sigmas(&[1e-4; 3]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    problem.add_residual_block_with_noise(
        &[pose_keys[0]],
        Box::new(apex_solver::factors::pose::PriorFactor::new(
            poses[0].clone(),
        )),
        None,
        NoiseModel::from_sigmas(&[1e-3; 6]).unwrap_or_else(|e| panic!("{e}")),
    )?;

    for (k, key) in pose_keys.iter().enumerate() {
        let antenna_world =
            poses[k].translation() + poses[k].rotation_so3().rotation_matrix() * lever;
        let measured = c_gw * antenna_world + t_gw.translation();
        problem.add_residual_block(
            &[*key, frame_key],
            Box::new(GpsFactor::<SE3>::new_isotropic(measured, lever, 0.05)),
            None,
        )?;
    }

    let mut solver = lm_solver(300);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("GPS graph failed: {e}"));

    for (k, key) in pose_keys.iter().enumerate() {
        let hat = se3_of(result.parameters[*key].as_param_slice());
        let err = (hat.translation() - poses[k].translation()).norm();
        assert!(err < 0.05, "pose {k} position error {err:.4}");
    }
    let frame_hat = se3_of(result.parameters[frame_key].as_param_slice());
    let frame_err = (frame_hat.translation() - t_gw.translation()).norm();
    assert!(
        frame_err < 0.1,
        "world→GPS translation error {frame_err:.4}"
    );
    Ok(())
}

/// `GpsAsyncFactor` carries a preintegration from the keyframe to the GPS
/// timestamp, so a fix that lands between keyframes still constrains the state.
#[test]
fn gps_async_factor_uses_a_fix_between_keyframes() -> Result<(), Box<dyn std::error::Error>> {
    let key_times = [0.0f64, 0.5];
    let (truth, segments) = build_imu_dataset(&key_times);
    let params = imu_params();
    let lever = Vector3::new(0.1, 0.0, 0.2);

    // Preintegrate only part of the interval: the GPS sample is mid-segment.
    let t_gps = 0.3;
    let partial: Vec<_> = segments[0]
        .iter()
        .filter(|m| m.timestamp <= t_gps + 1e-9)
        .cloned()
        .collect();
    let mut sb_ref = SpeedAndBias::zeros();
    let v0 = truth[0].1.velocity();
    sb_ref[0] = v0.x;
    sb_ref[1] = v0.y;
    sb_ref[2] = v0.z;
    for i in 0..3 {
        sb_ref[3 + i] = common::BG_TRUE[i];
        sb_ref[6 + i] = common::BA_TRUE[i];
    }
    let preint = ImuPreintegration::new(
        partial.clone().into(),
        params.clone(),
        key_times[0],
        t_gps,
        &sb_ref,
    );

    // Where the antenna actually is at t_gps, by independent propagation.
    let mut pose_at_gps = truth[0].0.clone();
    let mut sb_at_gps = sb_ref;
    ImuPreintegration::propagation(
        &partial,
        &params,
        &mut pose_at_gps,
        &mut sb_at_gps,
        key_times[0],
        t_gps,
    );
    let measured = pose_at_gps.translation() + pose_at_gps.rotation_so3().rotation_matrix() * lever;

    let mut problem = Problem::new(JacobianMode::Sparse);
    let pose_key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&truth[0].0, [0.25, -0.2, 0.15, 0.0, 0.0, 0.0]),
    );
    let sb_key = problem.add_variable(ManifoldType::RN, {
        let mut v = DVector::zeros(9);
        for i in 0..9 {
            v[i] = sb_ref[i];
        }
        v
    });
    // The GPS frame coincides with the world frame here.
    let frame_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(SE3::identity().as_param_slice()),
    );

    anchor_se3(&mut problem, frame_key, &SE3::identity())?;
    anchor_rn(&mut problem, sb_key, sb_ref.as_slice())?;
    problem.add_residual_block_with_noise(
        &[pose_key],
        Box::new(apex_solver::factors::pose::PoseRotationPrior::<SE3>::from_pose(&truth[0].0)),
        None,
        NoiseModel::from_sigmas(&[1e-5; 3]).unwrap_or_else(|e| panic!("{e}")),
    )?;

    problem.add_residual_block(
        &[pose_key, sb_key, frame_key],
        Box::new(GpsAsyncFactor::<SE3, SE3>::new_isotropic(
            measured, lever, 0.02, preint,
        )),
        None,
    )?;

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("async GPS graph failed: {e}"));

    let hat = se3_of(result.parameters[pose_key].as_param_slice());
    let err = (hat.translation() - truth[0].0.translation()).norm();
    assert!(
        err < 0.05,
        "keyframe position error {err:.4}: the mid-segment fix should pull it back"
    );
    Ok(())
}

// ── 4. Bearing-only and pose-pose range ──────────────────────────────────────

/// A landmark seen only as a direction from several poses, plus a baseline
/// constraint between two of the poses.
#[test]
fn bearing_and_pose_pose_range_recover_a_landmark() -> Result<(), Box<dyn std::error::Error>> {
    let poses: Vec<SE3> = (0..4)
        .map(|k| {
            SE3::new(
                Vector3::new(k as f64 * 1.5, 0.0, 0.0),
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1 * k as f64),
            )
        })
        .collect();
    let landmark = Vector3::new(3.0, 5.0, 1.5);

    let mut problem = Problem::new(JacobianMode::Sparse);
    let pose_keys: Vec<_> = poses
        .iter()
        .map(|p| {
            problem.add_variable(
                ManifoldType::SE3,
                DVector::from_column_slice(p.as_param_slice()),
            )
        })
        .collect();
    // Only the landmark is unknown; the poses are anchored.
    for (k, key) in pose_keys.iter().enumerate() {
        anchor_se3(&mut problem, *key, &poses[k])?;
    }
    let lm_key = problem.add_variable(
        ManifoldType::RN,
        DVector::from_vec(vec![2.0, 3.0, 0.5]), // deliberately off
    );

    for (k, key) in pose_keys.iter().enumerate() {
        let delta = landmark - poses[k].translation();
        let bearing =
            poses[k].rotation_so3().rotation_matrix().transpose() * (delta / delta.norm());
        problem.add_residual_block(
            &[*key, lm_key],
            Box::new(BearingFactor::<SE3>::new_isotropic(bearing, 0.01)),
            None,
        )?;
    }

    // A baseline constraint between two poses — a pure pose-pose range edge.
    let baseline = (poses[0].translation() - poses[3].translation()).norm();
    problem.add_residual_block_with_noise(
        &[pose_keys[0], pose_keys[3]],
        Box::new(PosePoseRangeFactor::<SE3>::new(baseline)),
        None,
        NoiseModel::from_sigmas(&[0.01]).unwrap_or_else(|e| panic!("{e}")),
    )?;

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("bearing graph failed: {e}"));

    let hat = result.parameters[lm_key].as_param_slice();
    let err = (Vector3::new(hat[0], hat[1], hat[2]) - landmark).norm();
    assert!(err < 0.05, "landmark error {err:.4} from bearing-only rays");
    Ok(())
}

/// The same landmark, seen by `SE23` navigation states instead of `SE3` poses —
/// the shape a visual-inertial window actually has, where the state the IMU
/// factor constrains is the one the vision factor must attach to.
///
/// The states carry non-zero velocity, which the bearing measurements say
/// nothing about; the test asserts it is left alone.
#[test]
fn bearing_se23_recovers_a_landmark_without_touching_velocity()
-> Result<(), Box<dyn std::error::Error>> {
    let states: Vec<SE23> = (0..4)
        .map(|k| {
            SE23::new(
                Vector3::new(k as f64 * 1.5, 0.0, 0.0),
                Vector3::new(1.5, 0.2 * k as f64, -0.1),
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1 * k as f64),
            )
        })
        .collect();
    let landmark = Vector3::new(3.0, 5.0, 1.5);

    let mut problem = Problem::new(JacobianMode::Sparse);
    let state_keys: Vec<_> = states
        .iter()
        .map(|s| {
            problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(s.as_param_slice()),
            )
        })
        .collect();
    for (k, key) in state_keys.iter().enumerate() {
        anchor_se23(&mut problem, *key, &states[k])?;
    }
    let lm_key = problem.add_variable(
        ManifoldType::RN,
        DVector::from_vec(vec![2.0, 3.0, 0.5]), // deliberately off
    );

    for (k, key) in state_keys.iter().enumerate() {
        let delta = landmark - states[k].translation();
        let bearing = states[k].rotation_matrix().transpose() * (delta / delta.norm());
        problem.add_residual_block(
            &[*key, lm_key],
            Box::new(BearingFactor::<SE23>::new_isotropic(bearing, 0.01)),
            None,
        )?;
    }

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("SE23 bearing graph failed: {e}"));

    let hat = result.parameters[lm_key].as_param_slice();
    let err = (Vector3::new(hat[0], hat[1], hat[2]) - landmark).norm();
    assert!(err < 0.05, "landmark error {err:.4} from SE23 bearing rays");

    for (k, key) in state_keys.iter().enumerate() {
        let solved = SE23::from_param_slice(result.parameters[*key].as_param_slice());
        let drift = (solved.velocity() - states[k].velocity()).norm();
        assert!(
            drift < 1e-6,
            "state {k} velocity moved by {drift:.3e}; bearing carries no velocity information"
        );
    }
    Ok(())
}

/// Inverse-depth landmarks anchored in a host keyframe, reprojected into two
/// others through a fixed camera-IMU extrinsic — the shape a sliding-window VIO
/// carries, where a landmark is one scalar rather than three coordinates.
///
/// Keyframes 0 and 1 are anchored (that pins the gauge *and* the scale, which a
/// monocular graph cannot otherwise see); keyframe 2 and every inverse depth
/// start perturbed and must be recovered.
#[test]
fn inverse_depth_plane_recovers_a_pose_and_its_depths() -> Result<(), Box<dyn std::error::Error>> {
    let states: Vec<SE23> = [0.0, 0.6, 1.25]
        .iter()
        .enumerate()
        .map(|(k, x)| {
            SE23::new(
                Vector3::new(*x, 0.05 * k as f64, 0.0),
                Vector3::new(0.6, 0.0, 0.0),
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.03 * k as f64),
            )
        })
        .collect();
    let extrinsic = SE3::new(
        Vector3::new(0.02, -0.065, 0.01),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.0),
    );

    // Ground-truth chain, mirroring the factor's own.
    let project = |host: &SE23, observer: &SE23, bearing: Vector3<f64>, rho: f64| -> Vector3<f64> {
        let r_bc = extrinsic.rotation_so3().rotation_matrix();
        let p_bc = extrinsic.translation();
        let p_bk = r_bc * (bearing / rho) + p_bc;
        let p_w = host.rotation_matrix() * p_bk + host.translation();
        let p_bi = observer.rotation_matrix().transpose() * (p_w - observer.translation());
        r_bc.transpose() * (p_bi - p_bc)
    };

    let mut problem = Problem::new(JacobianMode::Sparse);
    let state_keys: Vec<_> = states
        .iter()
        .map(|s| {
            problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(s.as_param_slice()),
            )
        })
        .collect();
    // Keyframe 2 starts wrong; 0 and 1 are held.
    problem
        .set_variable_params(
            state_keys[2],
            SE23::new(
                Vector3::new(1.05, -0.03, 0.04),
                Vector3::new(0.6, 0.0, 0.0),
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.10),
            )
            .as_param_slice(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    anchor_se23(&mut problem, state_keys[0], &states[0])?;
    anchor_se23(&mut problem, state_keys[1], &states[1])?;

    let extrinsic_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(extrinsic.as_param_slice()),
    );
    anchor_se3(&mut problem, extrinsic_key, &extrinsic)?;

    let noise = NoiseModel::from_sigmas(&[1.0 / 460.0; 2]).unwrap_or_else(|e| panic!("{e}"));
    let mut depth_keys = Vec::new();
    let mut truth = Vec::new();
    for j in 0..8 {
        let f = j as f64;
        let bearing = Vector3::new(0.25 * (f * 0.9).sin(), 0.2 * (f * 1.7).cos(), 1.0);
        let rho = 1.0 / (3.0 + 0.4 * f);
        truth.push(rho);

        // Deliberately off, and by a different amount per landmark.
        let key = problem.add_variable(
            ManifoldType::RN,
            DVector::from_vec(vec![rho * (1.0 + 0.25 * (f * 0.5).sin())]),
        );
        depth_keys.push(key);

        for observer in 1..3 {
            let point = project(&states[0], &states[observer], bearing, rho);
            let measurement = Vector2::new(point.x / point.z, point.y / point.z);
            problem.add_residual_block_with_noise(
                &[state_keys[0], state_keys[observer], extrinsic_key, key],
                Box::new(InverseDepthPlaneFactor::<SE23>::new(bearing, measurement)),
                None,
                noise.clone(),
            )?;
        }
    }

    let mut solver = lm_solver(200);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("inverse-depth graph failed: {e}"));

    for (key, expected) in depth_keys.iter().zip(truth.iter()) {
        let got = result.parameters[*key].as_param_slice()[0];
        assert!(
            (got - expected).abs() < 1e-4,
            "inverse depth {got:.6} != {expected:.6}"
        );
    }
    let pose = SE23::from_param_slice(result.parameters[state_keys[2]].as_param_slice());
    let error = (pose.translation() - states[2].translation()).norm();
    assert!(error < 1e-3, "keyframe 2 translation error {error:.3e}");
    Ok(())
}

/// The same window as above, but with the landmarks spread across a 182° field
/// and the residual on the unit sphere.
///
/// Incidence sweeps to 91°, which is what a double-sphere lens images. Two
/// things break the normalized-plane factor out there and only one of them is
/// the obvious one:
///
/// - Past 90° the anchor has `z < 0`, so rescaling it to `z = 1` mirrors the
///   ray through the origin. That is a thin annulus of the image.
/// - Everywhere outside the centre, the gnomonic Jacobian stretches by
///   `1/cos²θ` — 4× at 60°, 33× at 80°, 131× at 85° — against a whitening of
///   `1 px / f` that is uniform. That is most of the image, and it is the term
///   that actually deforms the Hessian.
///
/// Here neither happens: the residual is an angle everywhere.
#[test]
fn inverse_depth_bearing_recovers_depths_across_a_fisheye_field()
-> Result<(), Box<dyn std::error::Error>> {
    let states: Vec<SE23> = [0.0, 0.6, 1.25]
        .iter()
        .enumerate()
        .map(|(k, x)| {
            SE23::new(
                Vector3::new(*x, 0.05 * k as f64, 0.0),
                Vector3::new(0.6, 0.0, 0.0),
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.03 * k as f64),
            )
        })
        .collect();
    let extrinsic = SE3::new(
        Vector3::new(0.02, -0.065, 0.01),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.0),
    );

    let project = |host: &SE23, observer: &SE23, bearing: Vector3<f64>, rho: f64| -> Vector3<f64> {
        let r_bc = extrinsic.rotation_so3().rotation_matrix();
        let p_bc = extrinsic.translation();
        let p_bk = r_bc * (bearing / rho) + p_bc;
        let p_w = host.rotation_matrix() * p_bk + host.translation();
        let p_bi = observer.rotation_matrix().transpose() * (p_w - observer.translation());
        r_bc.transpose() * (p_bi - p_bc)
    };

    let mut problem = Problem::new(JacobianMode::Sparse);
    let state_keys: Vec<_> = states
        .iter()
        .map(|s| {
            problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(s.as_param_slice()),
            )
        })
        .collect();
    problem
        .set_variable_params(
            state_keys[2],
            SE23::new(
                Vector3::new(1.05, -0.03, 0.04),
                Vector3::new(0.6, 0.0, 0.0),
                UnitQuaternion::from_euler_angles(0.0, 0.0, 0.10),
            )
            .as_param_slice(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    anchor_se23(&mut problem, state_keys[0], &states[0])?;
    anchor_se23(&mut problem, state_keys[1], &states[1])?;

    let extrinsic_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(extrinsic.as_param_slice()),
    );
    anchor_se3(&mut problem, extrinsic_key, &extrinsic)?;

    // One pixel at f = 190, in radians — the TUM VI fisheye's scale.
    let sigma = 1.0 / 190.0;
    let mut depth_keys = Vec::new();
    let mut truth = Vec::new();
    let mut past_the_equator = 0usize;
    let mut steep = 0usize;

    for j in 0..10 {
        let f = j as f64;
        // Incidence sweeping 0° → 91° off the host optical axis, the field a
        // 182° double sphere actually covers. The sweep is `sqrt`-spaced
        // because image area on a spherical cap grows with `sin θ`: a linear
        // sweep under-samples exactly the rim this factor exists for.
        let theta = (f / 9.0).sqrt() * 91.0_f64.to_radians();
        let phi = f * 1.3;
        let bearing = Vector3::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        );
        let rho = 1.0 / (3.0 + 0.4 * f);
        truth.push(rho);

        let key = problem.add_variable(
            ManifoldType::RN,
            DVector::from_vec(vec![rho * (1.0 + 0.25 * (f * 0.5).sin())]),
        );
        depth_keys.push(key);

        for observer in 1..3 {
            let point = project(&states[0], &states[observer], bearing, rho);
            if point.z < 0.0 {
                past_the_equator += 1;
            }
            if point.z < 0.18 * point.norm() {
                steep += 1;
            }
            let factor = InverseDepthBearingFactor::<SE23>::new_isotropic(bearing, point, sigma)
                .unwrap_or_else(|e| panic!("{e}"));
            problem.add_residual_block_with_noise(
                &[state_keys[0], state_keys[observer], extrinsic_key, key],
                Box::new(factor),
                None,
                NoiseModel::null(),
            )?;
        }
    }

    // Without these the scenario could silently degrade into a narrow-FOV one
    // and keep passing while testing nothing this factor exists for. `steep` is
    // `cos θ < 0.18`, i.e. beyond 80°, where the gnomonic stretch exceeds 30×.
    assert!(
        steep >= 6,
        "expected a genuinely wide field, only {steep} observations were beyond 80°"
    );
    assert!(
        past_the_equator >= 1,
        "expected at least one observation past the equator, got {past_the_equator}"
    );

    let mut solver = lm_solver(200);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("bearing inverse-depth graph failed: {e}"));

    for (key, expected) in depth_keys.iter().zip(truth.iter()) {
        let got = result.parameters[*key].as_param_slice()[0];
        assert!(
            (got - expected).abs() < 1e-4,
            "inverse range {got:.6} != {expected:.6}"
        );
    }
    let pose = SE23::from_param_slice(result.parameters[state_keys[2]].as_param_slice());
    let error = (pose.translation() - states[2].translation()).norm();
    assert!(error < 1e-3, "keyframe 2 translation error {error:.3e}");
    Ok(())
}

// ── 5. Epipolar geometry ─────────────────────────────────────────────────────

/// Both essential-matrix factors constrain a relative pose from 2D–2D matches.
/// Scale is unobservable from epipolar geometry, so rotation and the
/// translation *direction* are what must be recovered.
#[test]
fn essential_matrix_factors_recover_rotation_and_direction()
-> Result<(), Box<dyn std::error::Error>> {
    let t_21 = SE3::new(
        Vector3::new(0.8, -0.2, 0.1),
        UnitQuaternion::from_euler_angles(0.03, 0.08, -0.05),
    );
    let rot = t_21.rotation_so3().rotation_matrix();
    let trans = t_21.translation();

    // Normalized coordinates of a spread of points in both cameras.
    let mut p1 = Vec::new();
    let mut p2 = Vec::new();
    for i in 0..12 {
        let a = i as f64 * 0.5;
        let x1 = Vector3::new(0.4 * a.cos(), 0.3 * a.sin(), 3.0 + 0.2 * a);
        let x2 = rot * x1 + trans;
        p1.push(x1 / x1.z);
        p2.push(x2 / x2.z);
    }

    let mut problem = Problem::new(JacobianMode::Sparse);
    let key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&t_21, [0.05, 0.05, -0.05, 0.04, -0.03, 0.05]),
    );

    problem.add_residual_block_with_noise(
        &[key],
        Box::new(EssentialMatrixFactor::<SE3>::new(p1, p2).unwrap_or_else(|e| panic!("{e}"))),
        None,
        NoiseModel::from_sigmas(&[1e-3; 12]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    // The measured essential matrix as a 6D constraint on the same pose.
    problem.add_residual_block_with_noise(
        &[key],
        Box::new(
            EssentialMatrixConstraint::<SE3>::new(t_21.rotation_so3(), trans / trans.norm())
                .unwrap_or_else(|e| panic!("{e}")),
        ),
        None,
        NoiseModel::from_sigmas(&[1e-2; 6]).unwrap_or_else(|e| panic!("{e}")),
    )?;

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("epipolar graph failed: {e}"));

    let hat = se3_of(result.parameters[key].as_param_slice());
    let rot_err = hat
        .rotation_so3()
        .between(&t_21.rotation_so3(), None, None)
        .log(None)
        .axis_angle()
        .norm();
    assert!(rot_err < 1e-2, "relative rotation error {rot_err:.5} rad");

    let dir_hat = hat.translation() / hat.translation().norm();
    let dir_err = (dir_hat - trans / trans.norm()).norm();
    assert!(dir_err < 5e-2, "translation direction error {dir_err:.5}");
    Ok(())
}

// ── 6. Homogeneous landmark: depth measurements ──────────────────────────────

/// `DepthFactor`, its one-sided variant, and `HomogeneousPointFactor` all act
/// on an R⁴ homogeneous landmark. An RGB-D-style depth reading plus a weak
/// Euclidean prior should place it.
#[test]
fn depth_factors_place_a_homogeneous_landmark() -> Result<(), Box<dyn std::error::Error>> {
    let t_ws = SE3::new(
        Vector3::new(0.5, -0.2, 1.0),
        UnitQuaternion::from_euler_angles(0.02, -0.03, 0.2),
    );
    let t_sc = SE3::new(
        Vector3::new(0.05, 0.0, 0.1),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.0),
    );
    let landmark = Vector3::new(1.6, 0.8, 2.4);
    let hp_true = Vector4::new(landmark.x, landmark.y, landmark.z, 1.0);

    // Depth of the landmark in the camera frame, computed independently.
    let hp_c = t_sc.inverse(None).matrix() * (t_ws.inverse(None).matrix() * hp_true);
    let depth_true = hp_c[2] / hp_c[3];
    assert!(depth_true > 0.0, "test setup: landmark must be in front");

    let mut problem = Problem::new(JacobianMode::Sparse);
    let pose_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_ws.as_param_slice()),
    );
    let extrinsics_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_sc.as_param_slice()),
    );
    let lm_key = problem.add_variable(
        ManifoldType::RN,
        DVector::from_vec(vec![1.2, 0.4, 1.6, 1.0]), // off
    );
    anchor_se3(&mut problem, pose_key, &t_ws)?;
    anchor_se3(&mut problem, extrinsics_key, &t_sc)?;

    problem.add_residual_block(
        &[pose_key, lm_key, extrinsics_key],
        Box::new(DepthFactor::<false>::new_from_stdev(depth_true, 0.02)),
        None,
    )?;
    // The one-sided variant is inactive beyond the measurement, so it must not
    // fight the reading above; it only guards against the landmark coming closer.
    problem.add_residual_block(
        &[pose_key, lm_key, extrinsics_key],
        Box::new(OneSidedDepthFactor::<SE3>::new_from_stdev(depth_true, 0.05)),
        None,
    )?;
    // Lateral position comes from the dehomogenized-point prior.
    problem.add_residual_block(
        &[lm_key],
        Box::new(HomogeneousPointFactor::new_isotropic(landmark, 0.05)),
        None,
    )?;

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("depth graph failed: {e}"));

    let hat = result.parameters[lm_key].as_param_slice();
    let recovered = Vector3::new(hat[0], hat[1], hat[2]) / hat[3];
    let err = (recovered - landmark).norm();
    assert!(err < 0.05, "homogeneous landmark error {err:.4}");
    Ok(())
}

// ── 7. Distance-field ICP and the LOAM plane alias ───────────────────────────

/// `IcpFactor` aligns two poses through a distance field; `LidarPlaneFactor` is
/// that same factor against a precomputed plane. Three non-parallel planes
/// determine the translation between the scans.
#[test]
fn icp_and_lidar_plane_factors_align_two_scans() -> Result<(), Box<dyn std::error::Error>> {
    let t_wa = SE3::identity();
    let t_wb = SE3::new(
        Vector3::new(0.35, -0.2, 0.15),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.0),
    );

    // A corner: three orthogonal planes in frame A.
    let planes = [
        (Vector3::new(1.0, 0.0, 0.0), Vector3::new(2.0, 0.0, 0.0)),
        (Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 3.0, 0.0)),
        (Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.0, 0.0, 1.0)),
    ];

    let mut problem = Problem::new(JacobianMode::Sparse);
    let key_a = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_wa.as_param_slice()),
    );
    let key_b = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&t_wb, [0.2, 0.15, -0.1, 0.0, 0.0, 0.0]),
    );
    anchor_se3(&mut problem, key_a, &t_wa)?;
    // Rotation is not observable from three planes plus one point each.
    problem.add_residual_block_with_noise(
        &[key_b],
        Box::new(apex_solver::factors::pose::PoseRotationPrior::<SE3>::from_pose(&t_wb)),
        None,
        NoiseModel::from_sigmas(&[1e-5; 3]).unwrap_or_else(|e| panic!("{e}")),
    )?;

    for (i, (normal, point_on_plane)) in planes.iter().enumerate() {
        // A scan point that lies exactly on the plane when B is at truth.
        let p_a = *point_on_plane + Vector3::new(0.3, 0.4, 0.2);
        let corrected = p_a - *normal * normal.dot(&(p_a - *point_on_plane));
        let p_b = t_wb
            .inverse(None)
            .act(&t_wa.act(&corrected, None, None), None, None);

        if i == 0 {
            // Through the generic distance-field entry point.
            problem.add_residual_block(
                &[key_a, key_b],
                Box::new(IcpFactor::<SE3, _>::new(
                    PrecomputedPlane::new(*point_on_plane, *normal)?,
                    p_b,
                    0.02,
                )),
                None,
            )?;
        } else {
            // Through the LOAM plane helper (the same factor, aliased).
            problem.add_residual_block(
                &[key_a, key_b],
                Box::new(lidar_plane_factor_isotropic::<SE3>(
                    p_b,
                    *point_on_plane,
                    *normal,
                    0.02,
                )?),
                None,
            )?;
        }
    }

    // A LOAM edge feature: a point on a line, constraining the two directions
    // perpendicular to it.
    {
        let edge_point = Vector3::new(1.0, 1.0, 0.0);
        let edge_dir = Vector3::new(0.0, 0.0, 1.0);
        let on_line = edge_point + edge_dir * 0.7;
        let p_b = t_wb
            .inverse(None)
            .act(&t_wa.act(&on_line, None, None), None, None);
        problem.add_residual_block(
            &[key_a, key_b],
            Box::new(LidarEdgeFactor::<SE3>::new_isotropic(
                p_b, edge_point, edge_dir, 0.02,
            )),
            None,
        )?;
    }

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("ICP graph failed: {e}"));

    let hat = se3_of(result.parameters[key_b].as_param_slice());
    let err = (hat.translation() - t_wb.translation()).norm();
    assert!(err < 0.02, "scan pose translation error {err:.4}");
    Ok(())
}

/// A LiDAR scan registered to a map of planes on a navigation state: points
/// on the six walls of a room pull a perturbed `SE₂(3)` state back to truth
/// through a fixed LiDAR extrinsic. The velocity sees no LiDAR constraint and
/// is held fixed.
#[test]
fn lidar_map_plane_factor_registers_a_scan_on_a_navigation_state()
-> Result<(), Box<dyn std::error::Error>> {
    let truth = SE23::new(
        Vector3::new(0.4, -0.3, 1.2),
        Vector3::new(0.5, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.05, -0.02, 0.6),
    );
    let t_sl = SE3::new(
        Vector3::new(0.02, -0.01, 0.08),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 1.5),
    );
    // Walls of a 6 × 4 × 3 m room: (unit normal, offset) with nᵀx + d = 0.
    let walls = [
        (Vector3::x(), 3.0),
        (-Vector3::x(), 3.0),
        (Vector3::y(), 2.0),
        (-Vector3::y(), 2.0),
        (Vector3::z(), 0.0),
        (-Vector3::z(), 3.0),
    ];

    let mut problem = Problem::new(JacobianMode::Sparse);
    let start = truth.right_plus(
        &SE23Tangent::from_slice(&[0.2, -0.15, 0.1, 0.03, -0.02, 0.05, 0.0, 0.0, 0.0]),
        None,
        None,
    );
    let key_x = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(start.as_param_slice()),
    );
    for velocity_axis in 6..9 {
        problem.fix_variable(key_x, velocity_axis)?;
    }
    let key_e = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_sl.as_param_slice()),
    );
    anchor_se3(&mut problem, key_e, &t_sl)?;

    let world_to_lidar = |w: &Vector3<f64>| {
        let s = truth.rotation_matrix().transpose() * (w - truth.translation());
        t_sl.inverse(None).act(&s, None, None)
    };
    let mut count = 0;
    for (normal, offset) in &walls {
        let plane = Plane::new(*normal, *offset).unwrap_or_else(|e| panic!("{e}"));
        let foot = -*offset * *normal;
        let tangent_a = normal.cross(&Vector3::new(0.3, 0.5, 0.7)).normalize();
        let tangent_b = normal.cross(&tangent_a);
        for i in 0..4 {
            for j in 0..4 {
                let on_wall = foot
                    + tangent_a * (0.4 * f64::from(i) - 0.6)
                    + tangent_b * (0.4 * f64::from(j) - 0.6);
                problem.add_residual_block(
                    &[key_x, key_e],
                    Box::new(
                        LidarMapPlaneFactor::<SE23>::new(
                            world_to_lidar(&on_wall),
                            plane.clone(),
                            0.02,
                        )
                        .unwrap_or_else(|e| panic!("{e}")),
                    ),
                    None,
                )?;
                count += 1;
            }
        }
    }
    assert_eq!(count, 96);

    let mut solver = lm_solver(50);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("LiDAR map registration failed: {e}"));

    let hat = SE23::from_param_slice(result.parameters[key_x].as_param_slice());
    let position_err = (hat.translation() - truth.translation()).norm();
    let rotation_err = (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
    assert!(position_err < 1e-6, "position error {position_err:.2e}");
    assert!(rotation_err < 1e-6, "rotation error {rotation_err:.2e}");
    assert!((hat.velocity() - truth.velocity()).norm() < 1e-12);
    Ok(())
}

/// `L(p) = pᵀ·A·p − 1`: an ellipsoid with semi-axes 3, 2, 1 m, standing in
/// for an occupancy submap (negative inside, positive outside).
struct EllipsoidField;

impl DistanceField for EllipsoidField {
    fn query(&self, point: &Vector3<f64>) -> Option<(f64, Vector3<f64>)> {
        let ap = Vector3::new(1.0 / 9.0, 1.0 / 4.0, 1.0).component_mul(point);
        (point.norm() < 10.0).then(|| (point.dot(&ap) - 1.0, 2.0 * ap))
    }
}

/// OKVIS2-X LiDAR factors on navigation states: a submap anchored at a fixed
/// keyframe `X_a`; a scan at `X_k` (frame-to-submap, through `T_SL`) and a
/// second submap anchored at `X_b` (submap-to-submap) both start perturbed and
/// are pulled back onto the field's zero level set.
#[test]
fn lidar_submap_field_factors_register_a_scan_and_a_submap()
-> Result<(), Box<dyn std::error::Error>> {
    let x_a = SE23::new(
        Vector3::new(0.1, 0.2, 0.0),
        Vector3::new(0.4, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.2),
    );
    let x_k = SE23::new(
        Vector3::new(0.3, 0.1, 0.05),
        Vector3::new(0.4, 0.1, 0.0),
        UnitQuaternion::from_euler_angles(0.02, -0.01, 0.35),
    );
    let x_b = SE23::new(
        Vector3::new(0.5, -0.1, 0.1),
        Vector3::new(0.3, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(-0.03, 0.02, 0.5),
    );
    let t_sl = SE3::new(
        Vector3::new(0.02, -0.01, 0.08),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 1.5),
    );
    let field = std::sync::Arc::new(EllipsoidField);

    let mut problem = Problem::new(JacobianMode::Sparse);
    let add_state = |problem: &mut Problem, state: &SE23, nudge: [f64; 9]| {
        let start = state.right_plus(&SE23Tangent::from_slice(&nudge), None, None);
        let key = problem.add_variable(
            ManifoldType::SE23,
            DVector::from_column_slice(start.as_param_slice()),
        );
        for velocity_axis in 6..9 {
            problem.fix_variable(key, velocity_axis)?;
        }
        Ok::<_, apex_solver::core::CoreError>(key)
    };
    let key_a = add_state(&mut problem, &x_a, [0.0; 9])?;
    anchor_se23(&mut problem, key_a, &x_a)?;
    let key_k = add_state(
        &mut problem,
        &x_k,
        [0.08, -0.05, 0.04, 0.02, -0.015, 0.03, 0.0, 0.0, 0.0],
    )?;
    let key_b = add_state(
        &mut problem,
        &x_b,
        [-0.06, 0.05, -0.03, -0.02, 0.02, -0.025, 0.0, 0.0, 0.0],
    )?;
    let key_e = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_sl.as_param_slice()),
    );
    anchor_se3(&mut problem, key_e, &t_sl)?;

    for i in 0..12 {
        for j in 1..6 {
            let azimuth = std::f64::consts::TAU * f64::from(i) / 12.0;
            let polar = std::f64::consts::PI * f64::from(j) / 6.0;
            // A point on the surface, in the submap (anchor) frame.
            let surface = Vector3::new(
                3.0 * azimuth.cos() * polar.sin(),
                2.0 * azimuth.sin() * polar.sin(),
                polar.cos(),
            );
            let world = x_a.act(&surface, None, None);
            let body_k = x_k.inverse(None).act(&world, None, None);
            let point_l = t_sl.inverse(None).act(&body_k, None, None);
            problem.add_residual_block(
                &[key_a, key_k, key_e],
                Box::new(
                    LidarSubmapFieldFactor::<SE23, _>::new(field.clone(), point_l, 0.05)
                        .unwrap_or_else(|e| panic!("{e}")),
                ),
                None,
            )?;
            let point_b = x_b.inverse(None).act(&world, None, None);
            problem.add_residual_block(
                &[key_a, key_b],
                Box::new(
                    SubmapAlignmentFactor::<SE23, _>::new(field.clone(), point_b, 0.05)
                        .unwrap_or_else(|e| panic!("{e}")),
                ),
                None,
            )?;
        }
    }

    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("submap registration failed: {e}"));

    for (name, key, truth) in [("scan", key_k, &x_k), ("submap", key_b, &x_b)] {
        let hat = SE23::from_param_slice(result.parameters[key].as_param_slice());
        let position_err = (hat.translation() - truth.translation()).norm();
        let rotation_err =
            (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
        assert!(
            position_err < 1e-6,
            "{name} position error {position_err:.2e}"
        );
        assert!(
            rotation_err < 1e-6,
            "{name} rotation error {rotation_err:.2e}"
        );
        assert!((hat.velocity() - truth.velocity()).norm() < 1e-12);
    }
    Ok(())
}

/// FAST-LIVO2's visual update: LiDAR map points with reference patches pull a
/// perturbed navigation state back through direct photometric residuals in one
/// textured image (a photometric PnP). The reference patches carry a
/// brightness offset the zero-mean residual must ignore.
#[test]
fn photometric_patch_factor_recovers_a_navigation_state() -> Result<(), Box<dyn std::error::Error>>
{
    use apex_sensor_models::camera::{CameraModel, PinholeCamera};

    let texture = |x: f64, y: f64| {
        100.0 + 40.0 * (0.15 * x).sin() + 30.0 * (0.11 * y).cos() + 20.0 * (0.05 * (x + y)).sin()
    };
    let image = std::sync::Arc::new(
        IntensityImage::from_fn(640, 480, |x, y| texture(x as f64, y as f64) as f32)
            .unwrap_or_else(|e| panic!("{e}")),
    );
    let camera = PinholeCamera::from([500.0, 500.0, 320.0, 240.0]);
    let truth = SE23::new(
        Vector3::new(1.0, -0.5, 0.3),
        Vector3::new(0.4, 0.1, 0.0),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.4),
    );
    let t_sc = SE3::new(
        Vector3::new(0.05, -0.02, 0.01),
        UnitQuaternion::from_euler_angles(0.01, -0.02, 0.03),
    );

    let mut problem = Problem::new(JacobianMode::Sparse);
    let start = truth.right_plus(
        &SE23Tangent::from_slice(&[0.01, -0.008, 0.006, 0.003, -0.002, 0.004, 0.0, 0.0, 0.0]),
        None,
        None,
    );
    let key_x = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(start.as_param_slice()),
    );
    for velocity_axis in 6..9 {
        problem.fix_variable(key_x, velocity_axis)?;
    }
    let key_c = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(t_sc.as_param_slice()),
    );
    anchor_se3(&mut problem, key_c, &t_sc)?;

    let offsets = PhotometricPatchFactor::<SE23, PinholeCamera>::square_offsets(4, 1.0);
    for i in 0..6 {
        for j in 0..5 {
            // A LiDAR map point at 3–5 m, spread over the image.
            let depth = 3.0 + 0.4 * f64::from((i + j) % 5);
            let c = Vector3::new(
                (f64::from(i) - 2.5) * 0.12 * depth,
                (f64::from(j) - 2.0) * 0.12 * depth,
                depth,
            );
            let centre = camera.project(&c).unwrap_or_else(|e| panic!("{e}"));
            let reference: Vec<f64> = offsets
                .iter()
                .map(|o| {
                    let (value, _) = image
                        .sample(centre.x + o.x, centre.y + o.y)
                        .unwrap_or_else(|| panic!("reference patch off the image"));
                    value + 12.0
                })
                .collect();
            let point_w = truth.act(&t_sc.act(&c, None, None), None, None);
            problem.add_residual_block(
                &[key_x, key_c],
                Box::new(
                    PhotometricPatchFactor::<SE23, _>::new(
                        camera,
                        image.clone(),
                        point_w,
                        offsets.clone(),
                        &reference,
                        2.0,
                    )
                    .unwrap_or_else(|e| panic!("{e}")),
                ),
                None,
            )?;
        }
    }

    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("photometric alignment failed: {e}"));

    let hat = SE23::from_param_slice(result.parameters[key_x].as_param_slice());
    let position_err = (hat.translation() - truth.translation()).norm();
    let rotation_err = (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
    assert!(position_err < 1e-5, "position error {position_err:.2e}");
    assert!(rotation_err < 1e-5, "rotation error {rotation_err:.2e}");
    assert!((hat.velocity() - truth.velocity()).norm() < 1e-12);
    Ok(())
}

/// BALM-style LiDAR bundle adjustment: three navigation states see the six
/// walls of a room; one is anchored, two start perturbed, and the walls —
/// each one plane shared by all three frames, eliminated in closed form —
/// pull them back with no map and no plane variable.
#[test]
fn lidar_plane_bundle_factor_aligns_frames_through_shared_planes()
-> Result<(), Box<dyn std::error::Error>> {
    let t_sl = SE3::new(
        Vector3::new(0.02, -0.01, 0.08),
        UnitQuaternion::from_euler_angles(0.0, 0.0, 1.5),
    );
    let truths = [
        SE23::new(
            Vector3::new(0.0, 0.0, 1.2),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1),
        ),
        SE23::new(
            Vector3::new(0.6, 0.2, 1.25),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.02, -0.01, 0.4),
        ),
        SE23::new(
            Vector3::new(1.1, -0.3, 1.15),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(-0.02, 0.01, 0.8),
        ),
    ];
    let nudges = [
        [0.0; 9],
        [0.06, -0.04, 0.03, 0.01, -0.015, 0.02, 0.0, 0.0, 0.0],
        [-0.05, 0.05, -0.02, -0.02, 0.01, -0.025, 0.0, 0.0, 0.0],
    ];
    let mut problem = Problem::new(JacobianMode::Sparse);
    let keys: Vec<_> = truths
        .iter()
        .zip(&nudges)
        .map(|(truth, nudge)| {
            let start = truth.right_plus(&SE23Tangent::from_slice(nudge), None, None);
            let key = problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(start.as_param_slice()),
            );
            for velocity_axis in 6..9 {
                problem.fix_variable(key, velocity_axis)?;
            }
            Ok(key)
        })
        .collect::<Result<Vec<_>, apex_solver::core::CoreError>>()?;
    anchor_se23(&mut problem, keys[0], &truths[0])?;

    // Walls of a 6 × 4 × 3 m room, each sampled on a patch every frame sees.
    let walls = [
        (Vector3::x(), 3.0),
        (-Vector3::x(), 3.0),
        (Vector3::y(), 2.0),
        (-Vector3::y(), 2.0),
        (Vector3::z(), 0.0),
        (-Vector3::z(), 3.0),
    ];
    for (normal, offset) in &walls {
        let foot = -*offset * *normal;
        let a = normal.cross(&Vector3::new(0.3, 0.5, 0.7)).normalize();
        let b = normal.cross(&a);
        let per_frame: Vec<Vec<Vector3<f64>>> = truths
            .iter()
            .enumerate()
            .map(|(f, truth)| {
                (0..9)
                    .map(|k| {
                        let w = foot
                            + a * (0.3 * f64::from(k % 3) - 0.3 + 0.05 * f as f64)
                            + b * (0.3 * f64::from(k / 3) - 0.3);
                        let body = truth.rotation_matrix().transpose() * (w - truth.translation());
                        t_sl.inverse(None).act(&body, None, None)
                    })
                    .collect()
            })
            .collect();
        problem.add_residual_block(
            &keys,
            Box::new(
                LidarPlaneBundleFactor::<SE23>::new(t_sl.clone(), per_frame, Vec::new(), 0.02)
                    .unwrap_or_else(|e| panic!("{e}")),
            ),
            None,
        )?;
    }

    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("plane bundle adjustment failed: {e}"));
    for (key, truth) in keys.iter().zip(&truths) {
        let hat = SE23::from_param_slice(result.parameters[*key].as_param_slice());
        let position_err = (hat.translation() - truth.translation()).norm();
        let rotation_err =
            (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
        assert!(position_err < 1e-6, "position error {position_err:.2e}");
        assert!(rotation_err < 1e-6, "rotation error {rotation_err:.2e}");
    }
    Ok(())
}

/// A whole sweep's point-to-plane matches in one factor: a nudged pose
/// comes back exactly from points on the six walls of a room.
#[test]
fn lidar_map_planes_factor_registers_a_sweep_to_a_room() -> Result<(), Box<dyn std::error::Error>> {
    let truth = SE23::new(
        Vector3::new(0.4, -0.3, 1.2),
        Vector3::new(0.5, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.03, -0.02, 0.6),
    );
    let walls = [
        (Vector3::x(), -3.0),
        (-Vector3::x(), -3.0),
        (Vector3::y(), -2.0),
        (-Vector3::y(), -2.0),
        (Vector3::z(), 0.0),
        (-Vector3::z(), 3.0),
    ];
    let mut matches = Vec::new();
    for (normal, offset) in &walls {
        let foot = -*offset * *normal;
        let a = normal.cross(&Vector3::new(0.3, 0.5, 0.7)).normalize();
        let b = normal.cross(&a);
        for k in 0..9 {
            let w = foot + a * (0.4 * f64::from(k % 3) - 0.4) + b * (0.4 * f64::from(k / 3) - 0.4);
            matches.push(PlaneMatch {
                point: truth.inverse(None).act(&w, None, None),
                plane: Plane::new(*normal, *offset).unwrap_or_else(|e| panic!("{e}")),
                sigma: 0.01,
            });
        }
    }
    let start = truth.right_plus(
        &SE23Tangent::from_slice(&[0.05, -0.04, 0.03, 0.02, -0.01, 0.015, 0.0, 0.0, 0.0]),
        None,
        None,
    );
    let mut problem = Problem::new(JacobianMode::Sparse);
    let key = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(start.as_param_slice()),
    );
    for velocity_axis in 6..9 {
        problem.fix_variable(key, velocity_axis)?;
    }
    problem.add_residual_block_with_noise(
        &[key],
        Box::new(LidarMapPlanesFactor::<SE23>::new(matches).unwrap_or_else(|e| panic!("{e}"))),
        None,
        NoiseModel::null(),
    )?;
    let mut solver = lm_solver(50);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("sweep registration failed: {e}"));
    let hat = SE23::from_param_slice(result.parameters[key].as_param_slice());
    let position_err = (hat.translation() - truth.translation()).norm();
    let rotation_err = (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
    assert!(position_err < 1e-8, "position error {position_err:.2e}");
    assert!(rotation_err < 1e-8, "rotation error {rotation_err:.2e}");
    Ok(())
}

/// The moment form of the plane bundle: the same three frames in a room,
/// each wall a plane over every frame's point moments, anchored by a few
/// fixed world points — the nudged frames come back exactly.
#[test]
fn lidar_plane_moment_factor_aligns_frames_through_shared_planes()
-> Result<(), Box<dyn std::error::Error>> {
    let truths = [
        SE23::new(
            Vector3::new(0.0, 0.0, 1.2),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1),
        ),
        SE23::new(
            Vector3::new(0.6, 0.2, 1.25),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.02, -0.01, 0.4),
        ),
        SE23::new(
            Vector3::new(1.1, -0.3, 1.15),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(-0.02, 0.01, 0.8),
        ),
    ];
    let nudges = [
        [0.0; 9],
        [0.06, -0.04, 0.03, 0.01, -0.015, 0.02, 0.0, 0.0, 0.0],
        [-0.05, 0.05, -0.02, -0.02, 0.01, -0.025, 0.0, 0.0, 0.0],
    ];
    let mut problem = Problem::new(JacobianMode::Sparse);
    let keys: Vec<_> = truths
        .iter()
        .zip(&nudges)
        .map(|(truth, nudge)| {
            let start = truth.right_plus(&SE23Tangent::from_slice(nudge), None, None);
            let key = problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(start.as_param_slice()),
            );
            for velocity_axis in 6..9 {
                problem.fix_variable(key, velocity_axis)?;
            }
            Ok(key)
        })
        .collect::<Result<Vec<_>, apex_solver::core::CoreError>>()?;
    anchor_se23(&mut problem, keys[0], &truths[0])?;

    let walls = [
        (Vector3::x(), 3.0),
        (-Vector3::x(), 3.0),
        (Vector3::y(), 2.0),
        (-Vector3::y(), 2.0),
        (Vector3::z(), 0.0),
        (-Vector3::z(), 3.0),
    ];
    for (normal, offset) in &walls {
        let foot = -*offset * *normal;
        let a = normal.cross(&Vector3::new(0.3, 0.5, 0.7)).normalize();
        let b = normal.cross(&a);
        let patch = |shift: f64| -> Vec<Vector3<f64>> {
            (0..9)
                .map(|k| {
                    foot + a * (0.3 * f64::from(k % 3) - 0.3 + shift)
                        + b * (0.3 * f64::from(k / 3) - 0.3)
                })
                .collect()
        };
        let frames: Vec<Moments> = truths
            .iter()
            .enumerate()
            .map(|(f, truth)| {
                let body: Vec<Vector3<f64>> = patch(0.05 * f as f64)
                    .iter()
                    .map(|w| truth.rotation_matrix().transpose() * (w - truth.translation()))
                    .collect();
                Moments::from_points(&body)
            })
            .collect();
        problem.add_residual_block(
            &keys,
            Box::new(
                LidarPlaneMomentFactor::<SE23>::new(
                    frames,
                    Moments::from_points(&patch(-0.2)),
                    0.02,
                )
                .unwrap_or_else(|e| panic!("{e}")),
            ),
            None,
        )?;
    }

    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("plane moment adjustment failed: {e}"));
    for (key, truth) in keys.iter().zip(&truths) {
        let hat = SE23::from_param_slice(result.parameters[*key].as_param_slice());
        let position_err = (hat.translation() - truth.translation()).norm();
        let rotation_err =
            (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
        assert!(position_err < 1e-6, "position error {position_err:.2e}");
        assert!(rotation_err < 1e-6, "rotation error {rotation_err:.2e}");
    }
    Ok(())
}

/// The plane moment factors of a room, summed into one aggregate factor:
/// the solve is the same, from a fraction of the rows.
#[test]
fn aggregated_plane_moment_factors_align_frames_like_the_parts()
-> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::aggregate::{AggregateFactor, AggregatePart};
    let mut parts = Vec::new();
    let truths = [
        SE23::new(
            Vector3::new(0.0, 0.0, 1.2),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.1),
        ),
        SE23::new(
            Vector3::new(0.6, 0.2, 1.25),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(0.02, -0.01, 0.4),
        ),
        SE23::new(
            Vector3::new(1.1, -0.3, 1.15),
            Vector3::zeros(),
            UnitQuaternion::from_euler_angles(-0.02, 0.01, 0.8),
        ),
    ];
    let nudges = [
        [0.0; 9],
        [0.06, -0.04, 0.03, 0.01, -0.015, 0.02, 0.0, 0.0, 0.0],
        [-0.05, 0.05, -0.02, -0.02, 0.01, -0.025, 0.0, 0.0, 0.0],
    ];
    let mut problem = Problem::new(JacobianMode::Sparse);
    let keys: Vec<_> = truths
        .iter()
        .zip(&nudges)
        .map(|(truth, nudge)| {
            let start = truth.right_plus(&SE23Tangent::from_slice(nudge), None, None);
            let key = problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(start.as_param_slice()),
            );
            for velocity_axis in 6..9 {
                problem.fix_variable(key, velocity_axis)?;
            }
            Ok(key)
        })
        .collect::<Result<Vec<_>, apex_solver::core::CoreError>>()?;
    anchor_se23(&mut problem, keys[0], &truths[0])?;

    let walls = [
        (Vector3::x(), 3.0),
        (-Vector3::x(), 3.0),
        (Vector3::y(), 2.0),
        (-Vector3::y(), 2.0),
        (Vector3::z(), 0.0),
        (-Vector3::z(), 3.0),
    ];
    for (normal, offset) in &walls {
        let foot = -*offset * *normal;
        let a = normal.cross(&Vector3::new(0.3, 0.5, 0.7)).normalize();
        let b = normal.cross(&a);
        let patch = |shift: f64| -> Vec<Vector3<f64>> {
            (0..9)
                .map(|k| {
                    foot + a * (0.3 * f64::from(k % 3) - 0.3 + shift)
                        + b * (0.3 * f64::from(k / 3) - 0.3)
                })
                .collect()
        };
        let frames: Vec<Moments> = truths
            .iter()
            .enumerate()
            .map(|(f, truth)| {
                let body: Vec<Vector3<f64>> = patch(0.05 * f as f64)
                    .iter()
                    .map(|w| truth.rotation_matrix().transpose() * (w - truth.translation()))
                    .collect();
                Moments::from_points(&body)
            })
            .collect();
        parts.push(AggregatePart {
            factor: Box::new(
                LidarPlaneMomentFactor::<SE23>::new(
                    frames,
                    Moments::from_points(&patch(-0.2)),
                    0.02,
                )
                .unwrap_or_else(|e| panic!("{e}")),
            ),
            blocks: (0..keys.len()).collect(),
        });
    }
    problem.add_residual_block_with_noise(
        &keys,
        Box::new(
            AggregateFactor::new(parts, vec![9; keys.len()]).unwrap_or_else(|e| panic!("{e}")),
        ),
        None,
        NoiseModel::null(),
    )?;

    let mut solver = lm_solver(100);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("plane moment adjustment failed: {e}"));
    for (key, truth) in keys.iter().zip(&truths) {
        let hat = SE23::from_param_slice(result.parameters[*key].as_param_slice());
        let position_err = (hat.translation() - truth.translation()).norm();
        let rotation_err =
            (hat.rotation_quaternion().inverse() * truth.rotation_quaternion()).angle();
        assert!(position_err < 1e-6, "position error {position_err:.2e}");
        assert!(rotation_err < 1e-6, "rotation error {rotation_err:.2e}");
    }
    Ok(())
}

// ── 9. Motion constraints: a stopped, ground-bound vehicle ───────────────────

/// A vehicle that is stationary and on the ground. ZUPT should zero the
/// velocity, ZARU should hand the gyro bias its measured value, and the planar
/// constraint should flatten and drop the pose onto the plane — starting from a
/// state that is wrong in all three respects.
#[test]
fn motion_constraints_pin_a_stopped_ground_vehicle() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::motion::{
        NonholonomicFactor, PlanarMotionFactor, ZeroAngularRateFactor, ZeroVelocityFactor,
    };

    let measured_rate = Vector3::new(0.012, -0.004, 0.002);

    let mut problem = Problem::new(JacobianMode::Sparse);
    // Off the plane, tilted, drifting sideways, with an unknown gyro bias.
    let wrong = SE23::new(
        Vector3::new(2.0, -1.0, 0.4),
        Vector3::new(0.3, 0.25, -0.1),
        UnitQuaternion::from_euler_angles(0.08, -0.06, 0.5),
    );
    let state_key = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(wrong.as_param_slice()),
    );
    let bias_key = problem.add_variable(ManifoldType::RN, DVector::zeros(6));

    // The planar constraint acts on an SE3 pose, so the pose half of the state
    // is mirrored into its own variable and tied to the state's translation.
    let pose_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(
            SE3::new(wrong.translation(), wrong.rotation_quaternion()).as_param_slice(),
        ),
    );

    problem.add_residual_block_with_noise(
        &[state_key],
        Box::new(ZeroVelocityFactor::<SE23>::new()),
        None,
        NoiseModel::from_sigmas(&[0.01; 3]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    problem.add_residual_block_with_noise(
        &[state_key],
        Box::new(NonholonomicFactor::<SE23>::new()),
        None,
        NoiseModel::from_sigmas(&[0.05; 2]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    problem.add_residual_block_with_noise(
        &[bias_key],
        Box::new(ZeroAngularRateFactor::new(measured_rate)),
        None,
        NoiseModel::from_sigmas(&[1e-3; 3]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    problem.add_residual_block_with_noise(
        &[pose_key],
        Box::new(PlanarMotionFactor::<SE3>::new(0.1)),
        None,
        NoiseModel::from_sigmas(&[0.01; 3]).unwrap_or_else(|e| panic!("{e}")),
    )?;
    // The accelerometer half needs anchoring, the gyro half must stay free for
    // ZARU to determine it — so this prior is deliberately anisotropic rather
    // than a uniform `anchor_rn`, which would out-weight ZARU 1000:1.
    problem.add_residual_block_with_noise(
        &[bias_key],
        Box::new(apex_solver::factors::pose::EuclideanPriorFactor::new(
            DVector::zeros(6),
        )),
        None,
        NoiseModel::from_sigmas(&[1e3, 1e3, 1e3, 1e-4, 1e-4, 1e-4])
            .unwrap_or_else(|e| panic!("{e}")),
    )?;

    let mut solver = lm_solver(150);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("motion-constraint graph failed: {e}"));

    let state = SE23::from_param_slice(result.parameters[state_key].as_param_slice());
    assert!(
        state.velocity().norm() < 1e-3,
        "ZUPT should stop the vehicle, got |v| = {:.4}",
        state.velocity().norm()
    );

    let bias = result.parameters[bias_key].as_param_slice();
    for k in 0..3 {
        assert!(
            (bias[k] - measured_rate[k]).abs() < 5e-3,
            "ZARU should drive the gyro bias to the measured rate: \
             bias[{k}]={:.5} vs {:.5}",
            bias[k],
            measured_rate[k]
        );
    }
    // The accelerometer half is anchored at zero and must not be dragged along.
    for (k, value) in bias.iter().enumerate().take(6).skip(3) {
        assert!(value.abs() < 1e-3, "accel bias {k} moved: {value:.5}");
    }

    let pose = SE3::from_param_slice(result.parameters[pose_key].as_param_slice());
    assert!(
        (pose.translation().z - 0.1).abs() < 1e-2,
        "planar constraint should hold the height, got z = {:.4}",
        pose.translation().z
    );
    let rotation = pose.rotation_so3().rotation_matrix();
    assert!(
        rotation[(2, 0)].abs() < 1e-2 && rotation[(2, 1)].abs() < 1e-2,
        "planar constraint should level the pose, got tilt ({:.4}, {:.4})",
        rotation[(2, 0)],
        rotation[(2, 1)]
    );
    Ok(())
}

// ── 10. Extrinsic calibration from reprojections ─────────────────────────────

/// A miscalibrated camera-to-body transform, recovered from observations of
/// known landmarks at known body poses — the offline calibration problem.
#[test]
fn extrinsic_projection_recovers_the_camera_to_body_transform()
-> Result<(), Box<dyn std::error::Error>> {
    use apex_sensor_models::camera::{CameraModel, PinholeCamera};
    use apex_solver::factors::visual::ExtrinsicProjectionFactor;

    let camera = PinholeCamera::from([480.0, 480.0, 320.0, 240.0]);
    let truth = SE3::new(
        Vector3::new(0.14, -0.05, 0.09),
        UnitQuaternion::from_euler_angles(0.03, -0.02, 0.05),
    );

    // Views around a small target board.
    let poses: Vec<SE3> = (0..8)
        .map(|k| {
            let a = k as f64 * 0.5;
            SE3::new(
                Vector3::new(0.6 * a.cos(), 0.6 * a.sin(), 0.1 * a),
                UnitQuaternion::from_euler_angles(0.05 * a.sin(), 0.04 * a.cos(), 0.15 * a),
            )
        })
        .collect();
    // The pinhole model projects along +z, so the board sits in front of the
    // camera in depth, not off to the side.
    let board: Vec<Vector3<f64>> = (0..4)
        .flat_map(|i| {
            (0..4).map(move |j| {
                Vector3::new(
                    -0.45 + 0.3 * j as f64,
                    -0.45 + 0.3 * i as f64,
                    3.0 + 0.25 * i as f64,
                )
            })
        })
        .collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let pose_keys: Vec<_> = poses
        .iter()
        .map(|p| {
            problem.add_variable(
                ManifoldType::SE3,
                DVector::from_column_slice(p.as_param_slice()),
            )
        })
        .collect();
    // Start from a plausibly wrong calibration: ~3° and ~2 cm out.
    let extrinsics_key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&truth, [0.02, -0.015, 0.02, 0.05, -0.04, 0.03]),
    );

    // Poses and landmarks are surveyed in a calibration rig; only the
    // extrinsics are unknown.
    for (k, key) in pose_keys.iter().enumerate() {
        anchor_se3(&mut problem, *key, &poses[k])?;
    }

    let mut observations = 0usize;
    for (k, pose) in poses.iter().enumerate() {
        let t_wc = pose.compose(&truth, None, None);
        for point in &board {
            let p_cam = t_wc.inverse(None).act(point, None, None);
            let Ok(uv) = camera.project(&p_cam) else {
                continue; // outside the model's valid region
            };
            let landmark_key = problem.add_variable(
                ManifoldType::RN,
                DVector::from_vec(vec![point.x, point.y, point.z]),
            );
            anchor_rn(&mut problem, landmark_key, &[point.x, point.y, point.z])?;
            problem.add_residual_block_with_noise(
                &[pose_keys[k], extrinsics_key, landmark_key],
                Box::new(ExtrinsicProjectionFactor::<_, SE3>::new(camera, uv)),
                None,
                NoiseModel::from_sigmas(&[1.0; 2]).unwrap_or_else(|e| panic!("{e}")),
            )?;
            observations += 1;
        }
    }
    assert!(observations > 60, "only {observations} usable observations");

    let mut solver = lm_solver(200);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("extrinsic calibration failed: {e}"));

    let hat = SE3::from_param_slice(result.parameters[extrinsics_key].as_param_slice());
    let translation_error = (hat.translation() - truth.translation()).norm();
    let rotation_error = hat
        .rotation_so3()
        .between(&truth.rotation_so3(), None, None)
        .log(None)
        .axis_angle()
        .norm();
    assert!(
        translation_error < 5e-3,
        "extrinsic translation error {translation_error:.5} m"
    );
    assert!(
        rotation_error < 5e-3,
        "extrinsic rotation error {rotation_error:.5} rad"
    );
    Ok(())
}

// ── 11. Camera-to-IMU time offset ────────────────────────────────────────────

/// An unknown constant lag between the camera and IMU clocks, recovered from
/// reprojections while the platform moves. The offset is only observable
/// through motion, so the scenario keeps the platform translating and rotating.
#[test]
fn time_offset_projection_recovers_the_clock_offset() -> Result<(), Box<dyn std::error::Error>> {
    use apex_sensor_models::camera::{CameraModel, PinholeCamera};
    use apex_solver::apex_manifolds::so3::SO3Tangent;
    use apex_solver::factors::visual::TimeOffsetProjectionFactor;

    let camera = PinholeCamera::from([480.0, 480.0, 320.0, 240.0]);
    let extrinsics = SE3::new(
        Vector3::new(0.12, -0.04, 0.08),
        UnitQuaternion::from_euler_angles(0.02, 0.03, -0.01),
    );
    let truth_offset = 0.018_f64; // 18 ms
    let body_rate = Vector3::new(0.15, -0.08, 0.35);

    // A moving, rotating platform observed at several instants.
    let states: Vec<SE23> = (0..6)
        .map(|k| {
            let a = k as f64 * 0.4;
            SE23::new(
                Vector3::new(a, 0.3 * a.sin(), 0.1 * a),
                Vector3::new(1.2, 0.4 * a.cos(), -0.15),
                UnitQuaternion::from_euler_angles(0.04 * a, -0.03 * a, 0.2 * a),
            )
        })
        .collect();
    let landmarks: Vec<Vector3<f64>> = (0..12)
        .map(|i| {
            let a = i as f64 * 0.52;
            Vector3::new(4.0 + 0.5 * a.cos(), 0.8 * a.sin(), 1.0 + 0.3 * a.cos())
        })
        .collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let state_keys: Vec<_> = states
        .iter()
        .map(|s| {
            problem.add_variable(
                ManifoldType::SE23,
                DVector::from_column_slice(s.as_param_slice()),
            )
        })
        .collect();
    let extrinsics_key = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(extrinsics.as_param_slice()),
    );
    // Start the offset at zero: the usual assumption when nobody has calibrated.
    let offset_key = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![0.0]));

    anchor_se3(&mut problem, extrinsics_key, &extrinsics)?;
    for (k, key) in state_keys.iter().enumerate() {
        problem.add_residual_block_with_noise(
            &[*key],
            Box::new(apex_solver::factors::pose::PriorFactor::new(
                states[k].clone(),
            )),
            None,
            NoiseModel::from_sigmas(&[1e-4; 9]).unwrap_or_else(|e| panic!("{e}")),
        )?;
    }

    let mut observations = 0usize;
    for (k, state) in states.iter().enumerate() {
        // The body pose at true exposure time, built independently.
        let delta_rot = SO3Tangent::new(body_rate * truth_offset).exp(None);
        let t_wb = SE3::new(
            state.translation() + state.velocity() * truth_offset,
            state
                .rotation_so3()
                .compose(&delta_rot, None, None)
                .quaternion(),
        );
        let t_wc = t_wb.compose(&extrinsics, None, None);

        for point in &landmarks {
            let Ok(uv) = camera.project(&t_wc.inverse(None).act(point, None, None)) else {
                continue;
            };
            let landmark_key = problem.add_variable(
                ManifoldType::RN,
                DVector::from_vec(vec![point.x, point.y, point.z]),
            );
            anchor_rn(&mut problem, landmark_key, &[point.x, point.y, point.z])?;
            problem.add_residual_block_with_noise(
                &[state_keys[k], extrinsics_key, landmark_key, offset_key],
                Box::new(TimeOffsetProjectionFactor::<_, SE23>::new(
                    camera, uv, body_rate,
                )),
                None,
                NoiseModel::from_sigmas(&[1.0; 2]).unwrap_or_else(|e| panic!("{e}")),
            )?;
            observations += 1;
        }
    }
    assert!(observations > 40, "only {observations} usable observations");

    let mut solver = lm_solver(200);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("time-offset calibration failed: {e}"));

    let recovered = result.parameters[offset_key].as_param_slice()[0];
    assert!(
        (recovered - truth_offset).abs() < 1e-3,
        "time offset {recovered:.5} s should recover {truth_offset:.5} s"
    );
    Ok(())
}

// ── 8. The coverage guard ────────────────────────────────────────────────────

/// Every factor a domain module exports must appear in one of the integration
/// suites.
///
/// The list is not hand-maintained: it is read from the modules' own `pub use`
/// lines at compile time, so exporting a new factor without adding a scenario
/// fails here rather than going unnoticed.
/// A stereo rig: landmarks hosted in camera 0 at keyframe 0, seen by camera
/// 1 at the same instant ([`StereoInverseRangeFactor`]) and at keyframe 1
/// ([`InverseRangeProjectionFactor`]). The stereo pixels alone fix every
/// inverse range from the 11 cm baseline — the body state cancels — and the
/// later views then recover keyframe 1, which starts 8 cm and 3° off.
#[test]
fn stereo_inverse_range_factors_recover_ranges_and_a_pose() -> Result<(), Box<dyn std::error::Error>>
{
    use apex_solver::apex_sensor_models::camera::{
        CameraModel, DistortionModel, KannalaBrandtCamera, PinholeParams,
    };

    let camera = KannalaBrandtCamera::new(
        PinholeParams::new(190.4, 190.4, 252.6, 254.9).unwrap_or_else(|e| panic!("{e}")),
        DistortionModel::KannalaBrandt {
            k1: 0.0034,
            k2: 0.0018,
            k3: -0.0027,
            k4: 0.00033,
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let intrinsics: DVector<f64> = (&camera).into();
    // Both cameras look along body +z; camera 1 sits 11 cm to the right.
    let t_b0 = SE3::new(Vector3::new(-0.055, 0.0, 0.0), UnitQuaternion::identity());
    let t_b1 = SE3::new(
        Vector3::new(0.055, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.002, -0.003, 0.001),
    );
    let host = SE23::new(
        Vector3::zeros(),
        Vector3::new(0.3, 0.0, 0.0),
        UnitQuaternion::identity(),
    );
    let observer = SE23::new(
        Vector3::new(0.3, 0.05, 0.1),
        Vector3::new(0.3, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.02, -0.04, 0.03),
    );

    // Pixel of world point `w` in camera `t_bc` of `state`.
    let pixel = |state: &SE23, t_bc: &SE3, w: Vector3<f64>| -> Vector2<f64> {
        let in_body = state.rotation_matrix().transpose() * (w - state.translation());
        let in_camera =
            t_bc.rotation_so3().rotation_matrix().transpose() * (in_body - t_bc.translation());
        camera.project(&in_camera).unwrap_or_else(|e| panic!("{e}"))
    };

    let mut problem = Problem::new(JacobianMode::Sparse);
    let host_key = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(host.as_param_slice()),
    );
    anchor_se23(&mut problem, host_key, &host)?;
    let start = SE23::new(
        Vector3::new(0.36, 0.0, 0.15),
        Vector3::new(0.3, 0.0, 0.0),
        UnitQuaternion::from_euler_angles(0.0, -0.01, 0.06),
    );
    let observer_key = problem.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(start.as_param_slice()),
    );
    let mut extrinsic = |pose: &SE3| {
        let key = problem.add_variable(
            ManifoldType::SE3,
            DVector::from_column_slice(pose.as_param_slice()),
        );
        anchor_se3(&mut problem, key, pose)?;
        Ok::<_, Box<dyn std::error::Error>>(key)
    };
    let (b0_key, b1_key) = (extrinsic(&t_b0)?, extrinsic(&t_b1)?);
    let k_key = problem.add_variable(ManifoldType::RN, intrinsics.clone());
    anchor_rn(&mut problem, k_key, intrinsics.as_slice())?;

    let mut range_keys = Vec::new();
    let mut truth = Vec::new();
    for j in 0..12 {
        let f = f64::from(j);
        let world = Vector3::new(1.6 * (f * 0.7).sin(), 0.9 * (f * 1.3).cos(), 3.0 + 0.5 * f);
        let in_host = t_b0.rotation_so3().rotation_matrix().transpose()
            * (host.rotation_matrix().transpose() * (world - host.translation())
                - t_b0.translation());
        let (bearing, rho) = (in_host.normalize(), 1.0 / in_host.norm());
        truth.push(rho);
        let key = problem.add_variable(
            ManifoldType::RN,
            DVector::from_vec(vec![rho * (1.0 + 0.3 * (f * 0.9).cos())]),
        );
        range_keys.push(key);
        // Every range is in front, so the barrier must leave the solve alone.
        problem.add_residual_block(
            &[key],
            Box::new(InverseRangeBarrierFactor::new(1e-3)?),
            None,
        )?;

        let stereo = StereoInverseRangeFactor::<KannalaBrandtCamera>::new(
            bearing,
            pixel(&host, &t_b1, world),
            0.5,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        problem.add_residual_block(&[b0_key, b1_key, key, k_key], Box::new(stereo), None)?;

        let moving = InverseRangeProjectionFactor::<SE23, KannalaBrandtCamera>::new(
            bearing,
            pixel(&observer, &t_b1, world),
            0.5,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        problem.add_residual_block(
            &[host_key, observer_key, b0_key, b1_key, key, k_key],
            Box::new(moving),
            None,
        )?;
    }

    let mut solver = lm_solver(200);
    let result = solver
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("stereo inverse-range graph failed: {e}"));

    for (key, expected) in range_keys.iter().zip(&truth) {
        let got = result.parameters[*key].as_param_slice()[0];
        assert!(
            (got - expected).abs() < 1e-6,
            "inverse range {got:.8} != {expected:.8}"
        );
    }
    let solved = SE23::from_param_slice(result.parameters[observer_key].as_param_slice());
    let error = (solved.translation() - observer.translation()).norm();
    assert!(error < 1e-4, "keyframe 1 translation error {error:.3e}");
    let angle = (solved.rotation_quaternion().inverse() * observer.rotation_quaternion()).angle();
    assert!(angle < 1e-5, "keyframe 1 rotation error {angle:.3e}");
    Ok(())
}

/// A four-degree-of-freedom pose graph: nodes are `Rn(4)` `[x, y, z, ψ]` with a
/// constant tilt, and the relative-pose factors recover position and yaw.
#[test]
fn relative_4dof_factor_recovers_positions_and_yaws() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::pose::Relative4DofFactor;
    use nalgebra::Matrix3;

    let rot_z = |yaw: f64| {
        let (s, c) = yaw.sin_cos();
        Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    };
    let tilt = |roll: f64, pitch: f64| {
        let (sr, cr) = roll.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let rx = Matrix3::new(1.0, 0.0, 0.0, 0.0, cr, -sr, 0.0, sr, cr);
        let ry = Matrix3::new(cp, 0.0, sp, 0.0, 1.0, 0.0, -sp, 0.0, cp);
        ry * rx
    };

    let truth: [[f64; 4]; 4] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.2, 0.1, 0.3],
        [1.8, 1.1, 0.25, 0.6],
        [2.2, 2.0, 0.3, 1.0],
    ];
    let tilts = [
        tilt(0.02, -0.01),
        tilt(0.01, 0.03),
        tilt(-0.02, 0.02),
        tilt(0.0, 0.0),
    ];

    let mut problem = Problem::new(JacobianMode::Sparse);
    let keys: Vec<_> = truth
        .iter()
        .enumerate()
        .map(|(index, node)| {
            // Anchor node 0 at the truth; start the others off by a few
            // centimetres and degrees.
            let offset = if index == 0 { 0.0 } else { 0.05 * index as f64 };
            problem.add_variable(
                ManifoldType::RN,
                DVector::from_vec(vec![
                    node[0] + offset,
                    node[1] - offset,
                    node[2] + 0.5 * offset,
                    node[3] + 2.0 * offset,
                ]),
            )
        })
        .collect();
    anchor_rn(&mut problem, keys[0], &truth[0])?;

    let noise =
        NoiseModel::from_sigmas(&[0.01, 0.01, 0.01, 0.005]).unwrap_or_else(|e| panic!("{e}"));
    for (i, j) in [(0, 1), (1, 2), (2, 3), (0, 2)] {
        let (a, b) = (&truth[i], &truth[j]);
        let rotation = rot_z(a[3]) * tilts[i];
        let delta = rotation.transpose()
            * (Vector3::new(b[0], b[1], b[2]) - Vector3::new(a[0], a[1], a[2]));
        problem.add_residual_block_with_noise(
            &[keys[i], keys[j]],
            Box::new(Relative4DofFactor::new(tilts[i], delta, b[3] - a[3])),
            None,
            noise.clone(),
        )?;
    }

    let result = lm_solver(100)
        .optimize(&mut problem)
        .unwrap_or_else(|e| panic!("4-DoF graph failed: {e}"));
    for (key, expected) in keys.iter().zip(&truth) {
        let got = result.parameters[*key].as_param_slice();
        for axis in 0..4 {
            assert!(
                (got[axis] - expected[axis]).abs() < 1e-6,
                "axis {axis}: {} != {}",
                got[axis],
                expected[axis]
            );
        }
    }
    Ok(())
}

#[test]
fn every_exported_factor_is_exercised_by_an_integration_test() {
    const MODULES: &[&str] = &[
        include_str!("../src/factors/pose/mod.rs"),
        include_str!("../src/factors/visual/mod.rs"),
        include_str!("../src/factors/lidar/mod.rs"),
        include_str!("../src/factors/navigation/mod.rs"),
        include_str!("../src/factors/ranging/mod.rs"),
        include_str!("../src/factors/marginal/mod.rs"),
        include_str!("../src/factors/motion/mod.rs"),
        include_str!("../src/factors/imu/se23/mod.rs"),
        include_str!("../src/factors/imu/sgal3/mod.rs"),
    ];
    const WRAPPER_MODULES: &[&str] = &[
        include_str!("../src/factors/aggregate.rs"),
        include_str!("../src/factors/held.rs"),
        include_str!("../src/factors/offset.rs"),
        include_str!("../src/factors/projected.rs"),
    ];
    const SUITES: &[&str] = &[
        include_str!("factor_integration.rs"),
        include_str!("factor_coverage.rs"),
    ];

    // Aliases / internal descriptor structs that are covered through their primary type.
    const ALIASES: &[&str] = &["RegularDepthFactor", "AggregatePart"];

    fn is_ident_char(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_'
    }

    fn contains_ident(haystack: &str, ident: &str) -> bool {
        let bytes = haystack.as_bytes();
        let mut start = 0;
        while let Some(pos) = haystack[start..].find(ident) {
            let idx = start + pos;
            let end = idx + ident.len();
            let left_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
            let right_ok = end == bytes.len() || !is_ident_char(bytes[end]);
            if left_ok && right_ok {
                return true;
            }
            start = end;
        }
        false
    }

    let mut exported: Vec<String> = Vec::new();
    for source in MODULES {
        let mut stmt = String::new();
        let mut in_pub_use = false;
        for line in source.lines() {
            let trimmed = line.trim();
            if !in_pub_use {
                if trimmed.starts_with("pub use ") {
                    stmt.clear();
                    stmt.push_str(trimmed);
                    in_pub_use = !trimmed.ends_with(';');
                }
            } else {
                stmt.push(' ');
                stmt.push_str(trimmed);
                if trimmed.ends_with(';') {
                    in_pub_use = false;
                }
            }
            if !in_pub_use && !stmt.is_empty() {
                let body = stmt
                    .trim_start_matches("pub use ")
                    .trim_end_matches(';')
                    .replace(['{', '}'], " ");
                for name in body.split([',', ' ']) {
                    let name = name.rsplit("::").next().unwrap_or(name).trim();
                    if name.ends_with("Factor") && !ALIASES.contains(&name) {
                        exported.push(name.to_string());
                    }
                }
                stmt.clear();
            }
        }
    }
    for source in WRAPPER_MODULES {
        for line in source.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("pub struct ") {
                let name = rest
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !name.is_empty() && !ALIASES.contains(&name) {
                    exported.push(name.to_string());
                }
            }
        }
    }
    exported.sort();
    exported.dedup();
    assert!(
        exported.len() > 20,
        "the export scrape found only {} factors — the parser is probably broken",
        exported.len()
    );

    let missing: Vec<&String> = exported
        .iter()
        .filter(|name| !SUITES.iter().any(|s| contains_ident(s, name)))
        .collect();
    assert!(
        missing.is_empty(),
        "these exported factors have no integration coverage: {missing:?}\n\
         Add a scenario to tests/factor_coverage.rs."
    );
}

/// The Sampson-weighted epipolar factor recovers rotation and translation
/// direction from noise-free unit bearings, to solver precision; scale is the
/// factor's null direction, which Levenberg-Marquardt damping handles.
#[test]
fn sampson_essential_factor_recovers_rotation_and_direction()
-> Result<(), Box<dyn std::error::Error>> {
    let t_21 = SE3::new(
        Vector3::new(0.8, -0.2, 0.1),
        UnitQuaternion::from_euler_angles(0.03, 0.08, -0.05),
    );
    let rot = t_21.rotation_so3().rotation_matrix();
    let trans = t_21.translation();
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();
    for i in 0..12 {
        let a = i as f64 * 0.5;
        let x1 = Vector3::new(0.4 * a.cos(), 0.3 * a.sin(), 3.0 + 0.2 * a);
        b1.push(x1.normalize());
        b2.push((rot * x1 + trans).normalize());
    }

    let mut problem = Problem::new(JacobianMode::Sparse);
    let key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&t_21, [0.05, 0.05, -0.05, 0.04, -0.03, 0.05]),
    );
    problem.add_residual_block_with_noise(
        &[key],
        Box::new(SampsonEssentialFactor::<SE3>::new(b1, b2)?),
        None,
        NoiseModel::from_sigmas(&[1e-3; 12])?,
    )?;
    let mut solver = lm_solver(150);
    let result = solver.optimize(&mut problem)?;

    let hat = se3_of(result.parameters[key].as_param_slice());
    let rot_err = hat
        .rotation_so3()
        .between(&t_21.rotation_so3(), None, None)
        .log(None)
        .axis_angle()
        .norm();
    let dir_err = (hat.translation().normalize() - trans.normalize()).norm();
    let cost = result.final_cost;
    assert!(rot_err < 1e-6, "relative rotation error {rot_err:.3e} rad");
    assert!(dir_err < 1e-6, "translation direction error {dir_err:.3e}");
    assert!(cost < 1e-12, "final cost {cost:.3e}");
    Ok(())
}

/// The bearing reprojection factor recovers a camera-in-world pose `T_wc`
/// from fixed points and their measured camera-frame bearings.
#[test]
fn bearing_reprojection_factor_recovers_a_camera_pose() -> Result<(), Box<dyn std::error::Error>> {
    // The camera-from-world transform puts the points about 5 m in front.
    let camera_from_world = SE3::new(
        Vector3::new(0.2, -0.1, 5.0),
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.15),
    );
    let truth = camera_from_world.inverse(None);
    let trans = truth.translation();
    let points: Vec<Vector3<f64>> = (0..10)
        .map(|i| {
            let a = i as f64 * 0.7;
            Vector3::new(1.5 * a.cos(), 1.2 * a.sin(), 0.3 * i as f64 - 1.0)
        })
        .collect();
    let bearings: Vec<Vector3<f64>> = points
        .iter()
        .map(|p| camera_from_world.act(p, None, None).normalize())
        .collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&truth, [0.1, -0.1, 0.1, 0.05, -0.04, 0.06]),
    );
    problem.add_residual_block_with_noise(
        &[key],
        Box::new(BearingReprojectionFactor::<SE3>::new(points, bearings)?),
        None,
        NoiseModel::from_sigmas(&[1e-3; 30])?,
    )?;
    let mut solver = lm_solver(100);
    let result = solver.optimize(&mut problem)?;

    let hat = se3_of(result.parameters[key].as_param_slice());
    let t_err = (hat.translation() - trans).norm();
    let r_err = hat
        .rotation_so3()
        .between(&truth.rotation_so3(), None, None)
        .log(None)
        .axis_angle()
        .norm();
    assert!(t_err < 1e-3, "translation error {t_err:.2e}");
    assert!(r_err < 1e-3, "rotation error {r_err:.2e}");
    Ok(())
}

// ── Calibration & spline factors ─────────────────────────────────────────────

#[test]
fn hand_eye_closure_factor_recovers_extrinsic() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::pose::HandEyeClosureFactor;
    let x_true = SE3::from_translation_euler(0.25, -0.1, 0.15, 0.2, -0.3, 0.4);
    let motions = [
        SE3::from_translation_euler(0.4, 0.1, -0.2, 0.4, 0.1, -0.2),
        SE3::from_translation_euler(-0.3, 0.5, 0.1, -0.2, 0.5, 0.3),
        SE3::from_translation_euler(0.2, -0.3, 0.4, 0.1, -0.4, 0.6),
    ];
    let mut problem = Problem::new(JacobianMode::Sparse);
    let key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&x_true, [0.05, -0.04, 0.03, 0.06, -0.05, 0.04]),
    );
    for a in &motions {
        let b = x_true
            .inverse(None)
            .compose(a, None, None)
            .compose(&x_true, None, None);
        problem.add_residual_block(
            &[key],
            Box::new(HandEyeClosureFactor::<SE3>::new(a.clone(), b, 0.01, 0.01)?),
            None,
        )?;
    }
    let result = lm_solver(100).optimize(&mut problem)?;
    let hat = se3_of(result.parameters[key].as_param_slice());
    assert!((hat.translation() - x_true.translation()).norm() < 1e-4);
    Ok(())
}

#[test]
fn rotation_closure_factor_recovers_rotation_and_offset() -> Result<(), Box<dyn std::error::Error>>
{
    use apex_solver::apex_manifolds::so3::SO3;
    use apex_solver::factors::imu::{GyroOptions, GyroSeries};
    use apex_solver::factors::pose::RotationClosureFactor;
    use std::sync::Arc;
    let hz = 200.0;
    let times: Vec<f64> = (0..1000).map(|k| k as f64 / hz).collect();
    let rates: Vec<Vector3<f64>> = times
        .iter()
        .map(|&t| {
            Vector3::new(
                0.8 * (1.1 * t).sin(),
                0.7 * (0.9 * t).cos(),
                0.5 * (1.7 * t).sin(),
            )
        })
        .collect();
    let gyro = Arc::new(GyroSeries::from_rates(
        &times,
        &rates,
        GyroOptions::default(),
    )?);
    let r_true = UnitQuaternion::from_euler_angles(0.3, -0.2, 0.5);
    let t_d_true = 0.012;
    let mut problem = Problem::new(JacobianMode::Sparse);
    let r_init = r_true * UnitQuaternion::from_euler_angles(0.04, -0.03, 0.05);
    let r_key = problem.add_variable(
        ManifoldType::SO3,
        DVector::from_column_slice(SO3::new(r_init).as_param_slice()),
    );
    let b_key = problem.add_variable(ManifoldType::RN, DVector::zeros(3));
    let td_key = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![0.0]));
    for i in 0..40 {
        let t0 = 0.5 + i as f64 * 0.08;
        let t1 = t0 + 0.05;
        let delta = gyro
            .delta(t0 + t_d_true, t1 + t_d_true)
            .ok_or("delta inside gyro")?;
        let meas = r_true * delta.rotation * r_true.inverse();
        problem.add_residual_block(
            &[r_key, b_key, td_key],
            Box::new(RotationClosureFactor::<SO3>::new(
                Arc::clone(&gyro),
                t0,
                t1,
                meas,
                0.002,
            )?),
            None,
        )?;
    }
    let result = lm_solver(100).optimize(&mut problem)?;
    let r_hat = SO3::from_param_slice(result.parameters[r_key].as_param_slice()).quaternion();
    assert!((r_hat.inverse() * r_true).angle() < 1e-3);
    assert!((result.parameters[td_key].as_param_slice()[0] - t_d_true).abs() < 1e-3);
    Ok(())
}

#[test]
fn nonholonomic_extrinsic_factor_recovers_rotation() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::apex_manifolds::so3::SO3;
    use apex_solver::factors::motion::NonholonomicExtrinsicFactor;
    let r_true = UnitQuaternion::from_euler_angles(0.15, -0.1, 0.4);
    let r_mat = r_true.to_rotation_matrix().into_inner();
    let lever = 0.8;
    let mut problem = Problem::new(JacobianMode::Sparse);
    let r_init = r_true * UnitQuaternion::from_euler_angles(0.05, -0.05, 0.08);
    let r_key = problem.add_variable(
        ManifoldType::SO3,
        DVector::from_column_slice(SO3::new(r_init).as_param_slice()),
    );
    let l_key = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![0.5]));
    for i in 0..20 {
        let vx = 2.0 + 0.1 * i as f64;
        let wz = 0.3 * (0.4 * i as f64).sin() + 0.1;
        let v_s = r_mat.transpose() * Vector3::new(vx, wz * lever, 0.0);
        let w_s = r_mat.transpose() * Vector3::new(0.0, 0.0, wz);
        problem.add_residual_block(
            &[r_key, l_key],
            Box::new(NonholonomicExtrinsicFactor::<SO3>::new(
                v_s, w_s, 0.05, 0.01,
            )?),
            None,
        )?;
    }
    let result = lm_solver(100).optimize(&mut problem)?;
    let r_hat = SO3::from_param_slice(result.parameters[r_key].as_param_slice()).quaternion();
    assert!((r_hat.inverse() * r_true).angle() < 1e-2);
    Ok(())
}

#[test]
fn extrinsic_lidar_plane_and_line_factors_recover_se3() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::lidar::{
        LidarExtrinsicFactor, LineExtrinsicFactor, PlaneExtrinsicFactor,
    };
    let x_true = SE3::from_translation_euler(0.12, -0.07, 0.21, 0.08, -0.11, 0.19);
    let normals = [
        Vector3::x(),
        Vector3::y(),
        Vector3::z(),
        Vector3::new(1.0, 1.0, 0.5).normalize(),
    ];
    let mut problem = Problem::new(JacobianMode::Sparse);
    let key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&x_true, [0.05, -0.04, 0.06, 0.03, -0.03, 0.04]),
    );
    let ref_pose = SE3::identity();
    for (k, n) in normals.iter().enumerate() {
        for j in 0..3 {
            let p_tgt = Vector3::new(
                1.0 + 0.4 * j as f64,
                0.3 * k as f64 - 0.5,
                2.0 + 0.2 * j as f64,
            );
            let p_w = x_true.act(&p_tgt, None, None);
            let offset = -n.dot(&p_w);
            problem.add_residual_block(
                &[key],
                Box::new(LidarExtrinsicFactor::<SE3>::new(
                    ref_pose.clone(),
                    p_tgt,
                    *n,
                    offset,
                    0.02,
                )?),
                None,
            )?;
            problem.add_residual_block(
                &[key],
                Box::new(PlaneExtrinsicFactor::<SE3>::new(
                    p_tgt,
                    Plane::new(*n, offset)?,
                    0.02,
                )?),
                None,
            )?;
        }
    }
    let dir = Vector3::new(1.0, 0.2, 0.0).normalize();
    let p_line = x_true.act(&Vector3::new(0.5, 0.8, 1.5), None, None);
    problem.add_residual_block(
        &[key],
        Box::new(LineExtrinsicFactor::<SE3>::new(
            Vector3::new(0.5, 0.8, 1.5),
            p_line,
            dir,
            0.02,
        )?),
        None,
    )?;
    let result = lm_solver(100).optimize(&mut problem)?;
    let hat = se3_of(result.parameters[key].as_param_slice());
    assert!((hat.translation() - x_true.translation()).norm() < 1e-4);
    Ok(())
}

#[test]
fn rig_and_reference_projection_factors_recover_pose() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::apex_sensor_models::camera::{CameraModel, PinholeCamera};
    use apex_solver::factors::visual::{ReferenceProjectionFactor, RigProjectionFactor};
    use nalgebra::{Matrix2xX, Matrix3xX};
    let intr = [420.0, 418.0, 320.0, 240.0];
    let cam = PinholeCamera::from(intr);
    let pose_true = SE3::from_translation_euler(0.05, -0.03, 1.2, 0.04, -0.05, 0.02);
    let extr_true = SE3::from_translation_euler(-0.12, 0.01, 0.02, 0.01, -0.02, 0.01);
    let pts = [
        Vector3::new(-0.2, -0.15, 0.0),
        Vector3::new(0.2, -0.15, 0.1),
        Vector3::new(0.2, 0.15, 0.0),
        Vector3::new(-0.2, 0.15, -0.1),
        Vector3::new(0.0, 0.0, 0.15),
    ];
    let mut lms = Matrix3xX::zeros(pts.len());
    let mut obs_ref = Matrix2xX::zeros(pts.len());
    let mut obs_rig = Matrix2xX::zeros(pts.len());
    for (i, p) in pts.iter().enumerate() {
        lms.set_column(i, p);
        let q = pose_true.act(p, None, None);
        let uv0 = cam.project(&q)?;
        let uv1 = cam.project(&extr_true.act(&q, None, None))?;
        obs_ref[(0, i)] = uv0.x;
        obs_ref[(1, i)] = uv0.y;
        obs_rig[(0, i)] = uv1.x;
        obs_rig[(1, i)] = uv1.y;
    }
    let mut problem = Problem::new(JacobianMode::Sparse);
    let p_key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&pose_true, [0.02, -0.02, 0.03, 0.02, -0.01, 0.02]),
    );
    let e_key = problem.add_variable(
        ManifoldType::SE3,
        nudge_se3(&extr_true, [0.01, -0.01, 0.01, 0.01, -0.01, 0.01]),
    );
    let i_key = problem.add_variable(ManifoldType::RN, DVector::from_column_slice(&intr));
    anchor_rn(&mut problem, i_key, &intr)?;
    anchor_se3(&mut problem, e_key, &extr_true)?;
    problem.add_residual_block(
        &[p_key, i_key],
        Box::new(ReferenceProjectionFactor::<PinholeCamera, SE3>::new(
            obs_ref,
            lms.clone(),
        )?),
        None,
    )?;
    problem.add_residual_block(
        &[p_key, e_key, i_key],
        Box::new(RigProjectionFactor::<PinholeCamera, SE3>::new(
            obs_rig, lms,
        )?),
        None,
    )?;
    let result = lm_solver(100).optimize(&mut problem)?;
    let hat = se3_of(result.parameters[p_key].as_param_slice());
    assert!((hat.translation() - pose_true.translation()).norm() < 1e-3);
    Ok(())
}

#[test]
fn scale_gravity_imu_factor_recovers_scale() -> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::apex_manifolds::so3::SO3;
    use apex_solver::factors::imu::{ImuMeasurement, ImuSensorReadings};

    let scale_true = 1.6_f64;
    let tilt = UnitQuaternion::from_euler_angles(0.01, -0.012, 0.0);
    let gravity = tilt * Vector3::new(0.0, 0.0, -imu_params().g);
    let accel = Vector3::new(0.35, -0.25, 0.1);
    let rate = Vector3::new(0.0, 0.0, 0.3);
    let attitude = |t: f64| UnitQuaternion::from_scaled_axis(rate * t);
    let metric_state = |t: f64| SE23::new(accel * (0.5 * t * t), accel * t, attitude(t));
    let visual_state = |t: f64| {
        let s = metric_state(t);
        SE23::new(
            s.translation() / scale_true,
            s.velocity() / scale_true,
            s.rotation_quaternion(),
        )
    };
    let key_times: Vec<f64> = (0..=4).map(|k| k as f64 * 0.5).collect();

    let mut problem = Problem::new(JacobianMode::Sparse);
    let rot_key = problem.add_variable(
        ManifoldType::SO3,
        DVector::from_column_slice(SO3::new(tilt).as_param_slice()),
    );
    for i in 0..3 {
        problem.fix_variable(rot_key, i)?;
    }
    let scale_key = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![1.1]));

    let mut keys = Vec::new();
    for &t in &key_times {
        let s = problem.add_variable(
            ManifoldType::SE23,
            DVector::from_column_slice(visual_state(t).as_param_slice()),
        );
        let b = problem.add_variable(ManifoldType::RN, DVector::zeros(6));
        for i in 0..9 {
            problem.fix_variable(s, i)?;
        }
        for i in 0..6 {
            problem.fix_variable(b, i)?;
        }
        keys.push((s, b));
    }

    for k in 0..keys.len() - 1 {
        let (t0, t1) = (key_times[k], key_times[k + 1]);
        let samples: Vec<ImuMeasurement> = (0..=300)
            .map(|i| {
                let t = t0 + (t1 - t0) * f64::from(i) / 300.0;
                ImuMeasurement::new(
                    t,
                    ImuSensorReadings {
                        gyroscopes: rate,
                        accelerometers: attitude(t).inverse() * (accel - gravity),
                    },
                )
            })
            .collect();
        let preint =
            ImuPreintegration::new(samples.into(), imu_params(), t0, t1, &SpeedAndBias::zeros());
        problem.add_residual_block(
            &[
                keys[k].0,
                keys[k].1,
                keys[k + 1].0,
                keys[k + 1].1,
                rot_key,
                scale_key,
            ],
            Box::new(se23::ScaleGravityImuFactor::new(
                se23::CombinedImuFactor::new(preint),
            )),
            None,
        )?;
    }

    let result = lm_solver(100).optimize(&mut problem)?;
    let scale_hat = result.parameters[scale_key].as_param_slice()[0];
    assert!(
        (scale_hat - scale_true).abs() < 1e-4,
        "recovered scale {scale_hat} vs {scale_true}"
    );
    Ok(())
}

#[test]
fn photometric_inverse_range_and_affine_prior_recover_affine()
-> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::visual::{
        AffinePriorFactor, GradientImage, PhotometricInverseRangeFactor, PhotometricPoint,
        PhotometricWeights,
    };
    use std::sync::Arc;

    let size = 128usize;
    let k = [120.0, 120.0, 64.0, 64.0];
    let z = 4.0;
    let texture = |x: f64, y: f64| {
        128.0 + 40.0 * (3.0 * x).sin() * (2.5 * y).cos() + 25.0 * (4.0 * x + 2.0 * y).sin()
    };

    let mut data = vec![[0.0f32; 3]; size * size];
    let intensity: Vec<f64> = (0..size * size)
        .map(|idx| {
            let px = (idx % size) as f64;
            let py = (idx / size) as f64;
            texture((px - k[2]) / k[0] * z, (py - k[3]) / k[1] * z)
        })
        .collect();
    for y in 0..size {
        for x in 0..size {
            let i = x + y * size;
            data[i][0] = intensity[i] as f32;
            if x > 0 && y > 0 && x + 1 < size && y + 1 < size {
                data[i][1] = (0.5 * (intensity[i + 1] - intensity[i - 1])) as f32;
                data[i][2] = (0.5 * (intensity[i + size] - intensity[i - size])) as f32;
            }
        }
    }
    let image = Arc::new(GradientImage::new(size, size, Arc::new(data))?);
    let offsets = [
        [0.0, -1.0],
        [-1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, -1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [1.0, 1.0],
    ];

    let mut problem = Problem::new(JacobianMode::Sparse);
    let host = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(SE3::identity().as_param_slice()),
    );
    let target = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(SE3::identity().as_param_slice()),
    );
    let extr = problem.add_variable(
        ManifoldType::SE3,
        DVector::from_column_slice(SE3::identity().as_param_slice()),
    );
    for v in [host, target, extr] {
        for i in 0..6 {
            problem.fix_variable(v, i)?;
        }
    }
    let aff_h = problem.add_variable(ManifoldType::RN, DVector::zeros(2));
    let aff_t = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![0.1, -5.0]));
    let scale = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![1.0]));
    anchor_rn(&mut problem, aff_h, &[0.0, 0.0])?;
    anchor_rn(&mut problem, scale, &[1.0])?;
    problem.add_residual_block(
        &[aff_t],
        Box::new(AffinePriorFactor::new(0.01, 0.001)?),
        None,
    )?;

    for (cx, cy) in [(54.0, 54.0), (64.0, 64.0), (74.0, 74.0), (54.0, 74.0)] {
        let mut colors = [0.0f32; 8];
        for (c, o) in colors.iter_mut().zip(offsets) {
            *c = texture((cx + o[0] - k[2]) / k[0] * z, (cy + o[1] - k[3]) / k[1] * z) as f32;
        }
        let bearing_z = 1.0 / Vector3::new((cx - k[2]) / k[0], (cy - k[3]) / k[1], 1.0).norm();
        let rho = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![bearing_z / z]));
        problem.fix_variable(rho, 0)?;
        let pt = PhotometricPoint {
            pixel: [cx, cy],
            offsets,
            colors,
            weights: [1.0; 8],
        };
        let factor = PhotometricInverseRangeFactor::<SE3>::new(
            pt,
            k,
            Arc::clone(&image),
            PhotometricWeights::default(),
        )?;
        problem.add_residual_block(
            &[host, target, extr, rho, aff_h, aff_t, scale],
            Box::new(factor),
            None,
        )?;
    }

    let result = lm_solver(100).optimize(&mut problem)?;
    let aff_t_hat = result.parameters[aff_t].as_param_slice();
    assert!(
        aff_t_hat[0].abs() < 1e-2 && aff_t_hat[1].abs() < 0.2,
        "{aff_t_hat:?}"
    );
    Ok(())
}

#[test]
fn wrapper_factors_and_marginal_prior_and_doppler_state_solve()
-> Result<(), Box<dyn std::error::Error>> {
    use apex_solver::factors::held::HeldBlocks;
    use apex_solver::factors::marginal::MarginalPriorFactorT;
    use apex_solver::factors::navigation::DopplerStateFactor;
    use apex_solver::factors::offset::RightOffset;
    use apex_solver::factors::pose::BetweenFactor;
    use apex_solver::factors::projected::ProjectedFactor;
    use nalgebra::DMatrix;

    // 1. HeldBlocks + RightOffset + ProjectedFactor on SE3 between constraint
    let anchor = SE3::from_translation_euler(1.0, 0.0, 0.0, 0.0, 0.0, 0.1);
    let delta_true = SE3::from_translation_euler(0.5, 0.2, 0.0, 0.0, 0.0, 0.05);
    let offset = SE3::from_translation_euler(0.1, 0.0, 0.0, 0.0, 0.0, 0.0);
    let pose_true =
        anchor
            .compose(&delta_true, None, None)
            .compose(&offset.inverse(None), None, None);

    let between = BetweenFactor::<SE3>::new(delta_true);
    let offset_between = RightOffset::new(between, 1, 6, offset)?;
    let held_between = HeldBlocks::new(
        offset_between,
        vec![6, 6],
        vec![Some(anchor.as_param_slice().to_vec()), None],
    )?;
    // Project out nothing (empty null directions slice) to exercise ProjectedFactor end-to-end.
    let projected = ProjectedFactor::new(held_between, &[])?;

    let mut prob1 = Problem::new(JacobianMode::Sparse);
    let x1 = prob1.add_variable(
        ManifoldType::SE3,
        nudge_se3(&pose_true, [0.15, -0.1, 0.05, 0.02, -0.02, 0.03]),
    );
    prob1.add_residual_block(&[x1], Box::new(projected), None)?;
    let res1 = lm_solver(50).optimize(&mut prob1)?;
    let hat1 = se3_of(res1.parameters[x1].as_param_slice());
    assert!((hat1.translation() - pose_true.translation()).norm() < 1e-6);

    // 2. MarginalPriorFactorT over two SE3 variables
    let a = SE3::from_translation_euler(0.2, -0.3, 0.1, 0.05, -0.04, 0.08);
    let b = SE3::from_translation_euler(1.0, 0.4, -0.2, -0.02, 0.06, -0.03);
    let mut prob2 = Problem::new(JacobianMode::Sparse);
    let ka = prob2.add_variable(
        ManifoldType::SE3,
        nudge_se3(&a, [0.1, -0.1, 0.05, 0.02, 0.0, 0.0]),
    );
    let kb = prob2.add_variable(
        ManifoldType::SE3,
        nudge_se3(&b, [-0.1, 0.1, -0.05, 0.0, 0.02, 0.0]),
    );
    let prior_t = MarginalPriorFactorT::<SE3>::new(
        vec![a.clone(), b.clone()],
        DMatrix::identity(12, 12) * 10.0,
        DVector::zeros(12),
    )?;
    prob2.add_residual_block(&[ka, kb], Box::new(prior_t), None)?;
    let res2 = lm_solver(50).optimize(&mut prob2)?;
    assert!(
        (se3_of(res2.parameters[ka].as_param_slice()).translation() - a.translation()).norm()
            < 1e-6
    );
    assert!(
        (se3_of(res2.parameters[kb].as_param_slice()).translation() - b.translation()).norm()
            < 1e-6
    );

    // 3. DopplerStateFactor::<SE23> recovers velocity from 4 satellites
    let pos_true = Vector3::new(0.0, 0.0, 0.0);
    let vel_true = Vector3::new(3.0, -2.0, 1.5);
    let state_true = SE23::new(pos_true, vel_true, UnitQuaternion::identity());
    let state_init = SE23::new(
        pos_true,
        Vector3::new(0.5, 0.5, -1.0),
        UnitQuaternion::identity(),
    );
    let mut prob3 = Problem::new(JacobianMode::Sparse);
    let ks = prob3.add_variable(
        ManifoldType::SE23,
        DVector::from_column_slice(state_init.as_param_slice()),
    );
    // Hold position + orientation (cols 0..6); leave velocity (cols 6..9) free.
    for i in 0..6 {
        prob3.fix_variable(ks, i)?;
    }
    let sats = [
        (
            Vector3::new(2.0e7, 0.0, 1.5e7),
            Vector3::new(100.0, -200.0, 50.0),
        ),
        (
            Vector3::new(-1.8e7, 1.2e7, 1.4e7),
            Vector3::new(-150.0, 300.0, -80.0),
        ),
        (
            Vector3::new(0.5e7, -2.1e7, 1.6e7),
            Vector3::new(250.0, 120.0, -200.0),
        ),
        (
            Vector3::new(-0.8e7, -1.0e7, 2.2e7),
            Vector3::new(-90.0, -140.0, 310.0),
        ),
    ];
    for (s_pos, s_vel) in sats {
        let f_hat = (s_pos - pos_true).normalize();
        let rho_dot = f_hat.dot(&(s_vel - vel_true));
        prob3.add_residual_block(
            &[ks],
            Box::new(DopplerStateFactor::<SE23>::new(s_pos, s_vel, rho_dot)),
            None,
        )?;
    }
    let res3 = lm_solver(50).optimize(&mut prob3)?;
    let s3_hat = SE23::from_param_slice(res3.parameters[ks].as_param_slice());
    assert!((s3_hat.velocity() - state_true.velocity()).norm() < 1e-5);
    Ok(())
}

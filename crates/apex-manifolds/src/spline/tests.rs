//! Every public Jacobian convention of the spline, checked against central
//! differences, plus continuity and the construction errors.

use super::*;
use crate::se3::SE3Tangent;
use crate::so3::{SO3, SO3Tangent};
use crate::{LieGroup, Tangent, se3::SE3};
use nalgebra::Vector3;
use nalgebra::Vector6;

const DT_NS: i64 = 10_000_000; // 10 ms
const NUM_KNOTS: usize = 14;

/// Deterministic xorshift generator for test fixtures.
struct XorShift(u64);

impl XorShift {
    fn next_unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    fn vector(&mut self, scale: f64) -> Vector3<f64> {
        Vector3::new(self.next_unit(), self.next_unit(), self.next_unit()) * scale
    }
}

/// Test-only error wrapper so tests can propagate with `?` while the
/// workspace-wide no-`unwrap`/no-`expect` contract stays intact.
#[derive(Debug)]
struct TestError(String);

impl core::fmt::Display for TestError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<SplineError> for TestError {
    fn from(e: SplineError) -> Self {
        TestError(e.to_string())
    }
}

/// A non-trivial smooth trajectory: each knot a bounded random walk in
/// rotation (≈±17°) and translation (±0.2 m).
fn random_spline() -> std::result::Result<Se3Spline<4>, TestError> {
    let mut spline = Se3Spline::<4>::new(DT_NS, 0, NUM_KNOTS)?;
    let mut rng = XorShift(0x1234_5678_9abc_def0);
    for i in 0..NUM_KNOTS {
        let rot = if i == 0 {
            SO3Tangent::new(Vector3::new(0.2, -0.1, 0.3)).exp(None)
        } else {
            let prev = spline.knot(i - 1)?.rotation_so3();
            prev.compose(&SO3Tangent::new(rng.vector(0.3)).exp(None), None, None)
        };
        let trans = if i == 0 {
            Vector3::new(0.1, 0.2, 0.3)
        } else {
            spline.knot(i - 1)?.translation() + rng.vector(0.2)
        };
        spline.set_knot(i, &SE3::from_translation_so3(trans, rot))?;
    }
    Ok(spline)
}

/// Apply an apex right-plus increment to a knot: `T ⊞ δ = T·Exp(δ)`.
fn knot_right_plus(spline: &mut Se3Spline<4>, i: usize, delta: &Vector6<f64>) -> Result<()> {
    let before = spline.knot(i)?;
    let tangent = SE3Tangent::new(
        Vector3::new(delta[0], delta[1], delta[2]),
        Vector3::new(delta[3], delta[4], delta[5]),
    );
    let stepped = before.plus(&tangent, None, None);
    spline.set_knot(i, &stepped)
}

#[test]
fn spline_is_continuous_across_segments() -> std::result::Result<(), TestError> {
    let spline = random_spline()?;
    // Knots are B-spline *control points*; the curve generally does not
    // pass through them. It must, however, be C0/C1/C2 across segment
    // boundaries — evaluated identically from either side.
    for k in 1..NUM_KNOTS - 5 {
        let boundary = k as i64 * DT_NS;
        let r_left = spline.so3_evaluate(boundary - 1)?;
        let r_right = spline.so3_evaluate(boundary)?;
        let d_rot = r_left
            .inverse(None)
            .compose(&r_right, None, None)
            .log(None)
            .coeffs();
        assert!(
            d_rot.norm() < 1e-6,
            "rotation C0 break at knot {k}: {d_rot:.2e}"
        );

        let p_left = spline.pos_evaluate(boundary - 1)?;
        let p_right = spline.pos_evaluate(boundary)?;
        assert!(
            (p_left - p_right).norm() < 1e-6,
            "position C0 break at knot {k}"
        );

        let v_left = spline.pos_velocity(boundary - 1)?;
        let v_right = spline.pos_velocity(boundary)?;
        assert!(
            (v_left - v_right).norm() < 1e-3,
            "position C1 break at knot {k}: {:?}",
            (v_left - v_right) * 1e3
        );
    }
    Ok(())
}

#[test]
fn fd_so3_evaluate_jacobian() -> std::result::Result<(), TestError> {
    let spline = random_spline()?;
    let t = 5 * DT_NS + DT_NS * 37 / 100;
    let (res, jac) = spline.so3_evaluate_jacobian(t)?;

    let eps = 1e-6;
    for k in 0..4 {
        for d in 0..3 {
            // Basalt-left rotation increment on knot k.
            let perturb = |sign: f64| -> std::result::Result<SO3, TestError> {
                let mut s = spline.clone();
                let idx = jac.start + k;
                let mut delta = [0.0f64; 6];
                delta[3 + d] = sign * eps;
                s.knot_plus_basalt(idx, &delta);
                s.so3_evaluate(t).map_err(TestError::from)
            };
            let r_plus = perturb(1.0)?;
            let r_minus = perturb(-1.0)?;

            // Left-multiplied result perturbation: res' = exp((Jδ)^)·res.
            let e_plus = r_plus
                .compose(&res.inverse(None), None, None)
                .log(None)
                .coeffs();
            let e_minus = r_minus
                .compose(&res.inverse(None), None, None)
                .log(None)
                .coeffs();
            let numeric = (e_plus - e_minus) / (2.0 * eps);
            let analytic = jac.d_val_d_knot[k].column(d).into_owned();
            assert!(
                (numeric - analytic).norm() < 1e-6,
                "so3 eval jac knot {k} col {d}: numeric {numeric:.6}, analytic {analytic:.6}"
            );
        }
    }
    Ok(())
}

#[test]
fn fd_so3_velocity_body_jacobian() -> std::result::Result<(), TestError> {
    let spline = random_spline()?;
    let t = 5 * DT_NS + DT_NS * 61 / 100;
    let (_, jac) = spline.so3_velocity_body_jacobian(t)?;

    let eps = 1e-6;
    for k in 0..4 {
        for d in 0..3 {
            let perturb = |sign: f64| -> std::result::Result<Vector3<f64>, TestError> {
                let mut s = spline.clone();
                let idx = jac.start + k;
                let mut delta = [0.0f64; 6];
                delta[3 + d] = sign * eps;
                s.knot_plus_basalt(idx, &delta);
                s.so3_velocity_body(t).map_err(TestError::from)
            };
            let v_plus = perturb(1.0)?;
            let v_minus = perturb(-1.0)?;
            let numeric = (v_plus - v_minus) / (2.0 * eps);
            let analytic = jac.d_val_d_knot[k].column(d).into_owned();
            assert!(
                (numeric - analytic).norm() < 1e-5,
                "gyro jac knot {k} col {d}: numeric {numeric:.6}, analytic {analytic:.6}"
            );
        }
    }
    Ok(())
}

#[test]
fn fd_pose_jacobian_apex() -> std::result::Result<(), TestError> {
    let spline = random_spline()?;
    let t = 5 * DT_NS + DT_NS * 42 / 100;
    let (pose, blocks) = spline.pose_jacobian_apex(t)?;
    let start = (t / DT_NS) as usize;

    let eps = 1e-6;
    for (k, block) in blocks.iter().enumerate() {
        for d in 0..6 {
            let perturb = |sign: f64| -> std::result::Result<SE3, TestError> {
                let mut s = spline.clone();
                let mut delta = Vector6::zeros();
                delta[d] = sign * eps;
                knot_right_plus(&mut s, start + k, &delta)?;
                s.pose(t).map_err(TestError::from)
            };
            let pose_plus = perturb(1.0)?;
            let pose_minus = perturb(-1.0)?;

            // Result perturbation in the apex right-plus sense:
            // pose' = pose·Exp(ε) → ε = log(pose⁻¹·pose').
            let e_plus = pose.inverse(None).compose(&pose_plus, None, None).log(None);
            let e_minus = pose
                .inverse(None)
                .compose(&pose_minus, None, None)
                .log(None);
            let drho = (e_plus.rho() - e_minus.rho()) / (2.0 * eps);
            let dtheta = (e_plus.theta() - e_minus.theta()) / (2.0 * eps);

            let analytic_rho = Vector3::new(block[(0, d)], block[(1, d)], block[(2, d)]);
            let analytic_theta = Vector3::new(block[(3, d)], block[(4, d)], block[(5, d)]);
            assert!(
                (drho - analytic_rho).norm() < 1e-5,
                "pose apex jac knot {k} col {d} (rho):\n numeric {drho}\n analytic {analytic_rho}"
            );
            assert!(
                (dtheta - analytic_theta).norm() < 1e-5,
                "pose apex jac knot {k} col {d} (theta):\n numeric {dtheta}\n analytic {analytic_theta}"
            );
        }
    }
    Ok(())
}

#[test]
fn fd_d_pose_d_t_apex() -> std::result::Result<(), TestError> {
    // A gentle trajectory: the central difference below has O(dt²·jerk)
    // error, and the default random walk is far too stiff for it.
    let mut spline = Se3Spline::<4>::new(DT_NS, 0, NUM_KNOTS)?;
    let mut rng = XorShift(0xfeed_5959);
    for i in 0..NUM_KNOTS {
        let rot = if i == 0 {
            SO3Tangent::new(Vector3::new(0.1, 0.0, 0.0)).exp(None)
        } else {
            let prev = spline.knot(i - 1)?.rotation_so3();
            prev.compose(&SO3Tangent::new(rng.vector(0.02)).exp(None), None, None)
        };
        let trans = if i == 0 {
            Vector3::new(0.1, 0.2, 0.3)
        } else {
            spline.knot(i - 1)?.translation() + rng.vector(0.005)
        };
        spline.set_knot(i, &SE3::from_translation_so3(trans, rot))?;
    }
    let t = 5 * DT_NS + DT_NS * 55 / 100;
    let d = spline.d_pose_d_t_apex(t)?;

    // Central difference over ±0.1 ms: T(t−dt)⁻¹·T(t+dt) ≈ Exp(ε·2dt).
    let dt_ns = 100_000i64;
    let dt = 1e-4;
    let pose_plus = spline.pose(t + dt_ns)?;
    let pose_minus = spline.pose(t - dt_ns)?;
    let delta = pose_minus
        .inverse(None)
        .compose(&pose_plus, None, None)
        .log(None);
    let numeric_rho = delta.rho() / (2.0 * dt);
    let numeric_theta = delta.theta() / (2.0 * dt);

    let analytic_rho = Vector3::new(d[0], d[1], d[2]);
    let analytic_theta = Vector3::new(d[3], d[4], d[5]);
    assert!(
        (numeric_rho - analytic_rho).norm() < 1e-4,
        "d_pose_d_t rho: {numeric_rho} vs {analytic_rho}"
    );
    assert!(
        (numeric_theta - analytic_theta).norm() < 1e-4,
        "d_pose_d_t theta: {numeric_theta} vs {analytic_theta}"
    );
    Ok(())
}

/// A knot index past the end is an error, not an index panic.
#[test]
fn an_out_of_range_knot_is_an_error() -> std::result::Result<(), TestError> {
    let mut spline = Se3Spline::<4>::new(DT_NS, 0, NUM_KNOTS)?;
    assert!(matches!(
        spline.set_knot(NUM_KNOTS, &SE3::identity()),
        Err(SplineError::KnotOutOfRange {
            index: NUM_KNOTS,
            num_knots: NUM_KNOTS
        })
    ));
    assert!(matches!(
        spline.knot(NUM_KNOTS + 3),
        Err(SplineError::KnotOutOfRange { index, .. }) if index == NUM_KNOTS + 3
    ));
    spline.set_knot(NUM_KNOTS - 1, &SE3::identity())?;
    spline.knot(0)?;
    Ok(())
}

#[test]
fn invalid_construction_names_the_offending_value() {
    assert!(matches!(
        Se3Spline::<4>::new(0, 0, 8),
        Err(SplineError::NonPositiveInterval { dt_ns: 0 })
    ));
    assert!(matches!(
        Se3Spline::<4>::new(DT_NS, 0, 3),
        Err(SplineError::TooFewKnots {
            num_knots: 3,
            order: 4
        })
    ));
}

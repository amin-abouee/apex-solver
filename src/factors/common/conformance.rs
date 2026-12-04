//! Conformance harness: every factor's analytic Jacobian against the canonical
//! central difference, for any group it admits.
//!
//! A [`Block`] is one variable of a factor: its parameter vector, its tangent
//! dimension and how the group retracts a tangent step onto it. The check
//! perturbs each tangent axis of each block by `±STEP`, differences the
//! residuals and compares with the `linearize` Jacobian column by column.

use apex_manifolds::{LieGroup, Tangent};
use faer::mat::MatMut;

use crate::factors::Factor;

/// Central-difference step on the tangent space.
pub(crate) const STEP: f64 = 1e-6;

type Retract = Box<dyn Fn(&[f64], &[f64]) -> Vec<f64>>;

/// One variable of a factor under test.
pub(crate) struct Block {
    params: Vec<f64>,
    dof: usize,
    retract: Retract,
}

impl Block {
    /// A block on the Lie group `G`, retracted with `right_plus`.
    pub(crate) fn lie<G: LieGroup + 'static>(value: &G) -> Self {
        Self {
            params: value.as_param_slice().to_vec(),
            dof: value.tangent_dim(),
            retract: Box::new(|params, step| {
                let base = G::from_param_slice(params);
                let tangent = <G::TangentVector as Tangent<G>>::from_slice(step);
                base.right_plus(&tangent, None, None)
                    .as_param_slice()
                    .to_vec()
            }),
        }
    }

    /// A Euclidean block, retracted by addition.
    pub(crate) fn euclidean(values: &[f64]) -> Self {
        Self {
            params: values.to_vec(),
            dof: values.len(),
            retract: Box::new(|params, step| params.iter().zip(step).map(|(p, d)| p + d).collect()),
        }
    }

    fn moved(&self, axis: usize, delta: f64) -> Vec<f64> {
        let mut step = vec![0.0; self.dof];
        step[axis] = delta;
        (self.retract)(&self.params, &step)
    }
}

/// The residual and column-major Jacobian of `factor` at `params`.
pub(crate) fn evaluate<F: Factor + ?Sized>(factor: &F, params: &[&[f64]]) -> (Vec<f64>, Vec<f64>) {
    let (rows, cols) = factor.jacobian_shape();
    let mut residual = vec![0.0; factor.residual_dim()];
    let mut jacobian = vec![0.0; rows * cols];
    factor.linearize(
        params,
        &mut residual,
        Some(MatMut::from_column_major_slice_mut(
            &mut jacobian,
            rows,
            cols,
        )),
    );
    (residual, jacobian)
}

fn residual_at<F: Factor + ?Sized>(factor: &F, params: &[Vec<f64>]) -> Vec<f64> {
    let views: Vec<&[f64]> = params.iter().map(Vec::as_slice).collect();
    let mut residual = vec![0.0; factor.residual_dim()];
    factor.linearize(&views, &mut residual, None);
    residual
}

/// Largest absolute difference between the analytic Jacobian and the central
/// difference over all columns, or a message naming the first shape mismatch.
///
/// # Errors
///
/// The factor's Jacobian shape disagrees with the blocks' tangent dimensions.
pub(crate) fn max_jacobian_error<F: Factor + ?Sized>(
    factor: &F,
    blocks: &[Block],
) -> Result<f64, String> {
    let (rows, cols) = factor.jacobian_shape();
    let dofs: usize = blocks.iter().map(|b| b.dof).sum();
    if cols != dofs {
        return Err(format!("jacobian has {cols} columns, blocks span {dofs}"));
    }
    let views: Vec<&[f64]> = blocks.iter().map(|b| b.params.as_slice()).collect();
    let (_, analytic) = evaluate(factor, &views);
    let base: Vec<Vec<f64>> = blocks.iter().map(|b| b.params.clone()).collect();

    let mut worst = 0.0f64;
    let mut column = 0;
    for (index, block) in blocks.iter().enumerate() {
        for axis in 0..block.dof {
            let mut plus = base.clone();
            plus[index] = block.moved(axis, STEP);
            let mut minus = base.clone();
            minus[index] = block.moved(axis, -STEP);
            let up = residual_at(factor, &plus);
            let down = residual_at(factor, &minus);
            for row in 0..rows {
                let numeric = (up[row] - down[row]) / (2.0 * STEP);
                worst = worst.max((numeric - analytic[column * rows + row]).abs());
            }
            column += 1;
        }
    }
    Ok(worst)
}

/// Assert the analytic Jacobian matches the central difference within `tol`.
///
/// # Errors
///
/// A shape mismatch, or an error above `tol` (reported with its size).
pub(crate) fn finite_diff_jacobian_parity<F: Factor + ?Sized>(
    factor: &F,
    blocks: &[Block],
    tol: f64,
) -> Result<(), String> {
    let worst = max_jacobian_error(factor, blocks)?;
    if worst < tol {
        Ok(())
    } else {
        Err(format!("max Jacobian error {worst:.3e} exceeds {tol:.1e}"))
    }
}

/// Assert two factors give bit-equal residuals and Jacobians at `params`.
///
/// # Errors
///
/// The first differing entry, or a shape difference.
pub(crate) fn bit_parity<A: Factor + ?Sized, B: Factor + ?Sized>(
    old: &A,
    new: &B,
    params: &[&[f64]],
) -> Result<(), String> {
    if old.jacobian_shape() != new.jacobian_shape() {
        return Err("jacobian shapes differ".into());
    }
    let (r_old, j_old) = evaluate(old, params);
    let (r_new, j_new) = evaluate(new, params);
    let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    if !same(&r_old, &r_new) {
        return Err("residuals differ".into());
    }
    if !same(&j_old, &j_new) {
        return Err("jacobians differ".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::pose::{BetweenFactor, PriorFactor};
    use apex_manifolds::se2::SE2;
    use apex_manifolds::se3::SE3;
    use apex_manifolds::se23::SE23;
    use apex_manifolds::sgal3::SGal3;
    use apex_manifolds::sim3::Sim3;
    use apex_manifolds::so2::SO2;
    use apex_manifolds::so3::SO3;

    /// A pose a fixed small step from the identity. Random poses can put a
    /// landmark on or behind a camera plane, where the central difference
    /// loses more than the tolerance and a projection test fails on some draws.
    fn near_identity<G: LieGroup>(step: f64) -> G {
        let tangent = vec![step; G::random().tangent_dim()];
        <G::TangentVector as Tangent<G>>::from_slice(&tangent).exp(None)
    }

    const TOL: f64 = 1e-5;

    /// Runs `check` on up to three independent random draws and passes on the
    /// first that conforms. The residual is a logarithm, so a draw whose
    /// relative rotation lands within the step of the ±π cut (about one in ten
    /// thousand) differences across the discontinuity and fails by a large
    /// margin; a wrong Jacobian fails every draw.
    fn on_any_draw(mut check: impl FnMut() -> Result<(), String>) -> Result<(), String> {
        let mut last = check();
        for _ in 0..2 {
            if last.is_ok() {
                break;
            }
            last = check();
        }
        last
    }

    fn between_parity<G: LieGroup + Send + Sync + 'static>() -> Result<(), String> {
        on_any_draw(|| {
            let factor = BetweenFactor::new(G::random());
            let a = G::random();
            let b = G::random();
            finite_diff_jacobian_parity(&factor, &[Block::lie(&a), Block::lie(&b)], TOL)
                .map_err(|e| format!("{}: {e}", G::NAME))
        })
    }

    fn prior_parity<G: LieGroup + Send + Sync + 'static>() -> Result<(), String> {
        on_any_draw(|| {
            let factor = PriorFactor::new(G::random());
            let x = G::random();
            finite_diff_jacobian_parity(&factor, &[Block::lie(&x)], TOL)
                .map_err(|e| format!("{}: {e}", G::NAME))
        })
    }

    #[test]
    fn between_factor_conforms_on_every_group() -> Result<(), String> {
        between_parity::<SO2>()?;
        between_parity::<SE2>()?;
        between_parity::<SO3>()?;
        between_parity::<SE3>()?;
        between_parity::<SE23>()?;
        between_parity::<SGal3>()?;
        between_parity::<Sim3>()
    }

    #[test]
    fn prior_factor_conforms_on_every_group() -> Result<(), String> {
        prior_parity::<SO2>()?;
        prior_parity::<SE2>()?;
        prior_parity::<SO3>()?;
        prior_parity::<SE3>()?;
        prior_parity::<SE23>()?;
        prior_parity::<SGal3>()?;
        prior_parity::<Sim3>()
    }

    #[test]
    fn a_wrong_jacobian_is_caught() {
        struct Wrong;
        impl Factor for Wrong {
            fn linearize(&self, p: &[&[f64]], r: &mut [f64], j: Option<MatMut<'_, f64>>) {
                r[0] = p[0][0] * p[0][0];
                if let Some(mut j) = j {
                    *j.rb_mut().get_mut(0, 0) = 1.0;
                }
            }
            fn residual_dim(&self) -> usize {
                1
            }
            fn jacobian_shape(&self) -> (usize, usize) {
                (1, 1)
            }
        }
        use faer::prelude::ReborrowMut;
        let result = finite_diff_jacobian_parity(&Wrong, &[Block::euclidean(&[3.0])], TOL);
        assert!(result.is_err());
    }

    #[test]
    fn bit_parity_accepts_identical_and_rejects_different_factors() -> Result<(), String> {
        let relative = SE3::random();
        let a = SE3::random();
        let b = SE3::random();
        let params: [&[f64]; 2] = [a.as_param_slice(), b.as_param_slice()];
        let first = BetweenFactor::new(relative.clone());
        bit_parity(&first, &BetweenFactor::new(relative), &params)?;
        match bit_parity(&first, &BetweenFactor::new(SE3::random()), &params) {
            Ok(()) => Err("different measurements compared equal".into()),
            Err(_) => Ok(()),
        }
    }

    mod lidar {
        use super::*;
        use crate::factors::lidar::{
            GicpFactor, IcpFactor, LidarEdgeFactor, Plane, PointToPlaneFactor, PoseToPointFactor,
            PrecomputedPlane,
        };
        use apex_manifolds::capability::ActsOnPoints3;
        use nalgebra::{Matrix3, Vector3};

        const POINT: [f64; 3] = [0.4, -0.7, 2.0];

        fn pair<G: ActsOnPoints3 + 'static>() -> [Block; 2] {
            [Block::lie(&G::random()), Block::euclidean(&POINT)]
        }

        fn two<G: ActsOnPoints3 + 'static>() -> [Block; 2] {
            [Block::lie(&G::random()), Block::lie(&G::random())]
        }

        fn conforms<G: ActsOnPoints3 + Send + Sync + 'static>() -> Result<(), String> {
            let name = |e: String| format!("{}: {e}", G::NAME);
            let plane = Plane::new(Vector3::new(0.2, 0.3, 0.9), -0.5).map_err(|e| e.to_string())?;
            let cov = Matrix3::identity() * 0.05;
            finite_diff_jacobian_parity(
                &PoseToPointFactor::<G>::new(Vector3::new(1.0, 2.0, 3.0)),
                &pair::<G>(),
                TOL,
            )
            .map_err(name)?;
            finite_diff_jacobian_parity(&PointToPlaneFactor::<G>::new(plane), &pair::<G>(), TOL)
                .map_err(name)?;
            let gicp =
                GicpFactor::<G>::new(Vector3::new(1.0, 2.0, 3.0), cov, cov, Matrix3::identity())
                    .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(&gicp, &pair::<G>(), TOL).map_err(name)?;
            let icp = IcpFactor::<G, _>::new(
                PrecomputedPlane::new(Vector3::new(0.0, 0.0, 1.0), Vector3::new(0.1, 0.2, 1.0))
                    .map_err(|e| e.to_string())?,
                Vector3::new(0.3, 0.1, -0.4),
                0.05,
            );
            finite_diff_jacobian_parity(&icp, &two::<G>(), TOL).map_err(name)?;
            let edge = LidarEdgeFactor::<G>::new_isotropic(
                Vector3::new(0.3, 0.1, -0.4),
                Vector3::new(0.0, 0.5, 0.0),
                Vector3::new(1.0, 0.2, 0.1),
                0.05,
            );
            finite_diff_jacobian_parity(&edge, &two::<G>(), TOL).map_err(name)
        }

        #[test]
        fn the_lidar_correspondence_factors_conform_on_every_admitted_group() -> Result<(), String>
        {
            conforms::<SO3>()?;
            conforms::<SE3>()?;
            conforms::<SE23>()?;
            conforms::<Sim3>()
        }
    }

    mod ranging {
        use super::*;
        use crate::factors::ranging::range::{
            BearingRangeFactor, PosePointRangeFactor, PosePoseRangeFactor,
        };
        use apex_manifolds::capability::{ActsOnPoints3, HasTranslation3};
        use nalgebra::Vector3;

        fn range_conforms<G: HasTranslation3 + Send + Sync + 'static>() -> Result<(), String> {
            let name = |e: String| format!("{}: {e}", G::NAME);
            let landmark = [3.0, -2.0, 5.0];
            finite_diff_jacobian_parity(
                &PosePoseRangeFactor::<G>::new(2.5),
                &[Block::lie(&G::random()), Block::lie(&G::random())],
                TOL,
            )
            .map_err(name)?;
            finite_diff_jacobian_parity(
                &PosePointRangeFactor::<G>::new(2.5),
                &[Block::lie(&G::random()), Block::euclidean(&landmark)],
                TOL,
            )
            .map_err(name)
        }

        fn bearing_range_conforms<G: ActsOnPoints3 + Send + Sync + 'static>() -> Result<(), String>
        {
            let landmark = [3.0, -2.0, 5.0];
            let both = BearingRangeFactor::<G>::new(Vector3::new(0.2, 0.1, 1.0), 4.0)
                .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(
                &both,
                &[Block::lie(&G::random()), Block::euclidean(&landmark)],
                TOL,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        #[test]
        fn the_range_factors_conform_on_every_admitted_group() -> Result<(), String> {
            range_conforms::<SE3>()?;
            range_conforms::<SE23>()?;
            range_conforms::<Sim3>()?;
            range_conforms::<SGal3>()?;
            bearing_range_conforms::<SO3>()?;
            bearing_range_conforms::<SE3>()?;
            bearing_range_conforms::<SE23>()?;
            bearing_range_conforms::<Sim3>()
        }
    }

    mod navigation {
        use super::*;
        use crate::factors::imu::{
            ImuMeasurement, ImuParameters, ImuPreintegration, ImuSensorReadings, SpeedAndBias,
        };
        use crate::factors::navigation::{
            AttitudeFactor, BarometricFactor, DopplerFactor, DopplerStateFactor, GpsAsyncFactor,
            GpsFactor, Position3, Velocity3,
        };
        use apex_manifolds::capability::{ActsOnPoints3, HasRotation, HasTranslation3, RigidPose};
        use nalgebra::Vector3;

        fn barometric_conforms<G: HasTranslation3 + Send + Sync + 'static>() -> Result<(), String> {
            finite_diff_jacobian_parity(
                &BarometricFactor::<G>::new(3.0),
                &[Block::lie(&G::random()), Block::euclidean(&[0.4])],
                TOL,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        fn attitude_conforms<G: HasRotation + Send + Sync + 'static>() -> Result<(), String> {
            let attitude = AttitudeFactor::<G>::new(
                Vector3::new(0.0, 0.0, -1.0),
                Vector3::new(0.1, 0.2, -1.0),
            )
            .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(&attitude, &[Block::lie(&G::random())], TOL)
                .map_err(|e| format!("{}: {e}", G::NAME))
        }

        fn gps_conforms<G: ActsOnPoints3 + Send + Sync + 'static>() -> Result<(), String> {
            let gps = GpsFactor::<G>::new_isotropic(
                Vector3::new(3.0, 1.0, -2.0),
                Vector3::new(0.1, 0.0, 0.2),
                0.5,
            );
            finite_diff_jacobian_parity(
                &gps,
                &[Block::lie(&G::random()), Block::lie(&G::random())],
                TOL,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        fn doppler_conforms<G: Position3 + Velocity3 + Send + Sync + 'static>() -> Result<(), String>
        {
            let satellite = Vector3::new(40.0, -25.0, 60.0);
            let velocity = Vector3::new(1.5, 2.0, -0.5);
            let name = |e: String| format!("{}: {e}", <G as LieGroup>::NAME);
            let state = near_identity::<G>(0.3);
            finite_diff_jacobian_parity(
                &DopplerStateFactor::<G>::new(satellite, velocity, 0.7),
                &[Block::lie(&state)],
                TOL,
            )
            .map_err(name)?;
            finite_diff_jacobian_parity(
                &DopplerFactor::<G, G>::new(satellite, velocity, 0.7),
                &[Block::lie(&state), Block::lie(&near_identity::<G>(-0.2))],
                TOL,
            )
            .map_err(name)
        }

        fn gps_async_conforms<G, F>() -> Result<(), String>
        where
            G: RigidPose + Send + Sync + 'static,
            F: ActsOnPoints3 + Send + Sync + 'static,
        {
            let params = ImuParameters {
                g: 9.81,
                ..ImuParameters::default()
            };
            let samples: Vec<ImuMeasurement> = (0..=20)
                .map(|i| {
                    ImuMeasurement::new(
                        f64::from(i) * 0.005,
                        ImuSensorReadings {
                            gyroscopes: Vector3::new(0.1, -0.2, 0.3),
                            accelerometers: Vector3::new(0.4, 0.2, 9.7),
                        },
                    )
                })
                .collect();
            let preintegration =
                ImuPreintegration::try_new(samples, params, 0.0, 0.1, &SpeedAndBias::zeros())
                    .map_err(|e| e.to_string())?;
            let factor = GpsAsyncFactor::<G, F>::new_isotropic(
                Vector3::new(3.0, 1.0, -2.0),
                Vector3::new(0.1, 0.0, 0.2),
                0.5,
                preintegration,
            );
            finite_diff_jacobian_parity(
                &factor,
                &[
                    Block::lie(&near_identity::<G>(0.2)),
                    Block::euclidean(&[0.3, -0.1, 0.2, 0.01, -0.02, 0.01, 0.05, 0.02, -0.03]),
                    Block::lie(&near_identity::<F>(0.15)),
                ],
                1e-4,
            )
            .map_err(|e| format!("{} in {}: {e}", G::NAME, F::NAME))
        }

        #[test]
        fn doppler_factors_conform_on_kinematic_groups() -> Result<(), String> {
            doppler_conforms::<SE23>()?;
            doppler_conforms::<SGal3>()
        }

        #[test]
        fn asynchronous_gps_conforms_with_any_frame_group() -> Result<(), String> {
            gps_async_conforms::<SE23, SE3>()?;
            gps_async_conforms::<SE23, SE23>()?;
            gps_async_conforms::<SE3, Sim3>()?;
            gps_async_conforms::<SE3, SO3>()
        }

        #[test]
        fn the_navigation_factors_conform_on_every_admitted_group() -> Result<(), String> {
            barometric_conforms::<SE3>()?;
            barometric_conforms::<SE23>()?;
            barometric_conforms::<Sim3>()?;
            barometric_conforms::<SGal3>()?;
            attitude_conforms::<SO3>()?;
            attitude_conforms::<SE3>()?;
            attitude_conforms::<SE23>()?;
            attitude_conforms::<Sim3>()?;
            attitude_conforms::<SGal3>()?;
            gps_conforms::<SO3>()?;
            gps_conforms::<SE3>()?;
            gps_conforms::<SE23>()?;
            gps_conforms::<Sim3>()
        }
    }

    mod motion {
        use super::*;
        use crate::factors::motion::{
            NonholonomicExtrinsicFactor, NonholonomicFactor, PlanarMotionFactor, ZeroVelocityFactor,
        };
        use apex_manifolds::capability::{HasRotation, HasTranslation3, HasVelocity};
        use nalgebra::Vector3;

        fn velocity_conforms<G: HasVelocity + Send + Sync + 'static>() -> Result<(), String> {
            let name = |e: String| format!("{}: {e}", G::NAME);
            finite_diff_jacobian_parity(
                &ZeroVelocityFactor::<G>::new(),
                &[Block::lie(&G::random())],
                TOL,
            )
            .map_err(name)?;
            finite_diff_jacobian_parity(
                &NonholonomicFactor::<G>::new(),
                &[Block::lie(&G::random())],
                TOL,
            )
            .map_err(name)
        }

        fn planar_conforms<G: HasRotation + HasTranslation3 + Send + Sync + 'static>()
        -> Result<(), String> {
            finite_diff_jacobian_parity(
                &PlanarMotionFactor::<G>::new(0.3),
                &[Block::lie(&G::random())],
                TOL,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        fn extrinsic_conforms<G: HasRotation + Send + Sync + 'static>() -> Result<(), String> {
            let factor = NonholonomicExtrinsicFactor::<G>::new(
                Vector3::new(3.2, -0.4, 0.2),
                Vector3::new(0.05, -0.08, 0.35),
                0.05,
                0.01,
            )
            .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(
                &factor,
                &[Block::lie(&G::random()), Block::euclidean(&[0.75])],
                TOL,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        /// `SGal3` was out of reach of the `SE23`-only code; the capability
        /// bound admits it.
        #[test]
        fn velocity_constraints_conform_on_se23_and_sgal3() -> Result<(), String> {
            velocity_conforms::<SE23>()?;
            velocity_conforms::<SGal3>()
        }

        #[test]
        fn planar_motion_conforms_on_every_admitted_group() -> Result<(), String> {
            planar_conforms::<SE3>()?;
            planar_conforms::<SE23>()?;
            planar_conforms::<Sim3>()?;
            planar_conforms::<SGal3>()
        }

        #[test]
        fn nonholonomic_extrinsic_conforms_on_every_admitted_group() -> Result<(), String> {
            extrinsic_conforms::<SO3>()?;
            extrinsic_conforms::<SE3>()?;
            extrinsic_conforms::<SE23>()?;
            extrinsic_conforms::<Sim3>()?;
            extrinsic_conforms::<SGal3>()
        }
    }

    mod rotation_and_epipolar {
        use super::*;
        use crate::factors::imu::{GyroOptions, GyroSeries};
        use crate::factors::pose::RotationClosureFactor;
        use crate::factors::visual::{
            EssentialMatrixConstraint, EssentialMatrixFactor, SampsonEssentialFactor,
        };
        use apex_manifolds::capability::{HasRotation, HasTranslation3};
        use nalgebra::{UnitQuaternion, Vector3};
        use std::sync::Arc;

        fn epipolar_conforms<G: HasRotation + HasTranslation3 + Send + Sync + 'static>()
        -> Result<(), String> {
            let name = |e: String| format!("{}: {e}", G::NAME);
            let pose = near_identity::<G>(0.25);
            let p1 = vec![
                Vector3::new(0.1, -0.2, 2.0),
                Vector3::new(-0.3, 0.25, 2.5),
                Vector3::new(0.2, 0.15, 3.0),
            ];
            let p2 = vec![
                Vector3::new(0.2, -0.1, 2.2),
                Vector3::new(-0.2, 0.3, 2.4),
                Vector3::new(0.3, 0.2, 3.1),
            ];
            let b1: Vec<Vector3<f64>> = p1.iter().map(|v| v.normalize()).collect();
            let b2: Vec<Vector3<f64>> = p2.iter().map(|v| v.normalize()).collect();

            let algebraic = EssentialMatrixFactor::<G>::new(p1, p2).map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(&algebraic, &[Block::lie(&pose)], TOL).map_err(name)?;

            let constraint =
                EssentialMatrixConstraint::<G>::new(SO3::identity(), Vector3::new(0.6, 0.3, -0.4))
                    .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(&constraint, &[Block::lie(&pose)], TOL).map_err(name)?;

            let sampson = SampsonEssentialFactor::<G>::new(b1, b2).map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(&sampson, &[Block::lie(&pose)], TOL).map_err(name)
        }

        fn closure_conforms<G: HasRotation + Send + Sync + 'static>() -> Result<(), String> {
            let hz = 200.0;
            let times: Vec<f64> = (0..600).map(|k| k as f64 / hz).collect();
            let rates: Vec<Vector3<f64>> = times
                .iter()
                .map(|&t| {
                    Vector3::new(
                        0.8 * (1.2 * t).sin(),
                        0.7 * (0.9 * t + 0.5).cos(),
                        0.6 * (1.7 * t).sin(),
                    )
                })
                .collect();
            let gyro = Arc::new(
                GyroSeries::from_rates(&times, &rates, GyroOptions::default())
                    .map_err(|e| e.to_string())?,
            );
            let factor = RotationClosureFactor::<G>::new(
                gyro,
                1.0,
                1.05,
                UnitQuaternion::from_euler_angles(0.1, -0.15, 0.2),
                0.05,
            )
            .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(
                &factor,
                &[
                    Block::lie(&near_identity::<G>(0.15)),
                    Block::euclidean(&[0.01, -0.02, 0.015]),
                    Block::euclidean(&[0.01]),
                ],
                1e-4,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        #[test]
        fn epipolar_factors_conform_on_every_admitted_group() -> Result<(), String> {
            epipolar_conforms::<SE3>()?;
            epipolar_conforms::<SE23>()?;
            epipolar_conforms::<Sim3>()?;
            epipolar_conforms::<SGal3>()
        }

        #[test]
        fn rotation_closure_conforms_on_every_admitted_group() -> Result<(), String> {
            closure_conforms::<SO3>()?;
            closure_conforms::<SE3>()?;
            closure_conforms::<SE23>()?;
            closure_conforms::<Sim3>()?;
            closure_conforms::<SGal3>()
        }
    }
    mod camera {
        use super::*;
        use crate::factors::visual::projection::ProjectionFactor;
        use crate::factors::{BundleAdjustment, OnlyPose};
        use apex_manifolds::capability::ActsOnPoints3;
        use apex_sensor_models::camera::PinholeCamera;
        use nalgebra::{Matrix2xX, Vector2};

        fn projection_conforms<G: ActsOnPoints3 + Send + Sync + 'static>() -> Result<(), String> {
            let camera = PinholeCamera::from([500.0, 500.0, 320.0, 240.0]);
            let observations =
                Matrix2xX::from_columns(&[Vector2::new(300.0, 250.0), Vector2::new(350.0, 200.0)]);
            let landmarks = [0.2, -0.1, 4.0, -0.3, 0.2, 5.0];
            let name = |e: String| format!("{}: {e}", G::NAME);
            let pose = near_identity::<G>(0.05);

            finite_diff_jacobian_parity(
                &ProjectionFactor::<_, BundleAdjustment, G>::new(observations.clone(), camera),
                &[Block::lie(&pose), Block::euclidean(&landmarks)],
                TOL,
            )
            .map_err(name)?;

            let landmark_matrix = nalgebra::Matrix3xX::from_column_slice(&landmarks);
            finite_diff_jacobian_parity(
                &ProjectionFactor::<_, OnlyPose, G>::new(observations, camera)
                    .with_fixed_landmarks(landmark_matrix),
                &[Block::lie(&pose)],
                TOL,
            )
            .map_err(|e| format!("{}: {e}", G::NAME))
        }

        #[test]
        fn projection_conforms_on_every_admitted_group() -> Result<(), String> {
            projection_conforms::<SO3>()?;
            projection_conforms::<SE3>()?;
            projection_conforms::<SE23>()?;
            projection_conforms::<Sim3>()
        }
    }
    mod rigid {
        use super::*;
        use crate::factors::visual::{
            InverseDepthBearingFactor, InverseDepthPlaneFactor, InverseRangeProjectionFactor,
        };
        use apex_manifolds::capability::RigidPose;
        use apex_sensor_models::camera::PinholeCamera;
        use nalgebra::{Vector2, Vector3};

        fn inverse_depth_conforms<G: RigidPose + Send + Sync + 'static>() -> Result<(), String> {
            let host = near_identity::<G>(0.02);
            let observer = near_identity::<G>(0.05);
            let extrinsic = near_identity::<SE3>(0.03);
            let blocks = [
                Block::lie(&host),
                Block::lie(&observer),
                Block::lie(&extrinsic),
                Block::euclidean(&[0.4]),
            ];
            let name = |e: String| format!("{}: {e}", G::NAME);
            let plane = InverseDepthPlaneFactor::<G>::new(
                Vector3::new(0.1, -0.05, 1.0),
                Vector2::new(0.1, 0.0),
            );
            finite_diff_jacobian_parity(&plane, &blocks, TOL).map_err(name)?;
            let bearing = InverseDepthBearingFactor::<G>::new_isotropic(
                Vector3::new(0.1, -0.05, 1.0),
                Vector3::new(0.12, 0.02, 1.0),
                0.01,
            )
            .map_err(|e| e.to_string())?;
            finite_diff_jacobian_parity(&bearing, &blocks, TOL)
                .map_err(|e| format!("{}: {e}", G::NAME))?;
            let pixel = InverseRangeProjectionFactor::<G, PinholeCamera>::new(
                Vector3::new(0.1, -0.05, 1.0),
                Vector2::new(330.0, 250.0),
                1.0,
            )
            .map_err(|e| e.to_string())?;
            let moving = [
                Block::lie(&host),
                Block::lie(&observer),
                Block::lie(&extrinsic),
                Block::lie(&near_identity::<SE3>(0.04)),
                Block::euclidean(&[0.4]),
                Block::euclidean(&[500.0, 500.0, 320.0, 240.0]),
            ];
            finite_diff_jacobian_parity(&pixel, &moving, TOL)
                .map_err(|e| format!("{}: {e}", G::NAME))
        }

        #[test]
        fn inverse_depth_factors_conform_on_every_rigid_pose() -> Result<(), String> {
            inverse_depth_conforms::<SE3>()?;
            inverse_depth_conforms::<SE23>()
        }
    }
}

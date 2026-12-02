//! The two SE_2(3) IMU factors.
//!
//! Both express an inertial interval directly on [`SE23`], the group whose
//! element *is* a navigation state `(R, t, v)`. A keyframe is one variable, and
//! the optimizer's update is an `SE23` right-plus, so the pose/velocity
//! coupling the IMU actually produces is handled by the group rather than by
//! bookkeeping across separate pose and velocity blocks.
//!
//! | Factor | Residual | Blocks |
//! |---|---|---|
//! | [`ImuFactor`] | 9D `[ρ, θ, ν]` | `(SE23, SE23, bias)` |
//! | [`CombinedImuFactor`] | 15D `[ρ, θ, ν, bg, ba]` | `(SE23, bias, SE23, bias)` |
//!
//! They differ in how bias evolution is modelled. [`ImuFactor`] shares one bias
//! variable across the interval and leaves the random walk to a separate edge
//! ([`bias_random_walk`](crate::factors::imu::bias::bias_random_walk));
//! [`CombinedImuFactor`] takes a bias per keyframe and puts the walk in its
//! trailing six rows, so it needs no companion edge. Using both at once would
//! count that uncertainty twice.
//!
//! Every derivative below comes from `SE23`'s own operations — `right_plus`,
//! `right_minus`, `compose`, `inverse`/`adjoint` all report their Jacobians in
//! the group's right convention.

use apex_manifolds::rn::Rn;
use apex_manifolds::se23::{Matrix9, SE23, SE23Tangent};
use apex_manifolds::{LieGroup, Tangent};
use nalgebra::{Matrix3, SMatrix, SVector, Vector2, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
use crate::factors::imu::SpeedAndBiasExt;
use crate::factors::imu::common::{kinematic_to_t0, split_bias, write_jacobian};
use crate::factors::imu::{IMU_CALIBRATION_DIM, ImuPreintegration};

/// Tangent derivatives of one interval evaluation.
struct IntervalJacobians {
    /// `∂r/∂state_i`.
    d_state_i: Matrix9<f64>,
    /// `∂r/∂state_j`.
    d_state_j: Matrix9<f64>,
    /// `∂r/∂[b_g, b_a]`, through the first-order bias correction.
    d_bias: SMatrix<f64, 9, 6>,
}

/// Evaluate the interval residual and (when `compute_jacobian` is `true`) its
/// `SE23`-tangent derivatives.
///
/// ```text
/// gc_i = SE23(t_i + v_i·Δt − ½g·Δt², v_i − g·Δt, R_i)   gravity-corrected
/// r    = (gc_i⁻¹ ∘ state_j) ⊟ (Δ ⊞ correction(b))
/// ```
///
/// Folding gravity into the state (rather than the residual) is what lets the
/// comparison against the preintegrated delta be a plain `SE23` right-minus.
fn evaluate(
    preint: &ImuPreintegration,
    state_i: &SE23,
    state_j: &SE23,
    b_g: Vector3<f64>,
    b_a: Vector3<f64>,
    compute_jacobian: bool,
) -> (SVector<f64, 9>, Option<IntervalJacobians>) {
    let dt = preint.delta_t();
    let gravity = Vector3::new(0.0, 0.0, preint.imu_params().g);
    let v_i = state_i.velocity();

    let gc_i = SE23::new(
        state_i.translation() + v_i * dt - 0.5 * gravity * dt * dt,
        v_i - gravity * dt,
        state_i.rotation_quaternion(),
    );
    let predicted = gc_i.inverse(None).compose(state_j, None, None);

    // First-order correction of the preintegrated delta for the current bias.
    // `ImuPreintegration` accumulates `Δp`, `Δv`, and their bias Jacobians in
    // the body frame at `t0`, whereas `SE23::right_plus` multiplies the
    // translation and velocity tangent increments by `ΔR`. Rotate frame-`t0`
    // position/velocity derivatives by `ΔRᵀ` and use the right-tangent rotation
    // derivative `dtheta_db_g = −ΔRᵀ · dalpha_db_g` so `Δ ⊞_right correction`
    // matches re-preintegration at `(b_g, b_a)` to first order for arbitrary
    // inter-keyframe rotations `ΔR`.
    let reference = preint.speed_and_biases_ref();
    let db_g = b_g - reference.gyro_bias();
    let db_a = b_a - reference.accel_bias();
    let rt = preint.delta_q().inverse().to_rotation_matrix().into_inner();
    let dtheta_dbg = preint.dtheta_db_g();

    if !compute_jacobian {
        let correction = SE23Tangent::new(
            rt * (preint.dp_db_g() * db_g - preint.dp_db_a() * db_a),
            dtheta_dbg * db_g,
            rt * (preint.dv_db_g() * db_g - preint.dv_db_a() * db_a),
        );
        let delta = preint.delta_se23().right_plus(&correction, None, None);
        let tangent = predicted.right_minus(&delta, None, None);
        return (
            SVector::<f64, 9>::from_column_slice(tangent.as_slice()),
            None,
        );
    }

    let dp_dbg_local = rt * preint.dp_db_g();
    let dp_dba_local = -(rt * preint.dp_db_a());
    let dv_dbg_local = rt * preint.dv_db_g();
    let dv_dba_local = -(rt * preint.dv_db_a());

    let correction = SE23Tangent::new(
        dp_dbg_local * db_g + dp_dba_local * db_a,
        dtheta_dbg * db_g,
        dv_dbg_local * db_g + dv_dba_local * db_a,
    );

    let mut d_delta_d_correction = Matrix9::zeros();
    let delta = preint
        .delta_se23()
        .right_plus(&correction, None, Some(&mut d_delta_d_correction));

    let mut d_r_d_predicted = Matrix9::zeros();
    let mut d_r_d_delta = Matrix9::zeros();
    let tangent = predicted.right_minus(&delta, Some(&mut d_r_d_predicted), Some(&mut d_r_d_delta));

    // ∂predicted/∂gc_i for the left argument of a between-style composition.
    let d_predicted_d_gc = -predicted.inverse(None).adjoint();

    // gc_i shares state_i's rotation and shifts translation/velocity by gravity
    // terms only, so to first order (δρ, δθ, δν) ↦ (δρ + Δt·δν, δθ, δν) — a
    // constant lift, independent of the linearization point.
    let mut d_gc_d_state_i = Matrix9::identity();
    d_gc_d_state_i
        .fixed_view_mut::<3, 3>(0, 6)
        .copy_from(&(Matrix3::identity() * dt));

    // The correction enters as [ρ, θ, ν] blocks in `Δ`'s right tangent space.
    let mut d_correction_d_bias = SMatrix::<f64, 9, 6>::zeros();
    d_correction_d_bias
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&dp_dbg_local);
    d_correction_d_bias
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&dtheta_dbg);
    d_correction_d_bias
        .fixed_view_mut::<3, 3>(6, 0)
        .copy_from(&dv_dbg_local);
    d_correction_d_bias
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&dp_dba_local);
    d_correction_d_bias
        .fixed_view_mut::<3, 3>(6, 3)
        .copy_from(&dv_dba_local);

    (
        SVector::<f64, 9>::from_column_slice(tangent.as_slice()),
        Some(IntervalJacobians {
            d_state_i: d_r_d_predicted * d_predicted_d_gc * d_gc_d_state_i,
            d_state_j: d_r_d_predicted,
            d_bias: d_r_d_delta * d_delta_d_correction * d_correction_d_bias,
        }),
    )
}

// ─────────────────────────────────────────────────────────────────────────────

/// IMU factor over two `SE23` states with a shared bias.
///
/// # Residual (9D)
///
/// ```text
/// r = sqrt_info · [ ρ (3)   position
///                   θ (3)   rotation
///                   ν (3) ] velocity
/// ```
///
/// Bias enters only through the first-order correction of the preintegrated
/// delta, so one bias variable covers the interval; its evolution between
/// keyframes belongs to a
/// [`bias_random_walk`](crate::factors::imu::bias::bias_random_walk) edge.
/// Weighting therefore uses the measurement-noise-only 9×9 information — the
/// random-walk terms live in that edge instead.
///
/// # Parameter layout (3 blocks, 24 minimal DOF)
///
/// ```text
/// params[0]: SE23 state i — 10D, 9 DOF
/// params[1]: SE23 state j — 10D, 9 DOF
/// params[2]: imu bias     — 6D [bg, ba], shared by both keyframes
/// ```
pub struct ImuFactor {
    preintegration: ImuPreintegration,
}

impl ImuFactor {
    /// Create the factor from a completed preintegration.
    #[must_use]
    pub fn new(preintegration: ImuPreintegration) -> Self {
        Self { preintegration }
    }

    /// Access the underlying preintegration.
    pub fn preintegration(&self) -> &ImuPreintegration {
        &self.preintegration
    }
}

impl Factor for ImuFactor {
    /// Columns: `[state_i(9) | state_j(9) | bias(6)]`.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let preint = &self.preintegration;
        let state_i = SE23::from_param_slice(params[0]);
        let state_j = SE23::from_param_slice(params[1]);
        let (b_g, b_a) = split_bias(params[2]);

        let (interval_residual, interval_jac) =
            evaluate(preint, &state_i, &state_j, b_g, b_a, jacobian.is_some());
        let to_t0 = kinematic_to_t0(preint);
        let sqrt_info = preint.kinematic_square_root_information() * to_t0;
        residual.copy_from_slice((sqrt_info * interval_residual).as_slice());

        let (Some(mut jac), Some(j)) = (jacobian, interval_jac) else {
            return;
        };

        let mut full = SMatrix::<f64, 9, 24>::zeros();
        full.fixed_view_mut::<9, 9>(0, 0).copy_from(&j.d_state_i);
        full.fixed_view_mut::<9, 9>(0, 9).copy_from(&j.d_state_j);
        full.fixed_view_mut::<9, 6>(0, 18).copy_from(&j.d_bias);

        write_jacobian(&(sqrt_info * full), &mut jac);
    }

    fn residual_dim(&self) -> usize {
        9
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (9, 24)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "SE23ImuFactor";
        expect_count(variables, 3, FACTOR)?;
        expect_manifold(variables[0], 0, SE23::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, SE23::NAME, FACTOR)?;
        expect_manifold(variables[2], 2, Rn::NAME, FACTOR)?;
        expect_size(variables[2], 2, 6, FACTOR)
    }
}

// ─────────────────────────────────────────────────────────────────────────────

/// IMU factor over two `SE23` states with a bias per keyframe.
///
/// # Residual (15D)
///
/// ```text
/// r = sqrt_info · [ ρ (3)     position
///                   θ (3)     rotation
///                   ν (3)     velocity
///                   r_bg (3)  gyro bias walk
///                   r_ba (3) ] accel bias walk
/// ```
///
/// The trailing six rows are the Gauss–Markov bias random walk, so this factor
/// needs no companion bias edge — and adding one would count that uncertainty
/// twice. Weighting uses the full 15×15 information, which includes the
/// random-walk covariance.
///
/// # Parameter layout (4 blocks, 30 minimal DOF)
///
/// ```text
/// params[0]: SE23 state i — 10D, 9 DOF    params[2]: SE23 state j — 10D, 9 DOF
/// params[1]: imu bias i   — 6D [bg, ba]   params[3]: imu bias j   — 6D
/// ```
pub struct CombinedImuFactor {
    preintegration: ImuPreintegration,
}

impl CombinedImuFactor {
    /// Create the factor from a completed preintegration.
    #[must_use]
    pub fn new(preintegration: ImuPreintegration) -> Self {
        Self { preintegration }
    }

    /// Access the underlying preintegration.
    pub fn preintegration(&self) -> &ImuPreintegration {
        &self.preintegration
    }
}

impl Factor for CombinedImuFactor {
    /// Columns: `[state_i(9) | bias_i(6) | state_j(9) | bias_j(6)]`.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let preint = &self.preintegration;
        let state_i = SE23::from_param_slice(params[0]);
        let (b_g_i, b_a_i) = split_bias(params[1]);
        let state_j = SE23::from_param_slice(params[2]);
        let (b_g_j, b_a_j) = split_bias(params[3]);

        let (interval_residual, interval_jac) =
            evaluate(preint, &state_i, &state_j, b_g_i, b_a_i, jacobian.is_some());
        let to_t0 = kinematic_to_t0(preint);

        // Rotate frame-t1 kinematic residuals into frame t0 and use `b_j - b_i`
        // so the 15D vector matches the exact frame and cross-covariance sign
        // of `ImuPreintegration::p_delta` (`e_t0 = [δp, δα, δv, δb_g, δb_a]`).
        let mut raw = SVector::<f64, 15>::zeros();
        raw.fixed_rows_mut::<9>(0)
            .copy_from(&(to_t0 * interval_residual));
        raw.fixed_rows_mut::<3>(9).copy_from(&(b_g_j - b_g_i));
        raw.fixed_rows_mut::<3>(12).copy_from(&(b_a_j - b_a_i));

        let sqrt_info = preint.square_root_information();
        residual.copy_from_slice((sqrt_info * raw).as_slice());

        let (Some(mut jac), Some(j)) = (jacobian, interval_jac) else {
            return;
        };

        let identity = Matrix3::identity();
        let mut full = SMatrix::<f64, 15, 30>::zeros();
        full.fixed_view_mut::<9, 9>(0, 0)
            .copy_from(&(to_t0 * j.d_state_i));
        full.fixed_view_mut::<9, 6>(0, 9)
            .copy_from(&(to_t0 * j.d_bias));
        full.fixed_view_mut::<9, 9>(0, 15)
            .copy_from(&(to_t0 * j.d_state_j));
        // The kinematic rows do not depend on bias_j.
        full.fixed_view_mut::<3, 3>(9, 9).copy_from(&(-identity));
        full.fixed_view_mut::<3, 3>(9, 24).copy_from(&identity);
        full.fixed_view_mut::<3, 3>(12, 12).copy_from(&(-identity));
        full.fixed_view_mut::<3, 3>(12, 27).copy_from(&identity);

        write_jacobian(&(sqrt_info * full), &mut jac);
    }

    fn residual_dim(&self) -> usize {
        15
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (15, 30)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "SE23CombinedImuFactor";
        expect_count(variables, 4, FACTOR)?;
        expect_manifold(variables[0], 0, SE23::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, Rn::NAME, FACTOR)?;
        expect_size(variables[1], 1, 6, FACTOR)?;
        expect_manifold(variables[2], 2, SE23::NAME, FACTOR)?;
        expect_manifold(variables[3], 3, Rn::NAME, FACTOR)?;
        expect_size(variables[3], 3, 6, FACTOR)
    }
}

// ─────────────────────────────────────────────────────────────────────────────

/// Combined `SE23` IMU factor with shared global 26-DoF IMU calibration block
/// `[gm(9), s_a(3), acc_cross(3), acc_align(3), gyro_temp(3), bias_temp(3), time_offset(2)]`
/// on `R²⁶` and a shared 3-DoF `world_gravity` vector on `R³`:
///
/// - `calib[0..9]`   row-major 3×3 gyro scale/misalignment `G` in `ω_cal += G·ω_raw`
/// - `calib[9..12]`  3D diagonal accel scale `s_a` in `a_cal += s_a ⊙ a_raw`
/// - `calib[12..15]` 3D symmetric off-diagonal accel shear `[c_xy, c_xz, c_yz]`
/// - `calib[15..18]` 3D skew-symmetric accel-to-gyro misalignment `ar` in `a_cal += ar × a_raw`
/// - `calib[18..21]` 3D thermal gyro scale slope `gt` in `ω_cal += ΔT · (gt ⊙ ω_raw)`
/// - `calib[21..24]` 3D thermal gyro bias RW slope `bt` in `r_bg = b_g_j − b_g_i − ΔT_ij · bt`
/// - `calib[24..26]` 2D `[dt_cam_imu, dt_acc_gyro]` clock offsets \[s\]
///
/// # Parameter layout (6 blocks, 59 minimal DOF)
///
/// ```text
/// params[0]: SE23 state i   — 10D, 9 DOF
/// params[1]: imu bias i     — 6D [bg, ba]
/// params[2]: SE23 state j   — 10D, 9 DOF
/// params[3]: imu bias j     — 6D [bg, ba]
/// params[4]: imu calib      — 26D
/// params[5]: world gravity  — 3D [+up specific force, nominally (0, 0, g)]
/// ```
pub struct CalibratedCombinedImuFactor {
    preintegration: ImuPreintegration,
}

impl CalibratedCombinedImuFactor {
    /// Create the factor from a completed preintegration.
    #[must_use]
    pub fn new(preintegration: ImuPreintegration) -> Self {
        Self { preintegration }
    }

    /// Access the underlying preintegration.
    pub fn preintegration(&self) -> &ImuPreintegration {
        &self.preintegration
    }
}

impl Factor for CalibratedCombinedImuFactor {
    /// Columns: `[state_i(9) | bias_i(6) | state_j(9) | bias_j(6) | calib(26) | gravity(3)]`.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let preint = &self.preintegration;
        let state_i = SE23::from_param_slice(params[0]);
        let (b_g_i, b_a_i) = split_bias(params[1]);
        let state_j = SE23::from_param_slice(params[2]);
        let (b_g_j, b_a_j) = split_bias(params[3]);
        let calib = params[4];
        let gravity = Vector3::new(params[5][0], params[5][1], params[5][2]);

        let cref = preint.calib_ref();
        let mut dgm = SVector::<f64, 9>::zeros();
        for row in 0..3 {
            for col in 0..3 {
                dgm[3 * row + col] = calib[3 * row + col] - cref.gyro_matrix[(row, col)];
            }
        }
        let vec3_at =
            |offset: usize| Vector3::new(calib[offset], calib[offset + 1], calib[offset + 2]);
        let dsa = vec3_at(9) - cref.accel_scale;
        let dcross = vec3_at(12) - cref.accel_cross;
        let dalign = vec3_at(15) - cref.accel_align;
        let dgt = vec3_at(18) - cref.gyro_temp;
        let bias_temp = vec3_at(21);
        let dtm = Vector2::new(calib[24], calib[25]) - cref.time_offset;

        let dt = preint.delta_t();
        let v_i = state_i.velocity();
        let gc_i = SE23::new(
            state_i.translation() + v_i * dt - 0.5 * gravity * dt * dt,
            v_i - gravity * dt,
            state_i.rotation_quaternion(),
        );
        let predicted = gc_i.inverse(None).compose(&state_j, None, None);

        let reference = preint.speed_and_biases_ref();
        let db_g = b_g_i - reference.gyro_bias();
        let db_a = b_a_i - reference.accel_bias();

        let rt = preint.delta_q().inverse().to_rotation_matrix().into_inner();
        let dtheta_dbg = preint.dtheta_db_g();

        let delta_temp = preint.delta_temp();
        let to_t0 = kinematic_to_t0(preint);
        let sqrt_info = preint.square_root_information();
        let want_jac = jacobian.is_some();

        let (correction, calib_locals) = if want_jac {
            // Map frame-t0 position/velocity bias & calibration perturbations into
            // SE23 right-tangent coordinates at `delta_q` via `ΔRᵀ`.
            let dp_dbg_local = rt * preint.dp_db_g();
            let dp_dba_local = -(rt * preint.dp_db_a());
            let dv_dbg_local = rt * preint.dv_db_g();
            let dv_dba_local = -(rt * preint.dv_db_a());

            let dp_dgm_local = rt * preint.dp_dgm();
            let dp_dsa_local = rt * preint.dp_dsa();
            let dp_dcross_local = rt * preint.dp_dacc_cross();
            let dp_dalign_local = rt * preint.dp_dacc_align();
            let dp_dgt_local = rt * preint.dp_dgt();
            let dp_dtm_local = rt * preint.dp_dtm();

            let dv_dgm_local = rt * preint.dv_dgm();
            let dv_dsa_local = rt * preint.dv_dsa();
            let dv_dcross_local = rt * preint.dv_dacc_cross();
            let dv_dalign_local = rt * preint.dv_dacc_align();
            let dv_dgt_local = rt * preint.dv_dgt();
            let dv_dtm_local = rt * preint.dv_dtm();

            let corr = SE23Tangent::new(
                dp_dbg_local * db_g
                    + dp_dba_local * db_a
                    + dp_dgm_local * dgm
                    + dp_dsa_local * dsa
                    + dp_dcross_local * dcross
                    + dp_dalign_local * dalign
                    + dp_dgt_local * dgt
                    + dp_dtm_local * dtm,
                dtheta_dbg * db_g
                    + preint.dtheta_dgm() * dgm
                    + preint.dtheta_dgt() * dgt
                    + preint.dtheta_dtm() * dtm,
                dv_dbg_local * db_g
                    + dv_dba_local * db_a
                    + dv_dgm_local * dgm
                    + dv_dsa_local * dsa
                    + dv_dcross_local * dcross
                    + dv_dalign_local * dalign
                    + dv_dgt_local * dgt
                    + dv_dtm_local * dtm,
            );
            (
                corr,
                Some((
                    dp_dbg_local,
                    dp_dba_local,
                    dv_dbg_local,
                    dv_dba_local,
                    dp_dgm_local,
                    dp_dsa_local,
                    dp_dcross_local,
                    dp_dalign_local,
                    dp_dgt_local,
                    dp_dtm_local,
                    dv_dgm_local,
                    dv_dsa_local,
                    dv_dcross_local,
                    dv_dalign_local,
                    dv_dgt_local,
                    dv_dtm_local,
                )),
            )
        } else {
            let dp_t0 = preint.dp_db_g() * db_g - preint.dp_db_a() * db_a
                + preint.dp_dgm() * dgm
                + preint.dp_dsa() * dsa
                + preint.dp_dacc_cross() * dcross
                + preint.dp_dacc_align() * dalign
                + preint.dp_dgt() * dgt
                + preint.dp_dtm() * dtm;
            let dv_t0 = preint.dv_db_g() * db_g - preint.dv_db_a() * db_a
                + preint.dv_dgm() * dgm
                + preint.dv_dsa() * dsa
                + preint.dv_dacc_cross() * dcross
                + preint.dv_dacc_align() * dalign
                + preint.dv_dgt() * dgt
                + preint.dv_dtm() * dtm;
            let corr = SE23Tangent::new(
                rt * dp_t0,
                dtheta_dbg * db_g
                    + preint.dtheta_dgm() * dgm
                    + preint.dtheta_dgt() * dgt
                    + preint.dtheta_dtm() * dtm,
                rt * dv_t0,
            );
            (corr, None)
        };

        let mut d_delta_d_correction = Matrix9::zeros();
        let delta = preint.delta_se23().right_plus(
            &correction,
            None,
            want_jac.then_some(&mut d_delta_d_correction),
        );

        let mut d_r_d_predicted = Matrix9::zeros();
        let mut d_r_d_delta = Matrix9::zeros();
        let tangent = predicted.right_minus(
            &delta,
            want_jac.then_some(&mut d_r_d_predicted),
            want_jac.then_some(&mut d_r_d_delta),
        );

        let tangent_vec = SVector::<f64, 9>::from_column_slice(tangent.as_slice());
        let mut raw = SVector::<f64, 15>::zeros();
        raw.fixed_rows_mut::<9>(0).copy_from(&(to_t0 * tangent_vec));
        raw.fixed_rows_mut::<3>(9)
            .copy_from(&(b_g_j - b_g_i - delta_temp * bias_temp));
        raw.fixed_rows_mut::<3>(12).copy_from(&(b_a_j - b_a_i));

        residual.copy_from_slice((sqrt_info * raw).as_slice());

        let (
            Some(mut jac),
            Some((
                dp_dbg_local,
                dp_dba_local,
                dv_dbg_local,
                dv_dba_local,
                dp_dgm_local,
                dp_dsa_local,
                dp_dcross_local,
                dp_dalign_local,
                dp_dgt_local,
                dp_dtm_local,
                dv_dgm_local,
                dv_dsa_local,
                dv_dcross_local,
                dv_dalign_local,
                dv_dgt_local,
                dv_dtm_local,
            )),
        ) = (jacobian, calib_locals)
        else {
            return;
        };

        let d_predicted_d_gc = -predicted.inverse(None).adjoint();
        let mut d_gc_d_state_i = Matrix9::identity();
        d_gc_d_state_i
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&(Matrix3::identity() * dt));
        let d_state_i = d_r_d_predicted * d_predicted_d_gc * d_gc_d_state_i;

        let ri_t = state_i.rotation_so3().rotation_matrix().transpose();
        let mut d_gc_d_gravity = SMatrix::<f64, 9, 3>::zeros();
        d_gc_d_gravity
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(-0.5 * dt * dt * ri_t));
        d_gc_d_gravity
            .fixed_view_mut::<3, 3>(6, 0)
            .copy_from(&(-dt * ri_t));
        let d_gravity = d_r_d_predicted * d_predicted_d_gc * d_gc_d_gravity;

        let d_r_d_corr = d_r_d_delta * d_delta_d_correction;

        let mut d_correction_d_bias = SMatrix::<f64, 9, 6>::zeros();
        d_correction_d_bias
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&dp_dbg_local);
        d_correction_d_bias
            .fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&dtheta_dbg);
        d_correction_d_bias
            .fixed_view_mut::<3, 3>(6, 0)
            .copy_from(&dv_dbg_local);
        d_correction_d_bias
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&dp_dba_local);
        d_correction_d_bias
            .fixed_view_mut::<3, 3>(6, 3)
            .copy_from(&dv_dba_local);

        let mut d_correction_d_calib = SMatrix::<f64, 9, IMU_CALIBRATION_DIM>::zeros();
        d_correction_d_calib
            .fixed_view_mut::<3, 9>(0, 0)
            .copy_from(&dp_dgm_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(0, 9)
            .copy_from(&dp_dsa_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(0, 12)
            .copy_from(&dp_dcross_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(0, 15)
            .copy_from(&dp_dalign_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(0, 18)
            .copy_from(&dp_dgt_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 2>(0, 24)
            .copy_from(&dp_dtm_local);

        d_correction_d_calib
            .fixed_view_mut::<3, 9>(3, 0)
            .copy_from(preint.dtheta_dgm());
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(3, 18)
            .copy_from(preint.dtheta_dgt());
        d_correction_d_calib
            .fixed_view_mut::<3, 2>(3, 24)
            .copy_from(preint.dtheta_dtm());

        d_correction_d_calib
            .fixed_view_mut::<3, 9>(6, 0)
            .copy_from(&dv_dgm_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(6, 9)
            .copy_from(&dv_dsa_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(6, 12)
            .copy_from(&dv_dcross_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(6, 15)
            .copy_from(&dv_dalign_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 3>(6, 18)
            .copy_from(&dv_dgt_local);
        d_correction_d_calib
            .fixed_view_mut::<3, 2>(6, 24)
            .copy_from(&dv_dtm_local);

        let identity = Matrix3::identity();
        let mut full = SMatrix::<f64, 15, { 30 + IMU_CALIBRATION_DIM + 3 }>::zeros();
        full.fixed_view_mut::<9, 9>(0, 0)
            .copy_from(&(to_t0 * d_state_i));
        full.fixed_view_mut::<9, 6>(0, 9)
            .copy_from(&(to_t0 * d_r_d_corr * d_correction_d_bias));
        full.fixed_view_mut::<9, 9>(0, 15)
            .copy_from(&(to_t0 * d_r_d_predicted));
        full.fixed_view_mut::<9, IMU_CALIBRATION_DIM>(0, 30)
            .copy_from(&(to_t0 * d_r_d_corr * d_correction_d_calib));
        full.fixed_view_mut::<9, 3>(0, 30 + IMU_CALIBRATION_DIM)
            .copy_from(&(to_t0 * d_gravity));
        full.fixed_view_mut::<3, 3>(9, 9).copy_from(&(-identity));
        full.fixed_view_mut::<3, 3>(9, 24).copy_from(&identity);
        full.fixed_view_mut::<3, 3>(9, 30 + 21)
            .copy_from(&(-identity * delta_temp));
        full.fixed_view_mut::<3, 3>(12, 12).copy_from(&(-identity));
        full.fixed_view_mut::<3, 3>(12, 27).copy_from(&identity);

        write_jacobian(&(sqrt_info * full), &mut jac);
    }

    fn residual_dim(&self) -> usize {
        15
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (15, 30 + IMU_CALIBRATION_DIM + 3)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "CalibratedCombinedImuFactor";
        expect_count(variables, 6, FACTOR)?;
        expect_manifold(variables[0], 0, SE23::NAME, FACTOR)?;
        expect_manifold(variables[1], 1, Rn::NAME, FACTOR)?;
        expect_size(variables[1], 1, 6, FACTOR)?;
        expect_manifold(variables[2], 2, SE23::NAME, FACTOR)?;
        expect_manifold(variables[3], 3, Rn::NAME, FACTOR)?;
        expect_size(variables[3], 3, 6, FACTOR)?;
        expect_manifold(variables[4], 4, Rn::NAME, FACTOR)?;
        expect_size(variables[4], 4, IMU_CALIBRATION_DIM, FACTOR)?;
        expect_manifold(variables[5], 5, Rn::NAME, FACTOR)?;
        expect_size(variables[5], 5, 3, FACTOR)
    }
}

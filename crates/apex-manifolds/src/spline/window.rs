//! [`SegmentWindow`]: the knots of one segment at one local time, and every
//! value and Jacobian the spline evaluates from them.

use nalgebra::{Matrix3, Matrix6, Vector3};

use crate::{LieGroup, Tangent, se3::SE3, so3::SO3, so3::SO3Tangent};

use super::coefficients::{base_coefficients, base_coeffs_with_time, blending_matrix};
use super::{PoseJacobian, RdJacobian, So3Jacobian};

/// The `ORDER` knots one segment depends on, at one local time `u`:
/// everything the value and derivative formulas read, on the stack, with
/// each relative rotation `log(R_i⁻¹·R_{i+1})` taken once.
///
/// [`Se3Spline`](super::Se3Spline) evaluates through it; continuous-time
/// spline factors build one straight from the knot variables they are handed,
/// so a factor evaluation neither allocates a scratch spline nor repeats a
/// logarithm.
pub struct SegmentWindow<const ORDER: usize> {
    /// Index of the first knot within its spline (reported by the
    /// Jacobian carriers).
    start: usize,
    u: f64,
    pow_inv_dt: [f64; ORDER],
    so3: [SO3; ORDER],
    pos: [Vector3<f64>; ORDER],
    /// `delta[i] = log(R_i⁻¹·R_{i+1})` for `i < ORDER − 1`; the last entry
    /// is unused.
    delta: [Vector3<f64>; ORDER],
}

impl<const ORDER: usize> SegmentWindow<ORDER> {
    const BLENDING_CUM: [[f64; ORDER]; ORDER] = blending_matrix::<ORDER, true>();
    const BLENDING_RD: [[f64; ORDER]; ORDER] = blending_matrix::<ORDER, false>();
    const BASE: [[f64; ORDER]; ORDER] = base_coefficients::<ORDER>();

    /// The window over `knots` (the segment's `ORDER` knots, in order) at
    /// `offset_ns` into a segment `dt_ns` long; `None` for a non-positive
    /// interval or an offset outside `[0, dt_ns)`.
    pub fn from_knots(knots: [&SE3; ORDER], dt_ns: i64, offset_ns: i64) -> Option<Self> {
        if dt_ns <= 0 || !(0..dt_ns).contains(&offset_ns) {
            return None;
        }
        Some(Self::new(
            0,
            offset_ns,
            dt_ns,
            knots.map(SE3::rotation_so3),
            knots.map(SE3::translation),
        ))
    }

    pub(super) fn new(
        start: usize,
        offset_ns: i64,
        dt_ns: i64,
        so3: [SO3; ORDER],
        pos: [Vector3<f64>; ORDER],
    ) -> Self {
        let inv = 1e9 / dt_ns as f64;
        let mut pow_inv_dt = [1.0f64; ORDER];
        for n in 1..ORDER {
            pow_inv_dt[n] = pow_inv_dt[n - 1] * inv;
        }
        let mut delta = [Vector3::zeros(); ORDER];
        for (i, d) in delta.iter_mut().enumerate().take(ORDER - 1) {
            *d = so3[i]
                .inverse(None)
                .compose(&so3[i + 1], None, None)
                .log(None)
                .coeffs();
        }
        Self {
            start,
            u: offset_ns as f64 / dt_ns as f64,
            pow_inv_dt,
            so3,
            pos,
            delta,
        }
    }

    /// `blending · [1 u … u^(N-1)]⁽ᵈ⁾ / dtᵈ`: the knot weights of the
    /// `derivative`-th time derivative under `blending`.
    fn coeffs(&self, blending: &[[f64; ORDER]; ORDER], derivative: usize) -> [f64; ORDER] {
        let p = base_coeffs_with_time::<ORDER>(&Self::BASE, derivative, self.u);
        let mut coeff = [0.0f64; ORDER];
        for (c, row) in coeff.iter_mut().zip(blending.iter()) {
            *c = row.iter().zip(p.iter()).map(|(m, v)| m * v).sum::<f64>()
                * self.pow_inv_dt[derivative];
        }
        coeff
    }

    /// Time derivative of the cumulative blend coefficients `[k_0 … k_{N-1}]`
    /// (`k_0 = 1` undifferentiated). The SO(3) spline differentiates the
    /// *cumulative* matrix (basalt `So3Spline::BLENDING_MATRIX` is
    /// cumulative), not the plain one.
    fn so3_coeffs(&self, derivative: usize) -> [f64; ORDER] {
        self.coeffs(&Self::BLENDING_CUM, derivative)
    }

    /// Rotation `R_w_i`.
    pub fn rotation(&self) -> SO3 {
        let coeff = self.so3_coeffs(0);
        let mut res = self.so3[0].clone();
        for i in 0..ORDER - 1 {
            let kdelta = SO3Tangent::new(self.delta[i] * coeff[i + 1]);
            res = res.compose(&kdelta.exp(None), None, None);
        }
        res
    }

    /// Rotation with the basalt-internal Jacobian (see
    /// [`Se3Spline::so3_evaluate_jacobian`](super::Se3Spline::so3_evaluate_jacobian)).
    pub fn rotation_jacobian(&self) -> (SO3, So3Jacobian<ORDER>) {
        let coeff = self.so3_coeffs(0);

        let mut jac = So3Jacobian {
            start: self.start,
            d_val_d_knot: std::array::from_fn(|_| Matrix3::identity()),
        };
        let mut j_helper = Matrix3::identity();
        let mut res = self.so3[0].clone();

        for i in 0..ORDER - 1 {
            let p0 = &self.so3[i];
            let delta = self.delta[i];
            let kdelta = delta * coeff[i + 1];

            let jl_inv_delta = SO3Tangent::new(delta).left_jacobian_inv();
            let jl_k_delta = SO3Tangent::new(kdelta).left_jacobian();

            // Slot i keeps the accumulated part (knot s+i entering as the
            // pair's first knot, through the products closed so far); its
            // second-knot part moves into the helper for slot i+1.
            let contribution = coeff[i + 1]
                * res.rotation_matrix()
                * jl_k_delta
                * jl_inv_delta
                * p0.inverse(None).rotation_matrix();
            jac.d_val_d_knot[i] = j_helper - contribution;
            j_helper = contribution;

            res = res.compose(&SO3Tangent::new(kdelta).exp(None), None, None);
        }
        jac.d_val_d_knot[ORDER - 1] = j_helper;
        (res, jac)
    }

    /// Body-frame angular velocity `ω_b = (RᵀṘ)∨` (no Jacobian).
    pub fn angular_velocity(&self) -> Vector3<f64> {
        let coeff = self.so3_coeffs(0);
        let dcoeff = self.so3_coeffs(1);

        let mut rot_vel = Vector3::zeros();
        for i in 0..ORDER - 1 {
            let delta = self.delta[i];
            let back = SO3Tangent::new(-delta * coeff[i + 1]).exp(None);
            rot_vel = back.act(&rot_vel, None, None) + delta * dcoeff[i + 1];
        }
        rot_vel
    }

    /// Body-frame angular velocity with the basalt-internal Jacobian (see
    /// [`Se3Spline::so3_velocity_body_jacobian`](super::Se3Spline::so3_velocity_body_jacobian)).
    pub fn angular_velocity_jacobian(&self) -> (Vector3<f64>, So3Jacobian<ORDER>) {
        let coeff = self.so3_coeffs(0);
        let dcoeff = self.so3_coeffs(1);

        let mut r_tmp = [Matrix3::identity(); ORDER];
        let mut exp_k_delta = [Matrix3::identity(); ORDER];
        let mut jr_delta_inv = [Matrix3::identity(); ORDER];
        let mut jr_kdelta = [Matrix3::identity(); ORDER];

        let mut accum = SO3::identity();
        for i in (0..ORDER - 1).rev() {
            let p1 = &self.so3[i + 1];
            let delta = self.delta[i];

            let mut jri = SO3Tangent::new(delta).right_jacobian_inv();
            jri *= p1.inverse(None).rotation_matrix();
            jr_delta_inv[i] = jri;

            let k_delta = delta * coeff[i + 1];
            jr_kdelta[i] = SO3Tangent::new(-k_delta).right_jacobian();

            r_tmp[i] = accum.rotation_matrix();
            let back = SO3Tangent::new(-k_delta).exp(None);
            exp_k_delta[i] = back.rotation_matrix();
            accum = accum.compose(&back, None, None);
        }

        let mut d_vel_d_delta = [Matrix3::identity(); ORDER];
        let mut rot_vel = self.delta[0] * dcoeff[1];
        d_vel_d_delta[0] = r_tmp[0] * jr_delta_inv[0] * dcoeff[1];
        for i in 1..ORDER - 1 {
            let term = r_tmp[i - 1] * SO3Tangent::new(rot_vel).hat() * jr_kdelta[i] * coeff[i + 1]
                + r_tmp[i] * dcoeff[i + 1];
            d_vel_d_delta[i] = term * jr_delta_inv[i];
            rot_vel = exp_k_delta[i] * rot_vel + self.delta[i] * dcoeff[i + 1];
        }

        let mut jac = So3Jacobian {
            start: self.start,
            d_val_d_knot: std::array::from_fn(|_| Matrix3::zeros()),
        };
        for (i, dv) in d_vel_d_delta.iter().enumerate().take(ORDER - 1) {
            jac.d_val_d_knot[i] -= dv;
            jac.d_val_d_knot[i + 1] += dv;
        }
        (rot_vel, jac)
    }

    /// The `derivative`-th time derivative of the position with its scalar
    /// knot weights.
    pub fn position(&self, derivative: usize) -> (Vector3<f64>, RdJacobian<ORDER>) {
        let coeff = self.coeffs(&Self::BLENDING_RD, derivative);
        let res = self.pos.iter().zip(coeff).map(|(k, c)| k * c).sum();
        (
            res,
            RdJacobian {
                start: self.start,
                d_val_d_knot: coeff,
            },
        )
    }

    /// Pose `T_w_i` (no Jacobian).
    pub fn pose(&self) -> SE3 {
        SE3::from_translation_so3(self.position(0).0, self.rotation())
    }

    /// Pose with the basalt-internal Jacobian blocks (see [`PoseJacobian`]).
    pub fn pose_jacobian_basalt(&self) -> (SE3, PoseJacobian<ORDER>) {
        let (rot, jr) = self.rotation_jacobian();
        let (pos, jp) = self.position(0);
        let rt = rot.inverse(None).rotation_matrix();

        let mut jac = PoseJacobian {
            start: self.start,
            d_pos_d_knot: std::array::from_fn(|_| Matrix3::zeros()),
            d_rot_d_knot: std::array::from_fn(|_| Matrix3::zeros()),
        };
        for i in 0..ORDER {
            jac.d_pos_d_knot[i] = rt * jp.d_val_d_knot[i];
            jac.d_rot_d_knot[i] = rt * jr.d_val_d_knot[i];
        }
        (SE3::from_translation_so3(pos, rot), jac)
    }

    /// Pose with Jacobian blocks in the apex right-plus convention (see
    /// [`Se3Spline::pose_jacobian_apex`](super::Se3Spline::pose_jacobian_apex)).
    pub fn pose_jacobian_apex(&self) -> (SE3, [Matrix6<f64>; ORDER]) {
        let (pose, basalt) = self.pose_jacobian_basalt();

        let mut blocks: [Matrix6<f64>; ORDER] = std::array::from_fn(|_| Matrix6::zeros());
        for (k, block) in blocks.iter_mut().enumerate() {
            let r_knot = self.so3[k].rotation_matrix();
            // Input: δ_b = blkdiag(R_knot, R_knot)·δ_apex.
            // Translation: the stored block is body-expressed
            //   (d_pos = R_evalᵀ·Jp), and the apex right-plus applies
            //   p' = p + R_eval·ρ, so ρ = R_evalᵀ·Δp_w = d_pos·δ_b directly.
            // Rotation: the stored block is the *right-trivialized* delta
            //   expressed via R_evalᵀ (d_rot = R_evalᵀ·J_so3, with
            //   R' = exp((J_so3·δ_b)^)·R_eval), and the apex right-plus
            //   theta IS that right-trivialized delta: θ = d_rot·δ_b.
            let d_rho = basalt.d_pos_d_knot[k] * r_knot;
            let d_theta = basalt.d_rot_d_knot[k] * r_knot;
            block.fixed_view_mut::<3, 3>(0, 0).copy_from(&d_rho);
            block.fixed_view_mut::<3, 3>(3, 3).copy_from(&d_theta);
        }
        (pose, blocks)
    }

    /// Body-frame angular velocity with Jacobian blocks w.r.t. the apex
    /// right-plus knot rotation increments (see
    /// [`Se3Spline::gyro_prediction_jacobian`](super::Se3Spline::gyro_prediction_jacobian)).
    pub fn gyro_prediction_jacobian(&self) -> (Vector3<f64>, [Matrix3<f64>; ORDER]) {
        let (omega, jac) = self.angular_velocity_jacobian();
        let mut blocks: [Matrix3<f64>; ORDER] = std::array::from_fn(|_| Matrix3::zeros());
        for (k, block) in blocks.iter_mut().enumerate() {
            let r_knot = self.so3[k].rotation_matrix();
            *block = jac.d_val_d_knot[k] * r_knot;
        }
        (omega, blocks)
    }

    /// Time derivative of the pose as an apex right-plus tangent (see
    /// [`Se3Spline::d_pose_d_t_apex`](super::Se3Spline::d_pose_d_t_apex)).
    pub fn d_pose_d_t_apex(&self) -> [f64; 6] {
        let r = self.rotation();
        let v_world = self.position(1).0;
        let omega = self.angular_velocity();
        let v_body = r.inverse(None).act(&v_world, None, None);
        [
            v_body[0], v_body[1], v_body[2], omega[0], omega[1], omega[2],
        ]
    }
}

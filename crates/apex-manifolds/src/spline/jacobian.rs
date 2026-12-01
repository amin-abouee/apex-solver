//! Jacobian carriers of the spline evaluations, in the basalt-internal
//! left-decoupled knot convention.

use nalgebra::Matrix3;

/// Jacobian of the SO(3) spline evaluation w.r.t. its `ORDER` active knots in
/// the basalt-internal left-decoupled knot convention.
#[derive(Debug, Clone)]
pub struct So3Jacobian<const ORDER: usize> {
    /// Index of the first active knot; all other knots have zero blocks.
    pub start: usize,
    /// One 3×3 block per active knot.
    pub d_val_d_knot: [Matrix3<f64>; ORDER],
}

/// Jacobian of the ℝ³ position-spline evaluation w.r.t. its active knots
/// (scalar weights multiplying each knot's 3-vector).
#[derive(Debug, Clone)]
pub struct RdJacobian<const ORDER: usize> {
    /// Index of the first active knot.
    pub start: usize,
    /// One scalar weight per active knot.
    pub d_val_d_knot: [f64; ORDER],
}

/// Jacobian of the SE(3) pose evaluation w.r.t. its active knots in the
/// basalt-internal convention: knot increments `δ_b` produce a world-frame
/// translation delta `Δp_w = R_eval·(d_pos_d_knot·δ_b)` (applied as
/// `p' = p + Δp_w`) and a left-multiplied rotation delta
/// `R' = exp((d_rot_d_knot·δ_b)^)·R_eval` (the block is body-expressed).
#[derive(Debug, Clone)]
pub struct PoseJacobian<const ORDER: usize> {
    /// Index of the first active knot.
    pub start: usize,
    /// Translation block per active knot (body-expressed).
    pub d_pos_d_knot: [Matrix3<f64>; ORDER],
    /// Rotation block per active knot (body-expressed).
    pub d_rot_d_knot: [Matrix3<f64>; ORDER],
}

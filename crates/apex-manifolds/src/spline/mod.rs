//! Continuous-time cumulative B-splines on SE(3), SO(3) and ℝᵈ.
//!
//! Uniform cumulative B-splines as used for continuous-time camera–IMU
//! calibration (Furgale et al., IJRR 2013; Usenko et al., arXiv:1911.08860).
//! The evaluation math follows the reference implementation in
//! `basalt-headers` (`so3_spline.h`, `rd_spline.h`, `se3_spline.h`, BSD-3),
//! re-expressed on top of `apex_manifolds` types.
//!
//! # Time model
//!
//! Knots are uniformly spaced at `dt_ns` nanoseconds starting at
//! `start_t_ns`; evaluation timestamps are integer nanoseconds, matching
//! dataset (ASL/EuRoC, MCAP) clocks directly. A segment `[t_s, t_{s+1})` is
//! parametrized by `u = (t − t_s)/dt ∈ [0, 1)` and depends on the `ORDER`
//! knots `s..s+ORDER`.
//!
//! # Jacobian conventions
//!
//! Knot increments can be applied in two equivalent ways and mixing them up
//! silently corrupts an optimization, so this module fixes one public
//! convention and tests it against central differences:
//!
//! * *Basalt-internal*: left-decoupled knot increment `δ_b = [υ; ω]` —
//!   knot translation `p += υ`, knot rotation `R ← exp(ω̂)·R`.
//! * *apex (public API)*: right-plus retraction, the one apex-solver applies
//!   to variables — `T ⊞ δ = T·Exp(δ)` with the apex tangent order
//!   `δ = [ρ; θ]`.
//!
//! To first order a knot update under the two is related by
//! `δ_b = blkdiag(R_knot, R_knot)·δ_apex`. The basalt-internal pose Jacobian
//! yields a world-frame translation delta `Δp_w = R_eval·(d_pos·δ_b)` applied
//! as `p' = p + Δp_w`, and a right-multiplied rotation delta
//! `R' = R·exp((R_eval·(d_rot·δ_b))^)`. The public
//! [`Se3Spline::pose_jacobian_apex`] wraps both conversions so that
//! `ε = Σ_k blocks[k]·δ_k`, applied as `T_w_i ⊞ ε = T_w_i·Exp(ε)`, is the
//! exact first-order effect of apex knot increments. Every wrapper is
//! asserted against central differences in this module's tests.

mod coefficients;
mod jacobian;
mod se3_spline;
#[cfg(test)]
mod tests;
mod window;

pub use jacobian::{PoseJacobian, RdJacobian, So3Jacobian};
pub use se3_spline::Se3Spline;
pub use window::SegmentWindow;

use thiserror::Error;

/// Errors from spline construction and evaluation.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum SplineError {
    /// The knot interval is zero or negative.
    #[error("knot interval must be positive, got {dt_ns} ns")]
    NonPositiveInterval {
        /// Requested knot interval.
        dt_ns: i64,
    },

    /// Fewer knots than one segment needs.
    #[error("{num_knots} knots is below the spline order {order}")]
    TooFewKnots {
        /// Requested knot count.
        num_knots: usize,
        /// Knots one segment depends on.
        order: usize,
    },

    /// A knot index past the last knot.
    #[error("knot {index} is out of range for a spline of {num_knots} knots")]
    KnotOutOfRange {
        /// Requested knot.
        index: usize,
        /// Knots in the spline.
        num_knots: usize,
    },

    /// Timestamp outside the evaluable spline interval.
    #[error("time {t_ns} ns outside spline span [{min_ns}, {max_ns}] ns")]
    TimeOutOfRange {
        /// Requested timestamp.
        t_ns: i64,
        /// Earliest evaluable timestamp.
        min_ns: i64,
        /// One past the latest evaluable timestamp.
        max_ns: i64,
    },
}

/// Convenience alias for spline results.
pub type Result<T> = std::result::Result<T, SplineError>;

//! Sampson-weighted epipolar factor on the relative pose.
//!
//! Sibling of [`EssentialMatrixFactor`](super::EssentialMatrixFactor): the same
//! variable (the relative pose `T_21`, `p₂ = R·p₁ + t`) and the same
//! constraint, but the residual is the *signed, unsquared Sampson residual*
//! of each bearing pair rather than the raw algebraic one:
//!
//! ```text
//! E   = [t]ₓ R
//! r   = b₂ᵀ E b₁
//! g₁  = (I − b₁b₁ᵀ) Eᵀ b₂,     g₂ = (I − b₂b₂ᵀ) E b₁
//! res = r / sqrt(‖g₁‖² + ‖g₂‖²)
//! ```
//!
//! It is zero exactly on the epipolar constraint, invariant to the scale of
//! `t` (so, unlike the algebraic residual, nothing normalises `t`), and
//! first-order equal to the point-to-epipolar-line distance. Where the
//! denominator is below `1e-12` the residual and its Jacobian are zero.
//!
//! # Scale invariance needs Levenberg-Marquardt
//!
//! The residual is *exactly* invariant to the scale of `t`: scaling `t` by `s`
//! scales both the numerator and the denominator by `s`. The Jacobian therefore
//! has a null direction along `t` (the translation magnitude), the normal
//! equations `JᵀJ` are rank deficient by one, and plain Gauss-Newton has no
//! unique step. Solve with Levenberg-Marquardt (damping makes the system
//! definite and leaves the scale where it started), not Gauss-Newton. The
//! recovered translation is a direction; its length is whatever the initial
//! value had.
//!
//! # Jacobian
//!
//! Analytic, `N × 6`, for the right perturbation `T' = T ∘ Exp(ρ, θ)`
//! (columns `ρ` then `θ`). With `g_b = E b₁ = t × q`, `q = R b₁ + t` (the
//! group action, [`act_point`]) and `g_a = Eᵀ b₂ = Rᵀ (b₂ × t)`:
//!
//! ```text
//! ∂g_b = [t]ₓ ∂q − [q]ₓ [R, 0]          ∂g_a = [ Rᵀ[b₂]ₓR , [g_a]ₓ ]
//! ∂num = b₂ᵀ ∂g_b
//! ∂den = ((P₁g_a)ᵀ ∂g_a + (P₂g_b)ᵀ ∂g_b) / den
//! ∂res = ∂num/den − num ∂den/den²
//! ```

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, SMatrix, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::group_point::act_point;
use crate::factors::common::math::skew;
use crate::factors::{Factor, FactorError, FactorResult};

/// A denominator below this is treated as zero (residual and Jacobian vanish).
const NEAR_ZERO: f64 = 1e-12;

/// The pieces of the Sampson residual of one pair under `E`.
struct Terms {
    /// Algebraic residual `b₂ᵀ E b₁`.
    num: f64,
    /// Gradient projected onto the tangent of view 1, `(I − b₁b₁ᵀ) Eᵀ b₂`.
    g1: Vector3<f64>,
    /// Gradient projected onto the tangent of view 2, `(I − b₂b₂ᵀ) E b₁`.
    g2: Vector3<f64>,
    /// `sqrt(‖g₁‖² + ‖g₂‖²)`.
    denom: f64,
}

fn terms(e: &Matrix3<f64>, b1: &Vector3<f64>, b2: &Vector3<f64>) -> Terms {
    let num = b2.dot(&(e * b1));
    let g1 = (Matrix3::identity() - b1 * b1.transpose()) * (e.transpose() * b2);
    let g2 = (Matrix3::identity() - b2 * b2.transpose()) * (e * b1);
    let denom = (g1.norm_squared() + g2.norm_squared()).sqrt();
    Terms { num, g1, g2, denom }
}

/// Sampson residual of a bearing correspondence under essential matrix `e`:
/// the signed algebraic residual normalised by its own linearised gradient
/// magnitude. Zero when the denominator is below `1e-12`.
fn sampson_residual(e: &Matrix3<f64>, b1: &Vector3<f64>, b2: &Vector3<f64>) -> f64 {
    let t = terms(e, b1, b2);
    if t.denom < NEAR_ZERO {
        0.0
    } else {
        t.num / t.denom
    }
}

/// Signed Sampson residual per bearing pair, over the relative pose `T_21`.
///
/// The bearings are fixed at construction and must be **unit vectors** (the
/// tangent projections `I − bbᵀ` and the analytic Jacobian assume it, so
/// [`new`](Self::new) rejects any bearing whose norm is not within `1e-9` of
/// one); the only variable is the relative `SE3` pose with `b₂ ∝ R·b₁ + t`.
/// The fields are private so the unit invariant cannot be broken afterwards;
/// read them through [`bearings_1`](Self::bearings_1) and
/// [`bearings_2`](Self::bearings_2).
#[derive(Clone)]
pub struct SampsonEssentialFactor {
    bearings_1: Vec<Vector3<f64>>,
    bearings_2: Vec<Vector3<f64>>,
}

/// How far a bearing's norm may be from one.
const UNIT_TOLERANCE: f64 = 1e-9;

impl SampsonEssentialFactor {
    /// Create the factor from matched bearing pairs, one residual row each.
    ///
    /// # Errors
    ///
    /// The lists are empty or differ in length, or a bearing is not a unit
    /// vector within `1e-9` (this includes NaN and infinite entries).
    pub fn new(bearings_1: Vec<Vector3<f64>>, bearings_2: Vec<Vector3<f64>>) -> FactorResult<Self> {
        const FACTOR: &str = "SampsonEssentialFactor";
        crate::factors::common::validate::expect_at_least(
            FACTOR,
            "bearing list",
            bearings_1.len(),
            1,
        )?;
        if bearings_1.len() != bearings_2.len() {
            return Err(FactorError::DimensionMismatch {
                factor: FACTOR,
                what: "second bearing list",
                expected: bearings_1.len(),
                actual: bearings_2.len(),
            }
            .log());
        }
        for bearing in bearings_1.iter().chain(&bearings_2) {
            let norm = bearing.norm();
            let deviation = (norm - 1.0).abs();
            // A NaN norm (a NaN entry) is rejected too.
            if deviation.is_nan() || deviation > UNIT_TOLERANCE {
                return Err(FactorError::InvalidValue {
                    factor: FACTOR,
                    what: "bearing norm",
                    requirement: "1 within 1e-9",
                    value: norm,
                }
                .log());
            }
        }
        Ok(Self {
            bearings_1,
            bearings_2,
        })
    }

    /// Number of bearing pairs.
    pub fn num_pairs(&self) -> usize {
        self.bearings_1.len()
    }

    /// The unit bearings in view 1.
    pub fn bearings_1(&self) -> &[Vector3<f64>] {
        &self.bearings_1
    }

    /// The matched unit bearings in view 2, same order as [`bearings_1`](Self::bearings_1).
    pub fn bearings_2(&self) -> &[Vector3<f64>] {
        &self.bearings_2
    }
}

impl Factor for SampsonEssentialFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 1, "SampsonEssentialFactor expects 1 pose");
        debug_assert_eq!(params[0].len(), 7, "params[0] must be SE3 (7D)");

        let pose = SE3::from_param_slice(params[0]);
        let r = pose.rotation_so3().rotation_matrix();
        let t = pose.translation();
        let e = skew(&t) * r;
        let t_skew = skew(&t);
        let rho_of_t = {
            // ∂t/∂ξ = [R, 0].
            let mut m = SMatrix::<f64, 3, 6>::zeros();
            m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
            m
        };

        for (i, (b1, b2)) in self.bearings_1.iter().zip(&self.bearings_2).enumerate() {
            residual[i] = sampson_residual(&e, b1, b2);

            let Some(jac) = jacobian.as_mut() else {
                continue;
            };
            let tm = terms(&e, b1, b2);
            let mut row = SMatrix::<f64, 1, 6>::zeros();
            if tm.denom >= NEAR_ZERO {
                let act = act_point(&pose, b1);
                let d_q = act.d_state.fixed_columns::<6>(0).into_owned();
                let g_a = e.transpose() * b2;

                // ∂g_b = [t]ₓ ∂q − [q]ₓ ∂t
                let d_gb = t_skew * d_q - skew(&act.world) * rho_of_t;
                // ∂g_a = [ Rᵀ[b₂]ₓR , [g_a]ₓ ]
                let mut d_ga = SMatrix::<f64, 3, 6>::zeros();
                d_ga.fixed_view_mut::<3, 3>(0, 0)
                    .copy_from(&(r.transpose() * skew(b2) * r));
                d_ga.fixed_view_mut::<3, 3>(0, 3).copy_from(&skew(&g_a));

                let d_num = b2.transpose() * d_gb;
                let d_den = (tm.g1.transpose() * d_ga + tm.g2.transpose() * d_gb) / tm.denom;
                row = d_num / tm.denom - d_den * (tm.num / (tm.denom * tm.denom));
            }
            for c in 0..6 {
                *jac.rb_mut().get_mut(i, c) = row[(0, c)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        self.bearings_1.len()
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.bearings_1.len(), 6)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        crate::factors::common::validate::expect_block_sizes(
            variables,
            &[SE3::REP_SIZE],
            "SampsonEssentialFactor",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use nalgebra::UnitQuaternion;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn pose(t: Vector3<f64>, angles: (f64, f64, f64)) -> SE3 {
        SE3::from_isometry(nalgebra::Isometry3::from_parts(
            nalgebra::Translation3::from(t),
            UnitQuaternion::from_euler_angles(angles.0, angles.1, angles.2),
        ))
    }

    /// Bearing pairs of world points seen exactly under `pose`.
    fn exact_pairs(pose: &SE3) -> (Vec<Vector3<f64>>, Vec<Vector3<f64>>) {
        let r = pose.rotation_so3().rotation_matrix();
        let t = pose.translation();
        let points = [
            Vector3::new(0.4, -0.3, 4.0),
            Vector3::new(-1.0, 0.6, 5.5),
            Vector3::new(1.3, 1.1, 3.2),
            Vector3::new(-0.2, -0.9, 6.0),
        ];
        let b1 = points.iter().map(|p| p.normalize()).collect();
        let b2 = points.iter().map(|p| (r * p + t).normalize()).collect();
        (b1, b2)
    }

    fn residuals(factor: &SampsonEssentialFactor, pose: &SE3) -> Vec<f64> {
        let mut out = vec![0.0; factor.residual_dim()];
        factor.linearize(&[pose.as_param_slice()], &mut out, None);
        out
    }

    #[test]
    fn zero_on_the_epipolar_constraint() -> TestResult {
        let truth = pose(Vector3::new(0.5, 0.1, -0.2), (0.05, -0.1, 0.08));
        let (b1, b2) = exact_pairs(&truth);
        let factor = SampsonEssentialFactor::new(b1, b2)?;
        for r in residuals(&factor, &truth) {
            assert!(r.abs() < 1e-12, "residual {r:e}");
        }
        let off = pose(Vector3::new(0.5, 0.1, -0.2), (0.15, -0.1, 0.08));
        assert!(residuals(&factor, &off).iter().any(|r| r.abs() > 1e-4));
        Ok(())
    }

    #[test]
    fn invariant_to_translation_scale() -> TestResult {
        let base = pose(Vector3::new(0.5, 0.1, -0.2), (0.05, -0.1, 0.08));
        let (b1, b2) = exact_pairs(&base);
        // An imperfect pose, so the residual is non-trivial.
        let probe = pose(Vector3::new(0.4, 0.2, -0.2), (0.07, -0.1, 0.08));
        let probe_scaled = pose(Vector3::new(2.0, 1.0, -1.0), (0.07, -0.1, 0.08));
        let f = SampsonEssentialFactor::new(b1.clone(), b2.clone())?;
        let a = residuals(&f, &probe);
        let b = residuals(&f, &probe_scaled);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }
        assert!(a.iter().any(|x| x.abs() > 1e-4));
        Ok(())
    }

    #[test]
    fn degenerate_denominator_gives_zero_residual_and_jacobian() -> TestResult {
        // Zero translation: E = 0, so the denominator vanishes.
        let still = pose(Vector3::zeros(), (0.1, 0.2, 0.3));
        let b = Vector3::new(0.1, 0.2, 1.0).normalize();
        let factor = SampsonEssentialFactor::new(vec![b], vec![b])?;
        let (residual, jacobian) =
            crate::factors::common::conformance::evaluate(&factor, &[still.as_param_slice()]);
        assert_eq!(residual, vec![0.0]);
        assert!(jacobian.iter().all(|v| *v == 0.0));
        Ok(())
    }

    #[test]
    fn constructor_rejects_non_unit_and_non_finite_bearings() {
        let unit = Vector3::z();
        for bad in [
            Vector3::new(0.0, 0.0, 1.001),
            Vector3::zeros(),
            Vector3::new(f64::NAN, 0.0, 1.0),
            Vector3::new(f64::INFINITY, 0.0, 0.0),
        ] {
            assert!(SampsonEssentialFactor::new(vec![bad], vec![unit]).is_err());
            assert!(SampsonEssentialFactor::new(vec![unit], vec![bad]).is_err());
        }
        // A rounding-level deviation is fine.
        let almost = Vector3::new(0.0, 0.0, 1.0 + 1e-12);
        assert!(SampsonEssentialFactor::new(vec![almost], vec![unit]).is_ok());
    }

    #[test]
    fn getters_expose_the_bearings() -> TestResult {
        let (a, b) = (Vector3::x(), Vector3::y());
        let factor = SampsonEssentialFactor::new(vec![a], vec![b])?;
        assert_eq!(factor.bearings_1(), &[a]);
        assert_eq!(factor.bearings_2(), &[b]);
        Ok(())
    }

    #[test]
    fn constructor_rejects_empty_and_mismatched_lists() {
        assert!(SampsonEssentialFactor::new(vec![], vec![]).is_err());
        assert!(
            SampsonEssentialFactor::new(vec![Vector3::z()], vec![Vector3::z(), Vector3::x()])
                .is_err()
        );
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences() -> TestResult {
        let truth = pose(Vector3::new(0.5, 0.1, -0.2), (0.05, -0.1, 0.08));
        let (b1, b2) = exact_pairs(&truth);
        let factor = SampsonEssentialFactor::new(b1, b2)?;
        for probe in [
            truth.clone(),
            pose(Vector3::new(0.4, 0.3, 0.2), (0.2, 0.1, -0.15)),
            pose(Vector3::new(-0.7, 0.2, 0.6), (-0.3, 0.25, 0.4)),
        ] {
            finite_diff_jacobian_parity(&factor, &[Block::lie::<SE3>(&probe)], 1e-5)?;
        }
        Ok(())
    }

    /// The pre-move apex-cv factor: one residual per pair, numeric Jacobian.
    struct Original {
        b1: Vector3<f64>,
        b2: Vector3<f64>,
    }

    impl Factor for Original {
        fn linearize(
            &self,
            params: &[&[f64]],
            residual: &mut [f64],
            _jacobian: Option<faer::mat::MatMut<'_, f64>>,
        ) {
            let pose = SE3::from_param_slice(params[0]);
            let r = pose.rotation_so3().rotation_matrix();
            let t = pose.translation();
            let e = skew(&t) * r;
            let num = self.b2.dot(&(e * self.b1));
            let g1 =
                (Matrix3::identity() - self.b1 * self.b1.transpose()) * (e.transpose() * self.b2);
            let g2 = (Matrix3::identity() - self.b2 * self.b2.transpose()) * (e * self.b1);
            let denom = (g1.norm_squared() + g2.norm_squared()).sqrt();
            residual[0] = if denom < 1e-12 { 0.0 } else { num / denom };
        }
        fn residual_dim(&self) -> usize {
            1
        }
        fn jacobian_shape(&self) -> (usize, usize) {
            (1, 6)
        }
    }

    /// Residuals are bit-equal to the apex-cv original. Its Jacobian was a
    /// central difference, so the new one is checked by finite-difference
    /// parity instead of bit parity.
    #[test]
    fn residual_is_bit_equal_to_the_apex_cv_original() -> TestResult {
        let truth = pose(Vector3::new(0.5, 0.1, -0.2), (0.05, -0.1, 0.08));
        let (b1, b2) = exact_pairs(&truth);
        let probe = pose(Vector3::new(0.45, 0.2, -0.1), (0.1, -0.05, 0.1));
        let new = SampsonEssentialFactor::new(b1.clone(), b2.clone())?;
        let got = residuals(&new, &probe);
        for (i, (x, y)) in b1.iter().zip(&b2).enumerate() {
            let old = Original { b1: *x, b2: *y };
            let mut want = [0.0];
            old.linearize(&[probe.as_param_slice()], &mut want, None);
            assert_eq!(got[i].to_bits(), want[0].to_bits(), "pair {i}");
        }
        Ok(())
    }
}

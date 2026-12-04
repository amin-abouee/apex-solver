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
//! first-order equal to the point-to-epipolar-line distance.
//!
//! # Degenerate configurations
//!
//! - **Zero translation** (`‖t‖ < 1e-12`): `E = 0` and the epipolar geometry is
//!   undefined. Every row gets the constant residual
//!   [`DEGENERATE_RESIDUAL`] (`1`) with a zero Jacobian, as
//!   [`EssentialMatrixFactor`](super::EssentialMatrixFactor) does, so collapsing
//!   the baseline is never a free cost reduction.
//! - **A pair at the epipole** (denominator below `1e-12 · ‖t‖`): both
//!   gradients vanish, the numerator with them, and the constraint holds
//!   trivially; that row's residual and Jacobian are zero.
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
//! Analytic, `N × 6`, in `SE3`'s right-perturbation tangent `[δρ, δθ]`
//! (`R' = R Exp(δθ)`, `t' = t + R δρ`). With `q₁ = R b₁`, `g_b = E b₁`, and
//! `g_a = Eᵀ b₂`:
//!
//! ```text
//! ∂g_b/∂δρ = −[q₁]× R,       ∂g_b/∂δθ = −E [b₁]×
//! ∂g_a/∂δρ = Rᵀ [b₂]× R,     ∂g_a/∂δθ = [g_a]×
//! ∂num     = b₂ᵀ ∂g_b
//! ∂den     = (g₁ᵀ ∂g_a + g₂ᵀ ∂g_b) / den     (P g = g for the projected g)
//! ∂res     = ∂num/den − num ∂den/den²
//! ```

use std::marker::PhantomData;

use apex_manifolds::capability::{HasRotation, HasTranslation3};
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::math::skew;
use crate::factors::{Factor, FactorError, FactorResult};

const MAX_DOF: usize = 10;

/// A translation norm below this is zero translation; a denominator below
/// this times `‖t‖` is a pair at the epipole.
const NEAR_ZERO: f64 = 1e-12;

/// Constant residual of every row at zero translation (zero Jacobian).
pub const DEGENERATE_RESIDUAL: f64 = 1.0;

/// The pieces of the Sampson residual of one pair under `E`.
struct Terms {
    /// Algebraic residual `b₂ᵀ E b₁`.
    num: f64,
    /// `Eᵀ b₂`.
    g_a: Vector3<f64>,
    /// Gradient projected onto the tangent of view 1, `(I − b₁b₁ᵀ) Eᵀ b₂`.
    g1: Vector3<f64>,
    /// Gradient projected onto the tangent of view 2, `(I − b₂b₂ᵀ) E b₁`.
    g2: Vector3<f64>,
    /// `sqrt(‖g₁‖² + ‖g₂‖²)`.
    denom: f64,
}

/// Project `v` onto the tangent plane of the unit vector `b`: `v − b (b·v)`.
fn reject(b: &Vector3<f64>, v: &Vector3<f64>) -> Vector3<f64> {
    v - b * b.dot(v)
}

fn terms(e: &Matrix3<f64>, b1: &Vector3<f64>, b2: &Vector3<f64>) -> Terms {
    let g_b = e * b1;
    let g_a = e.tr_mul(b2);
    let num = b2.dot(&g_b);
    let g1 = reject(b1, &g_a);
    let g2 = reject(b2, &g_b);
    let denom = (g1.norm_squared() + g2.norm_squared()).sqrt();
    Terms {
        num,
        g_a,
        g1,
        g2,
        denom,
    }
}

/// Signed Sampson residual per bearing pair, over the relative pose `T_21`
/// (`HasRotation + HasTranslation3`, defaulting to [`SE3`]).
///
/// The bearings are fixed at construction and must be **unit vectors** (the
/// tangent projections `I − bbᵀ` and the analytic Jacobian assume it, so
/// [`new`](Self::new) rejects any bearing whose norm is not within `1e-9` of
/// one); the only variable is the relative pose with `b₂ ∝ R·b₁ + t`.
/// The fields are private so the unit invariant cannot be broken afterwards;
/// read them through [`bearings_1`](Self::bearings_1) and
/// [`bearings_2`](Self::bearings_2).
#[derive(Clone)]
pub struct SampsonEssentialFactor<G: HasRotation + HasTranslation3 = SE3> {
    bearings_1: Vec<Vector3<f64>>,
    bearings_2: Vec<Vector3<f64>>,
    group: PhantomData<fn() -> G>,
}

impl<G: HasRotation + HasTranslation3> SampsonEssentialFactor<G> {
    /// Create the factor from matched bearing pairs, one residual row each.
    ///
    /// The residual does not depend on the length of `t`, so the Jacobian is
    /// rank deficient along the translation scale and the Gauss-Newton normal
    /// equations are singular. Solve with Levenberg-Marquardt, or add a prior
    /// that fixes the scale (e.g. on `‖t‖`); the translation length stays at its
    /// initial value either way.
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
        crate::factors::common::validate::expect_unit_bearings(
            FACTOR,
            bearings_1.iter().chain(&bearings_2),
        )?;
        Ok(Self {
            bearings_1,
            bearings_2,
            group: PhantomData,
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

impl<G: HasRotation + HasTranslation3 + Send + Sync + 'static> Factor
    for SampsonEssentialFactor<G>
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_DOF) };
        debug_assert_eq!(params.len(), 1, "SampsonEssentialFactor expects 1 pose");

        let pose = G::from_param_slice(params[0]);
        let r = pose.rotation_matrix();
        let t = pose.translation_vec();
        let t_norm = t.norm();
        if t_norm < NEAR_ZERO {
            // Zero translation: `E = 0`, no epipolar geometry. A bounded
            // constant keeps the factor from rewarding a collapsed baseline.
            residual.fill(DEGENERATE_RESIDUAL);
            if let Some(jac) = jacobian.as_mut() {
                jac.rb_mut().fill(0.0);
            }
            return;
        }
        let mut t_cols = [[0.0; 3]; MAX_DOF];
        if jacobian.is_some() {
            pose.write_translation_jacobian(&mut t_cols[..G::DOF]);
        }
        let e = skew(&t) * r;
        let r_t = r.transpose();
        let ra = G::ROTATION_OFFSET;

        for (i, (b1, b2)) in self.bearings_1.iter().zip(&self.bearings_2).enumerate() {
            let tm = terms(&e, b1, b2);
            let at_epipole = tm.denom < NEAR_ZERO * t_norm;
            residual[i] = if at_epipole { 0.0 } else { tm.num / tm.denom };

            let Some(jac) = jacobian.as_mut() else {
                continue;
            };
            if at_epipole {
                for c in 0..G::DOF {
                    *jac.rb_mut().get_mut(i, c) = 0.0;
                }
                continue;
            }

            let q1 = r * b1;
            let d_gb_t = -skew(&q1);
            let d_gb_theta = -e * skew(b1);
            let d_ga_t = r_t * skew(b2);
            let d_ga_theta = skew(&tm.g_a);

            let inv_den = 1.0 / tm.denom;
            let scale = tm.num * inv_den * inv_den;
            let d_num_t = b2.transpose() * d_gb_t;
            let d_num_theta = b2.transpose() * d_gb_theta;
            let d_den_t = (tm.g1.transpose() * d_ga_t + tm.g2.transpose() * d_gb_t) * inv_den;
            let d_den_theta =
                (tm.g1.transpose() * d_ga_theta + tm.g2.transpose() * d_gb_theta) * inv_den;
            let row_t = d_num_t * inv_den - d_den_t * scale;
            let row_theta = d_num_theta * inv_den - d_den_theta * scale;
            for (c, axis) in t_cols[..G::DOF].iter().enumerate() {
                *jac.rb_mut().get_mut(i, c) =
                    row_t[(0, 0)] * axis[0] + row_t[(0, 1)] * axis[1] + row_t[(0, 2)] * axis[2];
            }
            for k in 0..3 {
                *jac.rb_mut().get_mut(i, ra + k) += row_theta[(0, k)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        self.bearings_1.len()
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.bearings_1.len(), G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        crate::factors::common::validate::expect_manifolds(
            variables,
            &[G::NAME],
            "SampsonEssentialFactor",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::LieGroup;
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
        let factor = SampsonEssentialFactor::<SE3>::new(b1, b2)?;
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
        let f = SampsonEssentialFactor::<SE3>::new(b1.clone(), b2.clone())?;
        let a = residuals(&f, &probe);
        let b = residuals(&f, &probe_scaled);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }
        assert!(a.iter().any(|x| x.abs() > 1e-4));
        Ok(())
    }

    #[test]
    fn zero_translation_gives_constant_penalty_and_zero_jacobian() -> TestResult {
        // Zero translation: E = 0.
        let still = pose(Vector3::zeros(), (0.1, 0.2, 0.3));
        let b = Vector3::new(0.1, 0.2, 1.0).normalize();
        let c = Vector3::new(-0.3, 0.1, 1.0).normalize();
        let factor = SampsonEssentialFactor::<SE3>::new(vec![b, c], vec![b, b])?;
        let (residual, jacobian) =
            crate::factors::common::conformance::evaluate(&factor, &[still.as_param_slice()]);
        assert_eq!(residual, vec![DEGENERATE_RESIDUAL; 2]);
        assert!(jacobian.iter().all(|v| *v == 0.0));
        Ok(())
    }

    #[test]
    fn pair_at_the_epipole_gives_zero_residual_and_jacobian() -> TestResult {
        // b₁ maps onto the translation direction, so b₂ ∥ t ∥ R b₁.
        let relative = pose(Vector3::new(0.3, -0.2, 0.9), (0.1, -0.2, 0.05));
        let t = relative.translation();
        let r = relative.rotation_so3().rotation_matrix();
        let b1 = (r.transpose() * t).normalize();
        let b2 = t.normalize();
        let factor = SampsonEssentialFactor::<SE3>::new(vec![b1], vec![b2])?;
        let (residual, jacobian) =
            crate::factors::common::conformance::evaluate(&factor, &[relative.as_param_slice()]);
        assert!(residual[0].abs() < 1e-12, "residual {:e}", residual[0]);
        assert!(jacobian.iter().all(|v| *v == 0.0));
        Ok(())
    }

    /// Close to (not at) both degeneracies: a pair a few degrees off the
    /// epipole, and a short baseline. The analytic Jacobian still matches
    /// central differences.
    #[test]
    fn jacobian_matches_finite_differences_near_the_degenerate_denominator() -> TestResult {
        let relative = pose(Vector3::new(0.3, -0.2, 0.9), (0.1, -0.2, 0.05));
        let t = relative.translation();
        let r = relative.rotation_so3().rotation_matrix();
        // Off the epipole by about 0.05 rad in view 1 and 0.06 rad in view 2.
        let b1 = (r.transpose() * t.normalize() + Vector3::new(0.05, 0.0, 0.0)).normalize();
        let b2 = (t.normalize() + Vector3::new(0.0, 0.06, 0.0)).normalize();
        let factor = SampsonEssentialFactor::<SE3>::new(vec![b1], vec![b2])?;
        let tm = terms(&(skew(&t) * r), &b1, &b2);
        assert!(tm.denom < 0.1 * t.norm(), "probe must be near the epipole");
        finite_diff_jacobian_parity(&factor, &[Block::lie::<SE3>(&relative)], 1e-5)?;

        // A 1 mm baseline: well above the zero-translation threshold.
        let short = pose(Vector3::new(6e-4, -2e-4, 8e-4), (0.1, -0.2, 0.05));
        let (b1, b2) = exact_pairs(&pose(Vector3::new(0.5, 0.1, -0.2), (0.05, -0.1, 0.08)));
        let factor = SampsonEssentialFactor::<SE3>::new(b1, b2)?;
        // The ρ columns scale as 1/‖t‖; compare relative to that.
        let worst = crate::factors::common::conformance::max_jacobian_error(
            &factor,
            &[Block::lie::<SE3>(&short)],
        )?;
        assert!(worst * short.translation().norm() < 1e-5, "error {worst:e}");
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
            assert!(SampsonEssentialFactor::<SE3>::new(vec![bad], vec![unit]).is_err());
            assert!(SampsonEssentialFactor::<SE3>::new(vec![unit], vec![bad]).is_err());
        }
        // A rounding-level deviation is fine.
        let almost = Vector3::new(0.0, 0.0, 1.0 + 1e-12);
        assert!(SampsonEssentialFactor::<SE3>::new(vec![almost], vec![unit]).is_ok());
    }

    #[test]
    fn getters_expose_the_bearings() -> TestResult {
        let (a, b) = (Vector3::x(), Vector3::y());
        let factor = SampsonEssentialFactor::<SE3>::new(vec![a], vec![b])?;
        assert_eq!(factor.bearings_1(), &[a]);
        assert_eq!(factor.bearings_2(), &[b]);
        Ok(())
    }

    #[test]
    fn constructor_rejects_empty_and_mismatched_lists() {
        assert!(SampsonEssentialFactor::<SE3>::new(vec![], vec![]).is_err());
        assert!(
            SampsonEssentialFactor::<SE3>::new(
                vec![Vector3::z()],
                vec![Vector3::z(), Vector3::x()]
            )
            .is_err()
        );
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences() -> TestResult {
        let truth = pose(Vector3::new(0.5, 0.1, -0.2), (0.05, -0.1, 0.08));
        let (b1, b2) = exact_pairs(&truth);
        let factor = SampsonEssentialFactor::<SE3>::new(b1, b2)?;
        for probe in [
            truth.clone(),
            pose(Vector3::new(0.4, 0.3, 0.2), (0.2, 0.1, -0.15)),
            pose(Vector3::new(-0.7, 0.2, 0.6), (-0.3, 0.25, 0.4)),
        ] {
            finite_diff_jacobian_parity(&factor, &[Block::lie::<SE3>(&probe)], 1e-5)?;
        }
        Ok(())
    }
}

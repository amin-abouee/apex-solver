//! Corrector algorithm for applying robust loss functions in optimization.
//!
//! The Corrector implements the algorithm from Ceres Solver for transforming a robust loss
//! problem into an equivalent reweighted least squares problem. Instead of modifying the
//! solver internals, the corrector adjusts the residuals and Jacobians before they are
//! passed to the linear solver.
//!
//! # Algorithm Overview
//!
//! Given a residual vector `r` and a robust loss function ρ(s) where `s = ||r||²`, the
//! corrector computes modified residuals and Jacobians such that:
//!
//! ```text
//! minimize Σ ρ(||r_i||²)  ≡  minimize Σ ||r̃_i||²
//! ```
//!
//! where `r̃` are the corrected residuals and the Jacobian is similarly adjusted.
//!
//! # Mathematical Formulation
//!
//! For a residual `r` with Jacobian `J = ∂r/∂x`, the corrector computes:
//!
//! 1. **Square norm**: `s = ||r||² = r^T r`
//! 2. **Loss evaluation**: `[ρ(s), ρ'(s), ρ''(s)]` from the loss function
//! 3. **Scaling factors**:
//!    ```text
//!    √ρ₁ = √(ρ'(s))           (residual scaling)
//!    α² = ρ''(s) / ρ'(s)      (Jacobian correction factor)
//!    ```
//!
//! 4. **Corrected residuals**: `r̃ = √ρ₁ · r`
//! 5. **Corrected Jacobian**:
//!    ```text
//!    J̃ = √ρ₁ · J + α · (J^T r) · r^T / ||r||
//!    ```
//!
//! This ensures that `||r̃||² ≈ ρ(||r||²)` and the gradient is correct.
//!
//! # Reference
//!
//! Based on Ceres Solver implementation:
//! <https://github.com/ceres-solver/ceres-solver/blob/master/internal/ceres/corrector.cc>
//!
//! See also:
//! - Triggs et al., "Bundle Adjustment — A Modern Synthesis" (1999)
//! - Agarwal et al., "Ceres Solver" (<http://ceres-solver.org/>)
//!
//! # Example
//!
//! ```
//! use apex_solver::core::corrector::Corrector;
//! use apex_solver::core::loss_functions::{LossFunction, HuberLoss};
//! use nalgebra::{DVector, DMatrix};
//! # use apex_solver::core::CoreResult;
//! # fn main() -> CoreResult<()> {
//!
//! // Create a robust loss function
//! let loss = HuberLoss::new(1.0)?;
//!
//! // Original residual and Jacobian
//! let residual = DVector::from_vec(vec![2.0, 3.0, 1.0]); // Large residual (outlier)
//! let jacobian = DMatrix::from_row_slice(3, 2, &[
//!     1.0, 0.0,
//!     0.0, 1.0,
//!     1.0, 1.0,
//! ]);
//!
//! // Compute squared norm
//! let squared_norm = residual.dot(&residual);
//!
//! // Create corrector
//! let corrector = Corrector::new(&loss, squared_norm);
//!
//! // Apply corrections (flat column-major buffers)
//! let rows = 3;
//! let cols = 2;
//! let mut jac_flat: Vec<f64> = jacobian.as_slice().to_vec();
//! let mut corrected_residual = residual.clone();
//!
//! corrector.correct_jacobian_in_place(residual.as_slice(), &mut jac_flat, rows, cols);
//! corrector.correct_residual_in_place(corrected_residual.as_mut_slice());
//!
//! // The corrected values now account for the robust loss function
//! // Outliers have been downweighted appropriately
//! # Ok(())
//! # }
//! ```

use crate::core::loss_functions::LossFunction;

/// Corrector for applying robust loss functions via residual and Jacobian adjustment.
///
/// This struct holds the precomputed scaling factors needed to transform a robust loss
/// problem into an equivalent reweighted least squares problem. It is instantiated once
/// per residual block during each iteration of the optimizer.
///
/// # Fields
///
/// - `sqrt_rho1`: √(ρ'(s)) - Square root of the first derivative, used for residual scaling
/// - `residual_scaling`: √(ρ'(s)) - Same as sqrt_rho1, stored separately for clarity
/// - `alpha_sq_norm`: α² = ρ''(s) / ρ'(s) - Ratio of second to first derivative,
///   used for Jacobian correction
///
/// where `s = ||r||²` is the squared norm of the residual.
#[derive(Debug, Clone)]
pub struct Corrector {
    sqrt_rho1: f64,
    residual_scaling: f64,
    alpha_sq_norm: f64,
    robust_cost: f64,
}

impl Corrector {
    /// Create a new Corrector by evaluating the loss function at the given squared norm.
    ///
    /// # Arguments
    ///
    /// * `loss_function` - The robust loss function ρ(s)
    /// * `sq_norm` - The squared norm of the residual: `s = ||r||²`
    ///
    /// # Returns
    ///
    /// A `Corrector` instance with precomputed scaling factors
    ///
    /// # Example
    ///
    /// ```
    /// use apex_solver::core::corrector::Corrector;
    /// use apex_solver::core::loss_functions::{LossFunction, HuberLoss};
    /// use nalgebra::DVector;
    /// # use apex_solver::core::CoreResult;
    /// # fn main() -> CoreResult<()> {
    ///
    /// let loss = HuberLoss::new(1.0)?;
    /// let residual = DVector::from_vec(vec![1.0, 2.0, 3.0]);
    /// let squared_norm = residual.dot(&residual); // 14.0
    ///
    /// let corrector = Corrector::new(&loss, squared_norm);
    /// // corrector is now ready to apply corrections
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(loss_function: &dyn LossFunction, sq_norm: f64) -> Self {
        // Evaluate loss function: [ρ(s), ρ'(s), ρ''(s)]
        let rho = loss_function.evaluate(sq_norm);

        // Extract derivatives
        let rho_1 = rho[1]; // ρ'(s)
        let rho_2 = rho[2]; // ρ''(s)

        // Compute scaling factors. The square root is clamped at zero: kernels
        // whose effective weight is zero or negative past their threshold
        // (e.g. Tukey's flat outlier region, or DCS's saturating plateau
        // past s = Φ) fully suppress the block instead of producing NaN.
        let sqrt_rho1 = rho_1.max(0.0).sqrt(); // √(max(ρ'(s), 0))

        // Handle special cases (common case: rho[2] <= 0)
        // This occurs when the loss function has no curvature correction needed
        // The robust cost of this block is 0.5·ρ(s) — NOT 0.5·‖r̃‖² computed from
        // the corrected residual. The corrected residual exists so that J̃ᵀJ̃ and
        // J̃ᵀr̃ reproduce the Gauss-Newton approximation of the robust Hessian and
        // gradient; its norm is not the cost. Matches Ceres, which sets
        // `*cost = 0.5 * rho[0]` in `ResidualBlock::Evaluate`.
        let robust_cost = 0.5 * rho[0];

        if sq_norm == 0.0 || rho_2 <= 0.0 || rho_1 <= 0.0 {
            return Self {
                sqrt_rho1,
                residual_scaling: sqrt_rho1,
                alpha_sq_norm: 0.0,
                robust_cost,
            };
        }

        // Compute alpha by solving the quadratic equation:
        // 0.5·α² - α - (ρ''/ρ')·s = 0
        //
        // This gives: α = 1 - √(1 + 2·s·ρ''/ρ')
        //
        // Reference: Ceres Solver corrector.cc
        // https://github.com/ceres-solver/ceres-solver/blob/master/internal/ceres/corrector.cc
        // Floor at f64::EPSILON so `residual_scaling = sqrt_rho1 / (1 - alpha) = sqrt_rho1 / sqrt_d`
        // cannot divide by zero when `d` clamps to zero on aggressive negative curvature.
        let d = (1.0 + 2.0 * sq_norm * rho_2 / rho_1).max(0.0);
        let sqrt_d = d.sqrt().max(f64::EPSILON);
        let alpha = 1.0 - sqrt_d;

        Self {
            sqrt_rho1,
            residual_scaling: sqrt_rho1 / sqrt_d,
            alpha_sq_norm: alpha / sq_norm,
            robust_cost,
        }
    }

    /// The robust cost `0.5·ρ(s)` contributed by this residual block.
    ///
    /// This is the value the optimizer must use as the block's cost. Squaring the
    /// corrected residual instead gives `0.5·ρ'(s)/(1−α)²·s`, which is a different
    /// function.
    pub fn robust_cost(&self) -> f64 {
        self.robust_cost
    }

    /// In-place residual correction over a flat slice: `r̃ = √(ρ'(s)) · r`.
    #[inline]
    pub fn correct_residual_in_place(&self, residual: &mut [f64]) {
        let s = self.residual_scaling;
        for r in residual.iter_mut() {
            *r *= s;
        }
    }

    /// In-place Jacobian correction over a column-major (rows × cols) buffer.
    ///
    /// `jac.len() == rows * cols`, `residual.len() == rows`. The math is
    /// identical to [`Corrector::correct_jacobian`] but operates directly on
    /// flat memory — no `DVector`/`DMatrix` allocation or copy.
    ///
    /// Formula: J̃ = √ρ₁ · (J − α²·r·rᵀ·J)
    #[inline]
    pub fn correct_jacobian_in_place(
        &self,
        residual: &[f64],
        jac: &mut [f64],
        rows: usize,
        cols: usize,
    ) {
        debug_assert_eq!(jac.len(), rows * cols);
        debug_assert_eq!(residual.len(), rows);

        if self.alpha_sq_norm == 0.0 {
            let s = self.sqrt_rho1;
            for v in jac.iter_mut() {
                *v *= s;
            }
            return;
        }

        let alpha = self.alpha_sq_norm;
        let scale = self.sqrt_rho1;
        for c in 0..cols {
            let col = &mut jac[c * rows..c * rows + rows];
            // u_c = <r, col>
            let mut u_c = 0.0;
            for i in 0..rows {
                u_c += residual[i] * col[i];
            }
            let factor = alpha * u_c;
            for i in 0..rows {
                col[i] = scale * (col[i] - factor * residual[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::loss_functions::{CauchyLoss, HuberLoss};
    use nalgebra::{DMatrix, DVector};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn test_corrector_huber_inlier() -> TestResult {
        // Test corrector behavior for an inlier (small residual)
        let loss = HuberLoss::new(1.0)?;
        let residual = DVector::from_vec(vec![0.1, 0.2, 0.1]); // Small residual
        let squared_norm = residual.dot(&residual); // 0.06

        let corrector = Corrector::new(&loss, squared_norm);

        // For inliers, ρ'(s) ≈ 1, so scaling should be near 1
        assert!((corrector.sqrt_rho1 - 1.0).abs() < 1e-10);
        assert!((corrector.alpha_sq_norm).abs() < 1e-10); // ρ''(s) ≈ 0 for inliers

        // Corrected residual should be nearly unchanged
        let mut corrected_residual = residual.clone();
        corrector.correct_residual_in_place(corrected_residual.as_mut_slice());
        assert!((corrected_residual - residual).norm() < 1e-10);

        Ok(())
    }

    #[test]
    fn test_corrector_huber_outlier() -> TestResult {
        // Test corrector behavior for an outlier (large residual)
        let loss = HuberLoss::new(1.0)?;
        let residual = DVector::from_vec(vec![5.0, 5.0, 5.0]); // Large residual
        let squared_norm = residual.dot(&residual); // 75.0

        let corrector = Corrector::new(&loss, squared_norm);

        // For outliers, ρ'(s) < 1, so scaling should be < 1
        assert!(corrector.sqrt_rho1 < 1.0);
        assert!(corrector.sqrt_rho1 > 0.0);

        // Corrected residual should be downweighted
        let mut corrected_residual = residual.clone();
        corrector.correct_residual_in_place(corrected_residual.as_mut_slice());
        assert!(corrected_residual.norm() < residual.norm());

        Ok(())
    }

    #[test]
    fn test_corrector_cauchy() -> TestResult {
        // Test corrector with Cauchy loss
        let loss = CauchyLoss::new(1.0)?;
        let residual = DVector::from_vec(vec![2.0, 3.0]);
        let squared_norm = residual.dot(&residual); // 13.0

        let corrector = Corrector::new(&loss, squared_norm);

        // Cauchy loss should heavily downweight large residuals
        assert!(corrector.sqrt_rho1 < 1.0);
        assert!(corrector.sqrt_rho1 > 0.0);

        let mut corrected_residual = residual.clone();
        corrector.correct_residual_in_place(corrected_residual.as_mut_slice());
        assert!(corrected_residual.norm() < residual.norm());

        Ok(())
    }

    #[test]
    fn test_corrector_jacobian() -> TestResult {
        // Test Jacobian correction
        let loss = HuberLoss::new(1.0)?;
        let residual = DVector::from_vec(vec![2.0, 1.0]);
        let squared_norm = residual.dot(&residual);

        let corrector = Corrector::new(&loss, squared_norm);

        let jacobian = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);

        let original_jacobian = jacobian.clone();
        let mut corrected = jacobian.clone();
        let (rows, cols) = (corrected.nrows(), corrected.ncols());
        corrector.correct_jacobian_in_place(
            residual.as_slice(),
            corrected.as_mut_slice(),
            rows,
            cols,
        );

        // Jacobian should be modified
        assert!(corrected != original_jacobian);

        // Each element should be scaled and corrected
        // (Exact values depend on loss function derivatives)

        Ok(())
    }

    /// Custom loss function that produces positive rho_2 with large sq_norm,
    /// which can make d = 1 + 2*sq_norm*rho_2/rho_1 negative.
    struct EdgeCaseLoss;

    impl LossFunction for EdgeCaseLoss {
        fn evaluate(&self, _s: f64) -> [f64; 3] {
            // rho_1 = 0.1 (positive), rho_2 = 0.5 (positive)
            // For large sq_norm, d = 1 + 2*sq_norm*0.5/0.1 = 1 + 10*sq_norm
            // This is actually always positive. To force negative d:
            // rho_1 positive, rho_2 positive but rho_2/rho_1 negative ratio
            // Actually need rho_2 > 0 and rho_1 > 0 but the product negative,
            // which requires rho_1 < 0. Let's use that:
            // rho_1 = -0.1, rho_2 = 0.5 => d = 1 + 2*sq_norm*0.5/(-0.1) = 1 - 10*sq_norm
            // For sq_norm > 0.1, d < 0
            [0.5, -0.1, 0.5] // rho, rho', rho''
        }
    }

    #[test]
    fn test_corrector_no_nan_on_negative_d() {
        // rho_1 < 0 with rho_2 > 0 (the DCS regime past its threshold): d can
        // go negative AND sqrt(rho_1) would be NaN. Both are guarded — d is
        // clamped to 0 and the weight is clamped at zero — so a negative
        // effective weight fully suppresses the block instead of poisoning it.
        let loss = EdgeCaseLoss;
        let sq_norm = 100.0; // Large enough to make d very negative

        // This should NOT panic or produce NaN anywhere.
        let corrector = Corrector::new(&loss, sq_norm);

        assert!(!corrector.sqrt_rho1.is_nan());
        assert_eq!(corrector.sqrt_rho1, 0.0);
        assert_eq!(corrector.alpha_sq_norm, 0.0);
        let mut residual = vec![3.0, 4.0];
        corrector.correct_residual_in_place(&mut residual);
        assert_eq!(residual, vec![0.0, 0.0]);
        assert!(corrector.robust_cost().is_finite());
        // The key assertion: alpha computation must not produce NaN —
        // d is clamped to 0, so d.sqrt() = 0.
    }

    #[test]
    fn test_corrector_positive_rho1_large_rho2_ratio() {
        // More realistic edge case: rho_1 > 0 but rho_2/rho_1 ratio makes d negative
        // For loss with rho_1 small positive and rho_2 large positive
        struct HighCurvatureLoss;
        impl LossFunction for HighCurvatureLoss {
            fn evaluate(&self, _s: f64) -> [f64; 3] {
                // rho_1 = 0.001, rho_2 = 1.0
                // d = 1 + 2*sq_norm*1.0/0.001 = 1 + 2000*sq_norm
                // Always positive for positive sq_norm. But with negative rho_2:
                // rho_1 = 0.001, rho_2 = -1.0 => early return (rho_2 <= 0)
                // For the guard to matter: rho_1 > 0, rho_2 > 0
                // d = 1 + 2*s*rho_2/rho_1 — always >= 1 when rho_2/rho_1 > 0
                // So the guard protects against numerical edge cases (floating point)
                [0.5, 0.001, 0.001]
            }
        }

        let loss = HighCurvatureLoss;
        let corrector = Corrector::new(&loss, 10.0);

        // Should not produce NaN
        assert!(!corrector.sqrt_rho1.is_nan());
        assert!(!corrector.residual_scaling.is_nan());
        assert!(!corrector.alpha_sq_norm.is_nan());
    }

    /// ISSUE-0010 regression: for every loss (not just DCS past its
    /// threshold), the model the optimizer actually descends — `J̃ᵀr̃`, the
    /// Gauss-Newton gradient of the corrected residual — must equal the true
    /// derivative of `robust_cost()` with respect to state, on both sides of
    /// any internal branch threshold. Before the fix, DCS's declining ρ(s)
    /// past s = Φ kept moving `robust_cost()` while the clamped-negative-ρ'
    /// path already contributed zero gradient/Jacobian.
    #[test]
    fn test_dcs_cost_gradient_consistency_across_threshold() -> TestResult {
        use crate::core::loss_functions::DcsLoss;

        let phi = 1.0;
        let loss = DcsLoss::new(phi)?;
        let h = 1e-6;
        let cost = |x: f64| Corrector::new(&loss, x * x).robust_cost();

        // Scalar residual r(x) = x: sweep both sides of s = x² = Φ (x = 1).
        for x in [0.3, 0.9, 1.5, 3.0, 10.0] {
            let corrector = Corrector::new(&loss, x * x);
            let mut residual = [x];
            let mut jacobian = [1.0];
            corrector.correct_jacobian_in_place(&residual, &mut jacobian, 1, 1);
            corrector.correct_residual_in_place(&mut residual);
            let modeled_gradient = jacobian[0] * residual[0];

            let numeric_gradient = (cost(x + h) - cost(x - h)) / (2.0 * h);

            assert!(
                (modeled_gradient - numeric_gradient).abs() < 1e-3,
                "x={x} (s={}, phi={phi}): modeled={modeled_gradient} numeric={numeric_gradient}",
                x * x
            );
        }
        Ok(())
    }
}

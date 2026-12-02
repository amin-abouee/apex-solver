//! Homogeneous point error factor for landmark constraints.
//!
//! Implements a unary constraint on a homogeneous 4D landmark point,
//! penalizing deviation from a measured 3D Euclidean position.
//!
//! # Mathematical Formulation
//!
//! Given a homogeneous point `hp = [x, y, z, w]ᵀ ∈ R⁴`, the dehomogenized
//! 3D position is `p_est = hp[0:3] / hp[3]`.
//!
//! ```text
//! e = sqrt_info · (p_meas − p_est)   ∈ R³
//! ```
//!
//! # Parameter Layout (1 block, 4D)
//!
//! ```text
//! params[0]: hp — homogeneous landmark [x, y, z, w] (4D)
//! ```
//!
//! # Jacobian (3×4)
//!
//! ```text
//! ∂e/∂hp = −sqrt_info · [I₃ | −p_est] / w
//! ```

use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, SMatrix, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::factors::Factor;
use crate::factors::FactorResult;
use crate::factors::common::cheirality::CHEIRALITY_BASE_PENALTY;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};

/// Unary factor constraining a homogeneous 4D point to a measured 3D position.
#[derive(Clone, Debug)]
pub struct HomogeneousPointFactor {
    /// Measured 3D Euclidean position.
    measurement: Vector3<f64>,
    /// Square-root information matrix (3×3, `W` s.t. `Wᵀ W = Σ⁻¹`).
    sqrt_information: SMatrix<f64, 3, 3>,
}

impl HomogeneousPointFactor {
    /// Create a homogeneous point factor.
    ///
    /// # Arguments
    /// * `measurement` — measured 3D point position
    /// * `sqrt_information` — 3×3 square-root information matrix
    #[must_use]
    pub fn new(measurement: Vector3<f64>, sqrt_information: SMatrix<f64, 3, 3>) -> Self {
        Self {
            measurement,
            sqrt_information,
        }
    }

    /// Create with isotropic noise (scalar standard deviation).
    #[must_use]
    pub fn new_isotropic(measurement: Vector3<f64>, sigma: f64) -> Self {
        let sqrt_info = SMatrix::<f64, 3, 3>::identity() * (1.0 / sigma);
        Self::new(measurement, sqrt_info)
    }
}

impl Factor for HomogeneousPointFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(
            params.len(),
            1,
            "HomogeneousPointFactor expects 1 parameter block"
        );
        debug_assert_eq!(
            params[0].len(),
            4,
            "params[0] must be homogeneous point (4D)"
        );

        let hp = params[0];
        let w = hp[3];
        if w.abs() < 1e-12 {
            residual[0] = CHEIRALITY_BASE_PENALTY;
            residual[1] = CHEIRALITY_BASE_PENALTY;
            residual[2] = CHEIRALITY_BASE_PENALTY;
            if let Some(mut jac) = jacobian {
                jac.rb_mut().fill(0.0);
            }
            return;
        }

        // Dehomogenize
        let inv_w = 1.0 / w;
        let p_est = Vector3::new(hp[0] * inv_w, hp[1] * inv_w, hp[2] * inv_w);

        // Unweighted residual
        let raw_err = self.measurement - p_est;

        // Weighted residual
        let weighted_err = self.sqrt_information * raw_err;
        for i in 0..3 {
            residual[i] = weighted_err[i];
        }

        let Some(mut jac) = jacobian else {
            return;
        };

        let mut j_raw = SMatrix::<f64, 3, 4>::zeros();
        // First 3 cols: -I₃/w
        j_raw
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(-Matrix3::identity() * inv_w));
        // Last col: p_est/w = hp[0:3]/w²
        j_raw[(0, 3)] = p_est[0] * inv_w;
        j_raw[(1, 3)] = p_est[1] * inv_w;
        j_raw[(2, 3)] = p_est[2] * inv_w;

        let j_weighted = self.sqrt_information * j_raw;
        for row in 0..3 {
            for col in 0..4 {
                *jac.rb_mut().get_mut(row, col) = j_weighted[(row, col)];
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, 4)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "HomogeneousPointFactor";
        expect_count(variables, 1, FACTOR)?;
        expect_manifold(variables[0], 0, "Rn", FACTOR)?;
        expect_size(variables[0], 0, 4, FACTOR)
    }

    /// This factor whitens with the 3×3 sqrt-information supplied at construction,
    /// so it must be registered with `NoiseModel::null()`.
    fn whitens_internally(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_residual(factor: &HomogeneousPointFactor, hp: &[f64]) -> Vec<f64> {
        let mut residual = vec![0.0f64; factor.residual_dim()];
        factor.linearize(&[hp], &mut residual, None);
        residual
    }

    fn compute_with_jacobian(
        factor: &HomogeneousPointFactor,
        hp: &[f64],
    ) -> (Vec<f64>, nalgebra::DMatrix<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0f64; rows];
        let mut jac_buf = vec![0.0f64; rows * cols];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[hp], &mut residual, Some(jac_mut));
        let jacobian = nalgebra::DMatrix::from_column_slice(rows, cols, &jac_buf);
        (residual, jacobian)
    }

    // ── Test 1: zero residual when measurement matches dehomogenized point ──

    #[test]
    fn zero_residual_at_measurement() {
        let hp = [2.0, 4.0, 6.0, 2.0]; // p_est = [1, 2, 3]
        let measurement = Vector3::new(1.0, 2.0, 3.0);

        let factor = HomogeneousPointFactor::new_isotropic(measurement, 1.0);
        let r = compute_residual(&factor, &hp);

        for (i, ri) in r.iter().enumerate().take(3) {
            assert!(ri.abs() < 1e-12, "residual[{i}] = {} should be zero", ri);
        }
    }

    // ── Test 2: zero residual with w != 1 ───────────────────────────────────

    #[test]
    fn zero_residual_with_nonunit_w() {
        let w = 0.5;
        let p = Vector3::new(3.0, -1.0, 7.0);
        let hp = [p[0] * w, p[1] * w, p[2] * w, w];

        let factor = HomogeneousPointFactor::new_isotropic(p, 0.5);
        let r = compute_residual(&factor, &hp);

        for (i, ri) in r.iter().enumerate().take(3) {
            assert!(ri.abs() < 1e-12, "residual[{i}] = {}", ri);
        }
    }

    // ── Test 3: non-zero residual ───────────────────────────────────────────

    #[test]
    fn nonzero_residual() {
        let hp = [1.0, 2.0, 3.0, 1.0];
        let measurement = Vector3::new(2.0, 2.0, 3.0); // differs in x by 1

        let factor = HomogeneousPointFactor::new_isotropic(measurement, 1.0);
        let r = compute_residual(&factor, &hp);

        assert!((r[0] - 1.0).abs() < 1e-12);
        assert!(r[1].abs() < 1e-12);
        assert!(r[2].abs() < 1e-12);
    }

    // ── Test 4: finite-difference Jacobian check ────────────────────────────

    #[test]
    fn finite_difference_jacobian() {
        let hp = [2.0, -1.5, 4.0, 0.8];
        let measurement = Vector3::new(1.0, 2.0, 3.0);

        let sqrt_info = SMatrix::<f64, 3, 3>::new(1.0, 0.1, 0.0, 0.0, 2.0, 0.05, 0.0, 0.0, 0.5);
        let factor = HomogeneousPointFactor::new(measurement, sqrt_info);

        let (r0, jac) = compute_with_jacobian(&factor, &hp);

        const EPS: f64 = 1e-7;
        const TOL: f64 = 1e-5;

        for col in 0..4 {
            let mut hp_pert = hp;
            hp_pert[col] += EPS;
            let r_pert = compute_residual(&factor, &hp_pert);
            for row in 0..3 {
                let fd = (r_pert[row] - r0[row]) / EPS;
                crate::factors::common::test_utils::assert_close(
                    jac[(row, col)],
                    fd,
                    TOL,
                    &format!("J[{row},{col}]"),
                );
            }
        }
    }

    // ── Test 5: dimension ───────────────────────────────────────────────────

    #[test]
    fn dimension_is_three() {
        let factor = HomogeneousPointFactor::new_isotropic(Vector3::zeros(), 1.0);
        assert_eq!(factor.residual_dim(), 3);
    }

    #[test]
    fn zero_w_returns_finite_penalty_and_zero_jacobian() {
        let factor = HomogeneousPointFactor::new_isotropic(Vector3::zeros(), 1.0);
        let mut r = [0.0; 3];
        let mut j_buf = [999.0; 12];
        let j = faer::mat::MatMut::from_column_major_slice_mut(&mut j_buf, 3, 4);
        factor.linearize(&[&[1.0, 2.0, 3.0, 0.0]], &mut r, Some(j));
        assert!(
            r.iter()
                .all(|v| v.is_finite() && *v == CHEIRALITY_BASE_PENALTY)
        );
        assert!(j_buf.iter().all(|v| *v == 0.0));
    }
}

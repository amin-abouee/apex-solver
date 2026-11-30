//! Small numerical helpers used by IMU preintegration.
//!
//! `sinc` and `symm_sqrt_inverse` are copied verbatim from
//! `apex_solver::factors::common::math`; `skew` comes from
//! [`apex_manifolds::util::skew`], exactly as the solver re-exports it.

use nalgebra::{DMatrix, SMatrix};

pub(crate) use apex_manifolds::util::skew;

/// `sin(x) / x`, with a Taylor expansion near zero.
pub fn sinc(x: f64) -> f64 {
    let x2 = x * x;
    if x2 < 1e-10 {
        1.0 - x2 / 6.0 + x2 * x2 / 120.0
    } else {
        x.sin() / x
    }
}

/// Symmetric pseudo-inverse square root of a `D`×`D` PSD matrix.
///
/// Returns `U` such that `Uᵀ · U ≈ M⁻¹`. Eigenvalues below `1e-12` are clamped
/// to zero, so a rank-deficient `M` yields the pseudo-inverse root rather than
/// non-finite entries.
///
/// The eigendecomposition runs through a heap `DMatrix` rather than the
/// const-generic `SMatrix` path: expressing `SymmetricEigen`'s allocator bounds
/// generically over `Const<D>` does not normalize back to `ArrayStorage`, and
/// the alternative is one hand-written copy per dimension. The public signature
/// stays fixed-size, and the single small allocation is paid once per
/// preintegration rebuild — never inside `linearize`.
pub fn symm_sqrt_inverse<const D: usize>(m: &SMatrix<f64, D, D>) -> SMatrix<f64, D, D> {
    let eigen = nalgebra::SymmetricEigen::new(DMatrix::from_iterator(D, D, m.iter().copied()));
    let epsilon = 1e-12;

    let mut s_inv_sqrt = SMatrix::<f64, D, D>::zeros();
    for i in 0..D {
        let ev = eigen.eigenvalues[i];
        if ev > epsilon {
            s_inv_sqrt[(i, i)] = 1.0 / ev.sqrt();
        }
    }
    // U = S^{-1/2} · Vᵀ,  so that Uᵀ U = V S⁻¹ Vᵀ = M⁻¹
    let eigenvectors = SMatrix::<f64, D, D>::from_iterator(eigen.eigenvectors.iter().copied());
    s_inv_sqrt * eigenvectors.transpose()
}

/// `P ← 0.5·(P + Pᵀ)`, in place and with the same result as that expression.
///
/// Each pair of mirrored entries gets the one value `0.5·(a + b)`, which is
/// symmetric in `a` and `b` because addition is, and a diagonal entry keeps
/// `0.5·(a + a)`, which is `a`. The expression itself builds a transposed copy
/// and two more matrices; this does one pass.
pub(crate) fn symmetrize(p: &mut SMatrix<f64, 15, 15>) {
    for col in 1..15 {
        for row in 0..col {
            let mean = 0.5 * (p[(row, col)] + p[(col, row)]);
            p[(row, col)] = mean;
            p[(col, row)] = mean;
        }
    }
}

/// `P ← P + K` for a `K` that is zero except for `value` on the diagonal of
/// each 3x3 block starting at `start`.
///
/// Adding the scalar to a diagonal entry does to it what adding the full
/// matrix did; the zeros the full matrix also added to the rest changed
/// nothing (but the sign of an exact zero).
pub(crate) fn add_block_diagonals(p: &mut SMatrix<f64, 15, 15>, blocks: &[(usize, f64)]) {
    for &(start, value) in blocks {
        for d in 0..3 {
            p[(start + d, start + d)] += value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Vector3};

    #[test]
    fn sinc_at_zero() {
        assert!((sinc(0.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn sinc_small_angle_matches_exact() {
        let x = 1e-8_f64;
        assert!((sinc(x) - x.sin() / x).abs() < 1e-14);
    }

    #[test]
    fn sinc_large_angle() {
        let x = 1.0_f64;
        assert!((sinc(x) - x.sin() / x).abs() < 1e-15);
    }

    #[test]
    fn skew_matches_cross_product() {
        let v = Vector3::new(1.0, 2.0, 3.0);
        let w = Vector3::new(4.0, 5.0, 6.0);
        assert!((skew(&v) * w - v.cross(&w)).norm() < 1e-14);
    }

    #[test]
    fn symm_sqrt_inverse_of_identity() {
        let id = SMatrix::<f64, 15, 15>::identity();
        assert!((symm_sqrt_inverse(&id) - id).norm() < 1e-10);
    }

    #[test]
    fn symm_sqrt_inverse_roundtrip() {
        let mut m = SMatrix::<f64, 15, 15>::identity() * 2.0;
        m[(0, 1)] = 0.5;
        m[(1, 0)] = 0.5;
        let u = symm_sqrt_inverse(&m);
        let product = u.transpose() * u * m;
        let id = SMatrix::<f64, 15, 15>::identity();
        assert!((product - id).norm() < 1e-8);
    }

    #[test]
    fn symm_sqrt_inverse_generic_over_dimension() {
        // The 9×9 instantiation the non-combined IMU factors rely on.
        let mut m = SMatrix::<f64, 9, 9>::identity() * 4.0;
        m[(2, 5)] = 0.25;
        m[(5, 2)] = 0.25;
        let u = symm_sqrt_inverse(&m);
        let product = u.transpose() * u * m;
        assert!((product - SMatrix::<f64, 9, 9>::identity()).norm() < 1e-8);
    }

    #[test]
    fn symm_sqrt_inverse_clamps_rank_deficient_directions() {
        // A singular matrix must not produce non-finite entries.
        let mut m = SMatrix::<f64, 3, 3>::identity();
        m[(2, 2)] = 0.0;
        let u = symm_sqrt_inverse(&m);
        assert!(u.iter().all(|v| v.is_finite()));
    }

    /// Deterministic values in roughly [-1, 1), none of them zero.
    fn values(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed | 1;
        move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 2000) as f64 / 1000.0 - 0.9995
        }
    }

    /// Entry-wise equality, which also accepts `-0.0` for `0.0`: the one
    /// difference the rewritten expressions can make.
    fn same(a: &SMatrix<f64, 15, 15>, b: &SMatrix<f64, 15, 15>) -> bool {
        a.iter().zip(b.iter()).all(|(x, y)| x == y)
    }

    /// The in-place symmetrization is the expression it replaced, entry for
    /// entry, for a general matrix and for one with exact zeros and a large
    /// dynamic range, where an unlucky rounding would show.
    #[test]
    fn in_place_symmetrization_equals_the_expression_it_replaced() {
        let mut next = values(7);
        for trial in 0..4 {
            let mut p = SMatrix::<f64, 15, 15>::from_fn(|_, _| next());
            if trial >= 2 {
                p = p.map(|v| {
                    if v.abs() < 0.4 {
                        0.0
                    } else {
                        v * 10f64.powi((v * 20.0) as i32)
                    }
                });
            }
            let expected = 0.5 * (p + p.transpose());
            let mut actual = p;
            symmetrize(&mut actual);
            assert!(same(&expected, &actual), "trial {trial}");
        }
    }

    /// Adding scalars to the diagonal of 3x3 blocks is adding the matrix that
    /// holds them, which is how the covariance propagation used to do it.
    #[test]
    fn diagonal_block_adds_equal_adding_the_full_matrix() {
        let mut next = values(11);
        let blocks: [&[(usize, f64)]; 3] =
            [&[(3, 0.013)], &[(0, 7.1e-9), (6, -0.25)], &[(12, 1e-3)]];
        for blocks in blocks {
            let p = SMatrix::<f64, 15, 15>::from_fn(|_, _| next());
            let mut full = SMatrix::<f64, 15, 15>::zeros();
            for &(start, value) in blocks {
                full.fixed_view_mut::<3, 3>(start, start)
                    .copy_from(&(value * Matrix3::identity()));
            }
            let expected = p + full;
            let mut actual = p;
            add_block_diagonals(&mut actual, blocks);
            assert!(same(&expected, &actual));
        }
    }
}

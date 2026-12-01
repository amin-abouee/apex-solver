//! Blending and time-polynomial coefficient matrices of a uniform B-spline,
//! computed at compile time (basalt `computeBlendingMatrix`,
//! `computeBaseCoefficients`, `baseCoeffsWithTime`).

/// Binomial coefficient C(n, k).
const fn binomial(n: u64, k: u64) -> u64 {
    if k > n {
        return 0;
    }
    let mut r = 1u64;
    let mut d = 1u64;
    let mut n = n;
    while d <= k {
        r = r * n / d;
        n -= 1;
        d += 1;
    }
    r
}

/// `base^exp` for non-negative integer exponents (const-context friendly).
const fn fpow(base: f64, exp: u32) -> f64 {
    let mut result = 1.0f64;
    let mut e = exp;
    let mut b = base;
    while e > 0 {
        if e % 2 == 1 {
            result *= b;
        }
        b *= b;
        e /= 2;
    }
    result
}

/// Uniform B-spline blending matrix with `value(u) = knotsᵀ·M·[1 u … u^(N-1)]ᵀ`.
///
/// Row `j` holds the coefficients of `u^j`. With `CUMULATIVE`, rows are
/// suffix-summed so the coefficients weight knot *increments*
/// `log(Tᵢ₋₁⁻¹Tᵢ)` instead of absolute knots (basalt `computeBlendingMatrix`).
pub(crate) const fn blending_matrix<const ORDER: usize, const CUMULATIVE: bool>()
-> [[f64; ORDER]; ORDER] {
    let mut m = [[0.0f64; ORDER]; ORDER];
    let mut j = 0;
    while j < ORDER {
        let mut i = 0;
        while i < ORDER {
            let mut sum = 0.0f64;
            let mut s = j;
            while s < ORDER {
                let sign = if (s - j) % 2 == 0 { 1.0 } else { -1.0 };
                sum += sign
                    * binomial(ORDER as u64, (s - j) as u64) as f64
                    * fpow((ORDER - s - 1) as f64, (ORDER - 1 - i) as u32);
                s += 1;
            }
            m[j][i] = binomial((ORDER - 1) as u64, (ORDER - 1 - i) as u64) as f64 * sum;
            i += 1;
        }
        j += 1;
    }
    if CUMULATIVE {
        let mut i = 0;
        while i < ORDER {
            let mut jj = i + 1;
            while jj < ORDER {
                let mut c = 0;
                while c < ORDER {
                    m[i][c] += m[jj][c];
                    c += 1;
                }
                jj += 1;
            }
            i += 1;
        }
    }
    let mut factorial = 1u64;
    let mut i = 2;
    while i < ORDER {
        factorial *= i as u64;
        i += 1;
    }
    let f = factorial as f64;
    let mut i = 0;
    while i < ORDER {
        let mut j = 0;
        while j < ORDER {
            m[i][j] /= f;
            j += 1;
        }
        i += 1;
    }
    m
}

/// Row `n` holds the coefficients of the `n`-th derivative of the time
/// polynomial `1, u, u², …` (basalt `computeBaseCoefficients`).
pub(crate) const fn base_coefficients<const ORDER: usize>() -> [[f64; ORDER]; ORDER] {
    let deg = ORDER - 1;
    let mut c = [[0.0f64; ORDER]; ORDER];
    let mut i = 0;
    while i < ORDER {
        c[0][i] = 1.0;
        i += 1;
    }
    let mut n = 1;
    let mut order = deg;
    while n < ORDER {
        let mut i = deg - order;
        while i < ORDER {
            c[n][i] = ((order as i64 - deg as i64 + i as i64) as f64) * c[n - 1][i];
            i += 1;
        }
        order -= 1;
        n += 1;
    }
    c
}

/// `res[d] = Σ_j BASE(d, j)·u^(j−d)` — the `d`-th derivative of the time
/// polynomial at `u` (basalt `baseCoeffsWithTime`).
pub(super) fn base_coeffs_with_time<const ORDER: usize>(
    base: &[[f64; ORDER]; ORDER],
    derivative: usize,
    u: f64,
) -> [f64; ORDER] {
    let mut res = [0.0f64; ORDER];
    if derivative >= ORDER {
        return res;
    }
    res[derivative] = base[derivative][derivative];
    let mut ti = u;
    for (j, res_j) in res.iter_mut().enumerate().skip(derivative + 1) {
        *res_j = base[derivative][j] * ti;
        ti *= u;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blending_matrix_matches_reference_values() {
        // Rows are knot indices, columns powers of u: knot weight polynomial
        // coefficients (basalt m(j, i), j = knot, i = power).
        let m: [[f64; 4]; 4] = blending_matrix::<4, false>();
        let expected = [
            [1.0 / 6.0, -3.0 / 6.0, 3.0 / 6.0, -1.0 / 6.0],
            [4.0 / 6.0, 0.0, -6.0 / 6.0, 3.0 / 6.0],
            [1.0 / 6.0, 3.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0],
            [0.0, 0.0, 0.0, 1.0 / 6.0],
        ];
        for (j, (row, exp_row)) in m.iter().zip(expected).enumerate() {
            for (i, (v, e)) in row.iter().zip(exp_row).enumerate() {
                assert!((v - e).abs() < 1e-12, "blending [{j}][{i}]: {v} vs {e}");
            }
        }
        let c: [[f64; 4]; 4] = blending_matrix::<4, true>();
        let expected_cum = [
            [1.0, 0.0, 0.0, 0.0],
            [5.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0, 1.0 / 6.0],
            [1.0 / 6.0, 3.0 / 6.0, 3.0 / 6.0, -2.0 / 6.0],
            [0.0, 0.0, 0.0, 1.0 / 6.0],
        ];
        for (j, (row, exp_row)) in c.iter().zip(expected_cum).enumerate() {
            for (i, (v, e)) in row.iter().zip(exp_row).enumerate() {
                assert!((v - e).abs() < 1e-12, "cumulative [{j}][{i}]: {v} vs {e}");
            }
        }
    }
}

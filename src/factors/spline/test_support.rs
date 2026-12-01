//! Central-difference harness and synthetic knot fixtures for spline factor tests.

use apex_manifolds::se3::{SE3, SE3Tangent};
use apex_manifolds::so3::SO3Tangent;
use apex_manifolds::{LieGroup, Tangent};
use apex_sensor_models::camera::DoubleSphereCamera;
use nalgebra::{Vector3, Vector6};

use crate::factors::Factor;

pub(crate) const DT_NS: i64 = 10_000_000;

pub(crate) type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub(crate) struct XorShift(pub(crate) u64);

impl XorShift {
    pub(crate) fn next_unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    pub(crate) fn vector(&mut self, scale: f64) -> Vector3<f64> {
        Vector3::new(self.next_unit(), self.next_unit(), self.next_unit()) * scale
    }

    pub(crate) fn se3(&mut self, rot_scale: f64, trans_scale: f64) -> SE3 {
        let rot = SO3Tangent::new(self.vector(rot_scale)).exp(None);
        SE3::from_translation_so3(self.vector(trans_scale), rot)
    }
}

pub(crate) fn test_camera() -> TestResult<DoubleSphereCamera> {
    Ok(DoubleSphereCamera::try_from(
        [320.0, 318.0, 256.0, 256.0, -0.17, 0.59].as_slice(),
    )?)
}

pub(crate) fn fixture_knots<const N: usize>(rng: &mut XorShift) -> [SE3; N] {
    std::array::from_fn(|i| {
        let rot = SO3Tangent::new(rng.vector(0.05)).exp(None);
        let trans = Vector3::new(
            0.01 * i as f64 + rng.next_unit() * 0.02,
            rng.next_unit() * 0.02,
            -1.5 + rng.next_unit() * 0.02,
        );
        SE3::from_translation_so3(trans, rot)
    })
}

fn residual_of<F: Factor>(factor: &F, params: &[&[f64]]) -> Vec<f64> {
    let mut r = vec![0.0f64; factor.residual_dim()];
    factor.linearize(params, &mut r, None);
    r
}

#[derive(Clone, Copy)]
pub(crate) enum Col {
    Se3(usize, usize),
    Rn(usize, usize),
}

fn perturb_params(
    params: &[Vec<f64>],
    cols: &[Col],
    col: usize,
    sign: f64,
    eps: f64,
) -> Vec<Vec<f64>> {
    let mut p = params.to_vec();
    match cols[col] {
        Col::Se3(v, local) => {
            let se3 = SE3::from_param_slice(&p[v]);
            let mut delta = Vector6::zeros();
            delta[local] = sign * eps;
            let tangent = SE3Tangent::new(
                Vector3::new(delta[0], delta[1], delta[2]),
                Vector3::new(delta[3], delta[4], delta[5]),
            );
            p[v] = se3.plus(&tangent, None, None).as_param_slice().to_vec();
        }
        Col::Rn(v, local) => {
            p[v][local] += sign * eps;
        }
    }
    p
}

pub(crate) fn check_factor<F: Factor>(
    factor: &F,
    params: &[Vec<f64>],
    cols: &[Col],
    tol: f64,
    eps_for: impl Fn(usize) -> f64,
) {
    let n_res = factor.residual_dim();
    let (_, n_cols) = factor.jacobian_shape();
    assert_eq!(
        n_cols,
        cols.len(),
        "layout length must match jacobian width"
    );

    let slices: Vec<&[f64]> = params.iter().map(|p| p.as_slice()).collect();
    let mut analytic = vec![0.0f64; n_res * n_cols];
    {
        let jac = faer::mat::MatMut::from_column_major_slice_mut(&mut analytic, n_res, n_cols);
        factor.linearize(&slices, &mut vec![0.0; n_res], Some(jac));
    }

    for col in 0..n_cols {
        let eps = eps_for(col);
        let plus = perturb_params(params, cols, col, 1.0, eps);
        let minus = perturb_params(params, cols, col, -1.0, eps);
        let r_plus = {
            let s: Vec<&[f64]> = plus.iter().map(|x| x.as_slice()).collect();
            residual_of(factor, &s)
        };
        let r_minus = {
            let s: Vec<&[f64]> = minus.iter().map(|x| x.as_slice()).collect();
            residual_of(factor, &s)
        };
        for row in 0..n_res {
            let numeric = (r_plus[row] - r_minus[row]) / (2.0 * eps);
            let exact = analytic[col * n_res + row];
            assert!(
                (numeric - exact).abs() < tol * (1.0 + exact.abs()),
                "factor jacobian mismatch col {col} row {row}: analytic {exact}, numeric {numeric}"
            );
        }
    }
}

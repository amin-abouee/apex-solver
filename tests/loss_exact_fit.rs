//! GH-87: near an exact fit the robust-loss costs must not round to zero.
//!
//! `ln(1 + x)` rounds to 0 for `x` below about 1e-16, so a perfect fit made
//! Levenberg-Marquardt stop with `StalledNoProgress` instead of converging.

use apex_solver::core::loss_functions::{CauchyLoss, FairLoss, LossFunction, TDistributionLoss};
use apex_solver::core::problem::Problem;
use apex_solver::factors::pose::EuclideanPriorFactor;
use apex_solver::optimizer::OptimizationStatus;
use apex_solver::{JacobianMode, LevenbergMarquardt, LevenbergMarquardtConfig, ManifoldType};
use nalgebra::DVector;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SMALL_S: [f64; 5] = [1e-8, 1e-12, 1e-14, 1e-16, 1e-18];

/// Relative error of `got` against `want`.
fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

#[test]
fn cauchy_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let delta = 1.0;
    let loss = CauchyLoss::new(delta)?;
    for s in SMALL_S {
        let want = delta * delta * (s / (delta * delta)).ln_1p();
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn t_distribution_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let nu = 5.0;
    let loss = TDistributionLoss::new(nu)?;
    for s in SMALL_S {
        let want = (nu + 1.0) / 2.0 * (s / nu).ln_1p();
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn fair_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 1.0;
    let loss = FairLoss::new(c)?;
    for s in [1e-8_f64, 1e-12, 1e-14] {
        // ρ = c²(u − ln(1+u)) with u = √s / c; the series u²/2 − u³/3 + u⁴/4 is exact here.
        let u = s.sqrt() / c;
        let want = c * c * (u * u / 2.0 - u * u * u / 3.0 + u * u * u * u / 4.0);
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-6,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

fn solve_prior(
    loss: Box<dyn LossFunction + Send + Sync>,
) -> Result<(OptimizationStatus, f64), Box<dyn std::error::Error>> {
    const TARGET: f64 = 5.0;
    let mut problem = Problem::new(JacobianMode::Sparse);
    let x = problem.add_variable(ManifoldType::RN, DVector::from_vec(vec![4.0]));
    let factor = EuclideanPriorFactor::new(DVector::from_vec(vec![TARGET]));
    problem.add_residual_block(&[x], Box::new(factor), Some(loss))?;

    let mut solver = LevenbergMarquardt::with_config(LevenbergMarquardtConfig::new());
    let result = solver.optimize(&mut problem)?;
    let solution = result.parameters.get(x).ok_or("no x")?.as_param_slice()[0];
    Ok((result.status, (solution - TARGET).abs()))
}

#[test]
fn cauchy_exact_fit_converges_instead_of_stalling() -> TestResult {
    let (status, error) = solve_prior(Box::new(CauchyLoss::new(1.0)?))?;
    assert_ne!(
        status,
        OptimizationStatus::StalledNoProgress,
        "stalled near an exact fit"
    );
    assert!(error < 1e-10, "error in x: {error:e}");
    Ok(())
}

#[test]
fn barron_alpha_zero_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 1.0;
    let loss = apex_solver::core::loss_functions::BarronGeneralLoss::new(0.0, c)?;
    for s in SMALL_S {
        let want = (s / (2.0 * c * c)).ln_1p();
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

//! GH-87: near an exact fit the robust-loss costs must not round to zero.
//!
//! Expressions like `ln(1 + x)`, `1 - exp(-x)`, `1 - cos(θ)`, and
//! `(1 + x)^p - 1` round to 0 for `x` below about 1e-16, so a perfect fit made
//! Levenberg-Marquardt stop with `StalledNoProgress` instead of converging.

use apex_solver::core::loss_functions::{
    AndrewsWaveLoss, BarronGeneralLoss, CauchyLoss, FairLoss, L1Loss, LossFunction, LpNormLoss,
    RamsayEaLoss, TDistributionLoss, TukeyBiweightLoss, WelschLoss, loss_canonical_names,
    loss_from_name,
};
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
    for s in SMALL_S {
        // ρ = c²(u − ln(1+u)) with u = √s / c; the series u²/2 − u³/3 + u⁴/4 is accurate to < 1e-12 here.
        let u = s.sqrt() / c;
        let want = c * c * (u * u / 2.0 - u * u * u / 3.0 + u * u * u * u / 4.0);
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn fair_rho_and_derivative_continuous_across_epsilon() -> TestResult {
    let loss = FairLoss::new(1.0)?;
    assert_eq!(loss.evaluate(0.0), [0.0, 0.5, 0.0]);

    let below = loss.evaluate(2.22e-16);
    let above = loss.evaluate(2.23e-16);
    assert!(
        below[0] < above[0],
        "rho dropped across f64::EPSILON: {below:?} vs {above:?}"
    );
    assert!(
        (below[1] - 0.5).abs() < 1e-6 && (above[1] - 0.5).abs() < 1e-6,
        "rho' discontinuous across f64::EPSILON: {below:?} vs {above:?}"
    );
    Ok(())
}

#[test]
fn welsch_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 2.9846;
    let c2 = c * c;
    let loss = WelschLoss::new(c)?;
    for s in SMALL_S {
        let want = 0.5 * s * (1.0 - s / (2.0 * c2));
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn tukey_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 4.6851;
    let c2 = c * c;
    let loss = TukeyBiweightLoss::new(c)?;
    for s in SMALL_S {
        let u = s / c2;
        let want = 0.5 * s * (1.0 - u + u * u / 3.0);
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn andrews_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 1.339;
    let c2 = c * c;
    let loss = AndrewsWaveLoss::new(c)?;
    for s in SMALL_S {
        let want = 0.5 * s * (1.0 - s / (12.0 * c2));
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn ramsay_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let a = 0.3;
    let loss = RamsayEaLoss::new(a)?;
    for s in SMALL_S {
        let u = a * s.sqrt();
        let want = (1.0 / (a * a)) * (u * u / 2.0 - u.powi(3) / 3.0 + u.powi(4) / 8.0);
        let got = loss.evaluate(s)[0];
        assert!(
            rel(got, want) < 1e-12,
            "s = {s:e}: got {got:e}, want {want:e}"
        );
    }
    Ok(())
}

#[test]
fn barron_alpha_zero_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 1.0;
    let loss = BarronGeneralLoss::new(0.0, c)?;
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

#[test]
fn barron_general_rho_keeps_precision_for_tiny_squared_residuals() -> TestResult {
    let c = 1.0;
    let c2 = c * c;
    for alpha in [1.0, -2.0, 3.0, 1e-5, -1e-5] {
        let loss = BarronGeneralLoss::new(alpha, c)?;
        let sign = if alpha > 2.0 { 1.0 } else { -1.0 };
        for s in SMALL_S {
            let want = (s / (2.0 * c2)) * (1.0 + sign * s / (4.0 * c2));
            let got = loss.evaluate(s)[0];
            assert!(
                rel(got, want) < 1e-12,
                "alpha = {alpha}, s = {s:e}: got {got:e}, want {want:e}"
            );
        }
    }
    Ok(())
}

#[test]
fn l1_and_lp_rho_keep_precision_for_tiny_squared_residuals() -> TestResult {
    let eps = 1e-12_f64;
    let l1 = L1Loss::new();
    let lp = LpNormLoss::new(1.5)?;
    let r = 0.75_f64;
    for s in [1e-20_f64, 1e-24, 1e-28] {
        let want_l1 = s / eps.sqrt() * (1.0 - s / (4.0 * eps));
        let got_l1 = l1.evaluate(s)[0];
        assert!(
            rel(got_l1, want_l1) < 1e-12,
            "L1 s = {s:e}: got {got_l1:e}, want {want_l1:e}"
        );

        let want_lp = r * eps.powf(r - 1.0) * s * (1.0 + (r - 1.0) * s / (2.0 * eps));
        let got_lp = lp.evaluate(s)[0];
        assert!(
            rel(got_lp, want_lp) < 1e-12,
            "Lp(1.5) s = {s:e}: got {got_lp:e}, want {want_lp:e}"
        );
    }
    Ok(())
}

#[test]
fn all_registered_losses_positive_and_monotonic_near_zero() -> TestResult {
    let samples = [
        1e-28_f64, 1e-24, 1e-18, 1e-16, 2.22e-16, 2.23e-16, 1e-14, 1e-12, 1e-8,
    ];
    for name in loss_canonical_names() {
        let loss = loss_from_name(name, None)?;
        let mut prev_rho = 0.0;
        for s in samples {
            let rho = loss.evaluate(s)[0];
            assert!(rho.is_finite(), "{name} s = {s:e}: non-finite rho {rho}");
            assert!(rho > 0.0, "{name} s = {s:e}: rho rounded to {rho}");
            assert!(
                prev_rho < rho,
                "{name} s = {s:e}: rho not strictly increasing ({prev_rho:e} -> {rho:e})"
            );
            prev_rho = rho;
        }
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
fn all_registered_losses_exact_fit_converge_instead_of_stalling() -> TestResult {
    for name in loss_canonical_names() {
        let (status, error) = solve_prior(loss_from_name(name, None)?)?;
        assert_ne!(
            status,
            OptimizationStatus::StalledNoProgress,
            "{name}: stalled near an exact fit"
        );
        assert!(error < 1e-10, "{name}: error in x: {error:e}");
    }
    for alpha in [0.0, 1.0, -2.0, 3.0] {
        let (status, error) = solve_prior(Box::new(BarronGeneralLoss::new(alpha, 1.0)?))?;
        assert_ne!(
            status,
            OptimizationStatus::StalledNoProgress,
            "barron(alpha={alpha}): stalled near an exact fit"
        );
        assert!(
            error < 1e-10,
            "barron(alpha={alpha}): error in x: {error:e}"
        );
    }
    Ok(())
}

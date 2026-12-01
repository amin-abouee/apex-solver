//! Noise of the IMU bias random walk between two keyframes.
//!
//! Bias evolution is modelled as a zero-mean Gauss–Markov random walk over the
//! 6D bias `[b_g, b_a]`,
//!
//! ```text
//! b_j = b_i + w,     w ~ N(0, diag(σ_gw², σ_aw²) · Δt)
//! ```
//!
//! This module holds only the sensor-side formula — the six standard
//! deviations. The relative-constraint factor and its noise model live in the
//! solver (`apex_solver::factors::imu::bias`), which wraps these sigmas.

use super::error::{ImuError, ImuResult, LogError};
use super::types::ImuParameters;

/// Number of degrees of freedom in an IMU bias block: `[b_g(3), b_a(3)]`.
pub const BIAS_DIM: usize = 6;

/// Standard deviations of the bias random walk over an interval of `dt`
/// seconds: `σ_gw·√Δt` on the three gyro-bias axes, then `σ_aw·√Δt` on the
/// three accelerometer-bias axes, taken from `params`.
///
/// # Errors
///
/// [`ImuError::InvalidParameter`] if `dt` is not positive and finite, or if
/// either random-walk density in `params` is non-positive — a zero sigma would
/// make the information matrix singular.
pub fn bias_random_walk_sigmas(params: &ImuParameters, dt: f64) -> ImuResult<[f64; BIAS_DIM]> {
    let invalid = |param, requirement, value| {
        ImuError::InvalidParameter {
            owner: "bias random walk",
            param,
            requirement,
            value,
        }
        .log()
    };
    if !dt.is_finite() || dt <= 0.0 {
        return Err(invalid("dt", "finite and positive", dt));
    }
    if !params.sigma_gw_c.is_finite() || params.sigma_gw_c <= 0.0 {
        return Err(invalid(
            "sigma_gw_c",
            "finite and positive",
            params.sigma_gw_c,
        ));
    }
    if !params.sigma_aw_c.is_finite() || params.sigma_aw_c <= 0.0 {
        return Err(invalid(
            "sigma_aw_c",
            "finite and positive",
            params.sigma_aw_c,
        ));
    }

    let scale = dt.sqrt();
    let sg = params.sigma_gw_c * scale;
    let sa = params.sigma_aw_c * scale;
    Ok([sg, sg, sg, sa, sa, sa])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmas_scale_with_sqrt_dt() -> ImuResult<()> {
        let params = ImuParameters::default();
        let one = bias_random_walk_sigmas(&params, 1.0)?;
        let four = bias_random_walk_sigmas(&params, 4.0)?;
        for k in 0..BIAS_DIM {
            assert!(
                (four[k] - 2.0 * one[k]).abs() < 1e-15,
                "sigma[{k}] should double when dt quadruples"
            );
        }
        Ok(())
    }

    #[test]
    fn sigmas_are_gyro_then_accel_densities() -> ImuResult<()> {
        let params = ImuParameters::default();
        let s = bias_random_walk_sigmas(&params, 0.25)?;
        for k in 0..3 {
            assert_eq!(s[k], params.sigma_gw_c * 0.5);
            assert_eq!(s[3 + k], params.sigma_aw_c * 0.5);
        }
        Ok(())
    }

    #[test]
    fn rejects_non_positive_interval() {
        let params = ImuParameters::default();
        assert!(bias_random_walk_sigmas(&params, 0.0).is_err());
        assert!(bias_random_walk_sigmas(&params, -1.0).is_err());
        assert!(bias_random_walk_sigmas(&params, f64::NAN).is_err());
    }

    #[test]
    fn rejects_zero_random_walk_density() {
        let params = ImuParameters {
            sigma_gw_c: 0.0,
            ..ImuParameters::default()
        };
        assert!(bias_random_walk_sigmas(&params, 0.1).is_err());
        let params = ImuParameters {
            sigma_aw_c: 0.0,
            ..ImuParameters::default()
        };
        assert!(bias_random_walk_sigmas(&params, 0.1).is_err());
    }

    #[test]
    fn rejects_non_finite_random_walk_density() {
        for bad in [f64::NAN, f64::INFINITY] {
            let gw = ImuParameters {
                sigma_gw_c: bad,
                ..ImuParameters::default()
            };
            assert!(bias_random_walk_sigmas(&gw, 0.1).is_err());
            let aw = ImuParameters {
                sigma_aw_c: bad,
                ..ImuParameters::default()
            };
            assert!(bias_random_walk_sigmas(&aw, 0.1).is_err());
        }
    }
}

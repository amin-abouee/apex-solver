//! Per-point LiDAR measurement covariance from range and bearing noise
//! (VoxelMap, Yuan et al., RA-L 2022).
//!
//! A return is `p = r·b` with range `r` and unit bearing `b`. Range noise acts
//! along the ray, bearing noise across it:
//!
//! ```text
//! Σ_p = σ_r²·b·bᵀ + r²·σ_θ²·(I − b·bᵀ)
//! ```
//!
//! so near points are range-limited and far points bearing-limited — the
//! reason a far point on a plane is less certain than a near one.

use nalgebra::{Matrix3, Vector3};

/// Range below which a return has no defined bearing \[m\].
const MIN_RANGE: f64 = 1e-6;

/// Covariance of LiDAR point `point` (in the sensor frame) for range noise
/// `sigma_range` \[m\] and bearing noise `sigma_bearing` \[rad\].
///
/// Returns `None` for a point at the sensor origin, non-finite input or
/// negative noise.
pub fn point_covariance(
    point: &Vector3<f64>,
    sigma_range: f64,
    sigma_bearing: f64,
) -> Option<Matrix3<f64>> {
    let range = point.norm();
    let valid = range.is_finite()
        && range > MIN_RANGE
        && sigma_range.is_finite()
        && sigma_range >= 0.0
        && sigma_bearing.is_finite()
        && sigma_bearing >= 0.0;
    if !valid {
        return None;
    }
    let bearing = point / range;
    let along = bearing * bearing.transpose();
    Some(
        along * sigma_range * sigma_range
            + (Matrix3::identity() - along) * (range * sigma_bearing).powi(2),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_noise_runs_along_the_ray_and_bearing_noise_across() -> Result<(), String> {
        let point = Vector3::new(0.0, 0.0, 10.0);
        let cov = point_covariance(&point, 0.02, 0.001).ok_or("no covariance")?;
        assert!((cov[(2, 2)] - 0.02 * 0.02).abs() < 1e-15);
        assert!((cov[(0, 0)] - (10.0 * 0.001_f64).powi(2)).abs() < 1e-15);
        assert!((cov[(1, 1)] - cov[(0, 0)]).abs() < 1e-15);
        assert!(cov[(0, 2)].abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn far_points_are_less_certain_across_the_ray() -> Result<(), String> {
        let near = point_covariance(&Vector3::new(1.0, 1.0, 0.0), 0.02, 0.002).ok_or("near")?;
        let far = point_covariance(&Vector3::new(30.0, 30.0, 0.0), 0.02, 0.002).ok_or("far")?;
        assert!(far.trace() > near.trace());
        // Along the ray both are range-limited.
        let ray = Vector3::new(1.0, 1.0, 0.0).normalize();
        let along = |c: &Matrix3<f64>| (ray.transpose() * c * ray)[(0, 0)];
        assert!((along(&near) - along(&far)).abs() < 1e-15);
        Ok(())
    }

    #[test]
    fn the_covariance_is_symmetric_positive_definite() -> Result<(), String> {
        let cov = point_covariance(&Vector3::new(3.0, -4.0, 1.5), 0.03, 0.0015).ok_or("none")?;
        assert!((cov - cov.transpose()).norm() < 1e-18);
        assert!(nalgebra::SymmetricEigen::new(cov).eigenvalues.min() > 0.0);
        Ok(())
    }

    #[test]
    fn degenerate_inputs_give_none() {
        assert!(point_covariance(&Vector3::zeros(), 0.02, 0.001).is_none());
        assert!(point_covariance(&Vector3::new(f64::NAN, 0.0, 1.0), 0.02, 0.001).is_none());
        assert!(point_covariance(&Vector3::z(), -0.02, 0.001).is_none());
        assert!(point_covariance(&Vector3::z(), 0.02, f64::INFINITY).is_none());
    }
}

//! Closed-form rigid (and similarity) point-set alignment.
//!
//! > S. Umeyama, "Least-Squares Estimation of Transformation Parameters
//! > Between Two Point Patterns", PAMI 1991.

use crate::lidar::error::LidarError;
use nalgebra::{Matrix3, Vector3};

type AlignmentResult = Result<(Matrix3<f64>, Vector3<f64>, f64), LidarError>;

/// Best-fit rotation and singular values of a cross covariance built as
/// `Σ src·dstᵀ`.
///
/// The operand order is `V` first, `U` second (the covariance is `src·dstᵀ`,
/// one factor transposed relative to the usual `dst·srcᵀ`). The `det(V·Uᵀ)`
/// correction guarantees `det(R) = +1`, a proper rotation and never a
/// reflection, even for (near-)coplanar sets.
fn rotation_and_singular_values_from_cross_covariance(
    cov: &Matrix3<f64>,
) -> Result<(Matrix3<f64>, Vector3<f64>), LidarError> {
    if !cov.iter().all(|x| x.is_finite()) {
        return Err(LidarError::NonFinite);
    }
    let svd = cov
        .try_svd(true, true, 5.0 * f64::EPSILON, 300)
        .ok_or(LidarError::SvdFailed)?;
    match (svd.u, svd.v_t) {
        (Some(u), Some(v_t)) if svd.singular_values.iter().all(|s| s.is_finite()) => {
            let v = v_t.transpose();
            let u_t = u.transpose();
            let det_sign = (v * u_t).determinant().signum();
            let d = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, det_sign));
            Ok((v * d * u_t, svd.singular_values))
        }
        (Some(_), Some(_)) => Err(LidarError::NonFinite),
        _ => Err(LidarError::SvdFailed),
    }
}

/// Closed-form alignment: find `(R, t, scale)` minimising
/// `Σ ‖scale·R·src_i + t − dst_i‖²`.
///
/// # Errors
/// [`LidarError::TooFewPoints`] for `< 3` correspondences,
/// [`LidarError::SizeMismatch`] on length mismatch,
/// [`LidarError::Degenerate`] if the centered covariance has rank below two,
/// [`LidarError::SvdFailed`] / [`LidarError::NonFinite`] if the SVD of the
/// cross covariance fails.
pub fn align_kabsch(
    src: &[Vector3<f64>],
    dst: &[Vector3<f64>],
    estimate_scale: bool,
) -> AlignmentResult {
    let n = src.len();
    if n < 3 {
        return Err(LidarError::TooFewPoints { needed: 3, got: n });
    }
    if dst.len() != n {
        return Err(LidarError::SizeMismatch {
            src_len: n,
            dst_len: dst.len(),
        });
    }

    align_kabsch_points(n, |index| src[index], |index| dst[index], estimate_scale)
}

/// Fit an alignment using indexed point access.
fn align_kabsch_points(
    n: usize,
    src: impl Fn(usize) -> Vector3<f64>,
    dst: impl Fn(usize) -> Vector3<f64>,
    estimate_scale: bool,
) -> AlignmentResult {
    let nf = n as f64;
    let mean_src = (0..n).map(&src).sum::<Vector3<f64>>() / nf;
    let mean_dst = (0..n).map(&dst).sum::<Vector3<f64>>() / nf;

    let mut cov = Matrix3::<f64>::zeros();
    let mut var_src = 0.0_f64;
    for index in 0..n {
        let ds = src(index) - mean_src;
        let dd = dst(index) - mean_dst;
        cov += ds * dd.transpose();
        if estimate_scale {
            var_src += ds.norm_squared();
        }
    }
    let (r, singular_values) = rotation_and_singular_values_from_cross_covariance(&cov)?;
    let rank_tolerance = singular_values[0].max(1.0) * nf * f64::EPSILON;
    let rank = singular_values
        .iter()
        .filter(|value| **value > rank_tolerance)
        .count();
    if rank < 2 {
        return Err(LidarError::Degenerate);
    }

    let scale = if estimate_scale {
        if var_src / nf <= f64::EPSILON {
            return Err(LidarError::Degenerate);
        }
        // Σ (R·dsᵢ)·ddᵢ = tr(R · Σ dsᵢ·ddᵢᵀ) = tr(R · cov)
        let num = (r * cov).trace();
        num / var_src
    } else {
        1.0
    };

    let t = mean_dst - scale * r * mean_src;
    Ok((r, t, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Unit, UnitQuaternion};

    fn cube_points() -> Vec<Vector3<f64>> {
        vec![
            Vector3::new(-1.0, -1.0, -1.0),
            Vector3::new(1.0, -1.0, -1.0),
            Vector3::new(-1.0, 1.0, -1.0),
            Vector3::new(1.0, 1.0, -1.0),
            Vector3::new(-1.0, -1.0, 1.0),
            Vector3::new(1.0, -1.0, 1.0),
            Vector3::new(-1.0, 1.0, 1.0),
            Vector3::new(1.0, 1.0, 1.0),
        ]
    }

    fn rotation_matrix(axis: Vector3<f64>, angle: f64) -> Matrix3<f64> {
        UnitQuaternion::from_axis_angle(&Unit::new_normalize(axis), angle)
            .to_rotation_matrix()
            .into_inner()
    }

    #[test]
    fn recovers_exact_rigid_transform() -> Result<(), Box<dyn std::error::Error>> {
        let src = cube_points();
        let r_gt = rotation_matrix(Vector3::new(0.3, 0.5, 0.2), 0.6);
        let t_gt = Vector3::new(1.0, -2.0, 0.5);
        let dst: Vec<Vector3<f64>> = src.iter().map(|p| r_gt * p + t_gt).collect();

        let (r, t, s) = align_kabsch(&src, &dst, false)?;
        assert!((r - r_gt).norm() < 1e-10);
        assert!((t - t_gt).norm() < 1e-10);
        assert!((s - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn recovers_exact_similarity_transform_with_scale() -> Result<(), Box<dyn std::error::Error>> {
        let src = cube_points();
        let r_gt = rotation_matrix(Vector3::new(0.1, 0.2, 0.9), 0.3);
        let t_gt = Vector3::new(0.2, 0.1, -0.3);
        let scale_gt = 1.7;
        let dst: Vec<Vector3<f64>> = src.iter().map(|p| scale_gt * (r_gt * p) + t_gt).collect();

        let (r, t, s) = align_kabsch(&src, &dst, true)?;
        assert!((r - r_gt).norm() < 1e-9);
        assert!((t - t_gt).norm() < 1e-9);
        assert!((s - scale_gt).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn too_few_points_is_an_error() {
        let src = vec![Vector3::zeros(); 2];
        assert!(matches!(
            align_kabsch(&src, &src, false),
            Err(LidarError::TooFewPoints { needed: 3, got: 2 })
        ));
    }

    #[test]
    fn collinear_points_are_degenerate() {
        let src = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(2.0, 0.0, 0.0),
        ];
        assert!(matches!(
            align_kabsch(&src, &src, false),
            Err(LidarError::Degenerate)
        ));
    }

    #[test]
    fn coplanar_points_are_supported() -> Result<(), Box<dyn std::error::Error>> {
        let src = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(1.0, 1.0, 0.0),
        ];
        let r_gt = rotation_matrix(Vector3::z(), 0.4);
        let t_gt = Vector3::new(0.5, -0.2, 1.0);
        let dst = src.map(|point| r_gt * point + t_gt);

        let (r, t, _) = align_kabsch(&src, &dst, false)?;
        assert!((r - r_gt).norm() < 1e-10);
        assert!((t - t_gt).norm() < 1e-10);
        Ok(())
    }
}

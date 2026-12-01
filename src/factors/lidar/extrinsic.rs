//! Unary extrinsic point-to-plane and point-to-line factors for rigid
//! sensor-to-sensor calibration over `X ∈ SE(3)`.
//!
//! - [`LidarExtrinsicFactor`]: maps a target-sensor point through a fixed
//!   reference pose `ref_pose · X` onto a world-frame plane `(n_w, d_w)`.
//! - [`PlaneExtrinsicFactor`]: maps a source-sensor point directly through `X`
//!   onto a destination-sensor [`Plane`] (`n_dst · (X · p_src) + d_dst = 0`).
//! - [`LineExtrinsicFactor`]: projects `(X · p_src - q_dst)` orthogonal to a
//!   3D line direction `d_dst` (`(I - d_dst d_dstᵀ)(X · p_src - q_dst) ∈ ℝ³`).

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{
    expect_finite, expect_manifolds, expect_point_and_sigma, expect_positive,
};
use crate::factors::lidar::Plane;
use crate::factors::{Factor, FactorError, FactorResult};

/// Point-to-plane factor for a single target-sensor return registered through a
/// fixed reference pose `ref_pose` against a world-frame plane.
///
/// ```text
/// r(X) = (1 / σ) · (n_wᵀ · (ref_pose · X · p_target) + d_w)
/// ```
///
/// Variable layout: `[X (SE3)]`. Zero heap allocations per [`Factor::linearize`].
#[derive(Clone)]
pub struct LidarExtrinsicFactor {
    ref_pose: SE3,
    point_target: Vector3<f64>,
    plane_normal: Vector3<f64>,
    plane_offset: f64,
    weight: f64,
}

impl LidarExtrinsicFactor {
    /// Build a factor mapping `point_target` through `ref_pose * X` onto the
    /// plane `plane_normal · p + plane_offset = 0`, whitened by `1 / sigma_m`.
    ///
    /// # Errors
    ///
    /// Non-finite inputs, degenerate `plane_normal`, or non-positive `sigma_m`.
    pub fn new(
        ref_pose: SE3,
        point_target: Vector3<f64>,
        plane_normal: Vector3<f64>,
        plane_offset: f64,
        sigma_m: f64,
    ) -> FactorResult<Self> {
        expect_finite(
            "LidarExtrinsicFactor",
            "ref_pose",
            ref_pose.as_param_slice().iter(),
        )?;
        expect_point_and_sigma("LidarExtrinsicFactor", &point_target, sigma_m)?;
        expect_finite("LidarExtrinsicFactor", "plane_normal", plane_normal.iter())?;
        expect_finite("LidarExtrinsicFactor", "plane_offset", &[plane_offset])?;
        let norm = plane_normal.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(FactorError::Degenerate {
                factor: "LidarExtrinsicFactor",
                what: "plane_normal",
            }
            .log());
        }
        let (unit_normal, scaled_offset) = if (norm - 1.0).abs() < 1e-12 {
            (plane_normal, plane_offset)
        } else {
            (plane_normal / norm, plane_offset / norm)
        };
        Ok(Self {
            ref_pose,
            point_target,
            plane_normal: unit_normal,
            plane_offset: scaled_offset,
            weight: 1.0 / sigma_m,
        })
    }
}

impl Factor for LidarExtrinsicFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let x = SE3::from_param_slice(params[0]);
        let world_from_target = self.ref_pose.compose(&x, None, None);
        let p_world = world_from_target.act(&self.point_target, None, None);
        residual[0] = (self.plane_normal.dot(&p_world) + self.plane_offset) * self.weight;

        if let Some(mut jac) = jacobian {
            let n_target =
                world_from_target
                    .rotation_so3()
                    .inverse(None)
                    .act(&self.plane_normal, None, None)
                    * self.weight;
            let p_cross_n = self.point_target.cross(&n_target);
            *jac.rb_mut().get_mut(0, 0) = n_target.x;
            *jac.rb_mut().get_mut(0, 1) = n_target.y;
            *jac.rb_mut().get_mut(0, 2) = n_target.z;
            *jac.rb_mut().get_mut(0, 3) = p_cross_n.x;
            *jac.rb_mut().get_mut(0, 4) = p_cross_n.y;
            *jac.rb_mut().get_mut(0, 5) = p_cross_n.z;
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, 6)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &["SE3"], "LidarExtrinsicFactor")
    }
}

/// Zero-allocation point-to-plane extrinsic factor mapping `point_src` onto a
/// destination [`Plane`]:
///
/// ```text
/// r(X) = (1 / σ) · (n_dstᵀ · (X · p_src) + d_dst)
/// ```
///
/// Variable layout: `[X (SE3)]`.
#[derive(Clone, Debug)]
pub struct PlaneExtrinsicFactor {
    point_src: Vector3<f64>,
    plane: Plane,
    weight: f64,
}

impl PlaneExtrinsicFactor {
    /// Build a whitened point-to-plane extrinsic factor (`weight = 1 / sigma_m`).
    ///
    /// # Errors
    ///
    /// Non-finite inputs, degenerate plane normal, or non-positive `sigma_m`.
    pub fn new(point_src: Vector3<f64>, plane: Plane, sigma_m: f64) -> FactorResult<Self> {
        expect_point_and_sigma("PlaneExtrinsicFactor", &point_src, sigma_m)?;
        let plane = Plane::new(plane.normal, plane.offset)?;
        Ok(Self {
            point_src,
            plane,
            weight: 1.0 / sigma_m,
        })
    }
}

impl Factor for PlaneExtrinsicFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let t_ds = SE3::from_param_slice(params[0]);
        let p_dst = t_ds.act(&self.point_src, None, None);
        residual[0] = (self.plane.normal.dot(&p_dst) + self.plane.offset) * self.weight;

        if let Some(mut jac) = jacobian {
            let n_s = t_ds
                .rotation_so3()
                .inverse(None)
                .act(&self.plane.normal, None, None)
                * self.weight;
            let p_x_n = self.point_src.cross(&n_s);
            *jac.rb_mut().get_mut(0, 0) = n_s.x;
            *jac.rb_mut().get_mut(0, 1) = n_s.y;
            *jac.rb_mut().get_mut(0, 2) = n_s.z;
            *jac.rb_mut().get_mut(0, 3) = p_x_n.x;
            *jac.rb_mut().get_mut(0, 4) = p_x_n.y;
            *jac.rb_mut().get_mut(0, 5) = p_x_n.z;
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, 6)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &["SE3"], "PlaneExtrinsicFactor")
    }
}

/// Zero-allocation 3D point-to-line extrinsic factor:
///
/// ```text
/// r(X) = (1 / σ) · (I - d_dst · d_dstᵀ) · (X · p_src - q_dst)  ∈ ℝ³
/// ```
///
/// Variable layout: `[X (SE3)]`.
#[derive(Clone, Debug)]
pub struct LineExtrinsicFactor {
    point_src: Vector3<f64>,
    line_point_dst: Vector3<f64>,
    line_direction_dst: Vector3<f64>,
    weight: f64,
}

impl LineExtrinsicFactor {
    /// Build a whitened 3D point-to-line extrinsic factor (`weight = 1 / sigma_m`).
    ///
    /// # Errors
    ///
    /// Non-finite inputs, degenerate `line_direction_dst`, or non-positive `sigma_m`.
    pub fn new(
        point_src: Vector3<f64>,
        line_point_dst: Vector3<f64>,
        line_direction_dst: Vector3<f64>,
        sigma_m: f64,
    ) -> FactorResult<Self> {
        expect_finite("LineExtrinsicFactor", "point_src", point_src.iter())?;
        expect_finite(
            "LineExtrinsicFactor",
            "line_point_dst",
            line_point_dst.iter(),
        )?;
        expect_finite(
            "LineExtrinsicFactor",
            "line_direction_dst",
            line_direction_dst.iter(),
        )?;
        let sigma_m = expect_positive("LineExtrinsicFactor", "sigma_m", sigma_m)?;
        let norm = line_direction_dst.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(FactorError::Degenerate {
                factor: "LineExtrinsicFactor",
                what: "line_direction_dst",
            }
            .log());
        }
        let unit_dir = if (norm - 1.0).abs() < 1e-12 {
            line_direction_dst
        } else {
            line_direction_dst / norm
        };
        Ok(Self {
            point_src,
            line_point_dst,
            line_direction_dst: unit_dir,
            weight: 1.0 / sigma_m,
        })
    }
}

impl Factor for LineExtrinsicFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let t_ds = SE3::from_param_slice(params[0]);
        let p_dst = t_ds.act(&self.point_src, None, None);
        let d = self.line_direction_dst;
        let proj = Matrix3::identity() - d * d.transpose();
        let diff = p_dst - self.line_point_dst;
        let r_vec = (proj * diff) * self.weight;
        residual[0] = r_vec.x;
        residual[1] = r_vec.y;
        residual[2] = r_vec.z;

        if let Some(mut jac) = jacobian {
            let r_mat = t_ds.rotation_so3().rotation_matrix();
            let pr = proj * r_mat * self.weight;
            // d(p_dst)/d(rho) = R_ds; d(p_dst)/d(theta) = -R_ds [p_src]_x.
            let p_hat = Matrix3::new(
                0.0,
                -self.point_src.z,
                self.point_src.y,
                self.point_src.z,
                0.0,
                -self.point_src.x,
                -self.point_src.y,
                self.point_src.x,
                0.0,
            );
            let j_theta = -pr * p_hat;
            for row in 0..3 {
                for col in 0..3 {
                    *jac.rb_mut().get_mut(row, col) = pr[(row, col)];
                    *jac.rb_mut().get_mut(row, 3 + col) = j_theta[(row, col)];
                }
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, 6)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &["SE3"], "LineExtrinsicFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::so3::SO3;

    #[test]
    fn lidar_extrinsic_jacobian_matches_finite_differences()
    -> Result<(), Box<dyn std::error::Error>> {
        let ref_pose = SE3::from_translation_euler(1.2, -0.4, 0.3, 0.1, -0.2, 0.5);
        let x = SE3::from_translation_euler(-0.25, 0.18, 0.07, -0.3, 0.2, 1.1);
        let point = Vector3::new(5.1, -2.3, 1.4);
        let normal = Vector3::new(-0.4, 0.7, 0.59).normalize();
        let factor = LidarExtrinsicFactor::new(ref_pose, point, normal, -3.1, 0.04)?;
        finite_diff_jacobian_parity(&factor, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("LidarExtrinsicFactor parity failed: {e}"))?;
        Ok(())
    }

    #[test]
    fn plane_and_line_extrinsic_jacobians_match_finite_differences()
    -> Result<(), Box<dyn std::error::Error>> {
        let x = SE3::from_translation_euler(0.15, -0.08, 0.22, -0.3, 0.2, 0.9);
        let p_src = Vector3::new(2.4, -0.7, 0.5);
        let plane = Plane::new(Vector3::new(0.2, -0.3, -0.93), 2.4)?;
        let line_dir = Vector3::new(0.8, 0.1, 0.1).normalize();
        let line_pt = Vector3::new(0.1, -0.15, 2.55);

        let fp = PlaneExtrinsicFactor::new(p_src, plane, 0.02)?;
        let fe = LineExtrinsicFactor::new(p_src, line_pt, line_dir, 0.03)?;
        finite_diff_jacobian_parity(&fp, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("PlaneExtrinsicFactor parity failed: {e}"))?;
        finite_diff_jacobian_parity(&fe, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("LineExtrinsicFactor parity failed: {e}"))?;
        Ok(())
    }

    #[test]
    fn rejects_bad_inputs_and_validates_variables() -> FactorResult<()> {
        assert!(
            LidarExtrinsicFactor::new(SE3::identity(), Vector3::x(), Vector3::zeros(), 0.0, 0.1)
                .is_err()
        );
        assert!(
            LineExtrinsicFactor::new(Vector3::x(), Vector3::y(), Vector3::zeros(), 0.1).is_err()
        );

        let plane = Plane::new(Vector3::z(), -1.0)?;
        let fp = PlaneExtrinsicFactor::new(Vector3::x(), plane, 0.05)?;
        let se3_var = Variable::new(SE3::identity());
        let so3_var = Variable::new(SO3::identity());
        fp.validate_variables(&[&se3_var])?;
        assert!(fp.validate_variables(&[&so3_var]).is_err());
        Ok(())
    }
}

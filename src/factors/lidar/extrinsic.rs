//! Unary extrinsic point-to-plane and point-to-line factors for sensor-to-sensor
//! calibration over any [`ActsOnPoints3`] manifold (defaulting to [`SE3`]).
//!
//! - [`LidarExtrinsicFactor<G>`]: maps a target-sensor point through a fixed
//!   reference pose `ref_pose` (`SE3`) composed with `X: G` onto a world-frame
//!   plane `(n_w, d_w)`.
//! - [`PlaneExtrinsicFactor<G>`]: maps a source-sensor point directly through `X: G`
//!   onto a destination-sensor [`Plane`] (`n_dst · (X ⊙ p_src) + d_dst = 0`).
//! - [`LineExtrinsicFactor<G>`]: projects `(X ⊙ p_src - q_dst)` orthogonal to a
//!   3D line direction `d_dst` (`(I - d_dst d_dstᵀ)(X ⊙ p_src - q_dst) ∈ ℝ³`).

use std::marker::PhantomData;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::ActsOnPoints3;
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::group_point::act_point;
use crate::factors::common::validate::{
    expect_finite, expect_manifolds, expect_point_and_sigma, expect_positive,
};
use crate::factors::lidar::Plane;
use crate::factors::{Factor, FactorError, FactorResult};

fn linearize_point_on_plane<G: ActsOnPoints3>(
    x: &G,
    point_src: &Vector3<f64>,
    normal: &Vector3<f64>,
    offset: f64,
    weight: f64,
    residual: &mut [f64],
    jacobian: Option<faer::mat::MatMut<'_, f64>>,
) {
    if let Some(mut jac) = jacobian {
        let acted = act_point(x, point_src);
        residual[0] = (normal.dot(&acted.world) + offset) * weight;
        for col in 0..G::DOF {
            let col_vec = acted.d_state.fixed_view::<3, 1>(0, col);
            *jac.rb_mut().get_mut(0, col) = normal.dot(&col_vec) * weight;
        }
    } else {
        let p = x.act(point_src, None, None);
        residual[0] = (normal.dot(&p) + offset) * weight;
    }
}

/// Point-to-plane factor for a single target-sensor return registered through a
/// fixed reference pose `ref_pose` (`SE3`) against a world-frame plane.
///
/// ```text
/// r(X) = (1 / σ) · (n_wᵀ · (ref_pose ⊙ (X ⊙ p_target)) + d_w)
/// ```
///
/// Variable layout: `[X (G)]`. Zero heap allocations per [`Factor::linearize`].
#[derive(Clone, Debug)]
pub struct LidarExtrinsicFactor<G: ActsOnPoints3 = SE3> {
    point_target: Vector3<f64>,
    // World plane pre-transformed into `ref_pose`'s frame:
    // n_wᵀ · (R_ref · q + t_ref) + d_w = (R_refᵀ n_w)ᵀ · q + (n_wᵀ t_ref + d_w).
    plane_in_ref: Plane,
    weight: f64,
    _group: PhantomData<fn() -> G>,
}

impl<G: ActsOnPoints3> LidarExtrinsicFactor<G> {
    /// Build a factor mapping `point_target` through `ref_pose ⊙ (X ⊙ point_target)`
    /// onto the plane `plane_normal · p + plane_offset = 0`, whitened by `1 / sigma_m`.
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
        let world_plane = Plane::new(plane_normal, plane_offset)?;
        let r_ref = ref_pose.rotation_so3().rotation_matrix();
        let t_ref = ref_pose.translation();
        let plane_in_ref = Plane::new(
            r_ref.transpose() * world_plane.normal,
            world_plane.normal.dot(&t_ref) + world_plane.offset,
        )?;
        Ok(Self {
            point_target,
            plane_in_ref,
            weight: 1.0 / sigma_m,
            _group: PhantomData,
        })
    }
}

impl<G: ActsOnPoints3> Factor for LidarExtrinsicFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let x = G::from_param_slice(params[0]);
        linearize_point_on_plane(
            &x,
            &self.point_target,
            &self.plane_in_ref.normal,
            self.plane_in_ref.offset,
            self.weight,
            residual,
            jacobian,
        );
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, G::DOF)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "LidarExtrinsicFactor")
    }
}

/// Zero-allocation point-to-plane extrinsic factor mapping `point_src` onto a
/// destination [`Plane`]:
///
/// ```text
/// r(X) = (1 / σ) · (n_dstᵀ · (X ⊙ p_src) + d_dst)
/// ```
///
/// Variable layout: `[X (G)]`.
#[derive(Clone, Debug)]
pub struct PlaneExtrinsicFactor<G: ActsOnPoints3 = SE3> {
    point_src: Vector3<f64>,
    plane: Plane,
    weight: f64,
    _group: PhantomData<fn() -> G>,
}

impl<G: ActsOnPoints3> PlaneExtrinsicFactor<G> {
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
            _group: PhantomData,
        })
    }
}

impl<G: ActsOnPoints3> Factor for PlaneExtrinsicFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let x = G::from_param_slice(params[0]);
        linearize_point_on_plane(
            &x,
            &self.point_src,
            &self.plane.normal,
            self.plane.offset,
            self.weight,
            residual,
            jacobian,
        );
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, G::DOF)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "PlaneExtrinsicFactor")
    }
}

/// Zero-allocation 3D point-to-line extrinsic factor:
///
/// ```text
/// r(X) = (1 / σ) · (I - d_dst · d_dstᵀ) · (X ⊙ p_src - q_dst)  ∈ ℝ³
/// ```
///
/// Variable layout: `[X (G)]`.
#[derive(Clone, Debug)]
pub struct LineExtrinsicFactor<G: ActsOnPoints3 = SE3> {
    point_src: Vector3<f64>,
    line_point_dst: Vector3<f64>,
    line_direction_dst: Vector3<f64>,
    weight: f64,
    _group: PhantomData<fn() -> G>,
}

impl<G: ActsOnPoints3> LineExtrinsicFactor<G> {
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
            _group: PhantomData,
        })
    }
}

impl<G: ActsOnPoints3> Factor for LineExtrinsicFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let t_ds = G::from_param_slice(params[0]);
        let d = self.line_direction_dst;
        let proj = Matrix3::identity() - d * d.transpose();
        if let Some(mut jac) = jacobian {
            let acted = act_point(&t_ds, &self.point_src);
            let r_vec = (proj * (acted.world - self.line_point_dst)) * self.weight;
            residual[0] = r_vec.x;
            residual[1] = r_vec.y;
            residual[2] = r_vec.z;
            let p_jac = (proj * acted.d_state) * self.weight;
            for row in 0..3 {
                for col in 0..G::DOF {
                    *jac.rb_mut().get_mut(row, col) = p_jac[(row, col)];
                }
            }
        } else {
            let p_dst = t_ds.act(&self.point_src, None, None);
            let r_vec = (proj * (p_dst - self.line_point_dst)) * self.weight;
            residual[0] = r_vec.x;
            residual[1] = r_vec.y;
            residual[2] = r_vec.z;
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_manifolds(variables, &[G::NAME], "LineExtrinsicFactor")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::common::conformance::{Block, finite_diff_jacobian_parity};
    use apex_manifolds::se23::SE23;
    use apex_manifolds::sim3::Sim3;
    use apex_manifolds::so3::SO3;
    use nalgebra::UnitQuaternion;

    #[test]
    fn lidar_extrinsic_jacobian_matches_finite_differences()
    -> Result<(), Box<dyn std::error::Error>> {
        let ref_pose = SE3::from_translation_euler(1.2, -0.4, 0.3, 0.1, -0.2, 0.5);
        let x = SE3::from_translation_euler(-0.25, 0.18, 0.07, -0.3, 0.2, 1.1);
        let point = Vector3::new(5.1, -2.3, 1.4);
        let normal = Vector3::new(-0.4, 0.7, 0.59).normalize();
        let factor = LidarExtrinsicFactor::<SE3>::new(ref_pose.clone(), point, normal, -3.1, 0.04)?;
        finite_diff_jacobian_parity(&factor, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("LidarExtrinsicFactor parity failed: {e}"))?;

        let rot = UnitQuaternion::from_euler_angles(0.15, -0.22, 0.3);
        let se23 = SE23::new(
            Vector3::new(0.2, -0.1, 0.3),
            Vector3::new(0.5, 0.1, -0.2),
            rot,
        );
        finite_diff_jacobian_parity(
            &LidarExtrinsicFactor::<SE23>::new(ref_pose.clone(), point, normal, -3.1, 0.04)?,
            &[Block::lie(&se23)],
            1e-4,
        )?;
        let sim3 = Sim3::new(Vector3::new(0.2, -0.1, 0.3), rot, 1.25);
        finite_diff_jacobian_parity(
            &LidarExtrinsicFactor::<Sim3>::new(ref_pose, point, normal, -3.1, 0.04)?,
            &[Block::lie(&sim3)],
            1e-4,
        )?;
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

        let fp = PlaneExtrinsicFactor::<SE3>::new(p_src, plane.clone(), 0.02)?;
        let fe = LineExtrinsicFactor::<SE3>::new(p_src, line_pt, line_dir, 0.03)?;
        finite_diff_jacobian_parity(&fp, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("PlaneExtrinsicFactor parity failed: {e}"))?;
        finite_diff_jacobian_parity(&fe, &[Block::lie(&x)], 1e-4)
            .map_err(|e| format!("LineExtrinsicFactor parity failed: {e}"))?;

        let rot = UnitQuaternion::from_euler_angles(-0.2, 0.15, 0.4);
        let se23 = SE23::new(
            Vector3::new(0.1, -0.2, 0.3),
            Vector3::new(0.4, -0.1, 0.2),
            rot,
        );
        let sim3 = Sim3::new(Vector3::new(0.1, -0.2, 0.3), rot, 1.3);
        finite_diff_jacobian_parity(
            &PlaneExtrinsicFactor::<SE23>::new(p_src, plane.clone(), 0.02)?,
            &[Block::lie(&se23)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &PlaneExtrinsicFactor::<Sim3>::new(p_src, plane, 0.02)?,
            &[Block::lie(&sim3)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &LineExtrinsicFactor::<SE23>::new(p_src, line_pt, line_dir, 0.03)?,
            &[Block::lie(&se23)],
            1e-4,
        )?;
        finite_diff_jacobian_parity(
            &LineExtrinsicFactor::<Sim3>::new(p_src, line_pt, line_dir, 0.03)?,
            &[Block::lie(&sim3)],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn rejects_bad_inputs_and_validates_variables() -> FactorResult<()> {
        assert!(
            LidarExtrinsicFactor::<SE3>::new(
                SE3::identity(),
                Vector3::x(),
                Vector3::zeros(),
                0.0,
                0.1
            )
            .is_err()
        );
        assert!(
            LineExtrinsicFactor::<SE3>::new(Vector3::x(), Vector3::y(), Vector3::zeros(), 0.1)
                .is_err()
        );

        let plane = Plane::new(Vector3::z(), -1.0)?;
        let fp = PlaneExtrinsicFactor::<SE3>::new(Vector3::x(), plane, 0.05)?;
        let se3_var = Variable::new(SE3::identity());
        let so3_var = Variable::new(SO3::identity());
        fp.validate_variables(&[&se3_var])?;
        assert!(fp.validate_variables(&[&so3_var]).is_err());
        Ok(())
    }
}

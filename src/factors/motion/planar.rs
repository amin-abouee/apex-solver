//! Planar-motion constraint for ground vehicles.

use std::marker::PhantomData;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::{HasRotation, HasTranslation3};
use apex_manifolds::se3::SE3;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix3, Vector3};

use crate::core::variable::ManifoldVariable;
use crate::factors::{Factor, FactorResult};

const MAX_DOF: usize = 10;

/// A vehicle confined to a horizontal plane: fixed height, no roll, no pitch.
///
/// ```text
/// r = [ t.z − height,          altitude
///       e_zᵀ·R·e_x,            body x-axis is level
///       e_zᵀ·R·e_y ]           body y-axis is level      (3D)
/// ```
///
/// The two tilt rows are the world-z components of the body's x and y axes,
/// rather than roll and pitch angles: extracting Euler angles introduces a
/// gimbal singularity and a discontinuity that a least-squares residual should
/// not have, while these rows are smooth everywhere and vanish on exactly the
/// same set.
///
/// Three constraints per pose. On an indoor or road vehicle they remove the
/// three least-observable degrees of freedom in a 6-DOF estimate.
///
/// # Parameter layout (1 block)
///
/// ```text
/// params[0]: a state with 3-D rotation and translation (`SE3`, `SE23`, `Sim3`, `SGal3`)
/// ```
#[derive(Debug, Clone)]
pub struct PlanarMotionFactor<G: HasRotation + HasTranslation3 = SE3> {
    /// World height of the plane the vehicle travels on [m].
    height: f64,
    group: PhantomData<fn() -> G>,
}

impl<G: HasRotation + HasTranslation3> PlanarMotionFactor<G> {
    /// Constrain the pose to the plane `z = height`.
    #[must_use]
    pub fn new(height: f64) -> Self {
        Self {
            height,
            group: PhantomData,
        }
    }

    /// Constrain the pose to the plane `z = 0`.
    #[must_use]
    pub fn ground() -> Self {
        Self::new(0.0)
    }
}

impl<G: HasRotation + HasTranslation3 + Send + Sync + 'static> Factor for PlanarMotionFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        const { assert!(G::DOF <= MAX_DOF) };
        let state = G::from_param_slice(params[0]);
        // Roll and pitch are the world z components of the body x and y axes.
        let rotation = state.rotation_so3();
        let mut d_x = Matrix3::zeros();
        let mut d_y = Matrix3::zeros();
        let body_x = rotation.act(&Vector3::x(), Some(&mut d_x), None);
        let body_y = rotation.act(&Vector3::y(), Some(&mut d_y), None);
        residual[0] = state.translation_vec().z - self.height;
        residual[1] = body_x.z;
        residual[2] = body_y.z;

        let Some(mut jac) = jacobian else { return };
        jac.rb_mut().fill(0.0);

        let mut t_cols = [[0.0; 3]; MAX_DOF];
        state.write_translation_jacobian(&mut t_cols[..G::DOF]);
        for (col, axis) in t_cols[..G::DOF].iter().enumerate() {
            *jac.rb_mut().get_mut(0, col) = axis[2];
        }

        for col in 0..3 {
            *jac.rb_mut().get_mut(1, G::ROTATION_OFFSET + col) = d_x[(2, col)];
            *jac.rb_mut().get_mut(2, G::ROTATION_OFFSET + col) = d_y[(2, col)];
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, G::DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        crate::factors::common::validate::expect_manifolds(
            variables,
            &[G::NAME],
            "PlanarMotionFactor",
        )
    }
}

//! GNSS velocity factor (GTSAM `GPSVelocityFactor` analogue).
//!
//! 3D velocity prior from GNSS (e.g. Doppler-derived velocity in the ECEF or
//! local tangent frame). Generic over [`Velocity3`]: works on plain R³ (`Rn`)
//! as well as velocity-carrying Lie groups (`SE23`, `SGal3`).
//! For a *raw* Doppler range-rate along the satellite line of sight see
//! [`DopplerFactor`](super::DopplerFactor) and [`DopplerStateFactor`](super::DopplerStateFactor).

use std::marker::PhantomData;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::HasVelocity;
use apex_manifolds::rn::Rn;
use apex_manifolds::se23::SE23;
use apex_manifolds::sgal3::SGal3;
use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use crate::core::variable::ManifoldVariable;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
use crate::factors::{Factor, FactorResult};

/// Type-system capability for variables carrying a 3D world-frame velocity:
/// either a plain `Rn(3)` velocity vector or a Lie group implementing [`HasVelocity`].
pub trait Velocity3: LieGroup {
    /// Tangent-space columns in the factor Jacobian (`3` for `Rn`, `Self::DOF` for Lie groups).
    const BLOCK_DOF: usize;

    /// Extract the 3D world-frame velocity from a parameter slice.
    fn extract_velocity(params: &[f64]) -> Vector3<f64>;

    /// Write `BLOCK_DOF` columns of `∂v(g ⊞ δ)/∂δ` (at `δ = 0`) into `cols[..BLOCK_DOF]`.
    fn write_velocity_jacobian(params: &[f64], cols: &mut [[f64; 3]]);
}

impl Velocity3 for Rn {
    const BLOCK_DOF: usize = 3;

    fn extract_velocity(params: &[f64]) -> Vector3<f64> {
        Vector3::new(params[0], params[1], params[2])
    }

    fn write_velocity_jacobian(_params: &[f64], cols: &mut [[f64; 3]]) {
        cols[0] = [1.0, 0.0, 0.0];
        cols[1] = [0.0, 1.0, 0.0];
        cols[2] = [0.0, 0.0, 1.0];
    }
}

fn write_has_velocity_jacobian<G: HasVelocity>(params: &[f64], cols: &mut [[f64; 3]]) {
    cols[..G::DOF].fill([0.0; 3]);
    let state = G::from_param_slice(params);
    let rot = state.body_to_world();
    for (offset, slot) in cols[G::VELOCITY_AT..G::VELOCITY_AT + 3]
        .iter_mut()
        .enumerate()
    {
        *slot = [rot[(0, offset)], rot[(1, offset)], rot[(2, offset)]];
    }
}

impl Velocity3 for SE23 {
    const BLOCK_DOF: usize = Self::DOF;

    fn extract_velocity(params: &[f64]) -> Vector3<f64> {
        Self::from_param_slice(params).world_velocity()
    }

    fn write_velocity_jacobian(params: &[f64], cols: &mut [[f64; 3]]) {
        write_has_velocity_jacobian::<Self>(params, cols);
    }
}

impl Velocity3 for SGal3 {
    const BLOCK_DOF: usize = Self::DOF;

    fn extract_velocity(params: &[f64]) -> Vector3<f64> {
        Self::from_param_slice(params).world_velocity()
    }

    fn write_velocity_jacobian(params: &[f64], cols: &mut [[f64; 3]]) {
        write_has_velocity_jacobian::<Self>(params, cols);
    }
}

/// GNSS velocity factor over any [`Velocity3`] state (`Rn(3)`, `SE23`, `SGal3`).
#[derive(Clone, Debug)]
pub struct GpsVelocityFactor<V: Velocity3 = Rn> {
    /// Measured 3D velocity [m/s].
    pub measurement: Vector3<f64>,
    _group: PhantomData<fn() -> V>,
}

impl<V: Velocity3> GpsVelocityFactor<V> {
    /// Create the factor from the measured velocity.
    #[must_use]
    pub fn new(measurement: Vector3<f64>) -> Self {
        Self {
            measurement,
            _group: PhantomData,
        }
    }
}

impl<V: Velocity3 + Send + Sync + 'static> Factor for GpsVelocityFactor<V> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 1, "GpsVelocityFactor expects 1 variable");
        debug_assert!(V::BLOCK_DOF <= 16, "Velocity3 BLOCK_DOF exceeds scratch");

        let v = V::extract_velocity(params[0]);
        let r = v - self.measurement;
        residual[..3].copy_from_slice(r.as_slice());

        let Some(mut jac) = jacobian else { return };
        let mut cols = [[0.0; 3]; 16];
        V::write_velocity_jacobian(params[0], &mut cols[..V::BLOCK_DOF]);
        for (col, col_vec) in cols[..V::BLOCK_DOF].iter().enumerate() {
            for (row, &val) in col_vec.iter().enumerate() {
                *jac.rb_mut().get_mut(row, col) = val;
            }
        }
    }

    fn residual_dim(&self) -> usize {
        3
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (3, V::BLOCK_DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 1, "GpsVelocityFactor")?;
        expect_manifold(variables[0], 0, V::NAME, "GpsVelocityFactor")?;
        if V::NAME == Rn::NAME {
            expect_size(variables[0], 0, 3, "GpsVelocityFactor")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use apex_manifolds::Tangent;
    use apex_manifolds::se23::SE23Tangent;
    use apex_manifolds::sgal3::SGal3Tangent;
    use nalgebra::UnitQuaternion;

    #[test]
    fn residual_and_jacobian_are_identity() {
        let factor = GpsVelocityFactor::<Rn>::new(Vector3::new(1.0, -2.0, 0.5));
        let v = [1.2, -2.0, 0.3];

        let mut residual = vec![0.0; 3];
        let mut jac_buf = vec![99.0; 9];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, 3, 3);
        factor.linearize(&[&v], &mut residual, Some(jac_mut));

        assert!((residual[0] - 0.2).abs() < 1e-12);
        assert!(residual[1].abs() < 1e-12);
        assert!((residual[2] + 0.2).abs() < 1e-12);
        for row in 0..3 {
            for col in 0..3 {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((jac_buf[col * 3 + row] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn gps_velocity_se23_and_sgal3_fd_and_dirty_jacobian() {
        const EPS: f64 = 1e-6;
        const TOL: f64 = 1e-5;
        let z = Vector3::new(2.0, -1.5, 0.7);

        // SE23 check
        let se23 = SE23::new(
            Vector3::new(1.0, 2.0, -0.5),
            Vector3::new(1.5, -1.0, 0.4),
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.4),
        );
        let f_se23 = GpsVelocityFactor::<SE23>::new(z);
        let p = se23.as_param_slice().to_vec();
        let mut r0 = vec![0.0; 3];
        let mut jac = faer::Mat::<f64>::from_fn(3, SE23::DOF, |r, c| (r * 9 + c + 1) as f64);
        f_se23.linearize(&[&p], &mut r0, Some(jac.as_mut()));
        for col in 0..SE23::DOF {
            let mut tan = vec![0.0; SE23::DOF];
            tan[col] = EPS;
            let pert = se23.right_plus(&SE23Tangent::from_slice(&tan), None, None);
            let mut rp = vec![0.0; 3];
            f_se23.linearize(&[pert.as_param_slice()], &mut rp, None);
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!(
                    (fd - *jac.get(row, col)).abs() < TOL,
                    "SE23 J[{row},{col}] fd={fd} ana={}",
                    jac.get(row, col)
                );
            }
        }

        // SGal3 check
        let sgal3 = SGal3::new(
            Vector3::new(-0.5, 1.0, 2.0),
            Vector3::new(2.3, -1.1, 0.2),
            UnitQuaternion::from_euler_angles(-0.2, 0.5, -0.1),
            1.25,
        );
        let f_sgal3 = GpsVelocityFactor::<SGal3>::new(z);
        let p = sgal3.as_param_slice().to_vec();
        let mut r0 = vec![0.0; 3];
        let mut jac = faer::Mat::<f64>::from_fn(3, SGal3::DOF, |r, c| (r * 10 + c + 1) as f64);
        f_sgal3.linearize(&[&p], &mut r0, Some(jac.as_mut()));
        for col in 0..SGal3::DOF {
            let mut tan = vec![0.0; SGal3::DOF];
            tan[col] = EPS;
            let pert = sgal3.right_plus(&SGal3Tangent::from_slice(&tan), None, None);
            let mut rp = vec![0.0; 3];
            f_sgal3.linearize(&[pert.as_param_slice()], &mut rp, None);
            for row in 0..3 {
                let fd = (rp[row] - r0[row]) / EPS;
                assert!(
                    (fd - *jac.get(row, col)).abs() < TOL,
                    "SGal3 J[{row},{col}] fd={fd} ana={}",
                    jac.get(row, col)
                );
            }
        }
    }
}

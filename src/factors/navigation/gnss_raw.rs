//! Raw GNSS pseudorange and Doppler (range-rate) factors
//! (GTSAM `PseudorangeFactor` / `DopplerFactor` analogues).
//!
//! # Pseudorange
//!
//! ```text
//! r = ‖s − x‖ + b − ρ_measured        (1D, meters)
//! ```
//! with receiver position `x`, receiver clock bias `b` (in **meters**, i.e.
//! already range-equivalent), satellite position `s` and measured
//! pseudorange `ρ` fixed in the factor.
//!
//! # Doppler (range rate)
//!
//! ```text
//! r = f̂ᵀ·(v_s − v_r) − ρ̇_measured    (1D, m/s)
//! f̂ = (s − x)/‖s − x‖
//! ```
//! over receiver position and velocity; satellite position/velocity are
//! fixed ephemeris inputs. Both split `[position, velocity]` variables
//! ([`DopplerFactor`]) and combined kinematic Lie-group variables
//! ([`DopplerStateFactor`]) are supported.

use std::marker::PhantomData;

use apex_manifolds::LieGroup;
use apex_manifolds::capability::HasTranslation3;
use apex_manifolds::rn::Rn;
use apex_manifolds::se3::SE3;
use apex_manifolds::se23::SE23;
use apex_manifolds::sgal3::SGal3;
use apex_manifolds::sim3::Sim3;
use faer::prelude::ReborrowMut;
use nalgebra::Vector3;

use super::gps_velocity::Velocity3;
use crate::core::variable::ManifoldVariable;
use crate::factors::common::validate::{expect_count, expect_manifold, expect_size};
use crate::factors::{Factor, FactorResult};

const GNSS_DEGENERACY_PENALTY: f64 = 1.0e6;

/// Widest position or velocity tangent block the stack Jacobian scratch holds;
/// a wider [`Position3`] or [`Velocity3`] group fails to compile.
const MAX_BLOCK_DOF: usize = 16;

/// Type-system capability for variables carrying a 3D world-frame position:
/// either a plain `Rn(3)` point or a Lie group implementing [`HasTranslation3`].
pub trait Position3: LieGroup {
    /// Tangent-space columns in the factor Jacobian (`3` for `Rn`, `Self::DOF` for Lie groups).
    const BLOCK_DOF: usize;

    /// Extract the 3D position from a parameter slice.
    fn extract_position(params: &[f64]) -> Vector3<f64>;

    /// Write `BLOCK_DOF` columns of `∂t(g ⊞ δ)/∂δ` (at `δ = 0`) into `cols[..BLOCK_DOF]`.
    fn write_position_jacobian(params: &[f64], cols: &mut [[f64; 3]]);
}

impl Position3 for Rn {
    const BLOCK_DOF: usize = 3;

    fn extract_position(params: &[f64]) -> Vector3<f64> {
        Vector3::new(params[0], params[1], params[2])
    }

    fn write_position_jacobian(_params: &[f64], cols: &mut [[f64; 3]]) {
        cols[0] = [1.0, 0.0, 0.0];
        cols[1] = [0.0, 1.0, 0.0];
        cols[2] = [0.0, 0.0, 1.0];
    }
}

macro_rules! impl_position3_for_has_translation3 {
    ($($t:ty),* $(,)?) => {
        $(
            impl Position3 for $t {
                const BLOCK_DOF: usize = Self::DOF;

                fn extract_position(params: &[f64]) -> Vector3<f64> {
                    Self::from_param_slice(params).translation_vec()
                }

                fn write_position_jacobian(params: &[f64], cols: &mut [[f64; 3]]) {
                    Self::from_param_slice(params).write_translation_jacobian(cols);
                }
            }
        )*
    };
}

impl_position3_for_has_translation3!(SE3, SE23, Sim3, SGal3);

/// Raw pseudorange factor over `[receiver position (P), clock bias (1)]`.
#[derive(Clone, Debug)]
pub struct PseudorangeFactor<P: Position3 = Rn> {
    /// Satellite position (ECEF or the graph's global frame) \[m\].
    pub satellite_position: Vector3<f64>,
    /// Measured pseudorange \[m\] (includes the receiver clock bias).
    pub measured_range: f64,
    _group: PhantomData<fn() -> P>,
}

impl<P: Position3> PseudorangeFactor<P> {
    /// Create the factor from satellite position and measured pseudorange.
    #[must_use]
    pub fn new(satellite_position: Vector3<f64>, measured_range: f64) -> Self {
        Self {
            satellite_position,
            measured_range,
            _group: PhantomData,
        }
    }
}

impl<P: Position3 + Send + Sync + 'static> Factor for PseudorangeFactor<P> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(
            params.len(),
            2,
            "PseudorangeFactor expects [position, clock bias]"
        );
        const { assert!(P::BLOCK_DOF <= MAX_BLOCK_DOF) };
        debug_assert_eq!(params[1].len(), 1, "params[1] must be a scalar clock bias");

        let pos = P::extract_position(params[0]);
        let bias = params[1][0];
        let delta = pos - self.satellite_position;
        let dist = delta.norm();

        if dist < 1e-9 {
            // Receiver exactly at the satellite: geometry is undefined.
            // Bounded constant penalty keeps the factor from becoming free.
            residual[0] = GNSS_DEGENERACY_PENALTY;
            if let Some(mut jac) = jacobian {
                jac.rb_mut().fill(0.0);
            }
            return;
        }

        residual[0] = dist + bias - self.measured_range;

        let Some(mut jac) = jacobian else { return };
        let d_dist_d_pos = delta / dist; // 1×3
        let mut cols = [[0.0; 3]; MAX_BLOCK_DOF];
        P::write_position_jacobian(params[0], &mut cols[..P::BLOCK_DOF]);
        for (col, col_vec) in cols[..P::BLOCK_DOF].iter().enumerate() {
            let dot = d_dist_d_pos.x * col_vec[0]
                + d_dist_d_pos.y * col_vec[1]
                + d_dist_d_pos.z * col_vec[2];
            *jac.rb_mut().get_mut(0, col) = dot;
        }
        *jac.rb_mut().get_mut(0, P::BLOCK_DOF) = 1.0;
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, P::BLOCK_DOF + 1)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 2, "PseudorangeFactor")?;
        expect_manifold(variables[0], 0, P::NAME, "PseudorangeFactor")?;
        if P::NAME == Rn::NAME {
            expect_size(variables[0], 0, 3, "PseudorangeFactor")?;
        }
        expect_manifold(variables[1], 1, Rn::NAME, "PseudorangeFactor")?;
        expect_size(variables[1], 1, 1, "PseudorangeFactor")
    }
}

struct DopplerCore {
    residual: f64,
    pos_grad: Vector3<f64>,
    vel_grad: Vector3<f64>,
    valid: bool,
}

fn evaluate_doppler_core(
    sat_pos: &Vector3<f64>,
    sat_vel: &Vector3<f64>,
    measured_range_rate: f64,
    pos: Vector3<f64>,
    vel: Vector3<f64>,
) -> DopplerCore {
    let delta = sat_pos - pos;
    let dist = delta.norm();
    if dist < 1e-9 {
        return DopplerCore {
            residual: GNSS_DEGENERACY_PENALTY,
            pos_grad: Vector3::zeros(),
            vel_grad: Vector3::zeros(),
            valid: false,
        };
    }

    let f_hat = delta / dist;
    let rel_vel = sat_vel - vel;
    let range_rate = f_hat.dot(&rel_vel);
    let proj = rel_vel - f_hat * range_rate;
    DopplerCore {
        residual: range_rate - measured_range_rate,
        // ∂(f̂ᵀΔv)/∂x = −(Δv − (f̂ᵀΔv)f̂)/d
        pos_grad: -proj / dist,
        // ∂(f̂ᵀΔv)/∂vel_r = −f̂
        vel_grad: -f_hat,
        valid: true,
    }
}

/// Doppler range-rate factor over `[receiver position (P), receiver velocity (V)]`.
#[derive(Clone, Debug)]
pub struct DopplerFactor<P: Position3 = Rn, V: Velocity3 = Rn> {
    /// Satellite position (fixed ephemeris) \[m\].
    pub satellite_position: Vector3<f64>,
    /// Satellite velocity (fixed ephemeris) [m/s].
    pub satellite_velocity: Vector3<f64>,
    /// Measured range rate [m/s] (positive: range increasing).
    pub measured_range_rate: f64,
    _groups: PhantomData<fn() -> (P, V)>,
}

impl<P: Position3, V: Velocity3> DopplerFactor<P, V> {
    /// Create the factor from fixed satellite ephemeris and the measured
    /// range rate.
    #[must_use]
    pub fn new(
        satellite_position: Vector3<f64>,
        satellite_velocity: Vector3<f64>,
        measured_range_rate: f64,
    ) -> Self {
        Self {
            satellite_position,
            satellite_velocity,
            measured_range_rate,
            _groups: PhantomData,
        }
    }
}

impl<P: Position3 + Send + Sync + 'static, V: Velocity3 + Send + Sync + 'static> Factor
    for DopplerFactor<P, V>
{
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(
            params.len(),
            2,
            "DopplerFactor expects [position, velocity]"
        );
        const { assert!(P::BLOCK_DOF <= MAX_BLOCK_DOF && V::BLOCK_DOF <= MAX_BLOCK_DOF) };

        let core = evaluate_doppler_core(
            &self.satellite_position,
            &self.satellite_velocity,
            self.measured_range_rate,
            P::extract_position(params[0]),
            V::extract_velocity(params[1]),
        );
        residual[0] = core.residual;

        let Some(mut jac) = jacobian else { return };
        if !core.valid {
            jac.rb_mut().fill(0.0);
            return;
        }

        let mut pos_cols = [[0.0; 3]; MAX_BLOCK_DOF];
        P::write_position_jacobian(params[0], &mut pos_cols[..P::BLOCK_DOF]);
        for (col, col_vec) in pos_cols[..P::BLOCK_DOF].iter().enumerate() {
            *jac.rb_mut().get_mut(0, col) = core.pos_grad.x * col_vec[0]
                + core.pos_grad.y * col_vec[1]
                + core.pos_grad.z * col_vec[2];
        }

        let mut vel_cols = [[0.0; 3]; MAX_BLOCK_DOF];
        V::write_velocity_jacobian(params[1], &mut vel_cols[..V::BLOCK_DOF]);
        for (col, col_vec) in vel_cols[..V::BLOCK_DOF].iter().enumerate() {
            *jac.rb_mut().get_mut(0, P::BLOCK_DOF + col) = core.vel_grad.x * col_vec[0]
                + core.vel_grad.y * col_vec[1]
                + core.vel_grad.z * col_vec[2];
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, P::BLOCK_DOF + V::BLOCK_DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 2, "DopplerFactor")?;
        expect_manifold(variables[0], 0, P::NAME, "DopplerFactor")?;
        if P::NAME == Rn::NAME {
            expect_size(variables[0], 0, 3, "DopplerFactor")?;
        }
        expect_manifold(variables[1], 1, V::NAME, "DopplerFactor")?;
        if V::NAME == Rn::NAME {
            expect_size(variables[1], 1, 3, "DopplerFactor")?;
        }
        Ok(())
    }
}

/// Doppler range-rate factor on a single coupled kinematic state `G` carrying
/// both position and velocity (`SE23`, `SGal3`).
#[derive(Clone, Debug)]
pub struct DopplerStateFactor<G: Position3 + Velocity3 = SE23> {
    /// Satellite position (fixed ephemeris) \[m\].
    pub satellite_position: Vector3<f64>,
    /// Satellite velocity (fixed ephemeris) [m/s].
    pub satellite_velocity: Vector3<f64>,
    /// Measured range rate [m/s] (positive: range increasing).
    pub measured_range_rate: f64,
    _group: PhantomData<fn() -> G>,
}

impl<G: Position3 + Velocity3> DopplerStateFactor<G> {
    /// Create the factor from fixed satellite ephemeris and the measured range rate.
    #[must_use]
    pub fn new(
        satellite_position: Vector3<f64>,
        satellite_velocity: Vector3<f64>,
        measured_range_rate: f64,
    ) -> Self {
        Self {
            satellite_position,
            satellite_velocity,
            measured_range_rate,
            _group: PhantomData,
        }
    }
}

impl<G: Position3 + Velocity3 + Send + Sync + 'static> Factor for DopplerStateFactor<G> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        debug_assert_eq!(params.len(), 1, "DopplerStateFactor expects 1 variable");
        const { assert!(<G as Position3>::BLOCK_DOF <= MAX_BLOCK_DOF) };
        let dof = <G as Position3>::BLOCK_DOF;

        let core = evaluate_doppler_core(
            &self.satellite_position,
            &self.satellite_velocity,
            self.measured_range_rate,
            G::extract_position(params[0]),
            G::extract_velocity(params[0]),
        );
        residual[0] = core.residual;

        let Some(mut jac) = jacobian else { return };
        jac.rb_mut().fill(0.0);
        if !core.valid {
            return;
        }

        let mut pos_cols = [[0.0; 3]; MAX_BLOCK_DOF];
        let mut vel_cols = [[0.0; 3]; MAX_BLOCK_DOF];
        G::write_position_jacobian(params[0], &mut pos_cols[..dof]);
        G::write_velocity_jacobian(params[0], &mut vel_cols[..dof]);
        for col in 0..dof {
            let dp = core.pos_grad.x * pos_cols[col][0]
                + core.pos_grad.y * pos_cols[col][1]
                + core.pos_grad.z * pos_cols[col][2];
            let dv = core.vel_grad.x * vel_cols[col][0]
                + core.vel_grad.y * vel_cols[col][1]
                + core.vel_grad.z * vel_cols[col][2];
            *jac.rb_mut().get_mut(0, col) = dp + dv;
        }
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, <G as Position3>::BLOCK_DOF)
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(variables, 1, "DopplerStateFactor")?;
        expect_manifold(variables[0], 0, G::NAME, "DopplerStateFactor")?;
        if G::NAME == Rn::NAME {
            expect_size(variables[0], 0, 3, "DopplerStateFactor")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fd_check<F>(
        f: &F,
        params: &[Vec<f64>],
        rows: usize,
        cols: usize,
        tol: f64,
    ) -> Result<(), Box<dyn std::error::Error>>
    where
        F: Fn(&[&[f64]], &mut [f64], Option<faer::mat::MatMut<'_, f64>>),
    {
        let slices: Vec<&[f64]> = params.iter().map(|p| p.as_slice()).collect();
        let mut r0 = vec![0.0; rows];
        let mut jac_buf = vec![0.0; rows * cols];
        let jac_mut = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        f(&slices, &mut r0, Some(jac_mut));

        const EPS: f64 = 1.0;
        let mut col_offset = 0;
        for (block_idx, block_len) in [(0usize, 3usize), (1, params[1].len())] {
            for col in 0..block_len {
                let mut plus = params.to_vec();
                let mut minus = params.to_vec();
                plus[block_idx][col] += EPS;
                minus[block_idx][col] -= EPS;
                let plus_slices: Vec<&[f64]> = plus.iter().map(|p| p.as_slice()).collect();
                let minus_slices: Vec<&[f64]> = minus.iter().map(|p| p.as_slice()).collect();
                let mut r_plus = vec![0.0; rows];
                let mut r_minus = vec![0.0; rows];
                f(&plus_slices, &mut r_plus, None);
                f(&minus_slices, &mut r_minus, None);
                for row in 0..rows {
                    let fd = (r_plus[row] - r_minus[row]) / (2.0 * EPS);
                    let ana = jac_buf[(col_offset + col) * rows + row];
                    if (fd - ana).abs() > tol {
                        return Err(format!(
                            "J[{row},{}]: analytical={ana:.6} fd={fd:.6}",
                            col_offset + col
                        )
                        .into());
                    }
                }
            }
            col_offset += block_len;
        }
        Ok(())
    }

    #[test]
    fn pseudorange_zero_residual_and_fd() -> Result<(), Box<dyn std::error::Error>> {
        let sat = Vector3::new(1.9e7, 0.0, 1.2e7);
        let pos = Vector3::new(0.0, 0.0, 0.0);
        let geo_range = (sat - pos).norm();
        let bias = 50.0;
        let factor = PseudorangeFactor::<Rn>::new(sat, geo_range + bias);

        let pos_v = vec![0.0, 0.0, 0.0];
        let bias_v = vec![bias];
        let mut residual = vec![0.0; 1];
        factor.linearize(&[&pos_v, &bias_v], &mut residual, None);
        assert!(residual[0].abs() < 1e-6, "residual = {}", residual[0]);

        // Position Jacobian w.r.t. large coordinates needs EPS ≫ 1 m — the
        // helper uses EPS = 1.
        fd_check(
            &|p, r, j| factor.linearize(p, r, j),
            &[pos_v.clone(), bias_v.clone()],
            1,
            4,
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn pseudorange_degenerate_geometry_is_penalized() {
        let factor = PseudorangeFactor::<Rn>::new(Vector3::new(1.0, 2.0, 3.0), 10.0);
        let pos_v = vec![1.0, 2.0, 3.0]; // exactly at the satellite
        let bias_v = vec![0.0];
        let mut residual = vec![0.0; 1];
        factor.linearize(&[&pos_v, &bias_v], &mut residual, None);
        assert!(residual[0] > 1.0e5, "expected penalty, got {}", residual[0]);
    }

    #[test]
    fn doppler_zero_residual_and_fd() -> Result<(), Box<dyn std::error::Error>> {
        let sat_pos = Vector3::new(2.0e7, 1.0e6, 1.5e7);
        let sat_vel = Vector3::new(100.0, -500.0, 800.0);
        let pos = Vector3::new(0.0, 0.0, 0.0);
        let vel = Vector3::new(1.0, 2.0, -3.0);
        let f_hat = (sat_pos - pos).normalize();
        let measured = f_hat.dot(&(sat_vel - vel));
        let factor = DopplerFactor::<Rn, Rn>::new(sat_pos, sat_vel, measured);

        let pos_v = vec![0.0, 0.0, 0.0];
        let vel_v = vec![1.0, 2.0, -3.0];
        let mut residual = vec![0.0; 1];
        factor.linearize(&[&pos_v, &vel_v], &mut residual, None);
        assert!(residual[0].abs() < 1e-9, "residual = {}", residual[0]);

        fd_check(
            &|p, r, j| factor.linearize(p, r, j),
            &[pos_v, vel_v],
            1,
            6,
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn pseudorange_and_doppler_on_se23_and_sgal3_fd() -> Result<(), Box<dyn std::error::Error>> {
        use apex_manifolds::Tangent;
        use apex_manifolds::se23::SE23Tangent;
        use apex_manifolds::sgal3::SGal3Tangent;
        use nalgebra::UnitQuaternion;

        const EPS: f64 = 1e-4;
        const TOL: f64 = 1e-3;

        let sat_pos = Vector3::new(2.0e7, 1.0e6, 1.5e7);
        let sat_vel = Vector3::new(100.0, -500.0, 800.0);
        let se23 = SE23::new(
            Vector3::new(12.0, -5.0, 3.0),
            Vector3::new(1.0, 2.0, -3.0),
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.4),
        );
        let bias = [42.0];

        // PseudorangeFactor<SE23>
        let pr = PseudorangeFactor::<SE23>::new(
            sat_pos,
            (se23.translation() - sat_pos).norm() + bias[0],
        );
        let mut r0 = [0.0; 1];
        let mut jac = faer::Mat::<f64>::zeros(1, SE23::DOF + 1);
        pr.linearize(&[se23.as_param_slice(), &bias], &mut r0, Some(jac.as_mut()));
        assert!(r0[0].abs() < 1e-9);
        for col in 0..SE23::DOF {
            let mut tan = vec![0.0; SE23::DOF];
            tan[col] = EPS;
            let pert = se23.right_plus(&SE23Tangent::from_slice(&tan), None, None);
            let mut rp = [0.0; 1];
            pr.linearize(&[pert.as_param_slice(), &bias], &mut rp, None);
            let fd = (rp[0] - r0[0]) / EPS;
            assert!((fd - *jac.get(0, col)).abs() < TOL, "PR SE23 col {col}");
        }
        assert!((*jac.get(0, SE23::DOF) - 1.0).abs() < 1e-12);

        // DopplerStateFactor<SE23>
        let f_hat = (sat_pos - se23.translation()).normalize();
        let dop = DopplerStateFactor::<SE23>::new(
            sat_pos,
            sat_vel,
            f_hat.dot(&(sat_vel - se23.velocity())),
        );
        let mut r0 = [0.0; 1];
        let mut jac = faer::Mat::<f64>::from_fn(1, SE23::DOF, |_, c| (c + 1) as f64);
        dop.linearize(&[se23.as_param_slice()], &mut r0, Some(jac.as_mut()));
        assert!(r0[0].abs() < 1e-9);
        for col in 0..SE23::DOF {
            let mut tan = vec![0.0; SE23::DOF];
            tan[col] = EPS;
            let pert = se23.right_plus(&SE23Tangent::from_slice(&tan), None, None);
            let mut rp = [0.0; 1];
            dop.linearize(&[pert.as_param_slice()], &mut rp, None);
            let fd = (rp[0] - r0[0]) / EPS;
            assert!(
                (fd - *jac.get(0, col)).abs() < TOL,
                "DopplerState SE23 col {col}: fd={fd} ana={}",
                jac.get(0, col)
            );
        }

        // DopplerStateFactor<SGal3>
        let sgal3 = SGal3::new(
            Vector3::new(12.0, -5.0, 3.0),
            Vector3::new(1.0, 2.0, -3.0),
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.4),
            1.5,
        );
        let dop_sg = DopplerStateFactor::<SGal3>::new(
            sat_pos,
            sat_vel,
            f_hat.dot(&(sat_vel - sgal3.velocity())),
        );
        let mut r0 = [0.0; 1];
        let mut jac = faer::Mat::<f64>::from_fn(1, SGal3::DOF, |_, c| (c + 1) as f64);
        dop_sg.linearize(&[sgal3.as_param_slice()], &mut r0, Some(jac.as_mut()));
        for col in 0..SGal3::DOF {
            let mut tan = vec![0.0; SGal3::DOF];
            tan[col] = EPS;
            let pert = sgal3.right_plus(&SGal3Tangent::from_slice(&tan), None, None);
            let mut rp = [0.0; 1];
            dop_sg.linearize(&[pert.as_param_slice()], &mut rp, None);
            let fd = (rp[0] - r0[0]) / EPS;
            assert!(
                (fd - *jac.get(0, col)).abs() < TOL,
                "DopplerState SGal3 col {col}: fd={fd} ana={}",
                jac.get(0, col)
            );
        }
        Ok(())
    }
}

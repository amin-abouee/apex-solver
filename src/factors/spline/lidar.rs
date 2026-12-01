//! Point-to-plane factor evaluated on a continuous-time SE(3) B-spline.
//!
//! Connects [`LIDAR_SPLINE_WINDOW_KNOTS`] (5) consecutive knots of the IMU
//! trajectory `T_w_i(t)`, the extrinsic `T_i_l` (taking LiDAR coordinates into
//! the IMU frame), and the clock offset `t_d` (`t_imu = t_lidar + t_d`).

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use apex_manifolds::spline::SegmentWindow;
use faer::prelude::ReborrowMut;
use nalgebra::{Vector3, Vector6};

use super::SplineTiming;
use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{
    expect_count, expect_finite, expect_manifold, expect_point_and_sigma, expect_size,
};
use crate::factors::{Factor, FactorError, FactorResult};

/// Five knots (two adjacent segments), giving at least half a knot spacing of
/// time-offset travel in either direction without changing the graph topology.
pub const LIDAR_SPLINE_WINDOW_KNOTS: usize = 5;

const T_I_L_COL: usize = LIDAR_SPLINE_WINDOW_KNOTS * 6;
const T_D_COL: usize = T_I_L_COL + 6;
const TOTAL_COLS: usize = T_D_COL + 1;

/// Point-to-plane residual of one timed LiDAR return evaluated on a cubic
/// cumulative SE(3) B-spline.
///
/// Variable layout: `[knot₀..knot₄ (SE3×5) | T_i_l (SE3) | t_d (R¹)]`.
#[derive(Clone, Copy, Debug)]
pub struct PointToPlaneSplineFactor {
    timing: SplineTiming,
    t_pt_ns: i64,
    first_knot: usize,
    point_lidar: Vector3<f64>,
    plane_normal: Vector3<f64>,
    plane_offset: f64,
    weight: f64,
}

impl PointToPlaneSplineFactor {
    /// Build a factor for LiDAR return `point_lidar` measured at `t_pt_ns`,
    /// matched to world plane `plane_normal · p + plane_offset = 0`, whitened
    /// by `1 / sigma_m`.
    ///
    /// # Errors
    ///
    /// Non-finite inputs, degenerate `plane_normal`, or non-positive `sigma_m`.
    pub fn new(
        timing: SplineTiming,
        t_pt_ns: i64,
        first_knot: usize,
        point_lidar: Vector3<f64>,
        plane_normal: Vector3<f64>,
        plane_offset: f64,
        sigma_m: f64,
    ) -> FactorResult<Self> {
        expect_point_and_sigma("PointToPlaneSplineFactor", &point_lidar, sigma_m)?;
        expect_finite(
            "PointToPlaneSplineFactor",
            "plane_normal",
            plane_normal.iter(),
        )?;
        expect_finite("PointToPlaneSplineFactor", "plane_offset", &[plane_offset])?;
        let norm = plane_normal.norm();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(FactorError::Degenerate {
                factor: "PointToPlaneSplineFactor",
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
            timing,
            t_pt_ns,
            first_knot,
            point_lidar,
            plane_normal: unit_normal,
            plane_offset: scaled_offset,
            weight: 1.0 / sigma_m,
        })
    }
}

impl Factor for PointToPlaneSplineFactor {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let t_d = params[LIDAR_SPLINE_WINDOW_KNOTS + 1][0];
        let t_eval = (self.t_pt_ns - self.timing.start_t_ns) as f64 + t_d * 1e9;
        let position = t_eval / self.timing.dt_ns as f64 - self.first_knot as f64;
        let segment = usize::from(position >= 1.0);
        let u = position - segment as f64;
        let clamped = !(0.0..1.0).contains(&u);
        let u_clamped = u.clamp(0.0, 1.0 - 1e-12);

        let knots: [SE3; 4] = std::array::from_fn(|k| SE3::from_param_slice(params[segment + k]));
        let t_i_l = SE3::from_param_slice(params[LIDAR_SPLINE_WINDOW_KNOTS]);

        let Some(win) = SegmentWindow::from_knots(
            knots.each_ref(),
            self.timing.dt_ns,
            (u_clamped * self.timing.dt_ns as f64) as i64,
        ) else {
            residual[0] = f64::NAN;
            return;
        };

        let (pose_w_i, knot_derivs) = if jacobian.is_some() {
            let (pose, blocks) = win.pose_jacobian_apex();
            (pose, Some((blocks, win.d_pose_d_t_apex())))
        } else {
            (win.pose(), None)
        };

        let p_imu = t_i_l.act(&self.point_lidar, None, None);
        let p_world = pose_w_i.act(&p_imu, None, None);
        let signed_dist = self.plane_normal.dot(&p_world) + self.plane_offset;
        residual[0] = signed_dist * self.weight;

        let (Some(mut jac), Some((blocks, d_pose_d_t))) = (jacobian, knot_derivs) else {
            return;
        };

        for col in 0..TOTAL_COLS {
            *jac.rb_mut().get_mut(0, col) = 0.0;
        }

        let n_imu = pose_w_i
            .rotation_so3()
            .inverse(None)
            .act(&self.plane_normal, None, None)
            * self.weight;
        let g_wi = Vector6::new(
            n_imu.x,
            n_imu.y,
            n_imu.z,
            p_imu.y * n_imu.z - p_imu.z * n_imu.y,
            p_imu.z * n_imu.x - p_imu.x * n_imu.z,
            p_imu.x * n_imu.y - p_imu.y * n_imu.x,
        );

        for (k, mk) in blocks.iter().enumerate() {
            let col0 = (segment + k) * 6;
            let row_block = g_wi.transpose() * mk;
            for c in 0..6 {
                *jac.rb_mut().get_mut(0, col0 + c) = row_block[c];
            }
        }

        let n_lidar = t_i_l.rotation_so3().inverse(None).act(&n_imu, None, None);
        let p_cross_n = self.point_lidar.cross(&n_lidar);
        *jac.rb_mut().get_mut(0, T_I_L_COL) = n_lidar.x;
        *jac.rb_mut().get_mut(0, T_I_L_COL + 1) = n_lidar.y;
        *jac.rb_mut().get_mut(0, T_I_L_COL + 2) = n_lidar.z;
        *jac.rb_mut().get_mut(0, T_I_L_COL + 3) = p_cross_n.x;
        *jac.rb_mut().get_mut(0, T_I_L_COL + 4) = p_cross_n.y;
        *jac.rb_mut().get_mut(0, T_I_L_COL + 5) = p_cross_n.z;

        *jac.rb_mut().get_mut(0, T_D_COL) = if clamped {
            0.0
        } else {
            g_wi.dot(&Vector6::from(d_pose_d_t))
        };
    }

    fn residual_dim(&self) -> usize {
        1
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (1, TOTAL_COLS)
    }

    fn whitens_internally(&self) -> bool {
        true
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(
            variables,
            LIDAR_SPLINE_WINDOW_KNOTS + 2,
            "PointToPlaneSplineFactor",
        )?;
        for (i, v) in variables[..=LIDAR_SPLINE_WINDOW_KNOTS].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "PointToPlaneSplineFactor")?;
        }
        expect_size(
            variables[LIDAR_SPLINE_WINDOW_KNOTS + 1],
            LIDAR_SPLINE_WINDOW_KNOTS + 1,
            1,
            "PointToPlaneSplineFactor",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use apex_manifolds::rn::Rn;
    use apex_manifolds::se3::SE3Tangent;
    use nalgebra::DVector;

    fn sample_knots() -> [SE3; LIDAR_SPLINE_WINDOW_KNOTS] {
        std::array::from_fn(|k| {
            let t = k as f64 * 0.1;
            SE3::from_translation_euler(
                0.3 * t + 0.05 * t * t,
                -0.2 * t,
                0.15 * t.sin(),
                0.2 * t,
                -0.15 * t + 0.03,
                0.35 * t,
            )
        })
    }

    #[test]
    fn analytic_jacobian_matches_central_differences() -> FactorResult<()> {
        let dt_ns = 100_000_000_i64;
        let timing = SplineTiming {
            start_t_ns: 1_000_000_000,
            dt_ns,
        };
        let knots = sample_knots();
        let t_i_l = SE3::from_translation_euler(0.12, -0.05, 0.08, 0.25, -0.4, 0.7);
        let t_d = [0.015_f64];
        let t_pt_ns = timing.start_t_ns + dt_ns + 37_000_000;
        let normal = Vector3::new(0.3, -0.6, 0.74).normalize();
        let point = Vector3::new(4.2, -1.7, 0.9);
        let factor = PointToPlaneSplineFactor::new(timing, t_pt_ns, 0, point, normal, -2.5, 0.05)?;

        let eval = |ks: &[SE3; 5], ext: &SE3, td: f64| -> f64 {
            let td_arr = [td];
            let slices: [&[f64]; 7] = [
                ks[0].as_param_slice(),
                ks[1].as_param_slice(),
                ks[2].as_param_slice(),
                ks[3].as_param_slice(),
                ks[4].as_param_slice(),
                ext.as_param_slice(),
                &td_arr,
            ];
            let mut r = [0.0];
            factor.linearize(&slices, &mut r, None);
            r[0]
        };

        let slices: [&[f64]; 7] = [
            knots[0].as_param_slice(),
            knots[1].as_param_slice(),
            knots[2].as_param_slice(),
            knots[3].as_param_slice(),
            knots[4].as_param_slice(),
            t_i_l.as_param_slice(),
            &t_d,
        ];
        let mut r0 = [0.0];
        let mut jac_buf = [0.0; TOTAL_COLS];
        factor.linearize(
            &slices,
            &mut r0,
            Some(faer::mat::MatMut::from_column_major_slice_mut(
                &mut jac_buf,
                1,
                TOTAL_COLS,
            )),
        );

        let eps = 1e-6;
        for k in 0..LIDAR_SPLINE_WINDOW_KNOTS {
            for d in 0..6 {
                let mut step_rho = Vector3::zeros();
                let mut step_theta = Vector3::zeros();
                if d < 3 {
                    step_rho[d] = eps;
                } else {
                    step_theta[d - 3] = eps;
                }
                let mut kp = knots.clone();
                let mut km = knots.clone();
                kp[k] = knots[k].plus(&SE3Tangent::new(step_rho, step_theta), None, None);
                km[k] = knots[k].plus(&SE3Tangent::new(-step_rho, -step_theta), None, None);
                let num = (eval(&kp, &t_i_l, t_d[0]) - eval(&km, &t_i_l, t_d[0])) / (2.0 * eps);
                let ana = jac_buf[k * 6 + d];
                assert!(
                    (num - ana).abs() < 1e-5,
                    "knot {k} col {d}: analytic={ana} numeric={num}"
                );
            }
        }
        for d in 0..6 {
            let mut step_rho = Vector3::zeros();
            let mut step_theta = Vector3::zeros();
            if d < 3 {
                step_rho[d] = eps;
            } else {
                step_theta[d - 3] = eps;
            }
            let ep = t_i_l.plus(&SE3Tangent::new(step_rho, step_theta), None, None);
            let em = t_i_l.plus(&SE3Tangent::new(-step_rho, -step_theta), None, None);
            let num = (eval(&knots, &ep, t_d[0]) - eval(&knots, &em, t_d[0])) / (2.0 * eps);
            let ana = jac_buf[T_I_L_COL + d];
            assert!(
                (num - ana).abs() < 1e-5,
                "T_i_l col {d}: analytic={ana} numeric={num}"
            );
        }
        let eps_td = 1e-4;
        let num_td = (eval(&knots, &t_i_l, t_d[0] + eps_td)
            - eval(&knots, &t_i_l, t_d[0] - eps_td))
            / (2.0 * eps_td);
        let ana_td = jac_buf[T_D_COL];
        assert!(
            (num_td - ana_td).abs() < 1e-4,
            "t_d: analytic={ana_td} numeric={num_td}"
        );
        Ok(())
    }

    #[test]
    fn rejects_degenerate_inputs_and_validates_variables() -> FactorResult<()> {
        let timing = SplineTiming {
            start_t_ns: 0,
            dt_ns: 10_000_000,
        };
        assert!(
            PointToPlaneSplineFactor::new(timing, 0, 0, Vector3::x(), Vector3::zeros(), 0.0, 0.05)
                .is_err()
        );
        let factor =
            PointToPlaneSplineFactor::new(timing, 0, 0, Vector3::x(), Vector3::z(), -1.0, 0.05)?;
        let se3 = Variable::new(SE3::identity());
        let r1 = Variable::new(Rn::new(DVector::zeros(1)));
        factor.validate_variables(&[&se3, &se3, &se3, &se3, &se3, &se3, &r1])?;
        assert!(factor.validate_variables(&[&se3, &se3]).is_err());
        Ok(())
    }
}

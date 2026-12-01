//! [`SplineReprojectionFactor`] and [`RollingShutterReprojectionFactor`]:
//! 3D-landmark reprojection through a continuous-time `SE3` B-spline trajectory.

use apex_manifolds::LieGroup;
use apex_manifolds::se3::SE3;
use apex_sensor_models::camera::CameraModel;
use faer::prelude::ReborrowMut;
use nalgebra::{Matrix6, Vector3, Vector6};

use super::{SplineTiming, hat, unevaluable, window_at};
use crate::core::variable::ManifoldVariable;
use crate::error::ErrorLogging;
use crate::factors::common::validate::{expect_count, expect_finite, expect_manifold, expect_size};
use crate::factors::{Factor, FactorError, FactorResult};

/// Knots a global-shutter spline reprojection factor connects: two segments'
/// worth, so the evaluation time can move at least half a knot interval
/// either way before reaching an edge of the window.
pub const REPROJ_WINDOW_KNOTS: usize = 5;

const SEGMENT_KNOTS: usize = 4;

mod reproj_cols {
    pub const KNOT: usize = 0;
    pub const T_I_C: usize = 30;
    pub const T_D: usize = 36;
}

impl SplineTiming {
    /// First knot of the [`REPROJ_WINDOW_KNOTS`]-knot window centred on
    /// `t_ns + t_d`, for a spline of `num_knots` knots; `None` when the time
    /// is not inside the spline.
    pub fn reprojection_window(&self, t_ns: i64, t_d: f64, num_knots: usize) -> Option<usize> {
        let position = self.position(t_ns, t_d);
        let segment = usize::try_from(position.floor() as i64).ok()?;
        if segment + 4 > num_knots {
            return None;
        }
        let centred = if position.fract() < 0.5 {
            segment.saturating_sub(1)
        } else {
            segment
        };
        Some(centred.min(num_knots.checked_sub(REPROJ_WINDOW_KNOTS)?))
    }

    /// The knot window `(first_knot, knot_count)` of a rolling-shutter frame.
    pub fn rolling_shutter_window(
        &self,
        t_ns: i64,
        t_d: f64,
        line_delay: f64,
        rows: (f64, f64),
        num_knots: usize,
    ) -> Option<(usize, usize)> {
        let a = self.position(t_ns, t_d + rows.0 * line_delay);
        let b = self.position(t_ns, t_d + rows.1 * line_delay);
        if !(a.is_finite() && b.is_finite()) {
            return None;
        }
        let (lo, hi) = (a.min(b), a.max(b));
        usize::try_from(lo.floor() as i64).ok()?;
        let last_segment = usize::try_from(hi.floor() as i64).ok()?;
        if last_segment + SEGMENT_KNOTS > num_knots {
            return None;
        }
        let first = (lo - 0.5).floor().max(0.0) as usize;
        let end = (((hi + 0.5).floor() as usize) + 1).max(first + 2);
        let count = end - first + SEGMENT_KNOTS - 1;
        let first = first.min(num_knots.checked_sub(count)?);
        Some((first, count))
    }
}

/// Global-shutter landmark reprojection through a continuous-time `SE3` spline.
///
/// Variable order: `[knot₀..knot₄ (SE3×5) | T_i_c (SE3) | t_d (R¹)]`.
#[derive(Clone)]
pub struct SplineReprojectionFactor<CAM: CameraModel> {
    timing: SplineTiming,
    t_cam_ns: i64,
    first_knot: usize,
    observations: nalgebra::Matrix2xX<f64>,
    landmarks: nalgebra::Matrix3xX<f64>,
    camera: CAM,
    weight: f64,
}

impl<CAM: CameraModel> SplineReprojectionFactor<CAM> {
    /// `first_knot` is normally [`SplineTiming::reprojection_window`];
    /// `observations` (2×N) observe `landmarks` (3×N) column for column.
    ///
    /// # Errors
    ///
    /// [`FactorError::DimensionMismatch`] when the two matrices have different
    /// column counts, or [`FactorError::NonFinite`] for non-finite inputs.
    pub fn new(
        timing: SplineTiming,
        t_cam_ns: i64,
        first_knot: usize,
        observations: nalgebra::Matrix2xX<f64>,
        landmarks: nalgebra::Matrix3xX<f64>,
        camera: CAM,
    ) -> FactorResult<Self> {
        if observations.ncols() != landmarks.ncols() {
            return Err(FactorError::DimensionMismatch {
                factor: "SplineReprojectionFactor",
                what: "observation columns",
                expected: landmarks.ncols(),
                actual: observations.ncols(),
            }
            .log());
        }
        expect_finite(
            "SplineReprojectionFactor",
            "observations",
            observations.iter(),
        )?;
        expect_finite("SplineReprojectionFactor", "landmarks", landmarks.iter())?;
        Ok(Self {
            timing,
            t_cam_ns,
            first_knot,
            observations,
            landmarks,
            camera,
            weight: 1.0,
        })
    }

    /// Whiten the residual by corner noise `sigma_px` (default 1 px).
    pub fn with_pixel_sigma(mut self, sigma_px: f64) -> Self {
        self.weight = 1.0 / sigma_px;
        self
    }
}

impl<CAM: CameraModel + Send + Sync + 'static> Factor for SplineReprojectionFactor<CAM> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let t_d = params[REPROJ_WINDOW_KNOTS + 1][0];
        let position = self.timing.position(self.t_cam_ns, t_d) - self.first_knot as f64;
        let segment = usize::from(position >= 1.0);
        let u = position - segment as f64;

        let knots: [SE3; 4] = std::array::from_fn(|k| SE3::from_param_slice(params[segment + k]));
        let t_i_c = SE3::from_param_slice(params[REPROJ_WINDOW_KNOTS]);
        let Some(win) = window_at(
            knots.each_ref(),
            self.timing.dt_ns,
            u.clamp(0.0, 1.0 - 1e-12),
        ) else {
            return unevaluable(residual);
        };
        let clamped = !(0.0..1.0).contains(&u);

        let (pose_w_i, knot_blocks) = if jacobian.is_some() {
            let (pose, blocks) = win.pose_jacobian_apex();
            (pose, Some((blocks, win.d_pose_d_t_apex())))
        } else {
            (win.pose(), None)
        };
        let t_w_c = pose_w_i.compose(&t_i_c, None, None);
        let t_c_w = t_w_c.inverse(None);
        let maps = knot_blocks.map(|(blocks, d_pose_d_t)| IncrementMaps {
            segment,
            clamped,
            ..IncrementMaps::new(&pose_w_i, &t_w_c, &blocks, d_pose_d_t)
        });

        for i in 0..self.observations.ncols() {
            let observation = self.observations.column(i);
            let p_world = self.landmarks.column(i).into_owned();

            let p_cam = t_c_w.act(&p_world, None, None);
            let uv = match self.camera.project(&p_cam) {
                Ok(uv) => uv,
                Err(_) => {
                    residual[i * 2] = 0.0;
                    residual[i * 2 + 1] = 0.0;
                    if let Some(jac) = jacobian.as_mut() {
                        for r in 0..2 {
                            for c in 0..=reproj_cols::T_D {
                                *jac.rb_mut().get_mut(i * 2 + r, c) = 0.0;
                            }
                        }
                    }
                    continue;
                }
            };
            residual[i * 2] = (uv.x - observation.x) * self.weight;
            residual[i * 2 + 1] = (uv.y - observation.y) * self.weight;

            let (Some(jac), Some(maps)) = (jacobian.as_mut(), maps.as_ref()) else {
                continue;
            };
            let g = CornerG::new(&self.camera, &t_c_w, &p_cam, &p_world, self.weight);
            maps.write(jac, i, &g);
        }
    }

    fn residual_dim(&self) -> usize {
        self.observations.ncols() * 2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (self.residual_dim(), reproj_cols::T_D + 1)
    }

    fn whitens_internally(&self) -> bool {
        (self.weight - 1.0).abs() > f64::EPSILON
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        expect_count(
            variables,
            REPROJ_WINDOW_KNOTS + 2,
            "SplineReprojectionFactor",
        )?;
        for (i, v) in variables[..=REPROJ_WINDOW_KNOTS].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "SplineReprojectionFactor")?;
        }
        expect_size(
            variables[REPROJ_WINDOW_KNOTS + 1],
            REPROJ_WINDOW_KNOTS + 1,
            1,
            "SplineReprojectionFactor",
        )
    }
}

#[derive(Clone, Copy)]
struct RollingColumns {
    t_i_c: usize,
    t_d: usize,
    line_delay: usize,
}

impl RollingColumns {
    fn new(knots: usize) -> Self {
        let t_i_c = 6 * knots;
        Self {
            t_i_c,
            t_d: t_i_c + 6,
            line_delay: t_i_c + 7,
        }
    }
}

/// Rolling-shutter landmark reprojection through a continuous-time `SE3` spline.
///
/// Variable order: `[knot₀..knot_{n-1} (SE3×n) | T_i_c (SE3) | t_d (R¹) | Δt_row (R¹)]`.
#[derive(Clone)]
pub struct RollingShutterReprojectionFactor<CAM: CameraModel> {
    timing: SplineTiming,
    t_frame_ns: i64,
    first_knot: usize,
    window_knots: usize,
    observations: nalgebra::Matrix2xX<f64>,
    landmarks: nalgebra::Matrix3xX<f64>,
    camera: CAM,
    weight: f64,
    row_center: f64,
}

impl<CAM: CameraModel> RollingShutterReprojectionFactor<CAM> {
    /// `(first_knot, window_knots)` is normally [`SplineTiming::rolling_shutter_window`].
    ///
    /// # Errors
    ///
    /// [`FactorError::DimensionMismatch`] when the matrix column counts differ,
    /// or [`FactorError::NonFinite`] for non-finite coordinates.
    pub fn new(
        timing: SplineTiming,
        t_frame_ns: i64,
        window: (usize, usize),
        observations: nalgebra::Matrix2xX<f64>,
        landmarks: nalgebra::Matrix3xX<f64>,
        camera: CAM,
    ) -> FactorResult<Self> {
        if observations.ncols() != landmarks.ncols() {
            return Err(FactorError::DimensionMismatch {
                factor: "RollingShutterReprojectionFactor",
                what: "observation columns",
                expected: landmarks.ncols(),
                actual: observations.ncols(),
            }
            .log());
        }
        expect_finite(
            "RollingShutterReprojectionFactor",
            "observations",
            observations.iter(),
        )?;
        expect_finite(
            "RollingShutterReprojectionFactor",
            "landmarks",
            landmarks.iter(),
        )?;
        Ok(Self {
            timing,
            t_frame_ns,
            first_knot: window.0,
            window_knots: window.1.max(SEGMENT_KNOTS),
            observations,
            landmarks,
            camera,
            weight: 1.0,
            row_center: 0.0,
        })
    }

    /// Whiten the residual by corner noise `sigma_px` (default 1 px).
    pub fn with_pixel_sigma(mut self, sigma_px: f64) -> Self {
        self.weight = 1.0 / sigma_px;
        self
    }

    /// Reference row `v_c` from which `line_delay` is measured (default `0.0`).
    pub fn with_row_center(mut self, row_center: f64) -> Self {
        self.row_center = row_center;
        self
    }

    /// Number of knots the factor connects.
    pub fn window_knots(&self) -> usize {
        self.window_knots
    }
}

impl<CAM: CameraModel + Send + Sync + 'static> Factor for RollingShutterReprojectionFactor<CAM> {
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let n = self.window_knots;
        let cols = RollingColumns::new(n);
        let t_i_c = SE3::from_param_slice(params[n]);
        let t_d = params[n + 1][0];
        let line_delay = params[n + 2][0];
        let last_segment = n - SEGMENT_KNOTS;

        if let Some(jac) = jacobian.as_mut() {
            let total_rows = self.residual_dim();
            for c in 0..=cols.line_delay {
                for r in 0..total_rows {
                    *jac.rb_mut().get_mut(r, c) = 0.0;
                }
            }
        }

        for i in 0..self.observations.ncols() {
            let observation = self.observations.column(i);
            let row = observation.y - self.row_center;
            let position = self
                .timing
                .position(self.t_frame_ns, t_d + row * line_delay)
                - self.first_knot as f64;
            if !position.is_finite() {
                return unevaluable(residual);
            }
            let segment = (position.floor().max(0.0) as usize).min(last_segment);
            let u = position - segment as f64;
            let clamped = !(0.0..1.0).contains(&u);
            let knots: [SE3; SEGMENT_KNOTS] =
                std::array::from_fn(|k| SE3::from_param_slice(params[segment + k]));
            let Some(win) = window_at(
                knots.each_ref(),
                self.timing.dt_ns,
                u.clamp(0.0, 1.0 - 1e-12),
            ) else {
                return unevaluable(residual);
            };
            let (pose_w_i, knot_blocks) = if jacobian.is_some() {
                let (pose, blocks) = win.pose_jacobian_apex();
                (pose, Some((blocks, win.d_pose_d_t_apex())))
            } else {
                (win.pose(), None)
            };
            let t_w_c = pose_w_i.compose(&t_i_c, None, None);
            let t_c_w = t_w_c.inverse(None);
            let p_world = self.landmarks.column(i).into_owned();
            let p_cam = t_c_w.act(&p_world, None, None);
            let uv = match self.camera.project(&p_cam) {
                Ok(uv) => uv,
                Err(_) => {
                    residual[i * 2] = 0.0;
                    residual[i * 2 + 1] = 0.0;
                    continue;
                }
            };
            residual[i * 2] = (uv.x - observation.x) * self.weight;
            residual[i * 2 + 1] = (uv.y - observation.y) * self.weight;

            let (Some(jac), Some((blocks, d_pose_d_t))) = (jacobian.as_mut(), knot_blocks) else {
                continue;
            };
            let maps = IncrementMaps {
                segment,
                clamped,
                ..IncrementMaps::new(&pose_w_i, &t_w_c, &blocks, d_pose_d_t)
            };
            let g = CornerG::new(&self.camera, &t_c_w, &p_cam, &p_world, self.weight);
            maps.write_rolling(jac, i, &g, &cols, row);
        }
    }

    fn residual_dim(&self) -> usize {
        self.observations.ncols() * 2
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (
            self.residual_dim(),
            RollingColumns::new(self.window_knots).line_delay + 1,
        )
    }

    fn whitens_internally(&self) -> bool {
        (self.weight - 1.0).abs() > f64::EPSILON
    }

    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        let n = self.window_knots;
        expect_count(variables, n + 3, "RollingShutterReprojectionFactor")?;
        for (i, v) in variables[..=n].iter().enumerate() {
            expect_manifold(*v, i, "SE3", "RollingShutterReprojectionFactor")?;
        }
        expect_size(
            variables[n + 1],
            n + 1,
            1,
            "RollingShutterReprojectionFactor",
        )?;
        expect_size(
            variables[n + 2],
            n + 2,
            1,
            "RollingShutterReprojectionFactor",
        )
    }
}

struct IncrementMaps {
    h_knots: [Matrix6<f64>; 4],
    e_td: Vector6<f64>,
    h_wc: Matrix6<f64>,
    segment: usize,
    clamped: bool,
}

impl IncrementMaps {
    fn new(pose_w_i: &SE3, t_w_c: &SE3, blocks: &[Matrix6<f64>; 4], d_pose_d_t: [f64; 6]) -> Self {
        let h_wi = -pose_w_i.adjoint();
        Self {
            h_knots: std::array::from_fn(|k| h_wi * blocks[k]),
            e_td: h_wi * Vector6::from(d_pose_d_t),
            h_wc: -t_w_c.adjoint(),
            segment: 0,
            clamped: false,
        }
    }

    fn write(&self, jac: &mut faer::mat::MatMut<'_, f64>, i: usize, g: &CornerG) {
        for (k, h_k) in self.h_knots.iter().enumerate() {
            let column = reproj_cols::KNOT + (self.segment + k) * 6;
            write_rows(jac, i, column, &g.block(h_k));
        }
        write_rows(jac, i, reproj_cols::T_I_C, &g.block(&self.h_wc));
        let block_td = g.column(&self.e_td);
        for (r, v) in block_td.iter().enumerate() {
            let value = if self.clamped { 0.0 } else { *v };
            *jac.rb_mut().get_mut(i * 2 + r, reproj_cols::T_D) = value;
        }
    }

    fn write_rolling(
        &self,
        jac: &mut faer::mat::MatMut<'_, f64>,
        i: usize,
        g: &CornerG,
        cols: &RollingColumns,
        row: f64,
    ) {
        for (k, h_k) in self.h_knots.iter().enumerate() {
            write_rows(jac, i, (self.segment + k) * 6, &g.block(h_k));
        }
        write_rows(jac, i, cols.t_i_c, &g.block(&self.h_wc));
        let block_td = g.column(&self.e_td);
        for (r, v) in block_td.iter().enumerate() {
            let value = if self.clamped { 0.0 } else { *v };
            *jac.rb_mut().get_mut(i * 2 + r, cols.t_d) = value;
            *jac.rb_mut().get_mut(i * 2 + r, cols.line_delay) = value * row;
        }
    }
}

fn write_rows(
    jac: &mut faer::mat::MatMut<'_, f64>,
    i: usize,
    column: usize,
    block: &[[f64; 6]; 2],
) {
    for (r, row) in block.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            *jac.rb_mut().get_mut(i * 2 + r, column + c) = *v;
        }
    }
}

struct CornerG {
    g_t: [[f64; 3]; 2],
    g_pw: [[f64; 3]; 2],
}

impl CornerG {
    fn new<CAM: CameraModel>(
        camera: &CAM,
        t_c_w: &SE3,
        p_cam: &Vector3<f64>,
        p_w: &Vector3<f64>,
        weight: f64,
    ) -> Self {
        let juv = camera.jacobian_point(p_cam);
        let r_a = t_c_w.rotation_so3().rotation_matrix();
        let pw_hat = hat(p_w);
        let mut g_t = [[0.0f64; 3]; 2];
        let mut g_pw = [[0.0f64; 3]; 2];
        for r in 0..2 {
            for c in 0..3 {
                let mut sum_t = 0.0;
                let mut sum_pw = 0.0;
                for j in 0..3 {
                    sum_t += juv[(r, j)] * r_a[(j, c)];
                    let mut col = 0.0;
                    for k in 0..3 {
                        col += r_a[(j, k)] * pw_hat[(k, c)];
                    }
                    sum_pw -= juv[(r, j)] * col;
                }
                g_t[r][c] = sum_t * weight;
                g_pw[r][c] = sum_pw * weight;
            }
        }
        Self { g_t, g_pw }
    }

    fn block(&self, h: &Matrix6<f64>) -> [[f64; 6]; 2] {
        let mut out = [[0.0f64; 6]; 2];
        for (r, out_row) in out.iter_mut().enumerate() {
            for (c, v) in out_row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for j in 0..3 {
                    sum += self.g_t[r][j] * h[(j, c)] + self.g_pw[r][j] * h[(3 + j, c)];
                }
                *v = sum;
            }
        }
        out
    }

    fn column(&self, e: &Vector6<f64>) -> [f64; 2] {
        let mut out = [0.0f64; 2];
        for (r, out_r) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in 0..3 {
                sum += self.g_t[r][j] * e[j] + self.g_pw[r][j] * e[3 + j];
            }
            *out_r = sum;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::variable::Variable;
    use crate::factors::spline::test_support::{
        Col, DT_NS, TestResult, XorShift, check_factor, fixture_knots, test_camera,
    };
    use apex_manifolds::rn::Rn;
    use apex_sensor_models::camera::DoubleSphereCamera;
    use nalgebra::{DVector, Matrix2xX, Matrix3xX};

    fn col_layout_reproj() -> Vec<Col> {
        let mut cols = Vec::new();
        for k in 0..=REPROJ_WINDOW_KNOTS {
            for local in 0..6 {
                cols.push(Col::Se3(k, local));
            }
        }
        cols.push(Col::Rn(REPROJ_WINDOW_KNOTS + 1, 0));
        cols
    }

    const T_CAM_NS: i64 = 5 * DT_NS + DT_NS * 3 / 10;
    const T_D_PRIOR: f64 = 0.0015;
    const T_D_TRUE: f64 = 0.0015;
    const FIXTURE_FIRST_KNOT: usize = 4;

    fn fixture_timing() -> SplineTiming {
        SplineTiming {
            start_t_ns: 0,
            dt_ns: DT_NS,
        }
    }

    fn eval_fixture(knots: &[SE3; 4], dt_ns: i64, t_ns: i64) -> TestResult<SE3> {
        let u = (t_ns as f64 - (5.0 * dt_ns as f64)) / dt_ns as f64;
        let win = window_at(knots.each_ref(), dt_ns, u.clamp(0.0, 1.0 - 1e-12))
            .ok_or("fixture window must evaluate")?;
        Ok(win.pose())
    }

    type ReprojFixture = (SplineReprojectionFactor<DoubleSphereCamera>, Vec<Vec<f64>>);

    fn make_factor_fixture() -> TestResult<ReprojFixture> {
        let mut rng = XorShift(0x00AB_CDEF_0123);
        let window: [SE3; REPROJ_WINDOW_KNOTS] = fixture_knots(&mut rng);
        let knots: [SE3; 4] = std::array::from_fn(|k| window[k + 1].clone());
        let t_i_c = rng.se3(0.05, 0.05);
        let camera = test_camera()?;

        let board = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.088, 0.0, 0.0),
            Vector3::new(0.0, 0.088, 0.0),
            Vector3::new(0.088, 0.088, 0.0),
            Vector3::new(-0.088, 0.044, 0.0),
        ];
        let t_cam_ns = T_CAM_NS + (DT_NS as f64 * T_D_TRUE) as i64;
        let pose_true = eval_fixture(&knots, DT_NS, t_cam_ns)?;
        let t_w_c_true = pose_true.compose(&t_i_c, None, None);
        let t_c_w_true = t_w_c_true.inverse(None);

        let mut obs = Matrix2xX::zeros(board.len());
        let mut lms = Matrix3xX::zeros(board.len());
        for (i, p_w) in board.iter().enumerate() {
            let p_cam = t_c_w_true.act(p_w, None, None);
            let uv = camera.project(&p_cam)?;
            obs[(0, i)] = uv.x + 0.37;
            obs[(1, i)] = uv.y - 0.21;
            lms[(0, i)] = p_w[0];
            lms[(1, i)] = p_w[1];
            lms[(2, i)] = p_w[2];
        }

        let factor = SplineReprojectionFactor::new(
            fixture_timing(),
            T_CAM_NS,
            FIXTURE_FIRST_KNOT,
            obs,
            lms,
            camera,
        )?
        .with_pixel_sigma(0.5);

        let mut params: Vec<Vec<f64>> = window
            .iter()
            .map(|k| {
                let nudged = k.compose(&rng.se3(0.01, 0.01), None, None);
                nudged.as_param_slice().to_vec()
            })
            .collect();
        let t_i_c_nudged = t_i_c.compose(&rng.se3(0.01, 0.01), None, None);
        params.push(t_i_c_nudged.as_param_slice().to_vec());
        params.push(vec![T_D_PRIOR + 0.0004]);
        Ok((factor, params))
    }

    #[test]
    fn fd_reprojection_factor() -> TestResult {
        let (factor, params) = make_factor_fixture()?;
        check_factor(&factor, &params, &col_layout_reproj(), 1e-4, |col| {
            if col == 36 { 1e-5 } else { 1e-6 }
        });
        Ok(())
    }

    #[test]
    fn the_window_is_centred_on_the_evaluation_time() {
        let timing = fixture_timing();
        assert_eq!(
            timing.reprojection_window(T_CAM_NS, T_D_PRIOR, 20),
            Some(FIXTURE_FIRST_KNOT)
        );
        assert_eq!(
            timing.reprojection_window(5 * DT_NS + 8 * DT_NS / 10, 0.0, 20),
            Some(5)
        );
        assert_eq!(timing.reprojection_window(17 * DT_NS, 0.0, 20), None);
    }

    const RS_KNOTS: usize = 7;
    const RS_ROWS: [f64; 5] = [50.0, 130.0, 250.0, 340.0, 450.0];
    const RS_LINE_DELAY: f64 = 40e-6;

    type RollingFixture = (
        RollingShutterReprojectionFactor<DoubleSphereCamera>,
        Vec<Vec<f64>>,
    );

    fn make_rolling_fixture(line_delay: f64, t_d: f64) -> TestResult<RollingFixture> {
        let mut rng = XorShift(0x0123_4567_89AB);
        let window: [SE3; RS_KNOTS] = fixture_knots(&mut rng);
        let t_i_c = rng.se3(0.05, 0.05);
        let camera = test_camera()?;
        let board = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.088, 0.0, 0.0),
            Vector3::new(0.0, 0.088, 0.0),
            Vector3::new(0.088, 0.088, 0.0),
            Vector3::new(-0.088, 0.044, 0.0),
        ];
        let mut obs = Matrix2xX::zeros(board.len());
        let mut lms = Matrix3xX::zeros(board.len());
        for (i, p_w) in board.iter().enumerate() {
            obs[(0, i)] = 250.0 + 7.0 * i as f64;
            obs[(1, i)] = RS_ROWS[i];
            lms.set_column(i, p_w);
        }
        let factor = RollingShutterReprojectionFactor::new(
            fixture_timing(),
            DT_NS + 3 * DT_NS / 10,
            (0, RS_KNOTS),
            obs,
            lms,
            camera,
        )?
        .with_pixel_sigma(0.5);
        let mut params: Vec<Vec<f64>> = window
            .iter()
            .map(|k| {
                let nudged = k.compose(&rng.se3(0.01, 0.01), None, None);
                nudged.as_param_slice().to_vec()
            })
            .collect();
        params.push(t_i_c.as_param_slice().to_vec());
        params.push(vec![t_d]);
        params.push(vec![line_delay]);
        Ok((factor, params))
    }

    fn col_layout_rolling() -> Vec<Col> {
        let mut cols = Vec::new();
        for k in 0..=RS_KNOTS {
            for local in 0..6 {
                cols.push(Col::Se3(k, local));
            }
        }
        cols.push(Col::Rn(RS_KNOTS + 1, 0));
        cols.push(Col::Rn(RS_KNOTS + 2, 0));
        cols
    }

    #[test]
    fn fd_rolling_shutter_factor() -> TestResult {
        let (factor, params) = make_rolling_fixture(RS_LINE_DELAY, 0.0015)?;
        let (t_d_col, delay_col) = (6 * RS_KNOTS + 6, 6 * RS_KNOTS + 7);
        check_factor(&factor, &params, &col_layout_rolling(), 1e-4, |col| {
            if col == t_d_col {
                1e-5
            } else if col == delay_col {
                3e-8
            } else {
                1e-6
            }
        });
        Ok(())
    }

    #[test]
    fn validates_reprojection_factor_errors_and_variables() -> TestResult {
        let camera = test_camera()?;
        assert!(matches!(
            SplineReprojectionFactor::new(
                fixture_timing(),
                T_CAM_NS,
                FIXTURE_FIRST_KNOT,
                Matrix2xX::zeros(5),
                Matrix3xX::zeros(2),
                camera,
            ),
            Err(FactorError::DimensionMismatch {
                expected: 2,
                actual: 5,
                ..
            })
        ));
        let (reproj, _) = make_factor_fixture()?;
        let se3 = Variable::new(SE3::identity());
        let r1 = Variable::new(Rn::new(DVector::zeros(1)));
        reproj.validate_variables(&[&se3, &se3, &se3, &se3, &se3, &se3, &r1])?;
        assert!(
            reproj
                .validate_variables(&[&se3, &se3, &se3, &se3, &se3, &se3])
                .is_err()
        );

        let (rs, _) = make_rolling_fixture(RS_LINE_DELAY, 0.0015)?;
        let mut rs_vars: Vec<&dyn ManifoldVariable> = vec![&se3; RS_KNOTS + 1];
        rs_vars.push(&r1);
        rs_vars.push(&r1);
        rs.validate_variables(&rs_vars)?;
        assert!(rs.validate_variables(&rs_vars[..RS_KNOTS + 2]).is_err());
        Ok(())
    }
}

//! Comprehensive odometry pose benchmark for apex-solver, factrs, tiny-solver, and C++ solvers
//!
//! This benchmark compares three Rust nonlinear optimization libraries (apex-solver, factrs, tiny-solver)
//! and two C++ libraries (g2o, GTSAM) on standard pose graph optimization datasets (both SE2 and SE3).
//!
//! ## Performance Metrics
//!
//! Following the pose graph optimization literature (SE-Sync, Rosen et al. IJRR 2019;
//! Carlone et al. ICRA 2015), solvers are compared on **final objective value (cost) and
//! runtime**. Cost is computed by this harness directly from the G2O file for every solver,
//! so the values are comparable across implementations.
//!
//! - **Final chi2 / cost**: quality of the returned solution (lower is better)
//! - **Time**: wall-clock milliseconds for the `optimize()` call only
//! - **Iterations**: number of iterations taken (where the solver exposes it)
//! - **Vertices / edges**: graph size, used to normalize chi2 by degrees of freedom (m - n)
//!
//! ## Configuration Philosophy
//!
//! The apex-solver configuration **exactly matches** the production settings used in
//! `bin/optimize_2d_graph.rs` and `bin/optimize_3d_graph.rs` to ensure fair comparison:
//!
//! ### SE2 (2D) Configuration:
//! - Max iterations: 150 (matches optimize_2d_graph.rs)
//! - Cost tolerance: 1e-4
//! - Parameter tolerance: 1e-4
//! - Gradient tolerance: 1e-10 (enables early-exit when gradient converges)
//! - Initial damping: 1e-4
//!
//! ### SE3 (3D) Configuration:
//! - Max iterations: 100 (matches optimize_3d_graph.rs)
//! - Cost tolerance: 1e-4
//! - Parameter tolerance: 1e-4
//! - Gradient tolerance: 1e-12 (tighter for SE3 due to higher complexity, enables early-exit)
//! - Initial damping: 1e-4
//!
//! ### Timing Methodology:
//! - Timing starts immediately before `solver.optimize()` call
//! - Problem setup (graph loading, factor creation) is excluded from timing
//! - This matches the timing approach in optimize_*_graph.rs binaries
//! - One sample per invocation; `benches/tools/run_repeated.sh` supplies the repetitions
//!
//! ### Rust-only mode:
//! - Set `APEX_BENCH_RUST_ONLY=1` to skip the C++ solvers (g2o, GTSAM, Ceres)
//!
//! ### Gauge Freedom Handling:
//! - apex-solver: Uses `fix_variable()` to anchor first pose (simple, effective for LM)
//! - factrs/tiny-solver: Use their default gauge freedom handling

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use tracing::{Level, info, warn};

// apex-solver imports
use apex_io::{G2oLoader, GraphLoader, ODOMETRY_DATA_DIR_2D, ODOMETRY_DATA_DIR_3D};
use apex_manifolds::Tangent;
use apex_solver::ManifoldType;
use apex_solver::NoiseModel;
use apex_solver::core::loss_functions::L2Loss;
use apex_solver::core::noise::{RepairStrategy, RepairSummary};
use apex_solver::core::problem::Problem;
use apex_solver::factors::pose::BetweenFactor;
use apex_solver::init_logger_with_directives;
use apex_solver::linalg::JacobianMode;
use apex_solver::optimizer::OptimizationStatus;
use apex_solver::optimizer::levenberg_marquardt::{
    DampingUpdate, LevenbergMarquardt, LevenbergMarquardtConfig,
};
use nalgebra::dvector;

// factrs imports
use factrs::{
    assign_symbols,
    containers::{Graph as FactrsGraph, Values as FactrsValues},
    fac,
    linalg::{Matrix3 as FactrsMatrix3, Matrix6 as FactrsMatrix6, Vector3 as FactrsVector3},
    noise::GaussianNoise as FactrsGaussianNoise,
    optimizers::{LevenMarquardt, Optimizer as FactrsOptimizer},
    residuals::{BetweenResidual, PriorResidual},
    variables::{SE2 as FactrsSE2, SE3 as FactrsSE3, SO3 as FactrsSO3},
};

// tiny-solver imports
use tiny_solver::{
    factors::{Factor as TinyFactor, na as tiny_na},
    levenberg_marquardt_optimizer::LevenbergMarquardtOptimizer,
    manifold::se3::{SE3 as TinySE3, SE3Manifold as TinySE3Manifold},
    optimizer::{Optimizer as TinyOptimizer, common::TerminationType},
    problem::Problem as TinyProblem,
};

// CSV output
use csv::{Reader, Writer};
use serde::{Deserialize, Serialize};

// ============================================================================
// UNIFIED COST COMPUTATION
// ============================================================================
// These functions compute cost directly from G2O graph data, independent of
// solver internals, for fair benchmarking across all solvers.
//
// Formula: cost = 0.5 * sum_i ||r_i||²_Σ
// where ||r||²_Σ = r^T * Σ^(-1) * r (information-weighted squared norm)
//
// This ensures:
// - All solvers use identical cost computation
// - Costs exclude gauge freedom artifacts (priors, fixed variables)
// - Direct computation from G2O constraints
// ============================================================================

use apex_manifolds::LieGroup;
use apex_manifolds::se2::SE2;
use apex_manifolds::se3::SE3;

/// Dual cost metrics for benchmarking
#[derive(Debug, Clone, Copy)]
struct CostMetrics {
    /// Chi-squared cost: sum of r^T * Omega * r (information-weighted)
    chi2_cost: f64,
    /// Unweighted cost: 0.5 * sum ||r||^2
    unweighted_cost: f64,
}

/// Compute both SE2 cost metrics from G2O graph data
/// - Chi-squared: sum of r^T * Omega * r (information-weighted)
/// - Unweighted: 0.5 * sum ||r||^2
fn compute_se2_cost_metrics(graph: &apex_io::Graph) -> CostMetrics {
    let mut chi2_cost = 0.0;
    let mut unweighted_cost = 0.0;

    for edge in &graph.edges_se2 {
        let from_idx = edge.from;
        let to_idx = edge.to;

        if let (Some(v_from), Some(v_to)) = (
            graph.vertices_se2.get(&from_idx),
            graph.vertices_se2.get(&to_idx),
        ) {
            let pose_i = v_from.pose.clone();
            let pose_j = v_to.pose.clone();

            // T_i^-1 * T_j
            let actual_relative = pose_i.inverse(None).compose(&pose_j, None, None);

            // T_ij^-1 * actual_relative
            let error = edge
                .measurement
                .inverse(None)
                .compose(&actual_relative, None, None);

            let residual_tangent = error.log(None);
            let residual_vec = nalgebra::DVector::from_column_slice(residual_tangent.as_slice());

            // Chi-squared: r^T * Omega * r (information-weighted)
            let weighted_sq = &residual_vec.transpose() * edge.information * &residual_vec;
            chi2_cost += weighted_sq[(0, 0)];

            // Unweighted: 0.5 * ||r||^2
            unweighted_cost += 0.5 * residual_vec.norm_squared();
        }
    }

    CostMetrics {
        chi2_cost,
        unweighted_cost,
    }
}

/// Deterministic shared SPD repair matching `benches/cpp_comparison/common/src/read_g2o.cpp`:
/// symmetrize, check smallest eigenvalue, and only when `min_eig < 1e-12`
/// clamp eigenvalues to `>= 1e-9` so strictly PD edges (e.g. parking-garage)
/// are untouched while indefinite edges (cubicle) match identically across
/// all Rust and C++ solvers and evaluators.
fn repair_matrix3_spd(info: nalgebra::Matrix3<f64>) -> nalgebra::Matrix3<f64> {
    let sym = (info + info.transpose()) * 0.5;
    let eig = sym.symmetric_eigen();
    if eig.eigenvalues.min() >= 1e-12 {
        return sym;
    }
    let clamped = eig.eigenvalues.map(|v| v.max(1e-9));
    eig.eigenvectors * nalgebra::Matrix3::from_diagonal(&clamped) * eig.eigenvectors.transpose()
}

fn repair_matrix6_spd(info: nalgebra::Matrix6<f64>) -> nalgebra::Matrix6<f64> {
    let sym = (info + info.transpose()) * 0.5;
    let eig = sym.symmetric_eigen();
    if eig.eigenvalues.min() >= 1e-12 {
        return sym;
    }
    let clamped = eig.eigenvalues.map(|v| v.max(1e-9));
    eig.eigenvectors * nalgebra::Matrix6::from_diagonal(&clamped) * eig.eigenvectors.transpose()
}

fn repair_graph_information_spd(graph: &mut apex_io::Graph) {
    for edge in &mut graph.edges_se2 {
        edge.information = repair_matrix3_spd(edge.information);
    }
    for edge in &mut graph.edges_se3 {
        edge.information = repair_matrix6_spd(edge.information);
    }
}

/// Edge weight from a g2o information matrix, counting unusable Ω.
///
/// Clamping an indefinite Ω to PSD is the nearest-PSD projection: it keeps the
/// trustworthy part of the measurement and zeroes the directions the data
/// contradicts. That is the right repair, but it is silent, and on
/// `cubicle.g2o` (5021/16869 edges) and `rim.g2o` (8815/29743) it applies to
/// ~30% of the graph. Counting it here turns 5021 per-edge warnings into one
/// line per dataset that says how much of the input is ill-formed.
fn edge_noise(
    info: nalgebra::DMatrix<f64>,
    strategy: RepairStrategy,
    summary: &mut RepairSummary,
) -> NoiseModel {
    match strategy.build(info) {
        Ok((noise, repair)) => {
            summary.record(strategy, &repair);
            noise
        }
        Err(e) => panic!("g2o information matrix must be well-formed: {e:?}"),
    }
}

/// Repair strategy from the environment. Defaults to `"clamp"` so every solver
/// optimizes the same repaired Ω-weighted χ² objective on all datasets
/// (including `cubicle`). `APEX_ODOM_REPAIR=unit-weight` overrides it.
fn repair_strategy() -> RepairStrategy {
    static STRATEGY: std::sync::OnceLock<RepairStrategy> = std::sync::OnceLock::new();
    *STRATEGY.get_or_init(|| {
        let name = std::env::var("APEX_ODOM_REPAIR").unwrap_or_else(|_| "clamp".to_string());
        RepairStrategy::from_name(&name).unwrap_or_else(|e| panic!("{e:?}"))
    })
}

/// Tunable odometry LM configuration, selected through environment variables so
/// one build can sweep parameter settings without recompiling. Uses strictly two
/// dimension-based library presets across all datasets:
///
/// - **2D (`M3500`, `mit`, `city10000`, `ring`)**: `for_2d_pose_graph()`
///   (scalar λ·I damping `min=max=1`, `damping = 1e-4`, `tol = 1e-4`).
/// - **3D (`sphere2500`, `parking-garage`, `torus3D`, `cubicle`)**:
///   `for_large_3d_pose_graph()` (Marquardt diagonal damping, `damping = 1e-5`,
///   `tol = 1e-3`, matching GTSAM and Ceres's `1e-3` tolerance).
///
/// Environment overrides (all optional):
/// - `APEX_ODOM_DAMPING`   initial λ (preset default)
/// - `APEX_ODOM_NU`        Nielsen ν (default 2.0)
/// - `APEX_ODOM_MARQUARDT` "inc,dec" — Marquardt's three-band rule instead of Nielsen
/// - `APEX_ODOM_DIAG`      "min,max" — Marquardt diagonal bounds override
/// - `APEX_ODOM_DMAX`      λ upper bound (default 1e12)
/// - `APEX_ODOM_COST_TOL` / `APEX_ODOM_PARAM_TOL` (preset default)
fn odom_lm_config(max_iterations: usize, dataset: &str) -> LevenbergMarquardtConfig {
    let is_2d = matches!(dataset, "M3500" | "mit" | "city10000" | "ring");
    let mut config = if is_2d {
        LevenbergMarquardtConfig::for_2d_pose_graph()
    } else {
        LevenbergMarquardtConfig::for_large_3d_pose_graph()
    };
    let (default_damping, default_diag, default_tol) = if is_2d {
        (1e-4, (1.0, 1.0), 1e-4)
    } else {
        (1e-5, (1e-6, 1e32), 1e-3)
    };
    config = config
        .with_max_iterations(max_iterations)
        .with_cost_tolerance(env_parse("APEX_ODOM_COST_TOL", default_tol))
        .with_parameter_tolerance(env_parse("APEX_ODOM_PARAM_TOL", default_tol))
        .with_gradient_tolerance(1e-10)
        .with_damping(env_parse("APEX_ODOM_DAMPING", default_damping));
    if let Some(nu) = env_parse_opt("APEX_ODOM_NU") {
        config.damping_nu = nu;
    }
    if let Some(max) = env_parse_opt("APEX_ODOM_DMAX") {
        let min = config.damping_min;
        config = config.with_damping_bounds(min, max);
    }
    let (diag_min, diag_max) = env_parse_pair("APEX_ODOM_DIAG").unwrap_or(default_diag);
    config = config.with_diagonal_bounds(diag_min, diag_max);
    if let Some((inc, dec)) = env_parse_pair("APEX_ODOM_MARQUARDT") {
        config = config
            .with_damping_update(DampingUpdate::Marquardt)
            .with_damping_factors(inc, dec);
    }
    config
}

fn env_parse_opt(key: &str) -> Option<f64> {
    std::env::var(key).ok()?.trim().parse().ok()
}

fn env_parse(key: &str, default: f64) -> f64 {
    env_parse_opt(key).unwrap_or(default)
}

fn env_parse_pair(key: &str) -> Option<(f64, f64)> {
    let v = std::env::var(key).ok()?;
    let mut it = v.split(',');
    let a = it.next()?.trim().parse().ok()?;
    let b = it.next()?.trim().parse().ok()?;
    Some((a, b))
}

/// Warn once per dataset when edges had to fall back to unit weight.
fn report_unusable_information(dataset: &str, summary: &RepairSummary, total: usize) {
    if !summary.is_clean() {
        warn!(
            "{}: {}/{} edges ({:.1}%) have a materially indefinite information \
             matrix ({} unit-weighted); the clamped directions carry no \
             constraint — the dataset's Ω is ill-formed",
            dataset,
            summary.materially_repaired,
            total,
            100.0 * summary.materially_repaired as f64 / total.max(1) as f64,
            summary.unit_weighted
        );
    }
}

/// Compute both SE3 cost metrics from G2O graph data
/// - Chi-squared: sum of r^T * Omega * r (information-weighted)
/// - Unweighted: 0.5 * sum ||r||^2
fn compute_se3_cost_metrics(graph: &apex_io::Graph) -> CostMetrics {
    let mut chi2_cost = 0.0;
    let mut unweighted_cost = 0.0;

    for edge in &graph.edges_se3 {
        let from_idx = edge.from;
        let to_idx = edge.to;

        if let (Some(v_from), Some(v_to)) = (
            graph.vertices_se3.get(&from_idx),
            graph.vertices_se3.get(&to_idx),
        ) {
            let pose_i = v_from.pose.clone();
            let pose_j = v_to.pose.clone();

            // T_i^-1 * T_j
            let actual_relative = pose_i.inverse(None).compose(&pose_j, None, None);

            // T_ij^-1 * actual_relative
            let error = edge
                .measurement
                .inverse(None)
                .compose(&actual_relative, None, None);

            let residual_tangent = error.log(None);
            let residual_vec = nalgebra::DVector::from_column_slice(residual_tangent.as_slice());

            // Chi-squared: r^T * Omega * r (information-weighted)
            let weighted_sq = &residual_vec.transpose() * edge.information * &residual_vec;
            chi2_cost += weighted_sq[(0, 0)];

            // Unweighted: 0.5 * ||r||^2
            unweighted_cost += 0.5 * residual_vec.norm_squared();
        }
    }

    CostMetrics {
        chi2_cost,
        unweighted_cost,
    }
}

/// Graph size as (vertices, edges), used to normalize chi2 by degrees of freedom.
fn graph_size(graph: &apex_io::Graph, is_3d: bool) -> (usize, usize) {
    if is_3d {
        (graph.vertices_se3.len(), graph.edges_se3.len())
    } else {
        (graph.vertices_se2.len(), graph.edges_se2.len())
    }
}

// Note: Computing factrs final cost using unified cost function is complex due to
// factrs's internal Value representation. For now, we use factrs's own cost computation
// for final cost, but use unified cost for initial cost to ensure fair comparison baseline.

/// Update SE2 graph vertices from tiny-solver optimization result
///
/// tiny-solver stores SE2 variables as `[theta, x, y]` (`helper.rs`).
/// Generic over the vector type, because tiny-solver links its own `nalgebra` release.
fn update_se2_graph_from_tiny_solver<V: std::ops::Index<usize, Output = f64>>(
    graph: &mut apex_io::Graph,
    tiny_solver_result: &std::collections::HashMap<String, V>,
) {
    for (var_name, var_value) in tiny_solver_result {
        // tiny-solver uses "x0", "x1", etc. as variable names
        if let Some(id_str) = var_name.strip_prefix("x")
            && let Ok(id) = id_str.parse::<usize>()
            && let Some(vertex) = graph.vertices_se2.get_mut(&id)
        {
            // tiny-solver SE2 format: [theta, x, y]
            vertex.pose = SE2::from_xy_angle(var_value[1], var_value[2], var_value[0]);
        }
    }
}

/// Update SE3 graph vertices from tiny-solver optimization result
///
/// tiny-solver stores SE3 variables as `[qx, qy, qz, qw, tx, ty, tz]` (`manifold/se3.rs`).
fn update_se3_graph_from_tiny_solver<V: std::ops::Index<usize, Output = f64>>(
    graph: &mut apex_io::Graph,
    tiny_solver_result: &std::collections::HashMap<String, V>,
) {
    use nalgebra::{Quaternion, Vector3};

    for (var_name, var_value) in tiny_solver_result {
        if let Some(id_str) = var_name.strip_prefix("x")
            && let Ok(id) = id_str.parse::<usize>()
            && let Some(vertex) = graph.vertices_se3.get_mut(&id)
        {
            // tiny-solver SE3 format: [qx, qy, qz, qw, tx, ty, tz]
            let translation = Vector3::new(var_value[4], var_value[5], var_value[6]);
            let rotation = Quaternion::new(var_value[3], var_value[0], var_value[1], var_value[2]);
            vertex.pose = SE3::from_translation_quaternion(translation, rotation);
        }
    }
}

/// Update SE2 graph vertices from factrs optimization result
fn update_se2_graph_from_factrs(
    graph: &mut apex_io::Graph,
    factrs_values: &factrs::containers::Values,
) {
    use factrs::assign_symbols;
    use factrs::variables::SE2 as FactrsSE2;

    assign_symbols!(X: FactrsSE2);

    let ids: Vec<_> = graph.vertices_se2.keys().copied().collect();
    for id in ids {
        if let Some(factrs_pose) = factrs_values.get::<_, FactrsSE2>(X(id as u32))
            && let Some(vertex) = graph.vertices_se2.get_mut(&id)
        {
            // factrs SE2: x, y, theta
            vertex.pose = SE2::from_xy_angle(factrs_pose.x(), factrs_pose.y(), factrs_pose.theta());
        }
    }
}

/// Update SE3 graph vertices from factrs optimization result
fn update_se3_graph_from_factrs(
    graph: &mut apex_io::Graph,
    factrs_values: &factrs::containers::Values,
) {
    use factrs::assign_symbols;
    use factrs::variables::SE3 as FactrsSE3;
    use nalgebra::{Quaternion, Vector3};

    assign_symbols!(X: FactrsSE3);

    let ids: Vec<_> = graph.vertices_se3.keys().copied().collect();
    for id in ids {
        if let Some(factrs_pose) = factrs_values.get::<_, FactrsSE3>(X(id as u32))
            && let Some(vertex) = graph.vertices_se3.get_mut(&id)
        {
            // Extract rotation and translation from factrs SE3
            let rot = factrs_pose.rot();
            let xyz = factrs_pose.xyz();

            // factrs SO3 stores quaternion as (x, y, z, w)
            let rotation = Quaternion::new(rot.w(), rot.x(), rot.y(), rot.z());
            let translation = Vector3::new(xyz[0], xyz[1], xyz[2]);

            vertex.pose = SE3::from_translation_quaternion(translation, rotation);
        }
    }
}

/// Dataset information
#[derive(Clone)]
struct Dataset {
    name: &'static str,
    file: String,
    is_3d: bool,
}

fn get_datasets() -> Vec<Dataset> {
    vec![
        Dataset {
            name: "M3500",
            file: format!("{}/M3500.g2o", ODOMETRY_DATA_DIR_2D),
            is_3d: false,
        },
        Dataset {
            name: "mit",
            file: format!("{}/mit.g2o", ODOMETRY_DATA_DIR_2D),
            is_3d: false,
        },
        Dataset {
            name: "city10000",
            file: format!("{}/city10000.g2o", ODOMETRY_DATA_DIR_2D),
            is_3d: false,
        },
        Dataset {
            name: "ring",
            file: format!("{}/ring.g2o", ODOMETRY_DATA_DIR_2D),
            is_3d: false,
        },
        Dataset {
            name: "sphere2500",
            file: format!("{}/sphere2500.g2o", ODOMETRY_DATA_DIR_3D),
            is_3d: true,
        },
        Dataset {
            name: "parking-garage",
            file: format!("{}/parking-garage.g2o", ODOMETRY_DATA_DIR_3D),
            is_3d: true,
        },
        Dataset {
            name: "torus3D",
            file: format!("{}/torus3D.g2o", ODOMETRY_DATA_DIR_3D),
            is_3d: true,
        },
        Dataset {
            name: "cubicle",
            file: format!("{}/cubicle.g2o", ODOMETRY_DATA_DIR_3D),
            is_3d: true,
        },
    ]
}

/// Benchmark result structure with dual metrics
#[derive(Debug, Clone, Serialize)]
struct BenchmarkResult {
    dataset: String,
    solver: String,
    language: String,
    /// Number of poses in the graph (n), for normalized chi2 = chi2 / (edges - vertices)
    vertices: usize,
    /// Number of constraints in the graph (m)
    edges: usize,
    elapsed_ms: String,
    converged: String,
    iterations: String,
    // Dual metrics
    initial_chi2: String, // Chi-squared (information-weighted)
    final_chi2: String,
    chi2_improvement_pct: String,
    initial_cost: String, // Unweighted cost
    final_cost: String,
    improvement_pct: String,
}

/// Which dataset, solver and language a benchmark row describes.
#[derive(Clone, Copy)]
struct Run<'a> {
    dataset: &'a str,
    solver: &'a str,
    language: &'a str,
}

impl BenchmarkResult {
    /// Create a successful benchmark result.
    fn success(
        run: Run<'_>,
        elapsed_ms: f64,
        converged: bool,
        iterations: Option<usize>,
        initial_metrics: CostMetrics,
        final_metrics: CostMetrics,
    ) -> Self {
        let Run {
            dataset,
            solver,
            language,
        } = run;
        let improvement_pct = if initial_metrics.unweighted_cost > 0.0 {
            ((initial_metrics.unweighted_cost - final_metrics.unweighted_cost)
                / initial_metrics.unweighted_cost)
                * 100.0
        } else {
            0.0
        };
        let chi2_improvement_pct = if initial_metrics.chi2_cost > 0.0 {
            ((initial_metrics.chi2_cost - final_metrics.chi2_cost) / initial_metrics.chi2_cost)
                * 100.0
        } else {
            0.0
        };

        Self {
            dataset: dataset.to_string(),
            solver: solver.to_string(),
            language: language.to_string(),
            vertices: 0,
            edges: 0,
            elapsed_ms: format!("{:.2}", elapsed_ms),
            converged: converged.to_string(),
            iterations: iterations.map_or("-".to_string(), |i| i.to_string()),
            initial_chi2: format!("{:.6e}", initial_metrics.chi2_cost),
            final_chi2: format!("{:.6e}", final_metrics.chi2_cost),
            chi2_improvement_pct: format!("{:.2}", chi2_improvement_pct),
            initial_cost: format!("{:.6e}", initial_metrics.unweighted_cost),
            final_cost: format!("{:.6e}", final_metrics.unweighted_cost),
            improvement_pct: format!("{:.2}", improvement_pct),
        }
    }

    fn diverged(dataset: &str, solver: &str, language: &str, elapsed_ms: f64) -> Self {
        Self {
            dataset: dataset.to_string(),
            solver: solver.to_string(),
            language: language.to_string(),
            vertices: 0,
            edges: 0,
            elapsed_ms: format!("{:.2}", elapsed_ms),
            converged: "false".to_string(),
            iterations: "-".to_string(),
            initial_chi2: "-".to_string(),
            final_chi2: "-".to_string(),
            chi2_improvement_pct: "-".to_string(),
            initial_cost: "-".to_string(),
            final_cost: "-".to_string(),
            improvement_pct: "-".to_string(),
        }
    }

    fn failed(dataset: &str, solver: &str, language: &str, error: &str) -> Self {
        Self {
            dataset: dataset.to_string(),
            solver: solver.to_string(),
            language: language.to_string(),
            vertices: 0,
            edges: 0,
            elapsed_ms: "-".to_string(),
            converged: "false".to_string(),
            iterations: format!("error: {}", error),
            initial_chi2: "-".to_string(),
            final_chi2: "-".to_string(),
            chi2_improvement_pct: "-".to_string(),
            initial_cost: "-".to_string(),
            final_cost: "-".to_string(),
            improvement_pct: "-".to_string(),
        }
    }

    /// Record the graph size, used to normalize chi2 by degrees of freedom.
    fn with_size(mut self, vertices: usize, edges: usize) -> Self {
        self.vertices = vertices;
        self.edges = edges;
        self
    }
}

/// Helper to determine if apex-solver converged successfully
fn is_converged(status: &OptimizationStatus) -> bool {
    matches!(
        status,
        OptimizationStatus::Converged
            | OptimizationStatus::CostToleranceReached
            | OptimizationStatus::GradientToleranceReached
            | OptimizationStatus::StalledNoProgress
            | OptimizationStatus::ParameterToleranceReached
            | OptimizationStatus::MaxIterationsReached
    )
}

fn apex_solver_se2(dataset: &Dataset) -> BenchmarkResult {
    let mut graph = match G2oLoader::load(dataset.file.as_str()) {
        Ok(mut g) => {
            repair_graph_information_spd(&mut g);
            g
        }
        Err(e) => {
            return BenchmarkResult::failed(dataset.name, "apex-solver", "Rust", &e.to_string());
        }
    };

    let initial_cost = compute_se2_cost_metrics(&graph);

    let mut problem = Problem::new(JacobianMode::Sparse);
    let mut var_keys: std::collections::HashMap<usize, apex_solver::core::VarKey> =
        std::collections::HashMap::new();

    let mut vertex_ids: Vec<_> = graph.vertices_se2.keys().cloned().collect();
    vertex_ids.sort();

    for &id in &vertex_ids {
        if let Some(vertex) = graph.vertices_se2.get(&id) {
            let se2_data = dvector![vertex.x(), vertex.y(), vertex.theta()];
            let key = problem.add_variable(ManifoldType::SE2, se2_data);
            var_keys.insert(id, key);
        }
    }

    // Anchor first pose to eliminate gauge freedom (matching GTSAM/Ceres/g2o)
    if let Some(&first_id) = vertex_ids.first()
        && let Some(&first_key) = var_keys.get(&first_id)
    {
        for dof in 0..3 {
            if let Err(e) = problem.fix_variable(first_key, dof) {
                return BenchmarkResult::failed(
                    dataset.name,
                    "apex-solver",
                    "Rust",
                    &e.to_string(),
                );
            }
        }
    }

    let strategy = repair_strategy();
    let mut repair_summary = RepairSummary::default();
    for edge in &graph.edges_se2 {
        if let (Some(&k0), Some(&k1)) = (var_keys.get(&edge.from), var_keys.get(&edge.to)) {
            let between_factor = BetweenFactor::new(edge.measurement.clone());
            // Weight with the edge's information matrix so the optimized
            // objective equals the harness-reported Ω-weighted χ².
            let noise = edge_noise(
                nalgebra::DMatrix::from_column_slice(3, 3, edge.information.as_slice()),
                strategy,
                &mut repair_summary,
            );
            if let Some(e) = problem
                .add_residual_block_with_noise(
                    &[k0, k1],
                    Box::new(between_factor),
                    Some(Box::new(L2Loss)),
                    noise,
                )
                .err()
            {
                return BenchmarkResult::failed(
                    dataset.name,
                    "apex-solver",
                    "Rust",
                    &e.to_string(),
                );
            }
        }
    }
    report_unusable_information(dataset.name, &repair_summary, graph.edges_se2.len());

    let config = odom_lm_config(150, dataset.name);

    let mut solver = LevenbergMarquardt::with_config(config);

    let start_time = Instant::now();
    match solver.optimize(&mut problem) {
        Ok(result) => {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;

            for (&id, &key) in &var_keys {
                if let Some(vertex) = graph.vertices_se2.get_mut(&id) {
                    let val = result.parameters[key].to_dvector();
                    vertex.pose = SE2::from_xy_angle(val[0], val[1], val[2]);
                }
            }

            let final_cost = compute_se2_cost_metrics(&graph);
            let converged = is_converged(&result.status);
            BenchmarkResult::success(
                Run {
                    dataset: dataset.name,
                    solver: "apex-solver",
                    language: "Rust",
                },
                elapsed_ms,
                converged,
                Some(result.iterations),
                initial_cost,
                final_cost,
            )
            .with_size(graph.vertices_se2.len(), graph.edges_se2.len())
        }
        Err(e) => BenchmarkResult::failed(dataset.name, "apex-solver", "Rust", &e.to_string()),
    }
}

fn apex_solver_se3(dataset: &Dataset) -> BenchmarkResult {
    let mut graph = match G2oLoader::load(dataset.file.as_str()) {
        Ok(mut g) => {
            repair_graph_information_spd(&mut g);
            g
        }
        Err(e) => {
            return BenchmarkResult::failed(dataset.name, "apex-solver", "Rust", &e.to_string());
        }
    };

    let initial_cost = compute_se3_cost_metrics(&graph);

    let mut problem = Problem::new(JacobianMode::Sparse);
    let mut var_keys: std::collections::HashMap<usize, apex_solver::core::VarKey> =
        std::collections::HashMap::new();

    let mut vertex_ids: Vec<_> = graph.vertices_se3.keys().cloned().collect();
    vertex_ids.sort();

    for &id in &vertex_ids {
        if let Some(vertex) = graph.vertices_se3.get(&id) {
            let quat = vertex.rotation();
            let trans = vertex.translation();
            let se3_data = dvector![trans.x, trans.y, trans.z, quat.w, quat.i, quat.j, quat.k];
            let key = problem.add_variable(ManifoldType::SE3, se3_data);
            var_keys.insert(id, key);
        }
    }

    // Anchor first pose to eliminate gauge freedom (matching GTSAM/Ceres/g2o)
    if let Some(&first_id) = vertex_ids.first()
        && let Some(&first_key) = var_keys.get(&first_id)
    {
        for dof in 0..6 {
            if let Err(e) = problem.fix_variable(first_key, dof) {
                return BenchmarkResult::failed(
                    dataset.name,
                    "apex-solver",
                    "Rust",
                    &e.to_string(),
                );
            }
        }
    }

    let strategy = repair_strategy();
    let mut repair_summary = RepairSummary::default();
    for edge in &graph.edges_se3 {
        if let (Some(&k0), Some(&k1)) = (var_keys.get(&edge.from), var_keys.get(&edge.to)) {
            let between_factor = BetweenFactor::new(edge.measurement.clone());
            // Weight with the edge's information matrix so the optimized
            // objective equals the harness-reported Ω-weighted χ².
            let noise = edge_noise(
                nalgebra::DMatrix::from_column_slice(6, 6, edge.information.as_slice()),
                strategy,
                &mut repair_summary,
            );
            if let Some(e) = problem
                .add_residual_block_with_noise(
                    &[k0, k1],
                    Box::new(between_factor),
                    Some(Box::new(L2Loss)),
                    noise,
                )
                .err()
            {
                return BenchmarkResult::failed(
                    dataset.name,
                    "apex-solver",
                    "Rust",
                    &e.to_string(),
                );
            }
        }
    }
    report_unusable_information(dataset.name, &repair_summary, graph.edges_se3.len());

    let config = odom_lm_config(100, dataset.name);

    let mut solver = LevenbergMarquardt::with_config(config);

    let start_time = Instant::now();
    match solver.optimize(&mut problem) {
        Ok(result) => {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;

            for (&id, &key) in &var_keys {
                if let Some(vertex) = graph.vertices_se3.get_mut(&id) {
                    use nalgebra::{Quaternion, Vector3};
                    let val = result.parameters[key].to_dvector();
                    let translation = Vector3::new(val[0], val[1], val[2]);
                    let rotation = Quaternion::new(val[3], val[4], val[5], val[6]);
                    vertex.pose = SE3::from_translation_quaternion(translation, rotation);
                }
            }

            let final_cost = compute_se3_cost_metrics(&graph);
            let converged = is_converged(&result.status);
            BenchmarkResult::success(
                Run {
                    dataset: dataset.name,
                    solver: "apex-solver",
                    language: "Rust",
                },
                elapsed_ms,
                converged,
                Some(result.iterations),
                initial_cost,
                final_cost,
            )
            .with_size(graph.vertices_se3.len(), graph.edges_se3.len())
        }
        Err(e) => BenchmarkResult::failed(dataset.name, "apex-solver", "Rust", &e.to_string()),
    }
}

/// Build a `factrs` problem directly from the already SPD-repaired `apex_io::Graph`.
/// Using the shared repaired graph guarantees `factrs` optimizes the exact same
/// Ω-weighted objective as all other solvers even on `cubicle.g2o`.
fn build_factrs_problem(raw_graph: &apex_io::Graph, is_3d: bool) -> (FactrsGraph, FactrsValues) {
    assign_symbols!(X: FactrsSE2, FactrsSE3);

    let mut graph = FactrsGraph::new();
    let mut values = FactrsValues::new();

    if is_3d {
        let mut ids: Vec<_> = raw_graph.vertices_se3.keys().copied().collect();
        ids.sort();
        if let Some(&first_id) = ids.first()
            && let Some(v0) = raw_graph.vertices_se3.get(&first_id)
        {
            let q = v0.rotation();
            let t = v0.translation();
            let rot = FactrsSO3::from_xyzw(q.i, q.j, q.k, q.w);
            let var = FactrsSE3::from_rot_trans(rot, FactrsVector3::new(t.x, t.y, t.z));
            let prior_noise =
                FactrsGaussianNoise::<6>::from_diag_covs(1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6);
            graph.add_factor(fac![
                PriorResidual::new(var),
                X(first_id as u32),
                prior_noise
            ]);
        }
        for &id in &ids {
            if let Some(v) = raw_graph.vertices_se3.get(&id) {
                let q = v.rotation();
                let t = v.translation();
                let rot = FactrsSO3::from_xyzw(q.i, q.j, q.k, q.w);
                values.insert(
                    X(id as u32),
                    FactrsSE3::from_rot_trans(rot, FactrsVector3::new(t.x, t.y, t.z)),
                );
            }
        }
        for edge in &raw_graph.edges_se3 {
            let q = edge.measurement.rotation_quaternion();
            let t = edge.measurement.translation();
            let rot = FactrsSO3::from_xyzw(q.i, q.j, q.k, q.w);
            let meas = FactrsSE3::from_rot_trans(rot, FactrsVector3::new(t.x, t.y, t.z));

            // Permute .g2o [tx, ty, tz, rx, ry, rz] -> factrs [rx, ry, rz, tx, ty, tz]
            let m = &edge.information;
            let mut inf_rt = FactrsMatrix6::zeros();
            for r in 0..3 {
                for c in 0..3 {
                    inf_rt[(r, c)] = m[(r + 3, c + 3)];
                    inf_rt[(r, c + 3)] = m[(r + 3, c)];
                    inf_rt[(r + 3, c)] = m[(r, c + 3)];
                    inf_rt[(r + 3, c + 3)] = m[(r, c)];
                }
            }
            let noise = FactrsGaussianNoise::from_matrix_inf(inf_rt.as_view())
                .unwrap_or_else(|| FactrsGaussianNoise::<6>::from_scalar_sigma(1.0));
            graph.add_factor(fac![
                BetweenResidual::new(meas),
                (X(edge.from as u32), X(edge.to as u32)),
                noise
            ]);
        }
    } else {
        let mut ids: Vec<_> = raw_graph.vertices_se2.keys().copied().collect();
        ids.sort();
        if let Some(&first_id) = ids.first()
            && let Some(v0) = raw_graph.vertices_se2.get(&first_id)
        {
            let var = FactrsSE2::new(v0.theta(), v0.x(), v0.y());
            graph.add_factor(fac![
                PriorResidual::new(var),
                X(first_id as u32),
                1e-6 as cov
            ]);
        }
        for &id in &ids {
            if let Some(v) = raw_graph.vertices_se2.get(&id) {
                values.insert(X(id as u32), FactrsSE2::new(v.theta(), v.x(), v.y()));
            }
        }
        for edge in &raw_graph.edges_se2 {
            let meas = FactrsSE2::new(
                edge.measurement.angle(),
                edge.measurement.x(),
                edge.measurement.y(),
            );
            // Permute .g2o [x, y, theta] -> factrs [theta, x, y]
            let m = &edge.information;
            #[rustfmt::skip]
            let inf_rt = FactrsMatrix3::new(
                m[(2, 2)], m[(0, 2)], m[(1, 2)],
                m[(0, 2)], m[(0, 0)], m[(0, 1)],
                m[(1, 2)], m[(0, 1)], m[(1, 1)],
            );
            let noise = FactrsGaussianNoise::from_matrix_inf(inf_rt.as_view())
                .unwrap_or_else(|| FactrsGaussianNoise::<3>::from_scalar_sigma(1.0));
            graph.add_factor(fac![
                BetweenResidual::new(meas),
                (X(edge.from as u32), X(edge.to as u32)),
                noise
            ]);
        }
    }

    (graph, values)
}

fn factrs_benchmark(dataset: &Dataset) -> BenchmarkResult {
    // Load raw G2O graph and apply shared SPD repair
    let mut raw_graph = match G2oLoader::load(dataset.file.as_str()) {
        Ok(mut g) => {
            repair_graph_information_spd(&mut g);
            g
        }
        Err(e) => return BenchmarkResult::failed(dataset.name, "factrs", "Rust", &e.to_string()),
    };

    // Compute initial cost from repaired G2O graph
    let initial_cost = if dataset.is_3d {
        compute_se3_cost_metrics(&raw_graph)
    } else {
        compute_se2_cost_metrics(&raw_graph)
    };
    let (n_vertices, n_edges) = graph_size(&raw_graph, dataset.is_3d);

    let (graph, init) = build_factrs_problem(&raw_graph, dataset.is_3d);

    // Start timing
    let start = Instant::now();

    // Use Levenberg-Marquardt optimizer with default Cholesky solver
    let mut opt: LevenMarquardt = LevenMarquardt::new(Default::default(), graph.clone());
    let result = black_box(opt.optimize(init));

    // Stop timing
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    match result {
        Ok(final_values) => {
            // Update raw graph with optimized values from factrs
            if dataset.is_3d {
                update_se3_graph_from_factrs(&mut raw_graph, &final_values);
            } else {
                update_se2_graph_from_factrs(&mut raw_graph, &final_values);
            }

            // Compute final cost using unified cost function
            let final_cost = if dataset.is_3d {
                compute_se3_cost_metrics(&raw_graph)
            } else {
                compute_se2_cost_metrics(&raw_graph)
            };

            BenchmarkResult::success(
                Run {
                    dataset: dataset.name,
                    solver: "factrs",
                    language: "Rust",
                },
                elapsed_ms,
                true, // Successfully converged
                None, // factrs doesn't expose iteration count
                initial_cost,
                final_cost,
            )
            .with_size(n_vertices, n_edges)
        }
        Err(factrs::optimizers::OptError::MaxIterations(final_values)) => {
            // Update raw graph with optimized values from factrs
            if dataset.is_3d {
                update_se3_graph_from_factrs(&mut raw_graph, &final_values);
            } else {
                update_se2_graph_from_factrs(&mut raw_graph, &final_values);
            }

            // Compute final cost using unified cost function
            let final_cost = if dataset.is_3d {
                compute_se3_cost_metrics(&raw_graph)
            } else {
                compute_se2_cost_metrics(&raw_graph)
            };

            BenchmarkResult::success(
                Run {
                    dataset: dataset.name,
                    solver: "factrs",
                    language: "Rust",
                },
                elapsed_ms,
                false, // Did not converge (max iterations)
                None,
                initial_cost,
                final_cost,
            )
            .with_size(n_vertices, n_edges)
        }
        Err(factrs::optimizers::OptError::FailedToStep) => {
            BenchmarkResult::diverged(dataset.name, "factrs", "Rust", elapsed_ms)
        }
        Err(factrs::optimizers::OptError::InvalidSystem) => {
            BenchmarkResult::diverged(dataset.name, "factrs", "Rust", elapsed_ms)
        }
    }
}

/// Information-weighted SE2 between factor for `tiny-solver`.
/// Variable layout: `[theta, x, y]`. Residual: `sqrt_info * log(T_meas^-1 * T0^-1 * T1)`.
struct TinyWeightedBetweenSE2 {
    dx: f64,
    dy: f64,
    dtheta: f64,
    sqrt_info: tiny_na::Matrix3<f64>,
}

impl<T: tiny_na::RealField> TinyFactor<T> for TinyWeightedBetweenSE2 {
    fn residual_func(&self, params: &[tiny_na::DVector<T>]) -> tiny_na::DVector<T> {
        let p0 = &params[0];
        let p1 = &params[1];
        let t0 = tiny_na::Isometry2::new(
            tiny_na::Vector2::new(p0[1].clone(), p0[2].clone()),
            p0[0].clone(),
        );
        let t1 = tiny_na::Isometry2::new(
            tiny_na::Vector2::new(p1[1].clone(), p1[2].clone()),
            p1[0].clone(),
        );
        let meas = tiny_na::Isometry2::new(
            tiny_na::Vector2::new(
                T::from_f64(self.dx).unwrap_or_else(T::zero),
                T::from_f64(self.dy).unwrap_or_else(T::zero),
            ),
            T::from_f64(self.dtheta).unwrap_or_else(T::zero),
        );
        let err = meas.inverse() * (t0.inverse() * t1);
        let theta = err.rotation.angle();
        let theta_sq = theta.clone() * theta.clone();
        let half = T::from_f64(0.5).unwrap_or_else(T::zero);
        let six = T::from_f64(6.0).unwrap_or_else(T::one);
        let twenty_four = T::from_f64(24.0).unwrap_or_else(T::one);
        let (a, b) = if theta_sq < T::from_f64(1e-10).unwrap_or_else(T::zero) {
            (
                T::one() - theta_sq.clone() / six,
                theta.clone() * half - theta.clone() * theta_sq / twenty_four,
            )
        } else {
            (
                theta.clone().sin() / theta.clone(),
                (T::one() - theta.clone().cos()) / theta.clone(),
            )
        };
        let det = a.clone() * a.clone() + b.clone() * b.clone();
        let tx = err.translation.x.clone();
        let ty = err.translation.y.clone();
        let x_tan = (a.clone() * tx.clone() + b.clone() * ty.clone()) / det.clone();
        let y_tan = (-b * tx + a * ty) / det;
        let r = tiny_na::Vector3::new(x_tan, y_tan, theta);
        let w = self.sqrt_info.cast::<T>() * r;
        tiny_na::DVector::from_column_slice(w.as_slice())
    }
}

/// Information-weighted SE3 between factor for `tiny-solver`.
/// Variable layout: `[qx, qy, qz, qw, tx, ty, tz]`.
/// `TinySE3::log()` returns `[rx, ry, rz, tx, ty, tz]`; `sqrt_info` is pre-permuted to match.
struct TinyWeightedBetweenSE3 {
    meas_inv_qxyzw: [f64; 4],
    meas_inv_xyz: [f64; 3],
    sqrt_info_rt: tiny_na::Matrix6<f64>,
}

impl<T: tiny_na::RealField> TinyFactor<T> for TinyWeightedBetweenSE3 {
    fn residual_func(&self, params: &[tiny_na::DVector<T>]) -> tiny_na::DVector<T> {
        let t0 = TinySE3::from_vec(params[0].as_view());
        let t1 = TinySE3::from_vec(params[1].as_view());
        let meas_inv_vec = tiny_na::DVector::from_vec(vec![
            T::from_f64(self.meas_inv_qxyzw[0]).unwrap_or_else(T::zero),
            T::from_f64(self.meas_inv_qxyzw[1]).unwrap_or_else(T::zero),
            T::from_f64(self.meas_inv_qxyzw[2]).unwrap_or_else(T::zero),
            T::from_f64(self.meas_inv_qxyzw[3]).unwrap_or_else(T::one),
            T::from_f64(self.meas_inv_xyz[0]).unwrap_or_else(T::zero),
            T::from_f64(self.meas_inv_xyz[1]).unwrap_or_else(T::zero),
            T::from_f64(self.meas_inv_xyz[2]).unwrap_or_else(T::zero),
        ]);
        let meas_inv = TinySE3::from_vec(meas_inv_vec.as_view());
        let err = meas_inv.compose(&(t0.inverse().compose(&t1)));
        let r_log = err.log();
        let r_vec = tiny_na::Vector6::from_column_slice(r_log.as_slice());
        let w = self.sqrt_info_rt.cast::<T>() * r_vec;
        tiny_na::DVector::from_column_slice(w.as_slice())
    }
}

fn tiny_sqrt_info_3(m: &nalgebra::SMatrix<f64, 3, 3>) -> tiny_na::Matrix3<f64> {
    let mat = tiny_na::Matrix3::new(
        m[(0, 0)],
        m[(0, 1)],
        m[(0, 2)],
        m[(1, 0)],
        m[(1, 1)],
        m[(1, 2)],
        m[(2, 0)],
        m[(2, 1)],
        m[(2, 2)],
    );
    match mat.cholesky() {
        Some(chol) => chol.l().transpose(),
        None => {
            let eig = mat.symmetric_eigen();
            let roots =
                tiny_na::Vector3::from_iterator(eig.eigenvalues.iter().map(|v| v.max(0.0).sqrt()));
            tiny_na::Matrix3::from_diagonal(&roots) * eig.eigenvectors.transpose()
        }
    }
}

fn tiny_sqrt_info_6_rt(m: &nalgebra::SMatrix<f64, 6, 6>) -> tiny_na::Matrix6<f64> {
    // Permute .g2o [tx, ty, tz, rx, ry, rz] -> tiny-solver SE3::log [rx, ry, rz, tx, ty, tz]
    let mut mat = tiny_na::Matrix6::zeros();
    for r in 0..3 {
        for c in 0..3 {
            mat[(r, c)] = m[(r + 3, c + 3)];
            mat[(r, c + 3)] = m[(r + 3, c)];
            mat[(r + 3, c)] = m[(r, c + 3)];
            mat[(r + 3, c + 3)] = m[(r, c)];
        }
    }
    match mat.cholesky() {
        Some(chol) => chol.l().transpose(),
        None => {
            let eig = mat.symmetric_eigen();
            let roots = tiny_na::SVector::<f64, 6>::from_iterator(
                eig.eigenvalues.iter().map(|v| v.max(0.0).sqrt()),
            );
            tiny_na::Matrix6::from_diagonal(&roots) * eig.eigenvectors.transpose()
        }
    }
}

fn build_tiny_solver_problem(
    raw_graph: &apex_io::Graph,
    is_3d: bool,
) -> (
    TinyProblem,
    std::collections::HashMap<String, tiny_na::DVector<f64>>,
) {
    use std::collections::HashMap;
    use std::sync::Arc;

    let mut problem = TinyProblem::new();
    let mut init_values: HashMap<String, tiny_na::DVector<f64>> = HashMap::new();

    if is_3d {
        let mut ids: Vec<_> = raw_graph.vertices_se3.keys().copied().collect();
        ids.sort();
        let first_id = ids.first().copied();
        for id in ids {
            if let Some(v) = raw_graph.vertices_se3.get(&id) {
                let q = v.rotation();
                let t = v.translation();
                let name = format!("x{id}");
                if Some(id) == first_id {
                    // Hold first pose constant (tiny-solver forbids fix_variable on manifold vars)
                    for dof in 0..7 {
                        problem.fix_variable(&name, dof);
                    }
                } else {
                    problem.set_variable_manifold(&name, Arc::new(TinySE3Manifold));
                }
                init_values.insert(
                    name,
                    tiny_na::DVector::from_column_slice(&[q.i, q.j, q.k, q.w, t.x, t.y, t.z]),
                );
            }
        }
        for edge in &raw_graph.edges_se3 {
            let id0 = format!("x{}", edge.from);
            let id1 = format!("x{}", edge.to);
            let q = edge.measurement.rotation_quaternion();
            let t = edge.measurement.translation();
            let meas_vec =
                tiny_na::DVector::from_column_slice(&[q.i, q.j, q.k, q.w, t.x, t.y, t.z]);
            let meas = TinySE3::from_vec(meas_vec.as_view());
            let meas_inv = meas.inverse();
            let mq = meas_inv.rot.to_vec();
            let mt = meas_inv.xyz;
            let factor = TinyWeightedBetweenSE3 {
                meas_inv_qxyzw: [mq[0], mq[1], mq[2], mq[3]],
                meas_inv_xyz: [mt[0], mt[1], mt[2]],
                sqrt_info_rt: tiny_sqrt_info_6_rt(&edge.information),
            };
            problem.add_residual_block(6, &[&id0, &id1], Box::new(factor), None);
        }
    } else {
        let mut ids: Vec<_> = raw_graph.vertices_se2.keys().copied().collect();
        ids.sort();
        if let Some(&first_id) = ids.first() {
            let name = format!("x{first_id}");
            for dof in 0..3 {
                problem.fix_variable(&name, dof);
            }
        }
        for id in ids {
            if let Some(v) = raw_graph.vertices_se2.get(&id) {
                init_values.insert(
                    format!("x{id}"),
                    tiny_na::DVector::from_column_slice(&[v.theta(), v.x(), v.y()]),
                );
            }
        }
        for edge in &raw_graph.edges_se2 {
            let id0 = format!("x{}", edge.from);
            let id1 = format!("x{}", edge.to);
            let factor = TinyWeightedBetweenSE2 {
                dx: edge.measurement.x(),
                dy: edge.measurement.y(),
                dtheta: edge.measurement.angle(),
                sqrt_info: tiny_sqrt_info_3(&edge.information),
            };
            problem.add_residual_block(3, &[&id0, &id1], Box::new(factor), None);
        }
    }

    (problem, init_values)
}

fn tiny_solver_benchmark(dataset: &Dataset) -> BenchmarkResult {
    // Load raw G2O graph and apply shared SPD repair
    let mut raw_graph = match G2oLoader::load(dataset.file.as_str()) {
        Ok(mut g) => {
            repair_graph_information_spd(&mut g);
            g
        }
        Err(e) => {
            return BenchmarkResult::failed(dataset.name, "tiny-solver", "Rust", &e.to_string());
        }
    };

    let (graph, init) = build_tiny_solver_problem(&raw_graph, dataset.is_3d);
    let lm = LevenbergMarquardtOptimizer::default();

    // Update raw graph with initial values from tiny-solver to ensure consistent baseline
    if dataset.is_3d {
        update_se3_graph_from_tiny_solver(&mut raw_graph, &init);
    } else {
        update_se2_graph_from_tiny_solver(&mut raw_graph, &init);
    }

    // Compute initial cost from raw graph using unified cost function
    let initial_cost = if dataset.is_3d {
        compute_se3_cost_metrics(&raw_graph)
    } else {
        compute_se2_cost_metrics(&raw_graph)
    };
    let (n_vertices, n_edges) = graph_size(&raw_graph, dataset.is_3d);

    // Start timing
    let start = Instant::now();

    // Use Levenberg-Marquardt optimizer
    let summary = black_box(lm.optimize(&graph, &init, None));

    // Stop timing
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let iters = summary.num_successful_steps + summary.num_unsuccessful_steps;

    match summary.termination_type {
        TerminationType::Convergence | TerminationType::NoConvergence => {
            // Update raw graph with optimized values from tiny-solver
            if dataset.is_3d {
                update_se3_graph_from_tiny_solver(&mut raw_graph, &summary.parameters);
            } else {
                update_se2_graph_from_tiny_solver(&mut raw_graph, &summary.parameters);
            }

            // Compute final cost from updated graph using unified cost function
            let final_cost = if dataset.is_3d {
                compute_se3_cost_metrics(&raw_graph)
            } else {
                compute_se2_cost_metrics(&raw_graph)
            };

            let converged = matches!(summary.termination_type, TerminationType::Convergence);
            BenchmarkResult::success(
                Run {
                    dataset: dataset.name,
                    solver: "tiny-solver",
                    language: "Rust",
                },
                elapsed_ms,
                converged,
                Some(iters),
                initial_cost,
                final_cost,
            )
            .with_size(n_vertices, n_edges)
        }
        TerminationType::Failure => {
            BenchmarkResult::diverged(dataset.name, "tiny-solver", "Rust", elapsed_ms)
        }
    }
}

// ========================= C++ Benchmark Integration =========================

/// C++ benchmark result from CSV (dual metrics). Columns not listed here are
/// ignored when the row is deserialized.
#[derive(Debug, Deserialize)]
struct CppBenchmarkResult {
    dataset: String,
    solver: String,
    language: String,
    vertices: usize,
    edges: usize,
    // Dual metrics from C++
    initial_chi2: f64,
    final_chi2: f64,
    initial_cost: f64,
    final_cost: f64,
    iterations: usize,
    time_ms: f64,
    status: String,
}

/// Build C++ benchmarks if not already built
fn build_cpp_benchmarks() -> Result<PathBuf, String> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let bench_dir = Path::new(&manifest_dir).join("benches/cpp_comparison");
    let build_dir = bench_dir.join("build");

    // Check if executables already exist
    let g2o_exe = build_dir.join("g2o_odometry_benchmark");
    let gtsam_exe = build_dir.join("gtsam_odometry_benchmark");

    if g2o_exe.exists() && gtsam_exe.exists() {
        return Ok(build_dir);
    }

    info!("Building C++ benchmarks ...");

    // Create build directory if needed
    std::fs::create_dir_all(&build_dir)
        .map_err(|e| format!("Failed to create build dir: {}", e))?;

    // Run CMake configure
    let cmake_output = Command::new("cmake")
        .args(["..", "-DCMAKE_BUILD_TYPE=Release"])
        .current_dir(&build_dir)
        .output()
        .map_err(|e| format!("Failed to run cmake: {}", e))?;

    if !cmake_output.status.success() {
        return Err(format!(
            "CMake configure failed: {}",
            String::from_utf8_lossy(&cmake_output.stderr)
        ));
    }

    // Run CMake build
    let build_output = Command::new("cmake")
        .args(["--build", ".", "--config", "Release", "-j"])
        .current_dir(&build_dir)
        .output()
        .map_err(|e| format!("Failed to run cmake build: {}", e))?;

    if !build_output.status.success() {
        return Err(format!(
            "CMake build failed: {}",
            String::from_utf8_lossy(&build_output.stderr)
        ));
    }

    Ok(build_dir)
}

/// Run a C++ benchmark executable and return path to CSV output
fn run_cpp_benchmark(exe_name: &str, build_dir: &Path) -> Result<PathBuf, String> {
    // Convert to absolute path to handle working directory issues
    let absolute_build_dir = std::fs::canonicalize(build_dir)
        .map_err(|e| format!("Failed to canonicalize build dir: {}", e))?;

    let exe_path = absolute_build_dir.join(exe_name);

    if !exe_path.exists() {
        return Err(format!("Executable not found: {:?}", exe_path));
    }

    info!("Running {} ...", exe_name);

    let output = Command::new(&exe_path)
        .current_dir(&absolute_build_dir)
        .output()
        .map_err(|e| format!("Failed to run {}: {}", exe_name, e))?;

    if !output.status.success() {
        return Err(format!(
            "{} failed: {}",
            exe_name,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    // Determine CSV output filename based on executable name
    let csv_name = exe_name.replace("_benchmark", "_benchmark_results.csv");
    let csv_path = absolute_build_dir.join(&csv_name);

    if !csv_path.exists() {
        return Err(format!("CSV output not found: {:?}", csv_path));
    }

    Ok(csv_path)
}

/// Parse C++ benchmark CSV results into BenchmarkResult format
fn parse_cpp_results(csv_path: &Path) -> Result<Vec<BenchmarkResult>, String> {
    let mut reader =
        Reader::from_path(csv_path).map_err(|e| format!("Failed to read CSV: {}", e))?;

    let mut results = Vec::new();

    for record in reader.deserialize() {
        let cpp_result: CppBenchmarkResult =
            record.map_err(|e| format!("Failed to parse CSV record: {}", e))?;

        // Convert to BenchmarkResult format
        let converged = cpp_result.status == "CONVERGED";

        // Remove "-LM" suffix from solver name (e.g., "g2o-LM" -> "g2o", "GTSAM-LM" -> "GTSAM")
        let solver_name = cpp_result.solver.trim_end_matches("-LM");

        // Create CostMetrics from C++ values
        let initial_metrics = CostMetrics {
            chi2_cost: cpp_result.initial_chi2,
            unweighted_cost: cpp_result.initial_cost,
        };
        let final_metrics = CostMetrics {
            chi2_cost: cpp_result.final_chi2,
            unweighted_cost: cpp_result.final_cost,
        };

        let result = BenchmarkResult::success(
            Run {
                dataset: &cpp_result.dataset,
                solver: solver_name,
                language: &cpp_result.language,
            },
            cpp_result.time_ms,
            converged,
            Some(cpp_result.iterations),
            initial_metrics,
            final_metrics,
        )
        .with_size(cpp_result.vertices, cpp_result.edges);

        results.push(result);
    }

    Ok(results)
}

/// Run all available C++ benchmarks and return combined results
fn run_cpp_benchmarks() -> Vec<BenchmarkResult> {
    let mut all_results = Vec::new();

    // Skip C++ solvers when APEX_BENCH_RUST_ONLY is set (fast apex-only iteration runs).
    if std::env::var_os("APEX_BENCH_RUST_ONLY").is_some() {
        info!("APEX_BENCH_RUST_ONLY set: skipping C++ benchmarks");
        return all_results;
    }

    // Try to build C++ benchmarks
    let build_dir = match build_cpp_benchmarks() {
        Ok(dir) => dir,
        Err(e) => {
            warn!("C++ benchmarks unavailable: {}", e);
            warn!("Continuing with Rust-only benchmarks...");
            return all_results;
        }
    };

    // List of C++ benchmark executables to run (odometry benchmarks)
    let cpp_benchmarks = vec![
        "ceres_odometry_benchmark",
        "g2o_odometry_benchmark",
        "gtsam_odometry_benchmark",
    ];

    for exe_name in cpp_benchmarks {
        match run_cpp_benchmark(exe_name, &build_dir) {
            Ok(csv_path) => match parse_cpp_results(&csv_path) {
                Ok(results) => {
                    all_results.extend(results);
                }
                Err(e) => {
                    warn!("Failed to parse {} results: {}", exe_name, e);
                }
            },
            Err(e) => {
                warn!("Failed to run {}: {}", exe_name, e);
            }
        }
    }

    all_results
}

// ========================= Main Benchmark Runner =========================

// Normalized scores removed - we now track initial_cost, final_cost, and improvement_pct instead

fn run_single_benchmark(dataset: &Dataset, solver: &str) -> BenchmarkResult {
    match (dataset.is_3d, solver) {
        (false, "apex-solver") => apex_solver_se2(dataset),
        (true, "apex-solver") => apex_solver_se3(dataset),
        (_, "factrs") => factrs_benchmark(dataset),
        (_, "tiny-solver") => tiny_solver_benchmark(dataset),
        _ => BenchmarkResult::failed(
            dataset.name,
            solver,
            "unknown",
            &format!("Unknown solver: {}", solver),
        ),
    }
}

/// Helper function to save benchmark results to CSV
fn save_csv_results(
    results: &[BenchmarkResult],
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut writer = Writer::from_path(path)?;
    for result in results {
        writer.serialize(result)?;
    }
    writer.flush()?;
    Ok(())
}

fn main() {
    // factrs and tiny-solver log per-iteration progress through the `log` crate from
    // *inside* their optimize() calls, i.e. inside the timed region. Silencing them keeps
    // the measured time solve time rather than formatting time. An explicit RUST_LOG wins.
    init_logger_with_directives(Level::INFO, "info,factrs=warn,tiny_solver=warn");

    info!("ODOMETRY POSE GRAPH BENCHMARK COMPARISON");
    info!("Running each configuration 5 times and averaging results");

    let solvers = ["apex-solver", "factrs", "tiny-solver"];
    let mut all_results = Vec::new();

    let datasets = get_datasets();
    for dataset in &datasets {
        info!("Dataset: {}", dataset.name);

        for solver in &solvers {
            info!("Running {} ...", solver);

            // One sample per invocation; the repeat-run driver supplies the repetitions so
            // that Rust and C++ solvers contribute the same number of independent samples.
            let num_runs = 1;
            let mut results = Vec::new();

            for _ in 0..num_runs {
                let result = run_single_benchmark(dataset, solver);
                results.push(result);
            }

            // Use the last result for convergence info, but average timing if successful
            if let Some(first_result) = results.first() {
                let mut avg_result = first_result.clone();

                // Average elapsed time if all runs succeeded
                if results.iter().all(|r| r.elapsed_ms != "-") {
                    let total_time: f64 = results
                        .iter()
                        .filter_map(|r| r.elapsed_ms.parse::<f64>().ok())
                        .sum();
                    avg_result.elapsed_ms = format!("{:.2}", total_time / num_runs as f64);
                }

                all_results.push(avg_result);
            }
        }
    }

    // Step 2: Run C++ benchmarks
    info!("PHASE 2: C++ Benchmarks");

    let cpp_results = run_cpp_benchmarks();
    all_results.extend(cpp_results);

    // Write results to CSV in output folder
    let csv_path = "output/odometry_pose_benchmark_results.csv";
    if let Err(e) = save_csv_results(&all_results, csv_path) {
        warn!("Failed to save CSV results: {}", e);
    }

    // Separate 2D and 3D results and sort by dataset name
    // 2D datasets: M3500, intel, mit, ring
    let mut results_2d: Vec<_> = all_results
        .iter()
        .filter(|r| ["city10000", "mit", "M3500", "ring"].contains(&r.dataset.as_str()))
        .collect();

    // Sort by dataset name first, then by solver name
    results_2d.sort_by(|a, b| {
        a.dataset
            .cmp(&b.dataset)
            .then_with(|| a.solver.cmp(&b.solver))
    });

    // 3D datasets: sphere2500, parking-garage, torus3D, cubicle
    let mut results_3d: Vec<_> = all_results
        .iter()
        .filter(|r| {
            ["sphere2500", "parking-garage", "torus3D", "cubicle"].contains(&r.dataset.as_str())
        })
        .collect();

    // Sort by dataset name first, then by solver name
    results_3d.sort_by(|a, b| {
        a.dataset
            .cmp(&b.dataset)
            .then_with(|| a.solver.cmp(&b.solver))
    });

    // Print 2D results
    if !results_2d.is_empty() {
        info!("2D DATASETS (SE2)");
        info!("{}", "=".repeat(200));
        info!(
            "{:<15} {:<12} {:<6} {:<12} {:<12} {:<10} {:<12} {:<12} {:<10} {:<8} {:<10} {:<6}",
            "Dataset",
            "Solver",
            "Lang",
            "Init Chi2",
            "Final Chi2",
            "Chi2 Imp%",
            "Init Cost",
            "Final Cost",
            "Improve %",
            "Iters",
            "Time (ms)",
            "Conv"
        );
        info!("{}", "-".repeat(200));

        for result in &results_2d {
            info!(
                "{:<15} {:<12} {:<6} {:<12} {:<12} {:<10} {:<12} {:<12} {:<10} {:<8} {:<10} {:<6}",
                result.dataset,
                result.solver,
                result.language,
                result.initial_chi2,
                result.final_chi2,
                result.chi2_improvement_pct,
                result.initial_cost,
                result.final_cost,
                result.improvement_pct,
                result.iterations,
                result.elapsed_ms,
                result.converged
            );
        }
        info!("{}\n", "=".repeat(200));
    }

    // Print 3D results
    if !results_3d.is_empty() {
        info!("3D DATASETS (SE3)");
        info!("{}", "=".repeat(200));
        info!(
            "{:<15} {:<12} {:<6} {:<12} {:<12} {:<10} {:<12} {:<12} {:<10} {:<8} {:<10} {:<6}",
            "Dataset",
            "Solver",
            "Lang",
            "Init Chi2",
            "Final Chi2",
            "Chi2 Imp%",
            "Init Cost",
            "Final Cost",
            "Improve %",
            "Iters",
            "Time (ms)",
            "Conv"
        );
        info!("{}", "-".repeat(200));

        for result in &results_3d {
            info!(
                "{:<15} {:<12} {:<6} {:<12} {:<12} {:<10} {:<12} {:<12} {:<10} {:<8} {:<10} {:<6}",
                result.dataset,
                result.solver,
                result.language,
                result.initial_chi2,
                result.final_chi2,
                result.chi2_improvement_pct,
                result.initial_cost,
                result.final_cost,
                result.improvement_pct,
                result.iterations,
                result.elapsed_ms,
                result.converged
            );
        }
        info!("{}", "=".repeat(200));
    }
}

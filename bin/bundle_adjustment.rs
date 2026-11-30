//! Bundle Adjustment Binary
//!
//! Loads BAL (Bundle Adjustment in the Large) files and optimizes them
//! using Levenberg-Marquardt optimization with Schur complement.
//!
//! # Usage
//! ```bash
//! cargo run --release --bin bundle_adjustment -- path/to/problem.txt
//!
//! # With limited points for quick testing:
//! cargo run --release --bin bundle_adjustment -- problem.txt -n 1000
//!
//! # With specific solver variant:
//! cargo run --release --bin bundle_adjustment -- problem.txt --solver implicit
//!
//! # With specific optimization type:
//! cargo run --release --bin bundle_adjustment -- problem.txt --type bundle-adjustment
//!
//! # With visualization (requires visualization feature):
//! cargo run --release --features visualization --bin bundle_adjustment -- path/to/problem.txt --with-visualizer
//!
//! # With limited points and visualization:
//! cargo run --release --features visualization --bin bundle_adjustment -- problem.txt -n 1000 --with-visualizer
//! ```
//!
//! # Camera Parameterization
//!
//! Uses ProjectionFactor with SE3 poses and BALPinholeCameraStrict camera model.

use apex_solver::JacobianMode;
use apex_solver::apex_io::{BalDataset, BalLoader};
use apex_solver::apex_manifolds::se3::SE3;
use apex_solver::apex_manifolds::so3::SO3;
use apex_solver::apex_manifolds::{LieGroup, ManifoldType};
use apex_solver::apex_sensor_models::camera::{
    BALPinholeCameraStrict, DistortionModel, PinholeParams,
};
use apex_solver::core::VarKey;
use apex_solver::core::loss_functions::HuberLoss;
use apex_solver::core::problem::Problem;
use apex_solver::factors::visual::ProjectionFactor;
use apex_solver::init_logger;
use apex_solver::linalg::{ExplicitSchurVariant, LinearSolverType, SchurPreconditioner};
use apex_solver::optimizer::levenberg_marquardt::{LevenbergMarquardt, LevenbergMarquardtConfig};
use clap::{Parser, ValueEnum};
use nalgebra::{DVector, Matrix2xX, Vector2, Vector3};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;
use tracing::info;

/// Solver variant for Schur complement
#[derive(Debug, Clone, Copy, ValueEnum, Default)]
enum SolverArg {
    /// Form S explicitly, factorize with sparse Cholesky. Fastest per
    /// iteration; memory is O(kept_dof^2)
    Explicit,
    /// Matrix-free PCG: never forms S, memory linear in problem size. Required
    /// for very large camera sets
    #[default]
    Implicit,
    /// Form S explicitly, then solve it with PCG. Mainly for comparison
    ExplicitIterative,
    /// Form S chunk-wise straight from J, then Cholesky. Same answer as
    /// `explicit` without ever building JtJ
    Chunked,
}

impl SolverArg {
    /// Which top-level solver this selects. `Implicit` is a different
    /// [`LinearSolver`](apex_solver::linalg::LinearSolver) entirely — it
    /// never forms `S` — so it is not expressible as an
    /// [`ExplicitSchurVariant`].
    fn linear_solver_type(self) -> LinearSolverType {
        match self {
            SolverArg::Implicit => LinearSolverType::ImplicitSparseSchur,
            SolverArg::Explicit | SolverArg::ExplicitIterative | SolverArg::Chunked => {
                LinearSolverType::ExplicitSparseSchur
            }
        }
    }
}

impl From<SolverArg> for ExplicitSchurVariant {
    /// Ignored when `arg.linear_solver_type()` is `ImplicitSparseSchur`.
    fn from(arg: SolverArg) -> Self {
        match arg {
            SolverArg::Explicit | SolverArg::Implicit => ExplicitSchurVariant::Sparse,
            SolverArg::ExplicitIterative => ExplicitSchurVariant::Iterative,
            SolverArg::Chunked => ExplicitSchurVariant::Chunked,
        }
    }
}

/// PCG preconditioner, for the iterative variants
#[derive(Debug, Clone, Copy, ValueEnum, Default)]
enum PreconditionerArg {
    /// Unpreconditioned CG
    None,
    /// Block diagonal of H_kk
    BlockDiagonal,
    /// Block diagonal of S itself (Ceres SCHUR_JACOBI); best convergence
    #[default]
    SchurJacobi,
}

impl From<PreconditionerArg> for SchurPreconditioner {
    fn from(arg: PreconditionerArg) -> Self {
        match arg {
            PreconditionerArg::None => SchurPreconditioner::None,
            PreconditionerArg::BlockDiagonal => SchurPreconditioner::BlockDiagonal,
            PreconditionerArg::SchurJacobi => SchurPreconditioner::SchurJacobi,
        }
    }
}

/// Optimization type (which parameters to optimize)
#[derive(Debug, Clone, Copy, ValueEnum, Default)]
enum OptimizationType {
    /// Bundle Adjustment: optimize pose + landmarks (intrinsics fixed)
    BundleAdjustment,
    /// Self-Calibration: optimize pose + landmarks + intrinsics (default)
    #[default]
    SelfCalibration,
    /// Only Pose: optimize pose (landmarks and intrinsics fixed)
    OnlyPose,
    /// Only Landmarks: optimize landmarks (pose and intrinsics fixed)
    OnlyLandmarks,
    /// Only Intrinsics: optimize intrinsics (pose and landmarks fixed)
    OnlyIntrinsics,
}

/// Bundle adjustment optimization for BAL datasets
#[derive(Parser)]
#[command(name = "bundle_adjustment")]
#[command(about = "Bundle adjustment optimization for BAL datasets")]
struct Args {
    /// BAL file path (required, positional).
    /// If the file does not exist, provide --cameras and --points to auto-download it
    /// from the dataset registry (the dataset name is inferred from the parent directory).
    #[arg(value_name = "FILE")]
    file: PathBuf,

    /// Number of cameras in the problem (used for auto-download if FILE is missing)
    #[arg(long)]
    cameras: Option<u32>,

    /// Number of points in the problem (used for auto-download if FILE is missing)
    #[arg(long)]
    points: Option<u32>,

    /// Limit number of points (for testing)
    #[arg(short = 'n', long)]
    num_points: Option<usize>,

    /// Solver variant for Schur complement
    #[arg(short = 's', long, value_enum, default_value = "implicit")]
    solver: SolverArg,

    /// PCG preconditioner (iterative variants only)
    #[arg(short = 'p', long, value_enum, default_value = "schur-jacobi")]
    preconditioner: PreconditionerArg,

    /// Maximum PCG iterations per linear solve (iterative variants only)
    #[arg(long, default_value = "200")]
    cg_max_iterations: usize,

    /// PCG relative residual tolerance (iterative variants only)
    #[arg(long, default_value = "1e-6")]
    cg_tolerance: f64,

    /// Optimization type
    #[arg(short = 't', long, value_enum, default_value = "self-calibration")]
    optimization_type: OptimizationType,

    /// Verbose output
    #[arg(short, long)]
    verbose: bool,

    /// Enable real-time Rerun visualization
    /// (Requires the `visualization` feature to be enabled)
    #[arg(long)]
    #[cfg(feature = "visualization")]
    with_visualizer: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();

    // Initialize logger
    init_logger();

    info!("APEX-SOLVER BUNDLE ADJUSTMENT");
    info!("");

    // Resolve file: download on demand if missing and --cameras/--points are provided
    let file_path = if args.file.exists() {
        args.file.clone()
    } else if let (Some(cameras), Some(points)) = (args.cameras, args.points) {
        // Infer dataset name from the parent directory (e.g. data/bundle_adjustment/ladybug/...)
        let dataset_name = args
            .file
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                format!(
                    "Cannot infer dataset name from path '{}'. \
                     Ensure the path has the form data/bundle_adjustment/<name>/problem-…txt",
                    args.file.display()
                )
            })?;
        info!(
            "File not found — downloading {dataset_name}/problem-{cameras}-{points} from registry …"
        );
        apex_solver::apex_io::ensure_ba_dataset(dataset_name, cameras, points)
            .map_err(|e| format!("Auto-download failed: {e}"))?
    } else {
        return Err(format!(
            "File not found: {}. Provide --cameras and --points to download it automatically.",
            args.file.display()
        )
        .into());
    };

    // Load BAL dataset
    info!("Loading BAL dataset: {}", file_path.display());
    let start_load = Instant::now();
    let dataset = BalLoader::load(file_path.to_string_lossy().as_ref())?;
    let load_time = start_load.elapsed();

    let num_points_to_use = args.num_points.unwrap_or(dataset.points.len());
    let num_points_to_use = num_points_to_use.min(dataset.points.len());

    info!("Dataset statistics:");
    info!("  Cameras: {}", dataset.cameras.len());
    info!("  Total points: {}", dataset.points.len());
    info!("  Points to use: {}", num_points_to_use);
    info!("  Observations: {}", dataset.observations.len());
    info!("  Load time: {:?}", load_time);
    info!("");

    #[cfg(feature = "visualization")]
    let with_visualizer = args.with_visualizer;
    #[cfg(not(feature = "visualization"))]
    let with_visualizer = false;

    // Run bundle adjustment
    run_bundle_adjustment(
        &dataset,
        num_points_to_use,
        SchurSettings {
            linear_solver_type: args.solver.linear_solver_type(),
            variant: args.solver.into(),
            preconditioner: args.preconditioner.into(),
            cg_max_iterations: args.cg_max_iterations,
            cg_tolerance: args.cg_tolerance,
        },
        args.optimization_type,
        args.verbose,
        with_visualizer,
    )
}

/// Convert axis-angle rotation to SO3
fn axis_angle_to_so3(axis_angle: &Vector3<f64>) -> SO3 {
    let angle = axis_angle.norm();
    if angle < 1e-10 {
        SO3::identity()
    } else {
        let axis = axis_angle / angle;
        SO3::from_axis_angle(&axis, angle)
    }
}

/// Schur solver settings gathered from the CLI.
#[derive(Debug, Clone, Copy)]
struct SchurSettings {
    linear_solver_type: LinearSolverType,
    variant: ExplicitSchurVariant,
    preconditioner: SchurPreconditioner,
    cg_max_iterations: usize,
    cg_tolerance: f64,
}

/// Run bundle adjustment with specified solver and optimization type
fn run_bundle_adjustment(
    dataset: &BalDataset,
    num_points: usize,
    schur: SchurSettings,
    opt_type: OptimizationType,
    verbose: bool,
    with_visualizer: bool,
) -> Result<(), Box<dyn Error>> {
    use apex_solver::factors::{
        BundleAdjustment, OnlyIntrinsics, OnlyLandmarks, OnlyPose, SelfCalibration,
    };

    let mut problem = Problem::new(JacobianMode::Sparse);

    // Track VarKeys by camera/point index
    let mut pose_keys: Vec<VarKey> = Vec::with_capacity(dataset.cameras.len());
    let mut intr_keys: Vec<VarKey> = Vec::with_capacity(dataset.cameras.len());
    let mut pt_keys: Vec<VarKey> = Vec::with_capacity(num_points);

    // Add cameras as SE3 poses + intrinsic variables
    info!(
        "Adding {} cameras as SE3 poses + intrinsics...",
        dataset.cameras.len()
    );
    for cam in &dataset.cameras {
        // Convert axis-angle to SE3
        let axis_angle = Vector3::new(cam.rotation.x, cam.rotation.y, cam.rotation.z);
        let translation = Vector3::new(cam.translation.x, cam.translation.y, cam.translation.z);
        let so3 = axis_angle_to_so3(&axis_angle);
        let pose = SE3::from_translation_so3(translation, so3);

        // Add SE3 pose variable (6 DOF)
        let pose_key = problem.add_variable(
            ManifoldType::SE3,
            DVector::from_column_slice(pose.as_param_slice()),
        );
        pose_keys.push(pose_key);

        // Add intrinsics: [focal, k1, k2] (3 DOF)
        let intrinsics_vec = DVector::from_vec(vec![cam.focal_length, cam.k1, cam.k2]);
        let intr_key = problem.add_variable(ManifoldType::RN, intrinsics_vec);
        intr_keys.push(intr_key);
    }

    // Add landmarks as RN(3)
    info!("Adding {} landmarks as RN(3) variables...", num_points);
    for j in 0..num_points {
        let point = &dataset.points[j];
        let point_vec =
            DVector::from_vec(vec![point.position.x, point.position.y, point.position.z]);
        let pt_key = problem.add_variable(ManifoldType::RN, point_vec);
        problem.mark_for_elimination(pt_key);
        pt_keys.push(pt_key);
    }

    // Count valid observations
    let valid_obs: Vec<_> = dataset
        .observations
        .iter()
        .filter(|obs| obs.point_index < num_points)
        .collect();

    // Add projection factors based on optimization type
    info!(
        "Adding {} projection factors (optimization: {:?})...",
        valid_obs.len(),
        opt_type
    );

    match opt_type {
        OptimizationType::SelfCalibration => {
            add_factors::<SelfCalibration>(
                &mut problem,
                dataset,
                &valid_obs,
                &BalKeys {
                    poses: &pose_keys,
                    points: &pt_keys,
                    intrinsics: &intr_keys,
                },
                true,
            )?;
        }
        OptimizationType::BundleAdjustment => {
            add_factors::<BundleAdjustment>(
                &mut problem,
                dataset,
                &valid_obs,
                &BalKeys {
                    poses: &pose_keys,
                    points: &pt_keys,
                    intrinsics: &intr_keys,
                },
                false,
            )?;
        }
        OptimizationType::OnlyPose => {
            add_factors::<OnlyPose>(
                &mut problem,
                dataset,
                &valid_obs,
                &BalKeys {
                    poses: &pose_keys,
                    points: &pt_keys,
                    intrinsics: &intr_keys,
                },
                false,
            )?;
        }
        OptimizationType::OnlyLandmarks => {
            add_factors::<OnlyLandmarks>(
                &mut problem,
                dataset,
                &valid_obs,
                &BalKeys {
                    poses: &pose_keys,
                    points: &pt_keys,
                    intrinsics: &intr_keys,
                },
                false,
            )?;
        }
        OptimizationType::OnlyIntrinsics => {
            add_factors::<OnlyIntrinsics>(
                &mut problem,
                dataset,
                &valid_obs,
                &BalKeys {
                    poses: &pose_keys,
                    points: &pt_keys,
                    intrinsics: &intr_keys,
                },
                true,
            )?;
        }
    }

    // Fix first camera pose (gauge freedom) - all 6 DOF
    info!("Fixing first camera pose (all 6 DOF) for gauge freedom...");
    for dof in 0..6 {
        problem.fix_variable(pose_keys[0], dof)?;
    }

    // Configure solver
    let mut config = LevenbergMarquardtConfig::for_bundle_adjustment();
    config.linear_solver_type = schur.linear_solver_type;
    config.schur_variant = schur.variant;
    config.schur_preconditioner = schur.preconditioner;
    config.schur_cg_max_iterations = schur.cg_max_iterations;
    config.schur_cg_tolerance = schur.cg_tolerance;

    info!("");
    info!("Solver configuration:");
    info!("  Linear solver: {:?}", schur.linear_solver_type);
    if matches!(
        schur.linear_solver_type,
        LinearSolverType::ExplicitSparseSchur
    ) {
        info!("  Explicit variant: {:?}", schur.variant);
    }
    if matches!(
        schur.linear_solver_type,
        LinearSolverType::ImplicitSparseSchur
    ) || matches!(schur.variant, ExplicitSchurVariant::Iterative)
    {
        info!("  Preconditioner: {:?}", schur.preconditioner);
        info!(
            "  PCG budget: {} iterations, tol {:.1e}",
            schur.cg_max_iterations, schur.cg_tolerance
        );
    }
    info!("  Optimization type: {:?}", opt_type);

    let mut solver = LevenbergMarquardt::with_config(config);

    // Without the `visualization` feature the flag is accepted and ignored.
    if with_visualizer {
        #[cfg(feature = "visualization")]
        {
            use apex_solver::observers::RerunObserver;
            use apex_solver::observers::visualization::VisualizationConfig;
            let config = VisualizationConfig::for_bundle_adjustment()
                .with_camera_frustum_scale(0.1)
                .with_initial_landmark_color([255, 255, 255])
                .with_optimized_landmark_color([255, 255, 255]);
            match RerunObserver::with_config(true, None, config) {
                Ok(observer) => {
                    solver.add_observer(observer);
                    info!("Rerun visualization enabled for bundle adjustment");
                }
                Err(e) => tracing::warn!("Failed to create Rerun observer: {}", e),
            }
        }
    }

    // Print diagnostic info
    let num_cameras = dataset.cameras.len();
    let num_factors = valid_obs.len();
    let pose_dof = num_cameras * 6;
    let intrinsic_dof = num_cameras * 3;
    let landmark_dof = num_points * 3;
    let total_dof = pose_dof + intrinsic_dof + landmark_dof;

    info!("");
    info!("Diagnostics:");
    info!("  Cameras: {}", num_cameras);
    info!("  Number of factors (observations): {}", num_factors);
    info!("  Pose DOF: {} (6 per camera)", pose_dof);
    info!("  Intrinsic DOF: {} (3 per camera)", intrinsic_dof);
    info!("  Landmark DOF: {}", landmark_dof);
    info!("  Total DOF: {}", total_dof);
    info!(
        "  DOF per observation: {:.2}",
        total_dof as f64 / num_factors as f64
    );

    // Optimize
    info!("");
    info!("Starting optimization...");
    let start = Instant::now();
    let result = solver.optimize(&mut problem)?;
    let elapsed = start.elapsed();

    info!("");
    info!("Optimization completed!");
    info!("Status: {:?}", result.status);
    info!("Iterations: {}", result.iterations);
    info!("Time: {:.2} seconds", elapsed.as_secs_f64());

    // A problem with no valid observations, or a zero initial cost, would turn
    // these into NaN/inf in user-facing output; report "n/a" instead.
    let num_obs = valid_obs.len() as f64;
    let rmse = |cost: f64| {
        if num_obs > 0.0 {
            format!("{:.3} pixels", (cost / num_obs).sqrt())
        } else {
            "n/a (no valid observations)".to_string()
        }
    };
    let initial_rmse = rmse(result.initial_cost);
    let final_rmse = rmse(result.final_cost);

    info!("");
    info!("Metrics:");
    info!("  Initial cost: {:.6e}", result.initial_cost);
    info!("  Final cost: {:.6e}", result.final_cost);
    info!("  Initial RMSE: {}", initial_rmse);
    info!("  Final RMSE: {}", final_rmse);
    if result.initial_cost > 0.0 {
        info!(
            "  Improvement: {:.2}%",
            (result.initial_cost - result.final_cost) / result.initial_cost * 100.0
        );
    } else {
        info!("  Improvement: n/a (initial cost is zero)");
    }

    if verbose {
        info!("");
        if result.iterations > 0 {
            info!(
                "  Per-iteration: {:.2}s",
                elapsed.as_secs_f64() / result.iterations as f64
            );
        }
    }

    Ok(())
}

/// Helper function to add factors with a specific optimization configuration
/// The variable keys of the cameras, points and intrinsics, by BAL index.
struct BalKeys<'a> {
    poses: &'a [VarKey],
    points: &'a [VarKey],
    intrinsics: &'a [VarKey],
}

fn add_factors<OP>(
    problem: &mut Problem,
    dataset: &BalDataset,
    valid_obs: &[&apex_solver::apex_io::BalObservation],
    keys: &BalKeys<'_>,
    include_intrinsics: bool,
) -> Result<(), Box<dyn Error>>
where
    OP: apex_solver::factors::visual::projection::OptimizationConfig + 'static,
{
    for obs in valid_obs {
        let cam = &dataset.cameras[obs.camera_index];
        // Focal length is already normalized by BAL loader
        let camera = BALPinholeCameraStrict::new(
            PinholeParams {
                fx: cam.focal_length,
                fy: cam.focal_length,
                cx: 0.0,
                cy: 0.0,
            },
            DistortionModel::Radial {
                k1: cam.k1,
                k2: cam.k2,
            },
        )?;

        // Single observation per factor
        let observations = Matrix2xX::from_columns(&[Vector2::new(obs.x, obs.y)]);
        let factor: ProjectionFactor<BALPinholeCameraStrict, OP> =
            ProjectionFactor::new(observations, camera);

        let pose_key = keys.poses[obs.camera_index];
        let pt_key = keys.points[obs.point_index];
        let intr_key = keys.intrinsics[obs.camera_index];

        let loss = Box::new(HuberLoss::new(1.0)?);

        if include_intrinsics {
            problem.add_residual_block(
                &[pose_key, pt_key, intr_key],
                Box::new(factor),
                Some(loss),
            )?;
        } else {
            problem.add_residual_block(&[pose_key, pt_key], Box::new(factor), Some(loss))?;
        }
    }
    Ok(())
}

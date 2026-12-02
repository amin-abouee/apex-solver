//! # Apex Solver
//!
//! A comprehensive Rust library for nonlinear least squares optimization, specifically designed
//! for computer vision applications such as bundle adjustment, graph-based pose optimization, and SLAM.
//!
//! ## Features
//!
//! - **Multiple Optimization Algorithms**: Gauss-Newton, Levenberg-Marquardt, and Dog Leg solvers
//! - **Flexible Linear Algebra Backend**: Support for both Sparse Cholesky and Sparse QR decomposition
//! - **Configurable Solver System**: Easy-to-use configuration system for algorithm and backend selection
//! - **High Performance**: Built on the faer linear algebra library for optimal performance
//! - **Companion Crates**: Built on the workspace `apex-manifolds` crate alongside separate
//!   external crates `apex-sensor-models` (camera/IMU/LiDAR models) and `apex-io` (file I/O),
//!   both re-exported here; continuous-time B-splines live in `apex-cv`.
//! - **Comprehensive Testing**: Extensive test suite ensuring correctness and reliability
//!
//!
//! ## Solver Types
//!
//! - **Gauss-Newton**: Fast convergence for well-conditioned problems
//! - **Levenberg-Marquardt**: Robust algorithm with adaptive damping
//! - **Dog Leg**: Trust region method combining Gauss-Newton and steepest descent
//!
//! ## Linear Algebra Backends
//!
//! - **Sparse Cholesky**: Efficient for positive definite systems
//! - **Sparse QR**: More robust for rank-deficient or ill-conditioned systems

// Re-export workspace and companion crates
pub use apex_io;
pub use apex_manifolds;
pub use apex_sensor_models;

// Re-export commonly used types from companion crates
pub use apex_sensor_models::camera::{
    CameraModel, CameraModelError, DoubleSphereCamera, EucmCamera, FovCamera, KannalaBrandtCamera,
    PinholeCamera, RadTanCamera, UcmCamera,
};

// Re-export optimization configuration types from factors module
pub use apex_io::{BalLoader, G2oLoader, Graph, ToroLoader};
pub use apex_manifolds::{
    Interpolatable, LieGroup, ManifoldType, Tangent, rn::Rn, se2::SE2, se3::SE3, so2::SO2, so3::SO3,
};
pub use factors::{
    BundleAdjustment, LandmarksAndIntrinsics, OnlyIntrinsics, OnlyLandmarks, OnlyPose,
    OptimizeParams, PoseAndIntrinsics, SelfCalibration,
};

// Local modules
pub mod core;
pub mod error;
pub mod factors;
pub mod linalg;
pub mod linearizer;
pub mod logger;
pub mod observers;
pub mod optimizer;
pub mod prelude;

// Re-export core types
pub use core::variable::Variable;
pub use error::{ApexSolverError, ApexSolverResult, ErrorChainExt, ErrorLogging};

// Re-export factor types
pub use core::marginalization::{
    AppliedMarginal, Marginal, MarginalizationError, MarginalizationResult, Marginalizer,
    SqrtInformation,
};
pub use core::noise::{InformationRepair, NoiseModel, RepairStrategy, RepairSummary};
pub use factors::Factor;
pub use factors::pose::{BetweenFactor, EuclideanPriorFactor, PriorFactor};
pub use factors::visual::{BearingReprojectionFactor, ProjectionFactor, SampsonEssentialFactor};
pub use linearizer::JacobianEvaluation;

// Re-export linear algebra types
pub use linalg::{
    Damping, DenseCholeskySolver, DenseMode, DenseQRSolver, ExplicitDenseSchur,
    ExplicitSparseSchur, ImplicitSparseSchur, JacobianMode, LinearSolver, LinearSolverType,
    LinearizationMode, SparseCholeskySolver, SparseMode, SparseQRSolver,
};

// Re-export logger
pub use logger::{init_logger, init_logger_with_directives, init_logger_with_level};

// Re-export optimizer types
pub use optimizer::{
    DogLeg, GaussNewton, LevenbergMarquardt, OptObserver, OptObserverVec, Optimizer, OptimizerType,
    levenberg_marquardt::{DampingUpdate, LevenbergMarquardtConfig},
};

#[cfg(feature = "visualization")]
pub use observers::{RerunObserver, VisualizationConfig};

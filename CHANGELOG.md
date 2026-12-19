# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **Robust-loss costs no longer round to zero near an exact fit (GH-87).** Cancellation in
  `ln(1 + x)`, `1 - exp(-x)`, `1 - cos(θ)`, and `(1 + x)^p - 1` rounded `ρ(s)` to 0 for small
  squared residuals (below about 1e-16), making Levenberg-Marquardt stop with `StalledNoProgress`
  (13 iterations, error 3e-9) instead of converging. `CauchyLoss`, `TDistributionLoss`, and
  `BarronGeneralLoss` (α → 0) now use `ln_1p`; general `BarronGeneralLoss` uses
  `exp_m1(α/2 · ln_1p(u))`; `WelschLoss` uses `exp_m1`; `TukeyBiweightLoss` uses the factored
  polynomial `(s/6)(1 + (1 − u) + (1 − u)²)`; `AndrewsWaveLoss` uses the half-angle identity
  `2 sin²(θ/2)` and a scale-normalized small-`s` threshold (`1e-6 · c²`); `RamsayEaLoss` sums its
  small-`u` series below `u = 0.1`; `FairLoss` sums its small-`u` series below `u = 0.01` and
  drops the 2× discontinuity at `s < f64::EPSILON` (returning `[0.0, 0.5, 0.0]` at `s <= 0.0`);
  and `L1Loss` / `LpNormLoss` use cancellation-free small-`s` forms (rationalized difference and
  `ε^(p/2) · exp_m1(p/2 · ln_1p(s/ε))`).

## [1.7.0] - 2026-12-04

Released with `apex-manifolds 0.6.0`. Companion crates
[apex-io](https://github.com/amin-abouee/apex-io) (`0.7.0`) and
[apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models) (`0.7.0`) now live in their
own repositories and are consumed as external crates (re-exported at the root of `apex-solver`),
and continuous-time B-spline math and spline factors moved to `apex-cv` so `apex-manifolds` and
`apex-solver` remain independent of `apex-cv`.

### Breaking
- `apex_solver::apex_camera_models` is now `apex_solver::apex_sensor_models` (the camera types are
  still re-exported at the root as before).
- Removed `factors::common::math::{sinc, symm_sqrt_inverse}`; they are now in
  `apex_sensor_models::imu::math`.
- `factors::lidar::PointMoments` is now `apex_sensor_models::lidar::Moments` (also
  `factors::lidar::Moments`); its `transformed(a, b)` is `transformed_affine(a, b)`, and
  `fit_plane_pca` comes from the same crate.
- Continuous-time B-splines and spline factors (`spline` math + `GyroFactor`, `AccelFactor`,
  `GravityNormFactor`, `GyroIntrinsicsFactor`, `AccelIntrinsicsFactor`, `IntrinsicsPriorFactor`,
  `SplineReprojectionFactor`, `RollingShutterReprojectionFactor`, `PointToPlaneSplineFactor`)
  moved out of `apex-manifolds` and `apex-solver` into `apex-cv`.
- The SE(2) optical-flow patch factor (`Se2PatchFactor`, `patch_sampling`) is not shipped by the
  solver; it stays in `apex-cv`.
- `BearingReprojectionFactor` (moved from `apex-cv`) now takes the camera-in-world pose `T_wc`, the
  repository's pose convention, instead of `apex-cv`'s camera-from-world pose; its constructor
  rejects non-finite points and bearings that are not finite unit vectors.
- Geometric, visual, navigation, motion, and calibration factors are now generic over capability
  traits (`ActsOnPoints3`, `RigidPose`, `HasRotation`, `HasTranslation3`, `HasVelocity`,
  `ConstDoF`, `Position3`, `Velocity3`) with defaults (`SE3`, `SE23`, `Rn`). Rust does not apply a
  default type parameter when it infers a bare constructor call, so some 1.6 calls now fail with
  "type annotations needed" (E0282):
  - `PoseRotationPrior`, `PoseTranslationPrior`, `EssentialMatrixFactor`,
    `EssentialMatrixConstraint`, `GpsAsyncFactor`, `GpsVelocityFactor`, `PseudorangeFactor` and
    `DopplerFactor` had no type parameter before: write the group, e.g.
    `PoseTranslationPrior::<SE3>::new(t)` or `PseudorangeFactor::<Rn>::new(..)`;
  - `InverseDepthFactor`, `SmartProjectionFactor`, `ExtrinsicProjectionFactor` and
    `TimeOffsetProjectionFactor` gained a group parameter after the camera: name the camera
    (`InverseDepthFactor::<PinholeCamera>::new(..)`, which takes the default group) or annotate the
    type of the binding.
- `PoseRotationPrior::new` and its `measured_rotation` field take an `SO3` instead of an `SE3`;
  pass `pose.rotation_so3()` or use `PoseRotationPrior::from_pose(&pose)`.
- `PlanarMotionFactor`, `PosePoseRangeFactor` and `PosePointRangeFactor` require `HasTranslation3`,
  and `AttitudeFactor` requires `HasRotation`, instead of `ActsOnPoints3`; `BarometricFactor`
  requires `HasTranslation3`. `SO3` is no longer accepted where a translation is required.
- `GicpFactor` no longer exposes the `target_covariance`, `body_covariance` and `combined` fields.
- `factors::lidar::PrecomputedPlane::new` and `lidar_plane_factor_isotropic` return a
  `FactorResult` and reject a non-finite point or a degenerate normal.
- Removed `optimizer::notify_observers`; use `notify_observers_generic`.
- `linearizer::AssemblyBackend` has a new required method, `hessian_as_sparse`; implementers
  outside the crate must add it.
- Removed the public modules `factors::imu::preintegration` and `factors::imu::types`; import their
  types from `factors::imu` (re-exported from `apex-sensor-models`).
- `imu::se23` and `imu::sgal3` `ImuFactor` / `CombinedImuFactor`, `GravityFrameImuFactor`,
  `ScaleGravityImuFactor`, `InverseRangeProjectionFactor` and `StereoInverseRangeFactor` now report
  `whitens_internally()`. Registering one with a non-null `NoiseModel` fails with
  `CoreError::DoubleWhitening`; in 1.6 it silently whitened twice.
- IMU residuals and costs differ from 1.6 whenever the preintegrated rotation is not the identity:
  the kinematic rows are expressed in the `t0` frame the preintegrated covariance uses, the
  first-order bias correction is rotated by `delta_q`, and the combined factors' bias rows are
  `b_j - b_i` (previously `b_i - b_j`).
- `InverseRangeProjectionFactor`, `StereoInverseRangeFactor` and `InverseDepthBearingFactor` no
  longer give a non-positive inverse range a flat penalty: they project the homogeneous point
  `rho * P`, smooth through `rho = 0`, and penalise only a non-finite `rho`. Add
  `InverseRangeBarrierFactor` to keep `rho` non-negative. `HomogeneousPointFactor` returns a penalty
  instead of non-finite values at `w = 0`.
- Variable validation strictly checks expected manifold names (including `Rn`) rather than parameter
  vector length alone.

### Added
- `factors::imu::{GyroSeries, GyroDelta, GyroError, GyroOptions}`, `HandEyeClosureFactor`,
  `InverseRangeBarrierFactor`, `imu::se23::CalibratedCombinedImuFactor`, the per-factor-type cost
  and gradient reports (`FactorTypeCost`, `GroupedFactorCost`, `FactorTypeGradient`) and the
  finite-difference `JacobianCheck`.
- **Capability-generic factors** across `SO3`, `SE3`, `SE23`, `Sim3`, and `SGal3`:
  `RotationClosureFactor<G: HasRotation>`, `NonholonomicExtrinsicFactor<G: HasRotation>`,
  `AttitudeFactor<G: HasRotation>`, `BarometricFactor<G: HasTranslation3>`,
  `PlanarMotionFactor<G: HasRotation + HasTranslation3>`,
  `PosePoseRangeFactor<G: HasTranslation3>`, `PosePointRangeFactor<G: HasTranslation3>`,
  `EssentialMatrixFactor<G: HasRotation + HasTranslation3>`,
  `EssentialMatrixConstraint<G: HasRotation + HasTranslation3>`,
  `SampsonEssentialFactor<G: HasRotation + HasTranslation3>`, `BearingReprojectionFactor<G>`,
  `GpsFactor<G, F>`, `GpsAsyncFactor<G, F>`, `GpsVelocityFactor<V>`, `PseudorangeFactor<P>`,
  `DopplerFactor<P, V>`, `LidarExtrinsicFactor<G>`, `PlaneExtrinsicFactor<G>`,
  `LineExtrinsicFactor<G>`, `RigProjectionFactor<CAM, G>`, and `ReferenceProjectionFactor<CAM, G>`.
- `factors::navigation::DopplerStateFactor<G: Position3 + Velocity3 = SE23>` sharing `evaluate_doppler_core`.
- `factors::navigation::{Position3, Velocity3}` capability traits covering `Rn(3)` and 3-D Lie groups.
- `apex-manifolds 0.6.0`: `HasRotation` and `HasTranslation3` capability traits, plus `SE2`, `SO2`,
  `Rn`, and `SGal3` fixes.
- Central finite-difference Jacobian conformance coverage across admitted groups (`SO3`, `SE3`,
  `SE23`, `Sim3`, `SGal3`) in `factors::common::conformance` and integration coverage in
  `tests/factor_coverage.rs`.

### Changed
- Zero-allocation normal-block transform handling via `Cow<'a, DMatrix<f64>>` in `NormalBlocks`
  (removing `ProjectedFactor::accumulate_normal` projection clones), stack-allocated `SmallVec`
  whitening buffers in `NoiseModel::Dense`, and direct zero-alloc closed-form evaluation in
  `AttitudeFactor`, `BarometricFactor`, `PlanarMotionFactor`, `PosePoseRangeFactor`, and
  `PosePointRangeFactor`.
- Deduplicated IMU preintegration and marginalization paths (`CalibratedCombinedImuFactor`,
  `MarginalPriorFactor` / `MarginalPriorFactorT`) and shared optimizer dispatch in `optimizer/mod.rs`.
- `#[must_use]` on factor constructors and builders.

### Fixed
- `BearingRangeFactor::linearize`: zero-distance degenerate branch clears all `4 × (G::DOF + 3)`
  Jacobian entries without slicing panic.
- `GaussNewton` and `DogLeg`: invoke `observers.notify_complete` upon convergence and pass Hessian /
  gradient data to attached observers.
- `SparseCholeskySolver` and `SparseQRSolver`: key cached symbolic factorizations by
  `PatternFingerprint` and rebuild when sparsity changes.
- `DenseCholeskySolver`: stage candidate matrices so a failed solve preserves previously published
  `hessian` and `gradient`.
- `Damping::new`: reject non-finite or non-positive `max_diagonal`.
- `Marginalizer::apply`: validate residual blocks atomically before mutating `Problem`, deduplicate
  keys, build the Markov blanket via `HashSet`, and reuse Cholesky solves in `SqrtInformation::Cholesky`.
- `logger`: make `init_with_filter` idempotent via `try_init()` and parse Windows path separators.

### Documentation
- Comprehensive `1.7.0` cookbook overhaul covering updated factor signatures, solver contracts,
  linear algebra backends, marginalization (`PriorFactor` / `Marginalizer`), observers, logging,
  benchmarks, and companion crate references (`apex-manifolds 0.6.0`, `apex-sensor-models 0.7.0`,
  `apex-io 0.7.0`).

## [1.6.0] - 2026-11-04

Workspace crates released together: apex-manifolds 0.5.0, apex-camera-models 0.5.0 and
apex-io 0.5.0 (each has its own changelog).

- MSRV is now 1.95 (was 1.93).
- **The examples are a learning path.** Twelve examples in four parts
  (`examples/README.md`): fundamentals (`curve_fitting`, `pose_graph_2d`,
  `robust_losses`, `uncertainty`), solver choices (`optimizers`,
  `linear_solvers`), bundle adjustment (`ba_synthetic`,
  `ba_parameterizations`, `bal_dataset`) and incremental estimation
  (`incremental_pose_graph`, `fixed_lag_smoother`, `sliding_window_ba`). They
  replace `compare_optimizers`, `compare_solvers`, `covariance_estimation`,
  `load_graph_file` and `loss_function_comparison`, and `doc/examples.md`,
  whose snippets predated the 1.5 factor API. The two Rerun examples moved to
  `examples/visualization/`.

### Added

- **Sliding-window and fixed-lag estimation.** The building blocks for a window
  that keeps a bounded number of states and summarizes what it drops:
  - `Marginalizer` (`compute` / `apply`) eliminates variables exactly into a
    Gaussian prior over their Markov blanket, `MarginalPriorFactor` and the
    typed `MarginalPriorFactorT` (one group) carry it, and the `Marginal` /
    `AppliedMarginal` reports say what was absorbed and the rank kept.
  - **First-estimate Jacobians**: `Problem::set_jacobian_evaluation`
    (`JacobianEvaluation::FirstEstimate`) with
    `freeze_linearization_point` / `set_linearization_point` /
    `clear_linearization_point`, so a prior and the factors around it agree on
    where they were linearized; the points survive a value write-back.
  - `Problem` can now remove variables (`try_remove_variable`) and residual
    blocks (`remove_residual_block`, `remove_residual_blocks`), compacts its
    rows, and reads and writes values (`variable_params`,
    `set_variable_params`, `update_values_from` for writing a solve back).
  - `AggregateFactor` compresses many factors into their exact normal
    equations (parts summed in parallel, reproducible), and the wrappers
    `HeldBlocks` (fix some blocks to given values), `RightOffset` (evaluate a
    block at `X·Δ`) and `ProjectedFactor` (drop degenerate directions) compose
    with any factor.
  - Three runnable examples, `incremental_pose_graph`, `fixed_lag_smoother`
    and `sliding_window_ba`, and the `window_kernels` benchmark (IMU
    preintegration, LiDAR factors, the window solve, marginalization). There is
    no single "smoother" type: the examples show how the pieces fit.
- **LiDAR factors**: `LidarMapPlaneFactor` (scan-to-map point-to-plane, the
  FAST-LIO2 residual), `LidarMapPlanesFactor` (a whole sweep on one pose),
  `LidarPlaneBundleFactor` and `LidarPlaneMomentFactor` (one plane over several
  frames, BALM's eigenvalue cost and Voxel-SLAM's window cost), and the OKVIS2-X
  submap occupancy-field factors `LidarSubmapFieldFactor` and
  `SubmapAlignmentFactor`.
- **Visual factors**: photometric factors (`PhotometricInverseRangeFactor` with
  `AffinePriorFactor`, `PhotometricTwoViewFactor`, `PhotometricPatchFactor`),
  inverse-range reprojection (`InverseDepthBearingFactor`,
  `InverseDepthPlaneFactor`, `InverseRangeProjectionFactor`,
  `StereoInverseRangeFactor`); `ProjectionFactor` is generic over the pose group.
- **IMU**: `GravityFrameImuFactor` (gravity direction estimated, for maps that
  start tilted) and `ScaleGravityImuFactor` (visual-frame scale and gravity as
  variables, DM-VIO).
- **Pose graphs**: `Relative4DofFactor`, relative position and yaw on `Rn(4)`
  nodes.
- A finite-difference conformance harness for factors, and capability traits in
  `apex-manifolds` (`ActsOnPoints3`, `RigidPose`, `HasVelocity`, `ConstDoF`) so
  factors are generic over the pose group instead of locked to `SE3`/`SE23`.
- Workspace crates: the Project Aria `Fisheye62` / `Fisheye624` camera models
  and `convert_camera` (apex-camera-models), the VRS reader/writer, the
  format-agnostic `BagReader` / `BagWriter`, the ROS1 ↔ CDR transcoder,
  LaMAria readers and `bag_merge` (apex-io), and checked constructors with
  hierarchical `ManifoldError` (apex-manifolds). See each crate's changelog.

### Changed (performance)

- `JᵀJ` is formed with a column kernel that skips zero factors; the sparsity
  pattern is hashed in parallel and `H` is fingerprinted once per structure; the
  Schur pattern is built once per structure and its update skips all-zero
  coupling rows.
- The dense Cholesky solver keeps its normal equations, factor and scratch
  between solves instead of allocating them every step; wrappers and the LiDAR
  chain no longer allocate per call.
- `Marginal::to_factor` copies only the parts the prior keeps, and the
  aggregate factor reuses its buffers, sums in parallel and skips `JᵀJ` on
  cost-only calls.

### Breaking Changes

- **Released as 1.6.0, not 2.0.0.** The removals below are breaking; the
  version is set by hand so release-plz's semver check does not turn the
  release into a major one.
- `StereoFactor` is generic over the pose group, like `ProjectionFactor`:
  `StereoFactor::<SE3>::new(..)`. The default parameter keeps the type name valid
  in a signature, but a constructor call needs the group named. Its Jacobian is
  checked against finite differences for `SE3`, `SE23`, `Sim3` and `SO3`.
- The back-compatibility module aliases are removed: `apex_solver::manifold`
  and `apex_solver::camera_models` (use `apex_solver::apex_manifolds` /
  `apex_solver::apex_camera_models`, or the crates directly) and
  `apex_solver::factors::camera` (use `apex_camera_models`).
- The remaining deprecated API is removed: `Problem::mark_as_schur_landmark`
  (use `mark_for_elimination`), and the no-op
  `LevenbergMarquardtConfig::with_trust_region` (use `with_step_quality`) and
  `with_min_trust_region_radius` (use `with_damping_bounds`).

- Errors are hierarchical and structured: `CoreError`, `FactorError`,
  `LinearizerError`, `LinAlgError`, `CovarianceError`, `OptimizerError`,
  `MarginalizationError` and `ObserverError` carry named fields instead of
  strings, are `#[non_exhaustive]`, and keep wrapped errors as `source()`
  behind a short context message. `ApexSolverError` also wraps
  `MarginalizationError`, `CovarianceError` and `PreintegrationError`.
- `Optimizer::optimize` (and `OptimizeResult`) return `OptimizerError`
  instead of `ApexSolverError`; `?` still converts at the API boundary.
- `Problem::add_residual_block`, `add_residual_block_with_noise`,
  `fix_variable` and `set_variable_bounds` return `CoreResult` instead of
  panicking; the `try_` variants are removed. `Problem::try_add_variable`
  validates parameters through the manifold's checked constructor.
- `Factor::validate_variables` returns `FactorResult<()>`, and factor
  constructors return `FactorResult`.
- `ErrorLogging` and `ErrorChainExt` live in each crate's own `error.rs` and are
  re-exported from `apex_solver::error`; `ApexSolverError::chain` is the
  `ErrorChainExt` method.
- Removed the never-produced `OptimizerError` variants and
  `OptimizationStatus::Failed`, and the deprecated `linalg::utils`,
  `create_jacobi_scaling`, `process_jacobian`, `create_linear_solver`,
  `enable_visualization` / `with_visualization` and
  `DogLegConfig::min_step_quality`.

### Fixed

- **IMU and SGal(3) correctness.** The SGal(3) group law (`compose`, `adjoint`,
  `exp`) had the time-velocity coupling backwards, and the IMU factor's use of it
  is corrected with it; the preintegration double-integral coefficient, the
  accelerometer scale and IMU extrinsic, and the preintegrated covariance (pinned
  to its closed form in all three blocks) are fixed.
- Levenberg-Marquardt treats a numerically failed linear solve as a rejected
  trial: it raises its damping and retries until the iteration budget or the
  damping bound is hit. A non-finite Jacobian entry or step is an error for
  every optimizer and linear solver, never an `Ok` result.
- Linear-solve and Schur-setup errors are logged once where they occur, not
  again by the optimizers; the observers no longer re-log their errors.
- A numerical factorization failure (non-positive pivot, singular `H_ee`
  block) is no longer logged where it is built: Dog Leg's μ retries that
  recover log nothing, and the optimizer that gives up logs it once with
  its chain (`ErrorLogging::log_chain`). Dog Leg stops at once on a
  non-numerical linear-solve error instead of retrying it ten times.
- The g2o writer emits `EDGE_SE2` information in g2o's order
  (`I11 I12 I13 I22 I23 I33`, what the reader and g2o itself expect) instead
  of TORO's (`I11 I12 I22 I33 I13 I23`); a written SE2 graph read back had a
  permuted, usually indefinite, information matrix. Reading was not affected.
- A NaN or infinite residual at a linearization point is reported as
  `LinearizerError::NonFiniteResidual` instead of poisoning the system.
- Jacobi scaling no longer falls back to the unscaled Jacobian (paired with
  a scaled step) when the pattern copy fails.
- Parameter steps are checked against the variables before any is moved;
  `ProjectionFactor` no longer asserts inside `linearize`.
- Singular preconditioner blocks replaced by the identity are warned about
  at a rate limit.

### Documentation

- **Cookbook for 1.6.** A chapter on [the examples](doc/cookbook/src/tools/examples.md) mapping each of the twelve
  examples to the chapter that explains it; the `StereoFactor` and `InverseDepthPlaneFactor` entries describe what the
  factors do (a pose and a landmark, generic over the pose group). The migration chapter lists every 1.6 removal.
- New in the repository: `plan/quality/` (the quality audit, with `STATUS.md` saying which findings are fixed, open or
  not re-checked). It is kept out of the published crate.

## [1.5.0] - 2026-09-29

### Breaking Changes

- **`PriorFactor` is now a tangent-space anchor** and generic over the manifold; the old
  ambient parameter-space factor is renamed **`EuclideanPriorFactor`** (`Rn` only).
  Struct-literal construction becomes `PriorFactor::new(prior)` /
  `EuclideanPriorFactor::new(data)`.
- **`apex-io` `rosbag` is now an opt-in feature** (was built unconditionally), and `download`
  / `clap` moved behind the default-on `download` / `cli` features. The `apex-solver`
  bins/examples likewise moved behind the default-on `cli` feature:
  ```toml
  apex-io = { version = "0.4", features = ["rosbag"] }
  apex-solver = { version = "1.5", features = ["rosbag"] }
  ```
- **`LinearSolver::solve_augmented_equation` takes `&Damping` instead of `lambda: f64`**
  (`Damping::identity(lambda)` reproduces the old uniform `λI`).
- **Schur solvers renamed and consolidated** around Ceres-style explicit/implicit naming,
  with no deprecated aliases: `SparseSchurComplementSolver` → `ExplicitSparseSchur`,
  `IterativeSchurSolver` → `ImplicitSparseSchur`, new `ExplicitDenseSchur`;
  `SchurVariant` → `ExplicitSchurVariant`;
  `LinearSolverType::SparseSchurComplement` → `ExplicitSparseSchur`.
- **`LevenbergMarquardtConfig::for_bundle_adjustment` now selects `ImplicitSparseSchur`**
  (2.2× faster across the BAL datasets); pass
  `.with_linear_solver_type(LinearSolverType::ExplicitSparseSchur)` for the exact reduced
  solve.

Migration steps: [Migrating from 1.4](doc/cookbook/src/migration.md).

### Changed

- **Levenberg-Marquardt damps with `λ·D`** (Ceres-style) from `λ = 1e-4`, and both LM and
  Dog Leg gate step acceptance on `min_relative_decrease`. Iterates change on every problem;
  measurements: `analysis/ceres-params-validation.md`.
- **Eleven previously-inert configuration fields now drive behaviour** (diagonal bounds,
  relative-decrease thresholds, condition-number checks, Marquardt damping policy) or are
  deprecated.
- **Ω-weighted objectives end-to-end** — `pose_graph_g2o` and the odometry benchmark weight
  edges with the parsed information matrices by default (`--no-noise` restores the
  unweighted solve).

### Added

- **Factor library expansion** — IMU (SE₂(3) / SGal(3)), visual, LiDAR, GNSS/navigation,
  range & bearing, motion-model and marginalization factors. Full list with variables,
  residual dimensions and weighting rules: [`doc/factors.md`](doc/factors.md);
  derivations: the [Factor Reference](doc/cookbook/src/factors/index.md).
- **Noise model layer** — `NoiseModel` (Null / Diagonal / Dense, sqrt-information domain)
  registered via `add_residual_block_with_noise`, whitening upstream of the robust corrector.
- **New Schur solvers** — matrix-free `ImplicitSparseSchur` in `JᵀJ` as well as `S`
  (5.9–13.4× faster), `ExplicitDenseSchur`, a PCG forcing sequence (Ceres `η`), and shared
  preconditioner handling across all Schur paths.
- **Multi-sensor integration suite** (`tests/factor_integration.rs`) and
  `apex-io` trajectory I/O (TUM / ASL ground truth).

### Fixed

- **Analytic-Jacobian and convention fixes across the manifolds** — SGal(3) group
  exponential and adjoint, Sim(3) action/adjoint/Jacobians, SE(3)/SE₂(3) right Jacobians,
  `SO3::log` small-angle sign. Details: [apex-manifolds](crates/apex-manifolds/CHANGELOG.md)
  and [apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models/blob/main/CHANGELOG.md) changelogs.
- **Optimizer fixes** — solver state (`λ`, `ν`, trust-region radius, `μ`) re-seeded per
  solve; `IterativeSchurSolver::get_gradient` sign convention; `compute_step_quality`
  rejecting cost-increasing steps; `ExplicitSparseSchur` honouring its preconditioner.
- **Factor corrections** — `BearingRangeFactor` now constrains the range (4D residual),
  `BarometricFactor` takes an SE3 pose, `AttitudeFactor` uses the correct hemisphere,
  `EuclideanPriorFactor` re-exported at `apex_solver::factors`.

### Known Limitations

- **`fix_variable` under-corrects free variables** that share factors with the fixed one;
  anchor with tight `EuclideanPriorFactor` / `PriorFactor` priors instead.
- The SGal(3) IMU factors' analytical Jacobians are pending FD validation (tests
  `#[ignore]`d); the residual formulation itself is exact.

### Notes

- Sub-crate versions bumped to `0.4.0` (`apex-manifolds`, `apex-io`, `apex-camera-models`).
## [1.4.0] - 2026-07-30

### Breaking Changes

This release changes the public API. Code written against `1.3.0` will not compile without
the edits below. (The version number is `1.4.0` rather than `2.0.0` by project decision.)

- **`Problem` uses handles instead of string names.** `add_variable` now returns a `VarKey`,
  and `add_residual_block` takes `&[VarKey]` and returns a `FactorKey` — previously `&[&str]`
  and `usize`. Keep the returned key and pass it where you used to pass a name:
  ```rust
  // 1.3.0
  problem.add_variable("pose_0", ManifoldType::SE3, params);
  problem.add_residual_block(&["pose_0", "pose_1"], factor, loss);

  // 1.4.0
  let k0 = problem.add_variable(ManifoldType::SE3, params);
  let k1 = problem.add_variable(ManifoldType::SE3, params_1);
  problem.add_residual_block(&[k0, k1], factor, loss);
  ```
- **`Factor::get_dimension` renamed to `Factor::residual_dim`.** Custom factor implementations
  must rename the method; there is no default implementation.
- **`OptimizationStatus` gained the `StalledNoProgress` variant.** Exhaustive `match`
  expressions over this enum need a new arm. Treat it as a *successful* termination — it means
  the solver reached a point where the cost can no longer improve (verified to return the same
  final cost as running to the iteration limit).

### Changed
- **Slot-map `Problem` data structure (faster).** `Problem` now stores variables and
  residual blocks in `slotmap::SlotMap`s keyed by stable, generational `VarKey` / `FactorKey`
  handles, replacing the previous `HashMap<String, _>` design. Per-variable side data (fixed
  indices, bounds, column offsets) moved to matching `SecondaryMap`s. Benefits:
  - O(1) generational access on the assembly hot path — no string hashing or comparison.
  - No per-key allocation; `VarKey`/`FactorKey` are `Copy` 8-byte handles.
  - Cache-friendly, dense-array iteration during residual/Jacobian assembly.
  - Generational safety: a stale handle returns `None` instead of aliasing a reused slot.
- **Zero-copy nalgebra ↔ faer boundary.** Manifold parameters stay in contiguous `nalgebra`
  storage and are handed to factors as `&[f64]` slices that `faer` views directly
  (`from_column_major_slice`), removing `DVector`↔`Mat` conversions from the inner loop. The
  symbolic sparsity structure is built once and reused every iteration; parallel assembly is
  lock-free over disjoint buffers (rayon).

### Added
- **`LevenbergMarquardt` stall detection.** New config field
  `max_consecutive_rejected_steps` (default `5`, matching Ceres'
  `max_num_consecutive_invalid_steps`) and the matching
  `OptimizationStatus::StalledNoProgress`. LM stops once trial steps are rejected repeatedly
  *and* damping has saturated at `damping_max` — the point past which the step is negligible
  and the cost provably cannot change. Both conditions are required: a run of rejections alone
  is normal LM behaviour (damping rises, the next step succeeds).
- **`init_logger_with_directives(level, directives)`** — installs the tracing subscriber with
  fallback filter directives, so a noisy dependency can be quieted without mutating the process
  environment. `RUST_LOG` still takes precedence when set.

### Fixed
- **SE3 cost was over-reported by the C++ benchmark harness.** `SO3LogMap` in
  `benches/cpp_comparison/common/src/unified_cost.cpp` ignored quaternion double cover: when
  `q.w() < 0` the angle landed near `2π` instead of the equivalent short rotation, and the
  inverse left Jacobian (which divides by `sin θ`) then blew up the translation residual. On
  parking-garage the initial cost read `1.22e8` instead of `8.36e3` (~14,000×); on sphere2500
  `8.26e7` instead of `1.28e5`. All six benchmarked solvers now agree on initial cost for both
  SE2 and SE3, making cross-implementation comparison valid for the first time.

### Performance
- **Wasted LM iterations eliminated on stalled problems**, with bit-identical final cost —
  no tolerance was loosened. Measured on the pose-graph benchmark:
  - `torus3D`: 101 → 23 iterations, 5877 → 1347 ms (4.3× faster)
  - `cubicle`: 101 → 21 iterations, 7466 → 1579 ms (4.7× faster)
  - All other datasets unchanged in both iteration count and cost.

### Documentation
- **Documentation cookbooks** (mdBook, KaTeX) for the three sub-crates, each under
  `crates/<crate>/doc/cookbook`:
  - `apex-manifolds` — every group and operation (exp/log, adjoint, Jacobians, ⊞/⊟) with
    formulas derived from the implementation and a shared Conventions page.
  - `apex-camera-models` — a unified eight-section template per model with validity merged
    into projection/inverse-projection and corrected inverse-projection formulas.
  - `apex-io` — every public functionality (pose-graph formats, ASL, ROS1/ROS2 bags, DDS,
    CLI tools) organized by domain.
- **Performance benchmarks** (`doc/performance.md`) rewritten: 5 independent runs reported as
  mean ± std, with plotly figures for cost and runtime. Metrics changed from "% cost
  improvement" to the literature-standard final objective value plus runtime (SE-Sync,
  Rosen et al. IJRR 2019; Carlone et al. ICRA 2015).

### Notes
- Sub-crate versions bumped to `0.3.0` (`apex-manifolds`, `apex-io`, `apex-camera-models`).

## [1.3.0] - 2026-04-29

### Added
- **Three new Lie group manifolds** in `apex-manifolds` (v0.2.0):
  - `SE_2(3)` — extended pose with velocity for IMU preintegration (9 DOF)
  - `SGal(3)` — special Galilean group for time-coupled inertial navigation (10 DOF)
  - `Sim(3)` — similarity transforms with scale for monocular SLAM (7 DOF)
- **`FThetaCamera`** in `apex-camera-models` (v0.2.0) — NVIDIA DriveWorks f-theta fisheye
  model for 220° FOV surround-view cameras
- **`jacobian_pose`** on `CameraModel` trait — analytic ∂(u,v)/∂ξ for all 10 camera models
- **Comprehensive unit test suite** across all workspace crates:
  - `apex-manifolds`: identity, compose, inverse, round-trip exp/log, numerical Jacobian
    verification for all 8 manifolds
  - `apex-camera-models`: projection/unprojection round-trip, Jacobian verification,
    parameter validation, batch projection consistency for all 10 models
  - `apex-solver`: extended integration tests and factor Jacobian checks

### Changed
- **SO(3) quaternion convention** aligned to w-first (Hamilton) `[qw, qx, qy, qz]` —
  previously inconsistent between construction and serialization paths
- **`TryFrom<&[f64]>`** replaces `From<&[f64]>` for all camera model structs — construction
  is now fallible with structured `CameraModelError`
- Sub-crate versions bumped: `apex-manifolds 0.2.0`, `apex-camera-models 0.2.0`
- Workspace `Cargo.toml` dependencies updated to new sub-crate versions

### Fixed
- **SE(3) Q-matrix** sign error in `right_minus` Jacobian block
- **SO(3) Jacobian inverse** numerical stability near θ = 0 and θ = π
- **Sim(3) Jacobian and V-matrix** computations near degenerate scale values
- **SGal(3) tangent space adjoint** representation

## [1.2.1] - 2026-03-07

### Fixed
- **Visualization for pose_graph_g2o binary** - Fixed `--with-visualizer` flag to work properly with Rerun visualization (requires `visualization` feature). Now displays both initial and optimized pose graphs.
- **Visualization for bundle_adjustment binary** - Fixed and improved visualization:
  - Added documentation and usage examples for `--with-visualizer` flag
  - Changed 3D point colors to white (255,255,255) for better visibility
  - Reduced camera frustum scale
  - Now displays both initial and optimized states
- **Binary instructions in README** - Fixed outdated command examples and added proper usage documentation for visualization features
- **Git LFS setup** - Added clear instructions in README Quick Start section reminding users to pull data files using `git lfs pull` before running examples

## [1.2.0] - 2026-02-22

### Changed
- **Workspace layout flattened** - `apex-solver` crate moved from `crates/apex-solver/`
  to the repository root, following the standard pattern of major Rust projects (tokio,
  serde, axum). Sub-directories `src/`, `bin/`, `benches/`, `examples/`, `tests/` now
  live at the top level.
- Root `Cargo.toml` is now both the workspace manifest and the `apex-solver` crate
  manifest (combined `[workspace]` + `[package]` sections).
- All data file paths in benchmarks and integration tests updated to be relative to the
  workspace root (removed `../../` prefix).

### No API Changes
All public APIs, types, imports, and behavior are identical to v1.1.0.

## [1.1.0] - 2026-02-21

### Added
- **Cargo workspace restructuring** - Codebase split into four focused, independently publishable crates:
  - `apex-manifolds` (v0.1.0) - Lie group manifolds (SE2, SE3, SO2, SO3, Rn) with analytic Jacobians
  - `apex-io` (v0.1.0) - File I/O for pose graphs (G2O, TORO, BAL formats) with SE2/SE3 support
  - `apex-camera-models` (v0.1.0) - Camera projection models (pinhole, fisheye, omnidirectional) for bundle adjustment
  - `apex-solver` (v1.1.0) - Core nonlinear least squares optimizer, now depends on the above crates
- **`apex-manifolds` crate** - Standalone Lie group library usable independently of the optimizer
- **`apex-io` crate** - Standalone pose graph I/O library with G2O, TORO, and BAL format support
- **`apex-camera-models` crate** - Standalone camera model library with 9 projection models and analytic Jacobians

### Changed
- `apex-solver` now uses workspace dependencies for internal crates (dual `path + version` for local dev and publishing)
- Benchmark damping explicitly set to `1e-4` in `odometry_pose_benchmark` to match README baseline (global LM default is `1e-3`, optimized for bundle adjustment)

## [1.0.0] - 2026-01-24

### Added
- **Bundle Adjustment with Camera Intrinsic Optimization** - Full support for simultaneous optimization of camera poses, 3D landmarks, and camera intrinsics
  - **`ProjectionFactor<CameraModel, OptConfig>` generic system** - Type-safe bundle adjustment with compile-time optimization configuration
    - Optimization modes: `SelfCalibration` (pose + landmarks + intrinsics), `BundleAdjustment` (pose + landmarks), `OnlyPose`, `OnlyLandmarks`, `OnlyIntrinsics`, `PoseAndIntrinsics`, `LandmarksAndIntrinsics`
    - Batch projection support for multiple observations per factor
    - Automatic cheirality checking for points behind camera
    - Analytic Jacobians for all camera models (no auto-differentiation overhead)
  - **9 Camera Projection Models** with analytic Jacobians w.r.t. pose, point, and intrinsics:
    - `BALPinholeCameraStrict` - Bundle Adjustment in the Large format (focal, k1, k2)
    - `RadialTangential` - Brown-Conrady distortion model (fx, fy, cx, cy, k1, k2, p1, p2) - OpenCV compatible
    - `Equidistant` - Fisheye lens model (fx, fy, cx, cy, k1, k2, k3, k4)
    - `FOV` - Field-of-view distortion (fx, fy, cx, cy, omega)
    - `UnifiedCamera (UCM)` - Unified camera model for wide FOV (fx, fy, cx, cy, alpha)
    - `ExtendedUnified (EUCM)` - Extended unified model for >180° FOV (fx, fy, cx, cy, alpha, beta)
    - `DoubleSphere` - Double sphere projection for fisheye (fx, fy, cx, cy, xi, alpha)
    - `KannalaBrandt` - Fisheye polynomial model (fx, fy, cx, cy, k1, k2, k3, k4) - GoPro-style cameras
    - `Orthographic` - Orthographic projection (fx, fy, cx, cy)
  - **`CameraModel` trait** with compile-time constant `INTRINSIC_DIM`
    - Associated types: `IntrinsicJacobian`, `PointJacobian` for static-sized matrices
    - Methods: `project()`, `is_valid_point()`, `jacobian_point()`, `jacobian_pose()`, `jacobian_intrinsics()`
    - Batch processing with `project_batch()` for vectorized computation
- **Schur Complement Solvers** - Specialized linear algebra backends for bundle adjustment that exploit problem structure
  - **Explicit Schur Complement** (`ExplicitSchurComplementSolver`) - Direct sparse Cholesky factorization
    - Constructs reduced camera matrix S = B - E·C⁻¹·Eᵀ explicitly in memory
    - Suitable for medium-to-large BA problems (<10,000 cameras)
    - High accuracy with moderate memory usage
    - Supports block reordering and symbolic factorization caching
  - **Implicit Schur Complement** (`IterativeSchurSolver`) - Matrix-free Preconditioned Conjugate Gradients (PCG)
    - Memory-efficient for very large problems (10,000+ cameras)
    - Never constructs S explicitly - computes only matrix-vector products S·x
    - Three preconditioner types: `None`, `BlockDiagonal`, `SchurJacobi` (recommended, matches Ceres behavior)
    - Configurable CG parameters: max_iterations (default: 500), tolerance (default: 1e-9)
    - Linear memory growth with problem size
  - **`StructuredSparseLinearSolver` trait** - Extends `SparseLinearSolver` with variable structure awareness
    - Methods: `initialize_structure()` for BA-specific setup, `solve_normal_equation()`, `solve_augmented_equation()`
    - Enables Schur complement solvers to distinguish camera/landmark blocks
    - Required for exploiting sparsity structure in BA problems
- **BAL (Bundle Adjustment in the Large) File Format Support** (`src/io/bal.rs`)
  - `BalLoader::load()` - Parse BAL format datasets
  - `BalDataset` struct with cameras, points, observations
  - Supports large-scale structure-from-motion datasets (Dubrovnik, Ladybug, Trafalgar, Venice)
  - Git LFS integration for multi-GB dataset storage
- **New Binary: `bundle_adjustment`** - Professional CLI tool for BA optimization
  - Command-line options:
    - `--solver [explicit|implicit]` - Choose Schur complement solver variant
    - `--type [self-calibration|bundle-adjustment|only-pose|only-landmarks|only-intrinsics]` - Optimization configuration
    - `-n NUM_POINTS` - Limit dataset size for testing/profiling
    - `-v/--verbose` - Detailed optimization output
  - Supports all camera models and optimization modes
  - Real-time RMSE reporting and convergence diagnostics
- **New Binary: `pose_graph_g2o`** - Unified pose graph optimization tool
  - Replaces separate `optimize_2d_graph` and `optimize_3d_graph` binaries
  - Single CLI handles both SE2 and SE3 datasets automatically
  - Enhanced command-line interface with dataset selection, optimizer choice, loss functions
  - Support for real-time Rerun visualization with `--with-visualizer` flag
  - Output saving with `--save-output` option
- **Comprehensive Bundle Adjustment Benchmarks** (`benches/bundle_adjustment_benchmark.rs`)
  - Compares apex-solver vs Ceres, GTSAM, g2o on 4 BAL datasets
  - Datasets tested:
    - Dubrovnik: 356 cameras, 226,730 landmarks, 1,255,268 observations
    - Ladybug: 1,723 cameras, 156,502 landmarks, 678,718 observations
    - Trafalgar: 257 cameras, 65,132 landmarks, 225,911 observations
    - Venice: 1,778 cameras, 993,923 landmarks, 5,001,946 observations (largest)
  - Metrics: Initial/final RMSE, wall-clock time, iterations, convergence status
  - Automated CSV export for reproducibility
- **Refactored Odometry Pose Benchmarks** (`benches/odometry_pose_benchmark.rs`)
  - Renamed from `solver_comparison_benchmark` for clarity
  - Cleaner structure with consistent metrics reporting across 2D and 3D datasets
  - Enhanced output formatting with summary statistics
- **C++ Comparison Benchmarks** (`benches/cpp_comparison/`)
  - Reference Ceres, g2o, GTSAM implementations for BA and odometry
  - Enables side-by-side performance validation with identical datasets
  - CMake build system for cross-platform compatibility
- **Test Datasets**
  - BAL datasets via Git LFS: Dubrovnik (356 cams), Ladybug (1,723 cams), Trafalgar (257 cams), Venice (1,778 cams)
  - `city10000.g2o` - Large SE2 pose graph dataset (10,000 poses) for scalability testing

### Changed
- **Binary Consolidation** - Streamlined executable structure for better user experience
  - **Replaced** `optimize_2d_graph` and `optimize_3d_graph` with unified `pose_graph_g2o` binary
  - Single binary automatically detects SE2/SE3 datasets and applies appropriate optimizer
  - Cleaner codebase with reduced duplication
  - **BREAKING**: Users must update scripts to use `pose_graph_g2o` instead of old binary names
- **Linear Algebra Improvements**
  - **Removed** PowerSeries Schur complement solver (inferior performance and accuracy compared to explicit/implicit variants)
  - Enhanced `LevenbergMarquardtConfig::for_bundle_adjustment()` - Preset configuration optimized for BA
    - Pre-configured Schur solver selection, appropriate tolerances, and damping parameters
    - Reduces boilerplate for common BA use cases
  - Improved `SchurBlockStructure` with better variable classification (camera vs landmark blocks)
- **Camera Model System Refactoring**
  - Unified `CameraModel` trait with compile-time intrinsic dimensions
  - Associated types (`IntrinsicJacobian`, `PointJacobian`) for zero-cost abstractions
  - Consistent API across all 9 camera models
  - Batch projection methods for efficient multi-observation processing
- **Code Quality Enhancements**
  - Improved error handling with structured `LinAlgError` types (SchurDecompositionFailed, PCGConvergenceFailed, etc.)
  - Enhanced logging throughout optimization pipeline with tracing instrumentation
  - Removed deprecated bundle adjustment examples (replaced with production-ready `bundle_adjustment` binary)
  - Better separation of concerns in factor graph construction
- **Benchmark Infrastructure**
  - Renamed `solver_comparison_benchmark` → `odometry_pose_benchmark` for semantic clarity
  - Consistent metrics reporting format across all benchmarks (time, iterations, cost, RMSE)
  - Better separation between 2D (SE2) and 3D (SE3) dataset results
  - Enhanced summary statistics with convergence rate tracking

### Performance
- **Bundle Adjustment - Production-Grade Scalability**
  - **100% convergence rate** on all 4 BAL datasets (4/4 successful optimizations)
  - **Superior scalability**: Only solver alongside g2o to complete Venice dataset (5M observations)
    - Ceres and GTSAM timeout after 10 minutes on Venice
    - apex-solver completes in 83 seconds with 0.458 RMSE (vs g2o: 252s with 10.126 RMSE)
  - **Best accuracy on largest dataset**: Achieves 0.458 RMSE on Venice in only 2 iterations
    - 22x better accuracy than g2o (10.126 RMSE in 20 iterations)
  - **Speed advantage over Ceres**:
    - Dubrovnik: 61x faster (47s vs 2,879s), better RMSE (0.533 vs 1.004)
    - Trafalgar: 4.2x faster (10s vs 44s), better RMSE (0.679 vs 1.320)
  - **Competitive with GTSAM**: Similar convergence speed and accuracy on smaller datasets
  - **Memory efficiency**: Implicit Schur solver handles 10,000+ camera problems with linear memory growth
    - Venice (1,778 cameras): ~2GB peak memory vs Ceres/GTSAM >8GB
- **Pose Graph Optimization - Maintained Excellence**
  - Maintained 100% convergence rate on all 8 odometry datasets (4 SE2 + 4 SE3)
  - Consistent performance across problem scales: 434 poses (ring) to 5,000 poses (torus3D)
  - 2-10x faster than Ceres on most datasets while achieving equivalent or better final cost

## [0.1.6] - 2025-11-29

### Added
- **Comprehensive benchmark infrastructure** comparing 6 optimization libraries across 8 standard datasets
  - Rust solvers: apex-solver, factrs, tiny-solver
  - C++ solvers: Ceres Solver, g2o, GTSAM
  - Benchmark results on 4 SE2 datasets (intel, mit, M3500, ring) and 4 SE3 datasets (sphere2500, parking-garage, torus3D, cubicle)
  - Automated benchmark runner with CSV output for reproducibility
  - Performance metrics: execution time, iterations, cost improvement, convergence status
- **Integration test suite** in `tests/integration_tests.rs`
  - End-to-end optimization verification on real G2O datasets
  - Metrics tracked: convergence status, cost improvement, execution time, iteration count
  - Fast tests (ring, intel) and slow tests (sphere2500, parking-garage) with `#[ignore]` annotation

### Changed
- **Improved logging infrastructure**
  - All `println!`/`eprintln!` replaced with `tracing` macros for structured logging
  - Centralized logger configuration in `src/logger.rs` with custom formatter
  - Color-coded log levels and environment variable control (`RUST_LOG`)
  - Consistent logging levels across all modules (info, warn, error, debug, trace)
- **Enhanced code quality**
  - Removed all unwrap() and expect() calls from production code paths
  - Comprehensive error handling with Result types throughout the codebase
  - Cargo.toml lints enforce `unwrap_used = "deny"` and `expect_used = "deny"`
  - Zero panic-inducing calls in hot optimization paths

### Documentation
- Added comprehensive benchmark comparison table to README.md with analysis
  - Convergence reliability comparison across all 6 solvers
  - Performance highlights and cost improvement quality assessment
  - Instructions for reproducing benchmarks
- Moved project status section from README.md to CHANGELOG.md for better organization
- Enhanced Key Features section with v0.1.6 highlights

### Performance
- apex-solver achieves 100% convergence rate (8/8 datasets) - most reliable Rust solver
- Competitive performance: 2-10x faster than Ceres on most datasets
- Excellent cost reduction quality (>99% on well-conditioned problems)

## [0.1.5] - 2025-11-03

### Added
- **Camera Projection Factors** - 5 camera models for calibration and bundle adjustment
  - `DoubleSphereProjectionFactor` - Wide FOV fisheye cameras (6 params: fx, fy, cx, cy, α, ξ)
  - `EucmProjectionFactor` - Extended unified camera model (6 params: fx, fy, cx, cy, α, β)
  - `KannalaBrandtProjectionFactor` - Fisheye polynomial model (8 params: fx, fy, cx, cy, k1-k4)
  - `RadTanProjectionFactor` - Brown-Conrady distortion (9 params: fx, fy, cx, cy, k1, k2, p1, p2, k3)
  - `UcmProjectionFactor` - Unified camera model (5 params: fx, fy, cx, cy, α)
- **Factors Module Restructuring** - Dedicated `src/factors/` module with improved organization
  - Separated pose factors (SE2, SE3, Prior) from camera projection factors
  - Better code organization and discoverability
- **Factor Trait Enhancement** - Updated `Factor` trait with `compute_jacobian` parameter for optional Jacobian computation
- **Analytical Jacobians** - All camera factors use hand-derived analytical gradients (no auto-diff overhead)
- **Batch Processing Support** - Efficient vectorized computation for multiple point correspondences
- **Validity Checking** - Automatic detection of invalid projections in all camera models

### Changed
- **Code Quality Improvements** - Streamlined imports, renamed `Loss` trait to `LossFunction`, reduced Debug bounds

## [0.1.4] - 2025.10.26

### Added
- **15 Robust Loss Functions** - Comprehensive outlier rejection (Huber, Cauchy, Tukey, Welsch, Barron, and more)
- **Enhanced Termination Criteria** - 8-9 comprehensive convergence checks with relative tolerances
- **Prior Factors** - Anchor poses with known values and incorporate GPS/sensor measurements
- **Fixed Variables** - Hard-constrain specific parameter indices during optimization
- **Relative Tolerances** - Parameter and cost tolerances that scale with problem magnitude
- **New OptimizationStatus Variants** - Better diagnostics with `TrustRegionRadiusTooSmall`, `MinCostThresholdReached`, `IllConditionedJacobian`, `InvalidNumericalValues`
- **New Examples** - `loss_function_comparison.rs` and `compare_constraint_scenarios_3d.rs`

### Changed
- **Updated Defaults** - max_iterations: 50, cost_tolerance: 1e-6, gradient_tolerance: 1e-10

## [0.1.3] - 2025.10.20

### Added
- **Persistent symbolic factorization** - 10-15% performance boost via cached symbolic decomposition
- **Covariance for both Cholesky and QR** - Complete uncertainty quantification for all linear solvers
- **G2O file writing** - Export optimized graphs with `G2oWriter::write()`
- **Enhanced error messages** - Structured errors (`OptimizerError`) with numeric context
- **Binary executables** - Professional CLI tools: `optimize_3d_graph` and `optimize_2d_graph`
- **Real-time Rerun visualization** - Live optimization debugging with time series plots, Hessian/gradient heat maps
- **Jacobi preconditioning** - Automatic column scaling for robustness (enabled by default)
- **Improved examples** - `covariance_estimation.rs` and `visualize_optimization.rs`

### Changed
- **Updated dependencies** - Rerun v0.26, improved Glam integration

---

*For detailed usage examples and API documentation, see [README.md](README.md)*

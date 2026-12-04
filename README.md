<div align="left">

  <table>
    <tr>
      <td align="left" width="150">
        <img src="assets/apex_solver.png" alt="Apex Solver Logo" width="130" />
      </td>
      <td align="left" valign="middle">
        <h1>Apex Solver</h1>
        <b>A high-performance Rust library for nonlinear least squares optimization in SLAM &amp; Computer Vision.</b>
      </td>
    </tr>
  </table>

  **Build & CI**

  [![CI Build](https://img.shields.io/github/actions/workflow/status/amin-abouee/apex-solver/ci.yml?branch=main&style=flat-square&logo=github)](https://github.com/amin-abouee/apex-solver/actions/workflows/ci.yml)
  [![Clippy](https://img.shields.io/github/actions/workflow/status/amin-abouee/apex-solver/clippy.yml?branch=main&style=flat-square&logo=github)](https://github.com/amin-abouee/apex-solver/actions/workflows/clippy.yml)
  [![Security Audit](https://img.shields.io/github/actions/workflow/status/amin-abouee/apex-solver/audit.yml?branch=main&style=flat-square&logo=github)](https://github.com/amin-abouee/apex-solver/actions/workflows/audit.yml)
  [![Coverage](https://img.shields.io/codecov/c/github/amin-abouee/apex-solver?style=flat-square&logo=codecov)](https://codecov.io/gh/amin-abouee/apex-solver)
  ![Platform Support](https://img.shields.io/badge/platform-Ubuntu%2022.04%20%7C%2024.04%20%7C%20macOS%20%7C%20Windows-blue?style=flat-square)
  ![Rust Version](https://img.shields.io/badge/Rust-1.95%2B-orange?style=flat-square&logo=rust)

  **Package & Docs**

  [![Crates.io Version](https://img.shields.io/crates/v/apex-solver.svg?style=flat-square&logo=rust)](https://crates.io/crates/apex-solver)
  [![Recent Downloads](https://img.shields.io/crates/dr/apex-solver?label=downloads&style=flat-square)](https://crates.io/crates/apex-solver)
  [![Docs.rs](https://img.shields.io/docsrs/apex-solver?style=flat-square&logo=docsdotrs)](https://docs.rs/apex-solver)
  [![Cookbook](https://img.shields.io/badge/docs-cookbooks-blueviolet?style=flat-square&logo=gitbook&logoColor=white)](https://amin-abouee.github.io/apex-solver/)
  [![Examples](https://img.shields.io/badge/examples-runnable-brightgreen?style=flat-square&logo=rust)](examples/)
  [![Benchmarks](https://img.shields.io/badge/benchmarks-Criterion.rs-blue?style=flat-square&logo=rust)](benches/)

  **Quality & Ecosystem**

  [![unsafe forbidden](https://img.shields.io/badge/unsafe_code-forbidden-success?style=flat-square)](https://github.com/rust-secure-code/safety-dance/)
  [![License](https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square)](LICENSE)
  [![Visualization: Rerun](https://img.shields.io/badge/viz-Rerun%20integrated-purple?style=flat-square)](https://rerun.io)
  [![Powered by: faer](https://img.shields.io/badge/backend-faer%20%7C%20nalgebra-informational?style=flat-square)](https://codeberg.org/sarah-quinones/faer)

  **Community**

  [![GitHub Stars](https://img.shields.io/github/stars/amin-abouee/apex-solver?style=flat-square&logo=github)](https://github.com/amin-abouee/apex-solver/stargazers)
  [![GitHub Forks](https://img.shields.io/github/forks/amin-abouee/apex-solver?style=flat-square&logo=github)](https://github.com/amin-abouee/apex-solver/network/members)
  [![Discussions](https://img.shields.io/badge/GitHub-Discussions-blue?style=flat-square&logo=github)](https://github.com/amin-abouee/apex-solver/discussions)

</div>

A high-performance Rust-based nonlinear least squares optimization library designed for computer vision applications including bundle adjustment, SLAM, and pose graph optimization. Built with focus on zero-cost abstractions, memory safety, and mathematical correctness.

Apex Solver is a comprehensive optimization library that bridges the gap between theoretical robotics and practical implementation. It provides manifold-aware optimization for Lie groups commonly used in computer vision, multiple optimization algorithms with unified interfaces, flexible linear algebra backends supporting both sparse Cholesky and QR decompositions, and industry-standard file format support for seamless integration with existing workflows.

## What's new in 1.7.0

- **Separate companion repositories.** `apex-io` (`0.7.0`) and `apex-sensor-models` (`0.7.0`,
  replacing `apex-camera-models`) now live in their own repositories
  ([amin-abouee/apex-io](https://github.com/amin-abouee/apex-io) and
  [amin-abouee/apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models)) and are
  consumed as external crates (re-exported at `apex_solver::apex_io` and
  `apex_solver::apex_sensor_models`). Continuous-time B-splines and spline factors moved to
  `apex-cv` so `apex-manifolds` (`0.6.0`) and `apex-solver` stay independent of `apex-cv`.
- **Capability-generic, zero-allocation factors.** Visual, epipolar, navigation, motion, ranging,
  LiDAR, and calibration factors accept capability traits (`HasRotation`, `HasTranslation3`,
  `ActsOnPoints3`, `RigidPose`, `HasVelocity`, `Position3`, `Velocity3`) across `SO3`, `SE3`,
  `SE23`, `Sim3`, and `SGal3` (with `SE3`/`SO3`/`Rn` defaults), plus new
  `SampsonEssentialFactor`, `BearingReprojectionFactor`, and `DopplerStateFactor`, zero-copy
  `Cow` transforms in `NormalBlocks`, and stack-allocated whitening buffers in `NoiseModel::Dense`.
- **Core solver & marginalizer fixes.** Completion callbacks for Gauss-Newton and Dog Leg observers,
  sparsity-keyed symbolic caching in sparse Cholesky/QR, staged dense Cholesky matrices on failed
  solves, finite damping validation, atomic `Marginalizer::apply`, `Corrector` near-zero guard, and
  `BearingRangeFactor` zero-distance handling.
- **Cookbook & diagnostics overhaul.** Updated the cookbook chapters for `1.7.0` algorithms and
  factor signatures, and updated `logger::init_with_filter` to be idempotent.

See the [changelog](CHANGELOG.md) for the full 1.7.0 and 1.6.0 notes.

## ⚠️ Upgrading from 1.6 to 1.7 — breaking changes

- Require `apex-manifolds = "0.6"`, `apex-sensor-models = "0.7"` and `apex-io = "0.7"` together
  with `apex-solver = "1.7"`; `apex_solver::apex_camera_models` is now
  `apex_solver::apex_sensor_models`.
- B-splines and spline factors moved to `apex-cv`.
- Factors that gained a group parameter no longer infer it from a bare `new` call (E0282):
  write `PoseTranslationPrior::<SE3>::new(t)`.
- IMU residuals are expressed in the `t0` frame and IMU and inverse-range factors whiten
  internally: register them with `NoiseModel::null()` and re-record golden costs.
- `BearingReprojectionFactor`, if you used the `apex-cv` version, now takes the camera-in-world
  pose `T_wc`.

The [migration chapter](doc/cookbook/src/tools/migration.md) and the
[changelog](CHANGELOG.md) list every item.

## Upgrading from 1.5 to 1.6

`1.6.0` removes the back-compatibility aliases and the remaining deprecated API (versioned
`1.6`, not `2.0`, on purpose — see the [changelog](CHANGELOG.md)). Code on `1.5.x` needs:

- `apex_solver::manifold` → `apex_solver::apex_manifolds`, `apex_solver::camera_models` →
  `apex_solver::apex_sensor_models::camera`, `factors::camera` → `apex_sensor_models::camera`.
- `Problem::mark_as_schur_landmark` → `mark_for_elimination`.
- `LevenbergMarquardtConfig::with_trust_region` → `with_step_quality`;
  `with_min_trust_region_radius` → `with_damping_bounds` (both did nothing).
- apex-io: `ReaderResult` / `ReaderError` → `BagResult` / `BagError`; `IoError` is now the crate
  root over one error per module. apex-manifolds 0.5 and apex-camera-models 0.5 (now
  apex-sensor-models) also change their error types — see their changelogs.

The [migration chapter](doc/cookbook/src/tools/migration.md) lists every item with its
replacement.

## Upgrading from 1.4 to 1.5 — breaking API changes

`1.5.0` changes the public API. Code written against `1.4.0` will not compile until you make
the edits below. Full detail in the [changelog](CHANGELOG.md) and the
[migration guide](doc/cookbook/src/tools/migration.md).

**1. `PriorFactor` is now a tangent-space anchor** (`r = Log(T_prior⁻¹ ∘ X)`), generic over
the manifold. The old ambient parameter-space factor is renamed **`EuclideanPriorFactor`**
and restricted to `Rn` variables; struct-literal construction becomes
`PriorFactor::new(prior)` / `EuclideanPriorFactor::new(data)`.

**2. Feature flags: `apex-io` `rosbag` is opt-in** (was built unconditionally), `download` /
`clap` moved behind the default-on `download` / `cli` features, and the `apex-solver`
bins/examples moved behind `cli`. Bag I/O users add `features = ["rosbag"]`.

**3. `LinearSolver::solve_augmented_equation` takes `&Damping` instead of `lambda: f64`**
(`Damping::identity(lambda)` reproduces the old uniform `λI`).

**4. Schur solvers renamed** to Ceres-style explicit/implicit names, no aliases:
`SparseSchurComplementSolver` → `ExplicitSparseSchur`, `IterativeSchurSolver` →
`ImplicitSparseSchur`, new `ExplicitDenseSchur`, and
`LinearSolverType::SparseSchurComplement` → `ExplicitSparseSchur`.

**5. `LevenbergMarquardtConfig::for_bundle_adjustment` now selects `ImplicitSparseSchur`**
(2.2× faster on BAL); pass `.with_linear_solver_type(LinearSolverType::ExplicitSparseSchur)`
for the exact reduced solve. LM also damps with `λ·D` (Ceres-style) — iterates change on
every problem.

## Key Features (v1.7.0)

- **Factor Library (~60 factors)**: IMU (SE₂(3)/SGal(3)), visual (geometric and photometric),
  LiDAR (scan-to-map, multi-frame planes, submap fields), GNSS/navigation, range & bearing,
  motion models and marginalization — see [Factors](#factors) below.
- **Sliding-Window & Fixed-Lag Estimation**: `Marginalizer` (exact Gaussian priors),
  first-estimate Jacobians, variable/block removal on `Problem`, and `AggregateFactor`
  compose into a bounded-cost smoother; see the `fixed_lag_smoother` and `sliding_window_ba`
  [examples](examples/README.md).
- **Noise Models**: per-residual-block measurement uncertainty (`NoiseModel`: Null /
  Diagonal / Dense) whitened upstream of the robust-loss corrector.
- **Slot-Map Problem Structure (faster)**: Variables and factors are stored in a
  [`slotmap`](https://docs.rs/slotmap)-backed arena and referenced by stable, generational
  `VarKey` / `FactorKey` handles instead of string keys. This gives O(1) access with no
  hashing or per-key allocation on the hot path, and keeps manifold parameters in contiguous
  `nalgebra` storage that `faer` views **without copying** — minimizing data movement between
  the two linear-algebra backends. See [Performance](#performance--data-structure).
- **Bundle Adjustment with Camera Intrinsic Optimization**: Simultaneous optimization of camera poses, 3D landmarks, and camera intrinsics (12 camera models via apex-sensor-models crate, including Project Aria fisheye) [apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models)
- **Explicit & Implicit Schur Complement Solvers**: Memory-efficient matrix-free PCG for large-scale problems (10,000+ cameras) alongside traditional explicit formulation
- **15 Robust Loss Functions**: Comprehensive outlier rejection (Huber, Cauchy, Tukey, Welsch, Barron, and more)
- **Manifold-Aware**: Full Lie group support (SE2, SE3, SO2, SO3, SE_2(3), SGal(3), Sim(3), Rn) with analytic Jacobians [apex-manifolds](crates/apex-manifolds/README.md)
- **Three Optimization Algorithms**: Levenberg-Marquardt, Gauss-Newton, and Dog Leg with unified interface
- **Prior Factors & Fixed Variables**: Anchor poses with known values and constrain specific parameter indices
- **Uncertainty Quantification**: Covariance estimation for both Cholesky and QR solvers
- **Real-time Visualization**: Integrated [Rerun](https://rerun.io/) support for live debugging of optimization progress
- **I/O**: Read and write G2O, Toro, BAL format files for seamless integration with SLAM ecosystems [apex-io](https://github.com/amin-abouee/apex-io)
- **High Performance**: Sparse linear algebra with persistent symbolic factorization
- **Mathematical Cookbooks**: Full derivations and explanations for [apex-manifolds](crates/apex-manifolds/doc/cookbook/src/introduction.md), [apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models/blob/main/doc/cookbook/src/introduction.md), and [apex-io](https://github.com/amin-abouee/apex-io/blob/main/doc/cookbook/src/introduction.md)
- **Production-Grade**: Comprehensive error handling, structured tracing, integration test suite

## Factors

`1.7.0` ships a broad capability-generic factor library grouped by sensor modality — pose & priors,
IMU (SE₂(3) and SGal(3) preintegration, with estimated gravity and scale), visual (projection,
stereo, inverse-depth and inverse-range, essential matrix, Sampson essential, bearing reprojection,
smart projection, photometric), LiDAR (point/point, point-to-plane, scan-to-map, multi-frame plane
bundles, GICP, LOAM edge, submap occupancy fields), GNSS & navigation (GPS, pseudorange, Doppler,
Doppler state, barometric, attitude), range & bearing, motion models, marginalization, and the
`Aggregate` / `Held` / `Offset` / `Projected` wrappers that compose with any of them (continuous-time
B-spline factors live in `apex-cv`).

→ **[Full factor list](doc/factors.md)** — every factor with its connected variables,
residual dimension, and weighting rules. Derivations in the
[Factor Reference](doc/cookbook/src/factors/index.md); design rationale in the
[Factor Catalog](doc/factor-catalog.md).

---

## Quick Start

```toml
[dependencies]
apex-solver = "1.7.0"
```

```rust
use apex_solver::core::problem::Problem;
use apex_solver::factors::pose::BetweenFactor;
use apex_solver::{G2oLoader, JacobianMode, ManifoldType};
use apex_solver::optimizer::levenberg_marquardt::{LevenbergMarquardt, LevenbergMarquardtConfig};
use nalgebra::dvector;
use std::collections::HashMap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load pose graph from G2O file
    let graph = G2oLoader::load("data/odometry/3d/sphere2500.g2o")?;

    // Create optimization problem
    let mut problem = Problem::new(JacobianMode::Sparse);
    let mut var_keys = HashMap::new();

    // Add SE3 poses as variables -- returns stable VarKey handles
    for (&id, vertex) in &graph.vertices_se3 {
        let quat = vertex.pose.rotation_quaternion();
        let trans = vertex.pose.translation();
        let se3_data = dvector![trans.x, trans.y, trans.z, quat.w, quat.i, quat.j, quat.k];
        let key = problem.add_variable(ManifoldType::SE3, se3_data);
        var_keys.insert(id, key);
    }

    // Add between factors (relative pose constraints) using VarKey handles
    for edge in &graph.edges_se3 {
        let k_from = var_keys[&edge.from];
        let k_to = var_keys[&edge.to];
        problem.add_residual_block(
            &[k_from, k_to],
            Box::new(BetweenFactor::new(edge.measurement.clone())),
            None,  // Optional: add HuberLoss for robustness
        )?;  // registration validates the factor against its variables
    }

    // Configure and run optimizer
    let config = LevenbergMarquardtConfig::new()
        .with_max_iterations(100)
        .with_cost_tolerance(1e-6)
        .with_compute_covariances(true);  // Enable uncertainty estimation

    let mut solver = LevenbergMarquardt::with_config(config);
    let result = solver.optimize(&mut problem)?;

    println!("Status: {:?}", result.status);
    println!("Initial cost: {:.3e}", result.initial_cost);
    println!("Final cost: {:.3e}", result.final_cost);
    println!("Iterations: {}", result.iterations);

    Ok(())
}
```

**Result**:
```
Status: CostToleranceReached
Initial cost: 1.280e+05
Final cost: 2.130e+01
Iterations: 5
```

---

## Architecture

The workspace root is the `apex-solver` crate alongside `crates/apex-manifolds`. The companion `apex-io` and `apex-sensor-models` crates live in separate repositories and are re-exported by `apex-solver`:

```
apex-solver/                # workspace root = apex-solver crate
├── src/
│   ├── core/               # Problem formulation, factors, residuals
│   ├── factors/            # Factors by sensor modality: pose/, visual/, lidar/,
│   │                       #   imu/, navigation/, ranging/, motion/, marginal/, common/
│   ├── optimizer/          # LM, GN, Dog Leg algorithms
│   ├── linalg/             # Cholesky, QR, Explicit/Implicit Schur
│   └── observers/          # Optimization observers and callbacks
├── bin/                    # Executable binaries
├── benches/                # Benchmarks
├── examples/               # Example programs
├── tests/                  # Integration tests
├── doc/                    # Extended documentation
└── crates/
    └── apex-manifolds/     # Lie groups: SE2, SE3, SO2, SO3, SE_2(3), SGal(3), Sim(3), Rn
```

**Core Modules** (in `src/`):
- **`core/`**: Optimization problem definitions, residual blocks, robust loss functions, and variable management
- **`optimizer/`**: Three optimization algorithms (Levenberg-Marquardt with adaptive damping, Gauss-Newton, Dog Leg trust region) with real-time visualization support
- **`linalg/`**: Linear algebra backends including sparse Cholesky decomposition, QR factorization, explicit Schur complement, and implicit Schur complement (matrix-free PCG)
- **`observers/`**: Optimization observers and callbacks (Rerun visualization, custom hooks)

**Workspace & Companion Crates**:
- **`apex-manifolds`** (`crates/apex-manifolds`, `0.6.0`): Lie group implementations (SE2, SE3, SO2, SO3, SE_2(3), SGal(3), Sim(3), Rn) with analytic Jacobians and capability traits
- **`apex-io`** ([separate repo](https://github.com/amin-abouee/apex-io), `0.7.0`): Pose graphs (G2O, TORO, BAL), ROS1/ROS2 bags (SQLite3, MCAP), Meta VRS, trajectories (TUM, ASL, LaMAria) and the dataset downloader
- **`apex-sensor-models`** ([separate repo](https://github.com/amin-abouee/apex-sensor-models), `0.7.0`): Camera projection models with analytic Jacobians, IMU math, and LiDAR moments

**Low-level Dependencies**:
- **`faer`** / **`nalgebra`**: High-performance linear algebra backends

---

## Performance & Data Structure

Apex Solver stores the optimization problem in a **slot-map arena**. `Problem` keeps its
variables and residual blocks in `slotmap::SlotMap`s and returns stable, generational
`VarKey` / `FactorKey` handles; per-variable side data (fixed indices, bounds, column
offsets) lives in matching `SecondaryMap`s.

Why it's faster than the previous string-keyed design:

- **O(1) generational access, no hashing.** Looking up a variable during residual/Jacobian
  assembly is an index + generation check, not a `HashMap<String, _>` hash and compare.
- **No per-key allocation.** `VarKey`/`FactorKey` are `Copy` 8-byte handles; there are no
  `String` keys to allocate, clone, or compare.
- **Cache-friendly iteration.** Values live in a dense backing array, so assembly sweeps
  contiguous memory.
- **Generational safety.** A removed handle can never alias a reused slot — stale keys
  return `None` instead of silently pointing at a different variable.

The handles also enable a **zero-copy nalgebra ↔ faer boundary**: manifold parameters stay in
contiguous `nalgebra` column-major storage and are handed to factors as `&[f64]` slices that
`faer` views directly (`MatRef`/`MatMut::from_column_major_slice`) — no `DVector`↔`Mat`
conversion in the inner loop. Combined with a persistent symbolic factorization (built once,
reused every iteration) and lock-free parallel assembly over disjoint buffers (rayon), the
per-iteration hot path is allocation- and copy-free for the manifold data.

→ **[Full performance benchmarks](doc/performance.md)**

---

## Datasets

Datasets are downloaded on demand using the `download_datasets` tool in the separate [apex-io](https://github.com/amin-abouee/apex-io) crate (examples and benchmarks also auto-download on first run). No Git LFS required.

```bash
# Using a sibling checkout ../apex-io (or install with `cargo install apex-io --bin download_datasets`)
# List all available datasets and selection numbers
cargo run --release --manifest-path ../apex-io/Cargo.toml --bin download_datasets -- --list

# Download benchmark datasets (all odometry g2o + largest from each BA dataset)
cargo run --release --manifest-path ../apex-io/Cargo.toml --bin download_datasets -- --select 10

# Download all odometry g2o datasets (2D + 3D)
cargo run --release --manifest-path ../apex-io/Cargo.toml --bin download_datasets -- --select 3

# Interactive mode (prompts for selection)
cargo run --release --manifest-path ../apex-io/Cargo.toml --bin download_datasets
```

Datasets are saved to `data/odometry/` (g2o files) and `data/bundle_adjustment/` (BAL format).

Available datasets:
- **Pose Graph SE2** (2D): `M3500`, `mit`, `city10000`, `ring`
- **Pose Graph SE3** (3D): `sphere2500`, `parking-garage`, `torus3D`, `cubicle`
- **Bundle Adjustment** (UW BAL): `ladybug`, `trafalgar`, `dubrovnik`, `venice`, `final`

---

## Workspace & Companion Crates

`apex-solver` shares this repository with `apex-manifolds`; `apex-io` and `apex-sensor-models` are maintained in their own repositories:

| Crate | Description | Docs | Cookbook |
|-------|-------------|------|----------|
| **[apex-manifolds](crates/apex-manifolds)** | Lie group manifolds (SE2, SE3, SO2, SO3, SE_2(3), SGal(3), Sim(3), Rn) with analytic Jacobians | [README](crates/apex-manifolds/README.md) | [Cookbook](crates/apex-manifolds/doc/cookbook/src/introduction.md) |
| **[apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models)** | Camera projection models, IMU preintegration and LiDAR point-cloud math (own repository) | [README](https://github.com/amin-abouee/apex-sensor-models#readme) | [Cookbook](https://github.com/amin-abouee/apex-sensor-models/blob/main/doc/cookbook/src/introduction.md) |
| **[apex-io](https://github.com/amin-abouee/apex-io)** | File I/O: pose graphs (G2O, TORO, BAL), ROS bags, VRS and trajectories (own repository) | [README](https://github.com/amin-abouee/apex-io#readme) | [Cookbook](https://github.com/amin-abouee/apex-io/blob/main/doc/cookbook/src/introduction.md) |

### Cookbooks

Each sub-crate ships an mdBook cookbook (KaTeX-rendered) that is the mathematical reference
for its domain — derived from the implementation, not restated from papers:

- **[apex-manifolds](crates/apex-manifolds/doc/cookbook/src/introduction.md)** — every group
  and operation: exp/log, adjoints, left/right Jacobians and inverses, ⊞/⊟, plus a shared
  [Conventions](crates/apex-manifolds/doc/cookbook/src/manifolds/conventions.md) page
  documenting w-first quaternions and `[ρ, θ]` twist order.
- **[apex-sensor-models](https://github.com/amin-abouee/apex-sensor-models/blob/main/doc/cookbook/src/introduction.md)** — one
  chapter per model on an eight-section template (Parameters → Projection → Inverse
  Projection → Point Jacobian → Intrinsic Jacobian → Linear Estimation → Example →
  References), with validity conditions merged into the projection sections.
- **[apex-io](https://github.com/amin-abouee/apex-io/blob/main/doc/cookbook/src/introduction.md)** — every public capability by
  domain: pose-graph formats, ASL/EuRoC, ROS1/ROS2 bags, DDS, CLI tools, and a feature-flag
  reference.

Build any of them locally:

```bash
cargo install mdbook mdbook-katex
mdbook build crates/apex-manifolds/doc/cookbook      # then open book/index.html
```

**Using sub-crates independently:**

```toml
[dependencies]
apex-manifolds = "0.6.0"

[dependencies]
apex-sensor-models = "0.7.0"

[dependencies]
apex-io = "0.7.0"
```

---

## Performance Benchmarks

Detailed benchmark tables comparing apex-solver against Ceres, GTSAM, g2o, factrs, and
tiny-solver on 8 pose-graph datasets (SE2/SE3) and 4 BAL bundle-adjustment datasets.

→ **[Full performance benchmarks](doc/performance.md)**

---

## Examples

Twelve examples form a learning path, from a custom factor to a sliding-window bundle
adjustment on a real dataset:

| Part | Examples |
|---|---|
| Fundamentals | `curve_fitting`, `pose_graph_2d`, `robust_losses`, `uncertainty` |
| Choosing the solver | `optimizers`, `linear_solvers` |
| Bundle adjustment | `ba_synthetic`, `ba_parameterizations`, `bal_dataset` |
| Incremental and windowed | `incremental_pose_graph`, `fixed_lag_smoother`, `sliding_window_ba` |

```bash
cargo run --release --example curve_fitting
```

→ **[The learning path](examples/README.md)**

---

## Technical Implementation

### Robust Loss Functions

15 robust loss functions for handling outliers in optimization:

- **L2Loss**: Standard least squares (no outliers)
- **L1Loss**: Linear growth (light outliers)
- **HuberLoss**: Quadratic near zero, linear after threshold (moderate outliers)
- **CauchyLoss**: Logarithmic growth (heavy outliers)
- **FairLoss**, **GemanMcClureLoss**, **WelschLoss**, **TukeyBiweightLoss**, **AndrewsWaveLoss**: Various robustness profiles
- **RamsayEaLoss**: Asymmetric outliers
- **TrimmedMeanLoss**: Ignores worst residuals
- **LpNormLoss**: Generalized Lp norm
- **BarronGeneralLoss**, **AdaptiveBarronLoss**: Adaptive robustness
- **TDistributionLoss**: Statistical outliers

**Usage**:
```rust
use apex_solver::core::loss_functions::HuberLoss;

let loss = HuberLoss::new(1.345)?;  // 95% efficiency threshold
problem.add_residual_block(&[key], Box::new(factor), Some(Box::new(loss)))?;
```

### Optimization Algorithms

#### Levenberg-Marquardt (Recommended)
- Adaptive damping between gradient descent and Gauss-Newton
- Robust convergence from poor initial estimates
- Supports covariance estimation for uncertainty quantification
- 9 comprehensive termination criteria (gradient norm, cost change, trust region radius, etc.)

#### Gauss-Newton
- Fast convergence near solution
- Minimal memory requirements
- Best for well-initialized problems

#### Dog Leg Trust Region
- Combines steepest descent and Gauss-Newton
- Global convergence guarantees
- Adaptive trust region management

### Linear Algebra Backends

Four sparse linear solvers for different use cases:

- **Sparse Cholesky**: Direct factorization of J^T J + λI - fast, moderate memory, best for well-conditioned problems
- **Sparse QR**: QR factorization of Jacobian - robust for rank-deficient systems, slightly slower
- **Explicit Schur Complement**: Constructs reduced camera matrix S = B - E C⁻¹ Eᵀ explicitly in memory - most accurate for bundle adjustment, moderate memory usage
- **Implicit Schur Complement**: Matrix-free PCG solver computing only S·x products - memory-efficient for large-scale problems (10,000+ cameras), highly scalable

Configure via `LinearSolverType` in optimizer config:
```rust
config.with_linear_solver_type(LinearSolverType::ExplicitSchur)  // For bundle adjustment
config.with_linear_solver_type(LinearSolverType::ImplicitSchur)  // For very large BA
```

---

## Interactive Visualization

Real-time optimization debugging with integrated [Rerun](https://rerun.io/) visualization using the observer pattern:

```rust
use apex_solver::optimizer::levenberg_marquardt::{LevenbergMarquardt, LevenbergMarquardtConfig};

let config = LevenbergMarquardtConfig::new()
    .with_max_iterations(100);

let mut solver = LevenbergMarquardt::with_config(config);

// Add Rerun visualization observer (requires `visualization` feature)
#[cfg(feature = "visualization")]
{
    use apex_solver::observers::RerunObserver;
    solver.add_observer(RerunObserver::new(true)?);  // true = spawn viewer
}

let result = solver.optimize(&mut problem)?;
```

**Visualized Metrics**:
- Time series: Cost, gradient norm, damping (λ), step quality (ρ), step norm
- Matrix visualizations: Hessian heat map, gradient vector
- 3D poses: SE3 camera frusta, SE2 2D points

**Run Examples**:
```bash
# Enable visualization feature and run
cargo run --release --features visualization --bin pose_graph_g2o -- --dataset sphere2500 --with-visualizer
cargo run --release --features visualization --bin pose_graph_g2o -- --dataset intel --with-visualizer
```

> **Note:** The data files (e.g., `sphere2500.g2o`) must be downloaded first.
> See [Datasets](#datasets) — run `cargo run --release --manifest-path ../apex-io/Cargo.toml --bin download_datasets -- --select 10` (or auto-download via examples) to get all benchmark datasets.

Zero overhead when disabled (feature-gated).

---

## Learning Resources

### Computer Vision Background
- [Multiple View Geometry](https://www.robots.ox.ac.uk/~vgg/hzbook/) (Hartley & Zisserman) - Mathematical foundations
- [Visual SLAM algorithms](http://www.robots.ox.ac.uk/~ian/Teaching/SLAMLect/) (Durrant-Whyte & Bailey) - Probabilistic robotics
- [g2o documentation](https://github.com/RainerKuemmerle/g2o) - Reference C++ implementation

### Lie Group Theory
- [A micro Lie theory](https://arxiv.org/abs/1812.01537) (Solà et al.) - Practical introduction
- [manif library](https://github.com/artivis/manif) - C++ reference we follow
- [State Estimation for Robotics](http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf) (Barfoot) - SO(3) and SE(3)

### Optimization Theory
- [Numerical Optimization](https://www.csie.ntu.edu.tw/~r97002/temp/num_optimization.pdf) (Nocedal & Wright) - Standard reference
- [Trust Region Methods](https://doi.org/10.1137/1.9780898719857) - Dog Leg theory
- [Ceres Solver Tutorial](http://ceres-solver.org/nnls_tutorial.html) - Practical guide

---

## Acknowledgments

Apex Solver draws inspiration and reference implementations from:

- **[Ceres Solver](http://ceres-solver.org/)** - Google's C++ optimization library
- **[g2o](https://github.com/RainerKuemmerle/g2o)** - General framework for graph optimization
- **[GTSAM](https://gtsam.org/)** - Georgia Tech Smoothing and Mapping library
- **[tiny-solver](https://github.com/ceres-solver/tiny-solver)** - Lightweight nonlinear least squares solver
- **[factrs](https://github.com/msabate00/factrs)** - Rust factor graph optimization library
- **[faer](https://codeberg.org/sarah-quinones/faer)** - High-performance linear algebra library for Rust
- **[manif](https://github.com/artivis/manif)** - C++ Lie theory library (for manifold conventions)
- **[nalgebra](https://nalgebra.org/)** - Geometry and linear algebra primitives

---

## Contributing, security and citation

- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md) for the code rules, the CI checks to run locally and the pull-request workflow. Questions and ideas go to [Discussions](https://github.com/amin-abouee/apex-solver/discussions).
- **Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **Security:** report vulnerabilities privately, see [SECURITY.md](SECURITY.md).
- **Citing:** [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

---

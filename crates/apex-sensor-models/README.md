<table>
  <tr>
    <td align="left" width="150">
      <img src="https://raw.githubusercontent.com/amin-abouee/apex-solver/main/crates/apex-sensor-models/assets/apex_camera_models.png" alt="apex-sensor-models logo" width="130" />
    </td>
    <td align="left" valign="middle">
      <h1>apex-sensor-models</h1>
      <b>Comprehensive camera projection models for bundle adjustment, SLAM, and Structure-from-Motion.</b>
    </td>
  </tr>
</table>

## What's new in 0.5.0 — hierarchical errors, Aria fisheye models, conversion

- **`Fisheye62Camera` and `Fisheye624Camera`** — Project Aria's fisheye models (12 and 16
  parameters, the latter being LaMAria's `RAD_TAN_THIN_PRISM_FISHEYE`), with analytic
  Jacobians and Newton unprojection; Aria's single-focal-length vectors convert with
  `from_aria_params` / `to_aria_params`.
- **`convert_camera`** fits a camera of any model to another's rays and reports the residual
  in pixels; exact `From` embeddings Kannala-Brandt → Fisheye62 → Fisheye624.
- **Hierarchical errors** — `CameraModelError` wraps `ParamError`, `ProjectionError`,
  `UnprojectionError`, `EstimationError` and `ConversionError`; `project_batch` returns one
  result per point instead of `(1e6, 1e6)` sentinels.
- **Breaking:** `DistortionModel` gains the `Fisheye62` and `Fisheye624` variants (an
  exhaustive `match` needs two more arms), and the error types above replace the old ones.
  See the [changelog](CHANGELOG.md).

## What's new in 0.4.0 — validation & domain geometry

- **`KannalaBrandtCamera::unproject` rejects out-of-domain and non-converged rays**
  (an `UnprojectionError`) instead of silently clamping, matching the
  validation the f-theta model already performed.
- **`projection_deficit`** — the signed depth deficit of a camera-frame point outside a
  model's projection domain, with its gradient; per-model domain geometry (z-forward
  default, BAL z-backward, double-sphere cone) is now explicit and unit-tested. Not yet
  charged by the solver. See the [changelog](CHANGELOG.md).

## What's new in 0.3.0 — Cookbook overhaul

The [cookbook](#cookbook) was rebuilt so every model chapter follows the **same eight-section
template** (Parameters → Projection → Inverse Projection → Point Jacobian → Intrinsic Jacobian
→ Linear Estimation → Example → References), with the geometric **validity conditions merged
into** the Projection and Inverse-Projection sections. All formulas were re-derived from the
implementation — correcting several inverse-projection formulas (the UCM Mei ξ-sphere inverse,
the EUCM numerator, the Kannala-Brandt ray reconstruction, and the f-theta point Jacobian) —
and prose now uses inline `$...$` math throughout.

## Cookbook

For the full mathematical formulations, Jacobian derivations, and references, see the
[apex-sensor-models cookbook](doc/cookbook/src/introduction.md). The cookbook is the
canonical source for projection equations, unprojection strategies, parameter layouts,
and validation rules. The per-model source files link back to the relevant chapter.

## Overview

This library provides a comprehensive collection of camera projection models commonly used in computer vision applications including bundle adjustment, SLAM, visual odometry, and Structure-from-Motion (SfM). Each camera model implements analytic Jacobians for efficient nonlinear optimization.

Camera models are essential for:
- **Bundle Adjustment**: Jointly optimizing camera poses, 3D structure, and camera parameters
- **Visual SLAM**: Real-time camera tracking and mapping
- **Structure-from-Motion**: 3D reconstruction from image sequences
- **Camera Calibration**: Estimating intrinsic and distortion parameters
- **Image Rectification**: Removing lens distortion

All models implement the `CameraModel` trait providing a unified interface for projection, unprojection, Jacobian computation, and parameter validation.

## Supported Camera Models

### Pinhole Models (No Distortion)

- **Pinhole**: Standard pinhole camera
  - Parameters: 4 (fx, fy, cx, cy)
  - FOV: ~60°
  - Use: Standard perspective cameras, initial estimates

- **BAL Pinhole**: Bundle Adjustment in the Large format
  - Parameters: 6 (fx, fy, cx, cy, k1, k2)
  - FOV: ~60°
  - Convention: Camera looks down **-Z axis**
  - Use: BAL dataset compatibility, with radial distortion

- **BAL Pinhole Strict**: Strict BAL format (Bundler convention)
  - Parameters: 3 (f, k1, k2)
  - FOV: ~60°
  - Constraints: fx = fy = f, cx = cy = 0
  - Use: Bundler-compatible bundle adjustment

### Distortion Models

- **RadTan (Radial-Tangential)**: OpenCV/Brown-Conrady model
  - Parameters: 9 (fx, fy, cx, cy, k1, k2, p1, p2, k3)
  - FOV: ~100°
  - Distortion: Radial (k1, k2, k3) + Tangential (p1, p2)
  - Use: Most standard cameras with lens distortion, OpenCV compatibility

- **Kannala-Brandt**: GoPro-style fisheye
  - Parameters: 8 (fx, fy, cx, cy, k1, k2, k3, k4)
  - FOV: ~180°
  - Distortion: Polynomial d(θ) = θ + k₁θ³ + k₂θ⁵ + k₃θ⁷ + k₄θ⁹
  - Use: Action cameras, GoPro, OpenCV fisheye calibration

- **Fisheye62** (Project Aria): fisheye with six radial and two tangential terms
  - Parameters: 12 (fx, fy, cx, cy, k0..k5, p0, p1)
  - FOV: ~180°
  - Distortion: R(θ) = θ + k₀θ³ + … + k₅θ¹³ in the incidence angle, then tangential
  - Use: Project Aria glasses; `Fisheye624` without thin-prism terms

- **Fisheye624** (Project Aria, `RAD_TAN_THIN_PRISM_FISHEYE` in LaMAria): fisheye with radial, tangential and thin-prism terms
  - Parameters: 16 (fx, fy, cx, cy, k0..k5, p0, p1, s0..s3); Aria's own vector has one focal length, 15 entries
  - FOV: ~180°
  - Distortion: `Fisheye62` plus thin-prism terms s₀..s₃
  - Use: Project Aria SLAM and RGB cameras, the LaMAria dataset
  - Source: Meta's [Project Aria camera intrinsic models](https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/camera_intrinsic_models) and `FisheyeRadTanThinPrism.h` in [projectaria_tools](https://github.com/facebookresearch/projectaria_tools)

### Omnidirectional Models

- **FOV (Field-of-View)**: Variable FOV distortion
  - Parameters: 5 (fx, fy, cx, cy, ω)
  - FOV: Variable (controlled by ω)
  - Distortion: Atan-based
  - Use: SLAM with wide-angle cameras, fisheye

- **UCM (Unified Camera Model)**: Unified projection
  - Parameters: 5 (fx, fy, cx, cy, α)
  - FOV: >90°
  - Projection: Unified sphere model
  - Use: Catadioptric cameras, wide FOV cameras

- **EUCM (Enhanced Unified Camera Model)**: Extended UCM
  - Parameters: 6 (fx, fy, cx, cy, α, β)
  - FOV: >180°
  - Projection: Extended unified with additional parameter β
  - Use: High-distortion fisheye, improved accuracy over UCM

- **Double Sphere**: Two-sphere projection
  - Parameters: 6 (fx, fy, cx, cy, ξ, α)
  - FOV: >180°
  - Projection: Consecutive projection onto two unit spheres
  - Use: Omnidirectional cameras, best accuracy for extreme FOV

- **F-Theta (FTheta)**: NVIDIA-style polynomial fisheye used in automotive and robotics
  - Parameters: 6 (cx, cy, k1, k2, k3, k4)
  - FOV: Up to 220°
  - Distortion: Polynomial f(θ) = k₁θ + k₂θ² + k₃θ³ + k₄θ⁴
  - Note: No separate focal length — k₁ acts as pixels-per-radian
  - Use: Automotive surround-view cameras, robotics fisheye, NVIDIA DriveWorks

## Converting Between Models

A camera can be moved to another model two ways. Some conversions are exact `From` impls
(Kannala-Brandt → Fisheye62/624, Fisheye62 → Fisheye624). For any other pair,
`convert_camera` fits the target's parameters to the source's rays and reports the
reprojection error in pixels:

```rust,ignore
use apex_sensor_models::camera::{convert_camera, ConversionOptions};

let (target, report) = convert_camera(&source, &initial, 640, 480, &ConversionOptions::default())?;
println!("rms {:.3} px", report.rms_px);
```

See the cookbook chapter *Conversion*.

## Camera Model Comparison

| Model | Parameters | FOV Range | Distortion Type | Jacobian Complexity | Primary Use Case |
|-------|-----------|-----------|----------------|---------------------|------------------|
| **Pinhole** | 4 | ~60° | None | Simple | Standard cameras, initial estimates |
| **RadTan** | 9 | ~100° | Radial + Tangential | Medium | OpenCV calibration, most cameras |
| **Kannala-Brandt** | 8 | ~180° | Polynomial on θ | Complex | GoPro, action cameras |
| **Fisheye62** | 12 | ~180° | Polynomial on θ + tangential | Complex | Project Aria |
| **Fisheye624** | 16 | ~180° | Polynomial on θ + tangential + thin prism | Complex | Project Aria, LaMAria |
| **FOV** | 5 | Variable | Atan-based | Medium | SLAM with wide-angle |
| **UCM** | 5 | >90° | Unified sphere | Medium | Catadioptric cameras |
| **EUCM** | 6 | >180° | Extended unified | Medium | High-distortion fisheye |
| **Double Sphere** | 6 | >180° | Two-sphere | Complex | Omnidirectional, best extreme FOV accuracy |
| **F-Theta** | 6 | Up to 220° | Polynomial f(θ) | Complex | Automotive surround-view, NVIDIA DriveWorks |
| **BAL Pinhole** | 6 | ~60° | Radial (k1, k2) | Simple | BAL datasets |
| **BAL Pinhole Strict** | 3 | ~60° | Radial (k1, k2) | Simple | Bundler compatibility |

**Performance Notes:**
- Simpler models (Pinhole, RadTan) have faster Jacobian computation
- Omnidirectional models (UCM, EUCM, DS) require more careful numerical handling
- Double Sphere provides best accuracy for extreme FOV but at higher computational cost

## Model Selection Guide

### By Field of View

**Narrow FOV (<90°)**
- Standard cameras: **Pinhole** (no distortion) or **RadTan** (with distortion)
- OpenCV calibrated: **RadTan**
- BAL datasets: **BAL Pinhole** or **BAL Pinhole Strict**

**Medium FOV (90°-120°)**
- Most cases: **RadTan**
- Wide-angle: **FOV** or **UCM**

**Wide FOV (120°-180°)**
- Fisheye lenses: **Kannala-Brandt**
- Project Aria / LaMAria cameras: **Fisheye624** (or **Fisheye62**)
- Action cameras (GoPro): **Kannala-Brandt**
- SLAM applications: **FOV**

**Extreme FOV (>180°, up to 220°)**
- Automotive/robotics surround-view: **F-Theta**
- Omnidirectional: **EUCM** or **Double Sphere**
- Best accuracy: **Double Sphere** (higher computational cost)
- Good balance: **EUCM**

### By Application

**Bundle Adjustment / SfM:**
- Standard cameras: **RadTan** (OpenCV compatibility)
- Fisheye: **Kannala-Brandt** or **Double Sphere**
- BAL format data: **BAL Pinhole** variants

**Visual SLAM:**
- Standard cameras: **RadTan**
- Wide FOV: **FOV** or **Kannala-Brandt**

**Camera Calibration:**
- Match your calibration tool:
  - OpenCV: **RadTan** or **Kannala-Brandt** (fisheye)
  - Kalibr: **Kannala-Brandt** (called "equidistant" in Kalibr) or **EUCM**
  - Bundler/BAL: **BAL Pinhole Strict**

**Robotics / Autonomous Vehicles:**
- 360° cameras: **Double Sphere** or **EUCM**
- Surround-view fisheye (automotive): **F-Theta** (NVIDIA DriveWorks)
- Fisheye: **Kannala-Brandt**
- Standard: **RadTan**

## Mathematical Background

Coordinate conventions, projection / unprojection equations, and the full Jacobian
derivations live in the [cookbook](doc/cookbook/src/introduction.md). All models
follow the standard computer vision RDF frame (`+Z` forward) except for the BAL Pinhole
family, which uses the Bundler convention (`-Z` forward).

## Features

- **Analytic Jacobians**: All models provide exact derivatives for:
  - Point Jacobian: ∂(u,v)/∂(x,y,z)
  - Pose Jacobian: ∂(u,v)/∂(pose) for SE(3) optimization
  - Intrinsic Jacobian: ∂(u,v)/∂(camera_params)
  
- **Const Generic Optimization**: Compile-time configuration
  - `BundleAdjustment`: Optimize pose + landmarks (fixed intrinsics)
  - `SelfCalibration`: Optimize pose + landmarks + intrinsics
  - `OnlyPose`: Visual odometry (fixed landmarks and intrinsics)
  - `OnlyLandmarks`: Triangulation (known poses)
  - `OnlyIntrinsics`: Camera calibration (known structure)

- **Type-Safe Parameter Management**
- **Unified CameraModel Trait**
- **Structured Error Handling**: a root `CameraModelError` over per-concern enums with typed variants containing actual parameter values (e.g., `ParamError::FocalLengthNotPositive { fx, fy }`, `ProjectionError::PointBehindCamera { z, min_z }`)
- **Comprehensive Validation**: Runtime checks for focal length finiteness, principal point validity, and model-specific parameter ranges (UCM α∈[0,1], Double Sphere α∈[0,1], EUCM β>0, etc.)
- **Zero-cost abstractions**

## Error Handling

`CameraModelError` is the root error. Each variant transparently wraps one
per-concern enum, so `?` lifts any of them to the root and `source()` walks the
chain. Every variant carries typed fields, never a `String`:

| Enum | Returned by | Variants |
|---|---|---|
| `ParamError` | `new`, `try_from_params`, `TryFrom<&[f64]>`, `validate_params` | `FocalLengthNotPositive`, `FocalLengthNotFinite`, `PrincipalPointNotFinite`, `DistortionNotFinite`, `ParameterOutOfRange`, `ParamCount { model, expected, actual }`, `DistortionVariant { model, expected, actual }`, `UnequalFocalLengths`, `PrincipalPointNotZero`, `ThinPrismNotZero` |
| `ProjectionError` | `project`, `project_batch` (per point) | `PointBehindCamera { z, min_z }`, `PointAtCameraCenter`, `DenominatorTooSmall`, `OutOfDomain { model, z }`, `DistortionFold { radial }` |
| `UnprojectionError` | `unproject` | `PointOutsideImage { x, y }`, `RadiusOutOfDomain`, `NotConverged { iterations, residual }`, `Diverged { theta }`, `SingularJacobian`, `DenominatorTooSmall`, `NonFinitePixel` |
| `EstimationError` | `linear_estimation` | `PointCountMismatch`, `TooFewPoints`, `DegenerateFocalLength`, `SvdSolve`, `InvalidEstimate(ParamError)` |
| `ConversionError` | `convert_camera` | `TooFewRays`, `InvalidInitial(ParamError)`, `InitialCannotProject` |

Projection and unprojection errors are expected outcomes on the hot path: they
are `Copy`, never allocate and are not logged. The checked constructors,
`linear_estimation` and `convert_camera` log their error once with
`tracing::error!` where they reject the input. `TryFrom<&[f64]>` checks the
exact length and validates but does not log, since solvers decode intrinsics
blocks with it on every linearization.

## Installation

```toml
[dependencies]
apex-sensor-models = "0.5.0"
```

## Usage

### Basic Projection

```rust
use apex_sensor_models::camera::{CameraModel, PinholeCamera};
use nalgebra::Vector3;

let camera = PinholeCamera::new(500.0, 500.0, 320.0, 240.0);

let point_3d = Vector3::new(1.0, 0.5, 2.0); // Point in camera frame
match camera.project(&point_3d) {
    Ok(pixel) => println!("Projected to pixel: ({}, {})", pixel.x, pixel.y),
    Err(e) => println!("Projection failed: {}", e), // Shows actual values in error
}
```

### F-Theta Projection (Automotive / Robotics)

```rust
use apex_sensor_models::camera::FThetaCamera;
use nalgebra::Vector3;

// Parameters: [cx, cy, k1, k2, k3, k4] — k1 acts as focal length (pixels/radian)
let camera = FThetaCamera::from([640.0, 400.0, 800.0, -0.5, 0.1, -0.01]);

// Can project points at extreme off-axis angles (e.g., >90°)
let point_3d = Vector3::new(2.0, 0.0, 1.0); // ~63° off optical axis
match camera.project(&point_3d) {
    Ok(pixel) => println!("F-Theta projected to: ({:.1}, {:.1})", pixel.x, pixel.y),
    Err(e) => println!("Projection failed: {}", e),
}

// Unproject a pixel back to a 3D ray (Newton-Raphson iteration)
let pixel = nalgebra::Vector2::new(640.0, 400.0); // principal point
let ray = camera.unproject(&pixel).unwrap();
println!("Unprojected ray: ({:.3}, {:.3}, {:.3})", ray.x, ray.y, ray.z);
// → (0.000, 0.000, 1.000)
```

### Parameter Validation

```rust
use apex_sensor_models::camera::{PinholeParams, ParamError};

// Creating pinhole parameters with validation
match PinholeParams::new(500.0, 500.0, 320.0, 240.0) {
    Ok(params) => println!("Valid parameters: fx={}, fy={}", params.fx, params.fy),
    Err(ParamError::FocalLengthNotPositive { fx, fy }) => {
        println!("Invalid focal lengths: fx={}, fy={}", fx, fy)
    }
    Err(e) => println!("Validation error: {}", e),
}
```

### Computing Jacobians

```rust
use apex_sensor_models::camera::{CameraModel, RadTanCamera};
use apex_manifolds::se3::SE3;
use nalgebra::Vector3;

let camera = RadTanCamera::new(
    500.0, 500.0, 320.0, 240.0,
    -0.2, 0.1, 0.0, 0.0, 0.0
);

let point_world = Vector3::new(1.0, 2.0, 5.0);
let pose = SE3::identity();

// Get Jacobian w.r.t. camera pose
let (proj_jac, pose_jac) = camera.jacobian_pose(&point_world, &pose);

// Get Jacobian w.r.t. intrinsics
let point_cam = Vector3::new(1.0, 0.5, 2.0);
let intrinsic_jac = camera.jacobian_intrinsics(&point_cam);
```

### Optimization Configuration

```rust
use apex_sensor_models::camera::{
    BundleAdjustment,
    SelfCalibration,
    OnlyPose,
    OptimizeParams,
};

// Bundle adjustment: optimize pose + landmarks (fixed intrinsics)
type BA = BundleAdjustment; // OptimizeParams<true, true, false>

// Self-calibration: optimize everything
type SC = SelfCalibration;  // OptimizeParams<true, true, true>

// Visual odometry: optimize pose only
type VO = OnlyPose;         // OptimizeParams<true, false, false>
```

### Advanced: Per-Camera Intrinsic Optimization

For multi-camera systems where each camera may have different intrinsics:

```rust
use apex_sensor_models::camera::{RadTanCamera, CameraModel, SelfCalibration};
use apex_solver::core::problem::Problem;
use apex_solver::factors::visual::ProjectionFactor;
use apex_solver::{JacobianMode, ManifoldType};
use nalgebra::DVector;

fn bundle_adjustment_per_camera_intrinsics() {
    let mut problem = Problem::new(JacobianMode::Sparse);

    // Add camera poses, landmarks, and per-camera intrinsics -- returns VarKey handles
    let mut pose_keys = Vec::new();
    let mut landmark_keys = Vec::new();
    let mut intrinsics_keys = Vec::new();

    for camera in &cameras {
        let pose = problem.add_variable(ManifoldType::SE3, camera.initial_pose.clone());
        let intr = problem.add_variable(
            ManifoldType::RN,
            DVector::from_vec(vec![
                camera.fx, camera.fy, camera.cx, camera.cy,
                camera.k1, camera.k2, camera.p1, camera.p2, camera.k3,
            ]),
        );
        pose_keys.push(pose);
        intrinsics_keys.push(intr);
    }

    for landmark in &landmarks {
        let pt = problem.add_variable(ManifoldType::RN, landmark.position.clone());
        landmark_keys.push(pt);
    }

    // Add projection factors linking pose + landmark + camera intrinsics via VarKey
    for observation in &observations {
        let camera = RadTanCamera::from_params(&intrinsics[observation.camera_id]);
        let factor: ProjectionFactor<RadTanCamera, SelfCalibration> =
            ProjectionFactor::new(measurements, camera);

        problem.add_residual_block(
            &[
                pose_keys[observation.camera_id],
                landmark_keys[observation.point_id],
                intrinsics_keys[observation.camera_id],
            ],
            Box::new(factor),
            Some(Box::new(HuberLoss::new(1.0))),
        );
    }

    // Solve with Levenberg-Marquardt
    let mut solver = LevenbergMarquardt::for_bundle_adjustment();
    let result = solver.optimize(&mut problem).unwrap();
}
```

### Advanced: Switching Camera Models

Different cameras in the same optimization:

```rust
use apex_sensor_models::camera::{PinholeCamera, KannalaBrandtCamera};

// Camera 0: Standard pinhole
let cam0 = PinholeCamera::new(fx, fy, cx, cy);
let factor0: ProjectionFactor<PinholeCamera, BundleAdjustment> = 
    ProjectionFactor::new(measurements0, cam0);

// Camera 1: Fisheye with Kannala-Brandt
let cam1 = KannalaBrandtCamera::new(fx, fy, cx, cy, k1, k2, k3, k4);
let factor1: ProjectionFactor<KannalaBrandtCamera, BundleAdjustment> = 
    ProjectionFactor::new(measurements1, cam1);

// Both can be added to the same problem
problem.add_residual_block(&[...], Box::new(factor0), None);
problem.add_residual_block(&[...], Box::new(factor1), None);
```

## Dependencies

- `nalgebra`: Linear algebra primitives
- `apex-manifolds`: SE(3) pose representation and Lie group operations

## References

The full bibliography (primary, academic, and survey references) lives in the
[cookbook references page](doc/cookbook/src/references.md).


## License

Apache-2.0

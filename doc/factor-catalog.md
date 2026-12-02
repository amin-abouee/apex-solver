# Factor Catalog

A critical audit of the GTSAM factor library mapped onto apex-solver: what is
implemented, what was deliberately skipped, and why. Each factor implements
the buffer-writing [`Factor`](../src/factors/mod.rs) trait with analytical
manifold Jacobians and finite-difference unit tests.

**This document** is the audit: what exists, what was skipped, and why. For the
mathematics of each factor — construction, error, and Jacobian written out —
see the [Factor Reference](cookbook/src/factors/index.md) chapters of the
cookbook.

**Layout.** A factor lives in the folder named for its sensor modality, and is
addressed by that path — `factors::visual::StereoFactor`,
`factors::imu::se23::ImuFactor`. `apex_solver::prelude` re-exports only the
common set. `factors::common/` holds what several families share; manifold
derivatives are *not* among them, since every group in `apex-manifolds` already
reports the Jacobians of its own operations.

**Two conventions worth knowing.** Poses are body-in-world (`T_wb`), so a
body-frame direction is `Rᵀ(p_world − t)`. And a factor either whitens
internally or expects a `NoiseModel` — never both; the ones that do report
`Factor::whitens_internally()`, and registering them with anything but
`NoiseModel::null()` is rejected rather than silently double-weighted.

## Implemented

### Pose / SLAM core (`src/factors/pose/`)
| Factor | GTSAM analogue | Notes |
|---|---|---|
| `PriorFactor<T>` | `PriorFactor<T>` | tangent-space, any Lie group |
| `EuclideanPriorFactor` | `PriorFactor<Rn>` / `PartialPriorFactor` | plain Rⁿ anchoring |
| `BetweenFactor<T>` | `BetweenFactor<T>` | relative constraints; loop closure = between + robust loss |
| `PoseRotationPrior` | `PoseRotationPrior` | rotation-only anchor (moved here from `marginal/`) |
| `PoseTranslationPrior` | `PoseTranslationPrior` | world-frame translation anchor |
| `HandEyeClosureFactor<G>` | — | `[X ∈ G]` (`ConstDoF`, default `SE3`); whitened `log(B⁻¹ · X⁻¹ · A · X)` hand-eye closure |
| `RotationClosureFactor<G>` | — | `[R_sg ∈ G, b_g ∈ R³, t_d ∈ R¹]` (`HasRotation`, default `SO3`); `GyroSeries` vs sensor rotation alignment |

### IMU (`src/factors/imu/`) — shared `ImuPreintegration`

Two factors per group and nothing else, so the choice is two questions.

**Which group?** `se23` models a keyframe as `(R, t, v)`. `sgal3` adds a time
coordinate, `(R, t, v, s)`, making the inter-keyframe interval an estimated
quantity — pick it for sensor time-offset or rolling-shutter calibration.

**Combined or not?** `ImuFactor` shares one bias variable across the interval
and leaves its evolution to a `bias::bias_random_walk` edge.
`CombinedImuFactor` takes a bias per keyframe and embeds the random walk in its
trailing six rows, so it needs no such edge. Using both counts that
uncertainty twice. Weighting follows the same split: the shared-bias form uses
a 9×9 information built from measurement noise alone, the combined form the
full 15×15.

| | `ImuFactor` | `CombinedImuFactor` |
|---|---|---|
| `se23` | 9D, `(SE23, SE23, bias)` | 15D, `(SE23, bias, SE23, bias)` |
| `sgal3` | 10D, `(SGal3, SGal3, bias)` | 16D, `(SGal3, bias, SGal3, bias)` |

Both names exist in both modules, so they are addressed by their group:
`imu::se23::ImuFactor`, `imu::sgal3::CombinedImuFactor`.

A keyframe is a **single** state variable on the group, not separate pose and
velocity blocks: the optimizer's update is then a group right-plus, and the
pose/velocity coupling inertial integration produces is the group's job.
The practical consequence is that aiding measurements attach to that state —
an `SE3`-only factor (`PoseTranslationPrior`, `ProjectionFactor`, …) cannot
attach to an `SE23` variable. `PriorFactor<SE23>` and `MarginalPriorFactor`
are generic and do work; see `tests/factor_integration.rs` for a GNSS
position+velocity fix written against a state.

SGal(3)'s extra row is `(t_j − t_i) − Δt`, weighted by `1/σ_t`
(`with_time_sigma`, default 100 µs).

An initial bias prior (`EuclideanPriorFactor` on R⁶) is required for
observability in every configuration.

### Visual (`src/factors/visual/`)
| Factor | GTSAM analogue | Notes |
|---|---|---|
| `StereoFactor` | `GenericStereoFactor3D` | rectified `(uL, uR, v)`, cheirality penalty |
| `InverseDepthFactor<CAM>` | `InvDepthFactor3` (unstable) | anchor pixel + inverse depth; well-conditioned for distant landmarks |
| `EssentialMatrixFactor<G>` | `EssentialMatrixFactor` | scalar epipolar residual over relative pose `G: HasRotation + HasTranslation3` (scale-free, default `SE3`) |
| `EssentialMatrixConstraint<G>` | `EssentialMatrixConstraint` | measured `(R_E, u_E)` as a 6D constraint on `G: HasRotation + HasTranslation3` (default `SE3`) |
| `SampsonEssentialFactor<G>` | — | signed Sampson-weighted epipolar residual per bearing pair over relative pose `G: HasRotation + HasTranslation3` (default `SE3`); scale-free, analytic Jacobian. Prefer it over `EssentialMatrixFactor` (algebraic residual) when the residual should approximate an epipolar-line distance and be invariant to the scale of `t`; it needs unit bearings and a Levenberg-Marquardt solver or a scale prior (the scale invariance leaves the normal equations rank deficient); zero translation gets a constant penalty with zero Jacobian |
| `BearingReprojectionFactor<G>` | — | pose-only, fixed world points, 3-D cross-product residual `b × normalize(T_wc⁻¹ ⊙ p)` on `T_wc` (`ActsOnPoints3`, default `SE3`); unit bearings validated; a point at the camera centre gets a constant unit-norm penalty with zero Jacobian |
| `ProjectionFactor<CAM, OP>` | `GenericProjectionFactor` | 9 camera models, pose/point/intrinsics flags, smooth cheirality penalty |
| `DepthFactor` / `OneSidedDepthFactor` | OKVIS `DepthErrorT` | 1D depth on a homogeneous landmark; one-sided variant penalizes only too-near points |
| `HomogeneousPointFactor` | `HomogeneousPointFactor` | unary prior on an R⁴ homogeneous landmark |
| `ExtrinsicProjectionFactor<CAM>` | — | `[T_WB, T_BC, landmark]`; the camera-to-body transform is a **variable**, so many observations calibrate it |
| `TimeOffsetProjectionFactor<CAM>` | — | `[SE23 state, T_BC, landmark, t_d]`; estimates the camera-to-IMU clock offset, observable only while moving |
| `RigProjectionFactor<CAM>` | — | `[T_c0_w, T_ci_c0, intrinsics]`; fixed-target bundle adjustment for non-reference rig camera; NaN on invalid intrinsics |
| `ReferenceProjectionFactor<CAM>` | — | `[T_c0_w, intrinsics]`; fixed-target bundle adjustment for rig reference camera; NaN on invalid intrinsics |
| `SmartProjectionFactor<CAM>` | `SmartProjectionPose3Factor` | pose-only, DLT + Gauss-Newton re-triangulation, exact implicit-Schur Jacobian; registers with `NoiseModel::null()` (internal whitening); degeneracy → bounded penalty |

### LiDAR (`src/factors/lidar/`)
| Factor | Analogue | Notes |
|---|---|---|
| `IcpFactor<F>` | distance-field ICP | `lidar/distance_field.rs`; generic over a `DistanceField` |
| `LidarEdgeFactor` | LOAM edge | `lidar/edge.rs`; point-to-line vector rejection |
| `LidarPlaneFactor` | LOAM plane | `lidar/plane.rs`; a type alias for `IcpFactor<PrecomputedPlane>` |
| `PoseToPointFactor` | `PoseToPointFactor` (unstable) | matched 3D correspondences |
| `PointToPlaneFactor` | LIO-SAM `PoseToPlane` fork | target plane `(n, d)`; no distance field needed |
| `GicpFactor` | Segal et al. GICP (external everywhere in GTSAM-land) | plane-to-plane via combined-covariance whitening, frozen at construction with a rotation hint |
| `LidarExtrinsicFactor<G>` | — | `[X ∈ G]` (`ActsOnPoints3`, default `SE3`); target point mapped through `ref_pose · X` onto world plane |
| `PlaneExtrinsicFactor<G>` | — | `[X ∈ G]` (`ActsOnPoints3`, default `SE3`); source point mapped through `X` onto destination `Plane` |
| `LineExtrinsicFactor<G>` | — | `[X ∈ G]` (`ActsOnPoints3`, default `SE3`); source point mapped through `X` onto 3D line |

> **Continuous-time B-spline factors** (including `PointToPlaneSplineFactor`, `GyroFactor`,
> `AccelFactor`, `GravityNormFactor`, `GyroIntrinsicsFactor`, `AccelIntrinsicsFactor`,
> `IntrinsicsPriorFactor`, `SplineReprojectionFactor`, and `RollingShutterReprojectionFactor`) live
> in `apex-cv` rather than `apex-solver` so the solver stays independent of computer-vision spline
> parameterizations.

### GNSS / navigation (`src/factors/navigation/`)
| Factor | GTSAM analogue | Notes |
|---|---|---|
| `GpsFactor<G, F>`, `GpsAsyncFactor<G, F>` | `GPSFactor` | `navigation/gps.rs`; async variant propagates through `ImuPreintegration` (generic over `ActsOnPoints3`/`RigidPose`, default `SE3`) |
| `GpsVelocityFactor<V>` | `GPSVelocityFactor` | `Velocity3` (`Rn(3)` default, `SE23`, `SGal3`) velocity |
| `PseudorangeFactor<P>` | `PseudorangeFactor` | `[P: Position3, clock bias]` (meters, default `Rn(3)`, also `SE3`/`SE23`/`Sim3`/`SGal3`); degenerate geometry penalized |
| `DopplerFactor<P, V>` | `DopplerFactor` | range-rate over `Position3` + `Velocity3` |
| `DopplerStateFactor<G>` | — | single navigation state carrying both `Position3 + Velocity3` (`SE23` default, `SGal3`) |
| `BarometricFactor<G>` | `BarometricFactor` | `navigation/barometric.rs`; `[G: HasTranslation3, R¹ bias]` (default `SE3`, also `SE23`/`Sim3`/`SGal3`) |
| `AttitudeFactor<G>` | `AttitudeFactor` / `MagFactor` | `navigation/attitude.rs`; `G: HasRotation` (default `SE3`, also `SO3`/`SE23`/`Sim3`/`SGal3`) gravity/mag direction |

### Motion models (`src/factors/motion/`)

No sensor involved — these are what the platform's own dynamics assert, which
makes them very cheap and very easy to misapply. Each is valid only while its
condition holds, so it is added by whatever detects that condition.

| Factor | Residual | Blocks | Asserts |
|---|---|---|---|
| `ZeroVelocityFactor<G>` (ZUPT) | 3D | `G: HasVelocity` (`SE23`, `SGal3`) | the platform is at rest |
| `ZeroAngularRateFactor` (ZARU) | 3D | bias (`Rn(6)`) | a stationary gyro reads its own bias |
| `NonholonomicFactor<G>` | 2D | `G: HasVelocity` (`SE23`, `SGal3`) | no lateral or vertical body velocity |
| `NonholonomicExtrinsicFactor<G>` | 4D | `G: HasRotation` (default `SO3`), `R¹` | sensor-to-vehicle rotation + rear-axle lever under non-holonomic motion |
| `PlanarMotionFactor<G>` | 3D | `G: HasRotation + HasTranslation3` (default `SE3`) | fixed height, no roll or pitch |

ZUPT bounds inertial drift through a stop; ZARU makes the stop *observe* the
gyro bias, so the two complement rather than duplicate each other. The planar
constraint uses the world-z components of the body axes rather than roll/pitch
angles — same zero set, no gimbal singularity.

### Range / bearing (`src/factors/ranging/`)
| Factor | GTSAM analogue | Notes |
|---|---|---|
| `PosePoseRangeFactor<G>` | `RangeFactor<Pose3,Pose3>` | `G: HasTranslation3` (default `SE3`, also `SE23`/`Sim3`/`SGal3`) |
| `PosePointRangeFactor<G>` | `RangeFactor<Pose3,Point3>` | `G: HasTranslation3` (default `SE3`, also `SE23`/`Sim3`/`SGal3`) |
| `BearingRangeFactor<G>` | `BearingRangeFactor` | 4D residual: 3 bearing + 1 range (`G: ActsOnPoints3`) |
| `BearingFactor<G>` | `BearingFactor` | 2D, projected onto tangent plane at measurement (`G: ActsOnPoints3`) |

### Marginalization (`src/factors/marginal/`)
| Factor | Analogue | Notes |
|---|---|---|
| `MarginalPriorFactor` | iSAM2 `LinearContainerFactor` | Gaussian prior over eliminated variables; manifold-agnostic via a caller-supplied local-log closure; container semantics (constant `S` Jacobian, rebuild on relinearization) |

The partial-pose priors now live in `pose/partial_prior.rs`: they anchor a pose
for loop-closure initialization rather than summarizing eliminated variables.

## Deliberately skipped (with reasons)

- **2D–2D / 3D–3D "matching factors"**: GTSAM has none — data association is
  upstream. The right analogues are `EssentialMatrixFactor` (2D–2D) and
  `PoseToPointFactor` (3D–3D), both implemented.
- `SmartProjectionRigFactor`, rolling-shutter variants, `SmartStereoProjection*`:
  niche/experimental in GTSAM itself (`gtsam_unstable`).
- `GeneralSFMFactor`: superseded here by `ProjectionFactor` + smart factors.
- Rotation-averaging family (`WahbaFactor`, `FrobeniusFactor`, `RotateFactor`,
  `KarcherMeanFactor`): initialization helpers, not measurement factors.
- `AntiFactor`, `BetweenFactorEM`, `RISAM*`: measurement rejection belongs to
  the robust-loss layer (`LossFunction` + Triggs corrector), which apex-solver
  already has.
- Carrier-phase GNSS: raw-ranging only for now.
- Plane and line **landmarks**: every landmark here is a 3D point.
  `PointToPlaneFactor` takes its plane as a measurement, not a variable, so
  there is no plane or line SLAM. Adding it is a manifold-layer decision first
  (a plane on S²×R, Plücker lines), not a factor-layer one.

## Test coverage

Every exported factor appears in at least one solved graph, enforced by
`every_exported_factor_is_exercised_by_an_integration_test` in
`tests/factor_coverage.rs`, which reads these modules' own `pub use` lines.

* `tests/factor_integration.rs` — VIO/SLAM scenarios on a synthetic trajectory.
* `tests/factor_coverage.rs` — the remaining factors, one scenario each.
* `tests/nclt_gnss_fusion.rs` — odometry + GNSS on the real
  [NCLT](https://robots.engin.umich.edu/nclt/) dataset (~40 MB of CSV, fetched
  on first run). Real recorded noise rather than measurements generated from
  the models under test: dead-reckoned odometry drifts to 44 m over 17 minutes,
  fusing GNSS holds it at the ~6 m receiver noise floor.

## Solver notes learned during integration

- **`fix_variable` caveat**: fixed indices are honored when applying steps,
  but the linear system still treats fixed coordinates as free; their step is
  discarded afterwards. When a fixed variable strongly couples with free ones
  through the same factors (e.g. fixed points in stereo BA), free variables
  are systematically under-corrected. Anchor with tight
  `EuclideanPriorFactor`/`PriorFactor` priors instead — see
  `tests/factor_integration.rs` (`anchor_rn`/`anchor_se3`).
- Fully-fixed variables can also surface as "structurally empty diagonal"
  errors in the sparse LM damping. Prefer prior anchoring there too.
- Planar/degenerate scenes: coplanar point clouds are homography-degenerate
  for projection/stereo/smart factors and in-plane-degenerate for point-to-plane
  factors. Integration tests deliberately use depth-distributed clouds.

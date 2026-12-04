# The Factor Catalogue

Every public factor type in the crate, by family, with the chapter that
explains it. The crate ships **75** concrete `Factor` structs across nine
families (plus type aliases, capability traits, and companion types).

## 1. Pose and priors — [chapter](./pose.md)

| Type | Blocks | Residual |
|---|---|---|
| `PriorFactor<T>` | one state (`T`) | tangent-space anchor $\log(X^{-1} \circ X_{\text{ref}})$ |
| `EuclideanPriorFactor` | one `Rn` | ambient parameter-space prior $x - x_{\text{ref}}$ |
| `BetweenFactor<T>` | two states (`T`, `T`) | relative state $\log(T_j^{-1} \circ T_i \circ T_{\text{meas}})$ |
| `Relative4DofFactor` | two `Rn(4)` | position and heading, fixed tilt |
| `PoseRotationPrior<G: HasRotation = SE3>` | one (`G`) | 3-D rotation part $\mathrm{Log}(R_{\text{meas}}^{-1} R)$ |
| `PoseTranslationPrior<G: HasTranslation3 = SE3>` | one (`G`) | 3-D translation part $t - t_{\text{meas}}$ |
| `HandEyeClosureFactor<G: ConstDoF = SE3>` | one (`G`) | whitened hand-eye closure $W\,\mathrm{Log}(B^{-1} X^{-1} A X)$ |
| `RotationClosureFactor<G: HasRotation = SO3>` | $R_{sg}$ (`G`), $b_g$ (`Rn(3)`), $t_d$ (`Rn(1)`) | whitened gyro-vs-sensor rotation closure |

## 2. Visual geometry — [chapter](./visual-geometry.md)

| Type | Blocks | Residual |
|---|---|---|
| `ProjectionFactor<CAM, OP, G = SE3>` | selected by `OP`: `pose`, `landmarks`, `K` | pixel reprojection $\pi_K(T \odot p_i) - uv_i$ |
| `SmartProjectionFactor<CAM, G = SE3>` | `N` poses (`G`) | structure-less Schur reprojection (internally whitened) |
| `StereoFactor<G = SE3>` | pose (`G`), point (`Rn(3)`) | rectified stereo `(u_L, u_R, v)` reprojection |
| `HomogeneousPointFactor` | `hp` (`Rn(4)`) | unary 3-D Euclidean position $W(p_{\text{meas}} - hp_{0:3}/w)$ (internally whitened) |
| `DepthFactor<ONESIDED, G = SE3>` | `T_WS (G)`, `hp_W (Rn(4))`, `T_SC (SE3)` | camera-frame $z$ depth residual (internally whitened) |
| `InverseDepthFactor<CAM, G = SE3>` | `pose_i (G)`, `[u, v, d] (Rn(3))`, `pose_j (G)` | 2-D pixel reprojection from host inverse depth |
| `InverseDepthPlaneFactor<G>` | `host (G)`, `obs (G)`, `T_bc (SE3)`, `ρ (Rn(1))` | tangent-plane bearing residual from inverse range (internally whitened) |
| `InverseDepthBearingFactor<G>` | `host (G)`, `obs (G)`, `T_bc (SE3)`, `ρ (Rn(1))` | sphere tangent-plane residual through $\rho = 0$ (internally whitened) |
| `InverseRangeProjectionFactor<G, CAM>` | `host (G)`, `obs (G)`, `T_b0`, `T_b1`, `ρ`, `K` | pixel projection of $\rho P$ through $\rho = 0$ (internally whitened) |
| `StereoInverseRangeFactor<CAM>` | `T_b0 (SE3)`, `T_b1 (SE3)`, `ρ (Rn(1))`, `K` | same-instant stereo pixel projection through $\rho = 0$ (internally whitened) |
| `InverseRangeBarrierFactor` | `ρ (Rn(1))` | one-sided $C^1$ penalty $\min(\rho, 0)/\sigma$ (internally whitened) |
| `BearingReprojectionFactor<G = SE3>` | `T_wc (G)` (**camera-in-world**) | $b_i \times (q_i/\|q_i\|)$ (`3N` rows) |
| `EssentialMatrixFactor<G = SE3>` | `T_21 (G)` (`HasRotation + HasTranslation3`) | algebraic epipolar residual $p_2^\top [t/\|t\|]_\times R p_1$ |
| `EssentialMatrixConstraint<G = SE3>` | `T_21 (G)` (`HasRotation + HasTranslation3`) | 6-D rank-5 relative pose constraint |
| `SampsonEssentialFactor<G = SE3>` | `T_21 (G)` (`HasRotation + HasTranslation3`) | first-order Sampson epipolar residual |
| `ExtrinsicProjectionFactor<CAM, G = SE3>` | `T_WB (G)`, `T_BC (SE3)`, `p_world (Rn(3))` | camera-to-body extrinsic calibration reprojection |
| `TimeOffsetProjectionFactor<CAM, G = SE23>` | `state (G)`, `T_BC (SE3)`, `p_world`, `t_d (Rn(1))` | camera–IMU time offset calibration reprojection |
| `RigProjectionFactor<CAM, G = SE3>` | `T_c0_w (G)`, `T_ci_c0 (SE3)`, `K` | multi-camera rig extrinsic + intrinsic calibration |
| `ReferenceProjectionFactor<CAM, G = SE3>` | `T_c0_w (G)`, `K` | rig reference camera intrinsic calibration |

Companions & aliases: `StereoCalibration`, `StereoPoint2`, `RegularDepthFactor`,
`OneSidedDepthFactor`, `TriangulationStatus`.

## 3. Visual photometric — [chapter](./visual-photometric.md)

| Type | Blocks | Residual |
|---|---|---|
| `PhotometricPatchFactor<G, CAM>` | `X (G)`, `T_SC (SE3)` | zero-mean reference patch vs current `IntensityImage` (internally whitened) |
| `PhotometricTwoViewFactor<G, CAM>` | `X (G)`, (`X_ref (G)` optional), `T_SC (SE3)` | both views rendered through `T_SC` (internally whitened) |
| `PhotometricInverseRangeFactor<G>` | `host`, `target`, `T_SC`, `ρ`, `aff_h`, `aff_t`, `scale` | DSO/DM-VIO direct photometric `GradientImage` residual (internally whitened) |
| `AffinePriorFactor` | `aff (Rn(2))` | prior on affine brightness transfer $(a, b)$ |

Companions: `IntensityImage`, `GradientImage`, `PhotometricPoint`,
`PhotometricWeights`, `ReferenceView`, `PlanePoint`.

## 4. IMU — [chapter](./imu.md)

| Type | Blocks | Residual (all internally whitened) |
|---|---|---|
| `se23::ImuFactor` | `state_i (SE23)`, `state_j (SE23)`, `bias (Rn(6))` | preintegrated kinematics in frame $t_0$ (9 rows) |
| `se23::CombinedImuFactor` | `state_i`, `bias_i`, `state_j`, `bias_j` | kinematics + bias random walk `b_j - b_i` (15 rows) |
| `se23::CalibratedCombinedImuFactor` | `state_i`, `bias_i`, `state_j`, `bias_j`, `calib (Rn(26))`, `gravity (Rn(3))` | kinematics + 26-DoF calibration + gravity + thermal bias walk (15 rows) |
| `se23::GravityFrameImuFactor` | `state_i`, `state_j`, `bias`, `R_g (SO3)` | interval with free gravity direction (9 rows) |
| `se23::ScaleGravityImuFactor` | `state_i`, `state_j`, `bias`, `s (Rn(1))`, `R_g (SO3)` | DM-VIO interval with free scale and gravity (9 rows) |
| `sgal3::ImuFactor` | `state_i (SGal3)`, `state_j (SGal3)`, `bias (Rn(6))` | kinematics + time residual (10 rows) |
| `sgal3::CombinedImuFactor` | `state_i`, `bias_i`, `state_j`, `bias_j` | kinematics + bias random walk + time residual (16 rows) |

Companions: `GyroSeries`, `GyroDelta`, `GyroOptions`, `GyroError`, plus
`ImuPreintegration`, `ImuParameters`, `ImuSensorReadings`, `ImuMeasurement`,
`SpeedAndBias`, `ImuCalibrationRef`, `ImuError`, `PreintegrationError`
(re-exported from `apex_sensor_models::imu`).

## 5. LiDAR — [chapter](./lidar.md)

| Type | Blocks | Residual |
|---|---|---|
| `LidarMapPlaneFactor<G>` | `X (G)`, `T_SL (SE3)` | one point against one map plane (internally whitened) |
| `LidarMapPlanesFactor<G>` | `X (G)` | whole sweep's `PlaneMatch` list, `accumulate_normal` (internally whitened) |
| `LidarPlaneBundleFactor<G>` | `X_1..X_m (G)` | one plane over frames, plane eliminated (internally whitened) |
| `LidarPlaneMomentFactor<G>` | `X_1..X_m (G)` | `Moments` compressed `4·frames + 4` residual (internally whitened) |
| `LidarSubmapFieldFactor<G, F>` | `X_a (G)`, `X_k (G)`, `T_SL (SE3)` | scan against submap field (internally whitened) |
| `SubmapAlignmentFactor<G, F>` | `X_a (G)`, `X_b (G)` | submap alignment against submap field (internally whitened) |
| `IcpFactor<G, F>` | `T_WA (G)`, `T_WB (G)` | scan vs reference `DistanceField` (incl. `LidarPlaneFactor<G>`, internally whitened) |
| `LidarEdgeFactor<G>` | `T_WA (G)`, `T_WB (G)` | scan vs reference edges (internally whitened) |
| `GicpFactor<G>` | `T_wr (G)`, `p_body (Rn(3))` | precomputed $C^{-1/2}$ GICP residual (internally whitened) |
| `PointToPlaneFactor<G>` | `X (G)`, `p_body (Rn(3))` | unwhitened point-to-plane residual |
| `PoseToPointFactor<G>` | `X (G)`, `p_body (Rn(3))` | unwhitened point-to-point residual |
| `LidarExtrinsicFactor<G = SE3>` | `X (G)` | point-to-plane extrinsic via `ref_pose` (internally whitened) |
| `PlaneExtrinsicFactor<G = SE3>` | `X (G)` | point-to-plane extrinsic (internally whitened) |
| `LineExtrinsicFactor<G = SE3>` | `X (G)` | 3-D point-to-line extrinsic (internally whitened) |

Companions & aliases: `Plane`, `PrecomputedPlane`, `LidarPointChain`, `PlaneMatch`,
`DistanceField`, `LidarPlaneFactor<G>`, `Moments` (`apex_sensor_models::lidar`).

## 6. Range and bearing — [chapter](./ranging.md)

| Type | Blocks | Residual |
|---|---|---|
| `PosePoseRangeFactor<G: HasTranslation3 = SE3>` | `X_i (G)`, `X_j (G)` | distance $\|t_i - t_j\| - d_{\text{meas}}$ |
| `PosePointRangeFactor<G: HasTranslation3 = SE3>` | `X (G)`, `p (Rn(3))` | distance $\|t - p\| - d_{\text{meas}}$ |
| `BearingRangeFactor<G: ActsOnPoints3>` | `X (G)`, `p (Rn(3))` | 3-D direction + 1-D range (4 rows) |
| `BearingFactor<G: ActsOnPoints3>` | `X (G)`, `p (Rn(3))` | 2-D tangent-plane bearing residual (internally whitened) |

## 7. Motion models — [chapter](./motion.md)

| Type | Blocks | Residual |
|---|---|---|
| `NonholonomicFactor<G: HasVelocity>` | `state (G)` | 2-D body velocity $[v_y, v_z]$ |
| `NonholonomicExtrinsicFactor<G: HasRotation = SO3>` | `R_vs (G)`, `l (Rn(1))` | 4-D nonholonomic extrinsic residual (internally whitened) |
| `PlanarMotionFactor<G: HasRotation + HasTranslation3 = SE3>` | `pose (G)` | 3-D height + roll/pitch tilt |
| `ZeroVelocityFactor<G: HasVelocity>` | `state (G)` | 3-D world velocity $v_{\text{world}}$ |
| `ZeroAngularRateFactor` | `bias (Rn(6))` | 3-D gyro bias residual $\omega_{\text{meas}} - b_g$ |

## 8. Navigation — [chapter](./navigation.md)

| Type | Blocks | Residual |
|---|---|---|
| `GpsFactor<G = SE3, F = G>` | `T_WS (G)`, `T_GW (F)` | GNSS position with antenna offset (internally whitened) |
| `GpsAsyncFactor<G = SE3, F = SE3>` | `T_WS (G)`, `sb_k (Rn(9))`, `T_GW (F)` | IMU-propagated async GNSS position (internally whitened) |
| `GpsVelocityFactor<V: Velocity3 = Rn>` | `v_or_state (V)` | 3-D velocity $v - v_{\text{meas}}$ |
| `PseudorangeFactor<P: Position3 = Rn>` | `pos (P)`, `clock_bias (Rn(1))` | 1-D raw GNSS pseudorange |
| `DopplerFactor<P = Rn, V = Rn>` | `pos (P)`, `vel (V)` | 1-D raw GNSS Doppler range rate |
| `DopplerStateFactor<G: Position3 + Velocity3 = SE23>` | `state (G)` | 1-D coupled-state GNSS Doppler range rate |
| `BarometricFactor<G: HasTranslation3 = SE3>` | `pose (G)`, `bias (Rn(1))` | 1-D barometric altitude |
| `AttitudeFactor<G: HasRotation = SE3>` | `pose (G)` | 3-D (rank-2) gravity/magnetometer direction |

Traits: `Position3`, `Velocity3`.

## 9. Marginalization — [chapter](../marginal/prior-factor.md)

| Type | Blocks | Residual |
|---|---|---|
| `MarginalPriorFactor` | one or more | linear container over a marginalized set (internally whitened) |
| `MarginalPriorFactorT<G: LieGroup>` | one or more, all on `G` | monomorphized container with chart fixed at compile time (internally whitened) |

## 10. Decorators — [chapter](./decorators.md)

| Type | What it does |
|---|---|
| `AggregateFactor` | compresses many factors into one exact block (internally whitened) |
| `ProjectedFactor<F>` | projects a Jacobian onto well-constrained directions |
| `HeldBlocks<F>` | holds some blocks at fixed parameter values |
| `RightOffset<F, G: ConstDoF>` | evaluates one block at $X \cdot \Delta$ |

Companion: `AggregatePart`.

## 11. The count

<div class="apx-table">
<span class="apx-title">The families, by size</span>

| Family | Concrete `Factor` types | Chapter |
|---|---:|---|
| visual geometry | 19 | [geometry](./visual-geometry.md) |
| visual photometric | 4 | [photometric](./visual-photometric.md) |
| LiDAR | 14 | [LiDAR](./lidar.md) |
| pose and priors | 8 | [pose](./pose.md) |
| navigation | 8 | [navigation](./navigation.md) |
| IMU | 7 | [IMU](./imu.md) |
| motion models | 5 | [motion](./motion.md) |
| range and bearing | 4 | [ranging](./ranging.md) |
| decorators (1 factor + 3 wrappers) | 4 | [decorators](./decorators.md) |
| marginalization | 2 | [prior factor](../marginal/prior-factor.md) |
| **total** | **75** | |

</div>

## 12. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a catalogue is an index, not a decision</span>

Every type here is a tool, and none of them is right by default. The choice
between `InverseDepthFactor` and `InverseDepthBearingFactor` is a choice
about the camera model and the state formulation; the choice between
`LidarMapPlanesFactor` and `LidarPlaneMomentFactor` is a choice about
whether the individual point weights matter; the choice between `NoiseModel::null()`
and an external noise model depends on `whitens_internally()`. Reading the
catalogue is how you find the candidates; the family chapters are how you
choose between them.

</div>

<div class="apx-note">
<span class="apx-title">Note — the crate's own API list</span>

The authoritative list is `cargo doc`; this page is a map of it. The two can
drift — a new factor type will appear in the API docs before it appears
here — and the crate's own `doc/factor-catalog.md` at the repository root
serves the same purpose for the older documentation surface.

</div>

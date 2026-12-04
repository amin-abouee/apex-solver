# Visual Factors: Geometry

The visual family is the largest in the crate: **19** geometric factor types
(plus 4 photometric types in the next chapter, and the `RegularDepthFactor` /
`OneSidedDepthFactor` aliases) covering the ways a camera or epipolar constraint
can constrain an unknown. They differ in three choices — the unknown's
parameterization, the measurement's representation, and which variables are
connected — and this chapter organizes them by those choices.

## 1. The parameterization of the unknown

A landmark in the world can be parameterized in three ways:

<div class="apx-table">
<span class="apx-title">Point parameterizations</span>

| Type | Unknown | Good for |
|---|---|---|
| `ProjectionFactor`, `StereoFactor`, `HomogeneousPointFactor` | 3-D point (`Rn(3)`) or 4-D homogeneous point (`Rn(4)`) | Euclidean or projective scenes; `HomogeneousPointFactor` is a unary 3-D position prior on `[x, y, z, w]` |
| `InverseDepthFactor` | `[u, v, d]` (`Rn(3)`) anchored in `pose_i` | points in front of the host camera (`d > 0`) |
| `InverseDepthPlaneFactor`, `InverseDepthBearingFactor`, `InverseRangeProjectionFactor`, `StereoInverseRangeFactor` | inverse range $\rho = 1/r$ (`Rn(1)`) along a fixed unit ray | visual-inertial graphs where points may approach infinity ($\rho \to 0$) |

</div>

Inverse range $\rho = 1/r$ is the workhorse of visual-inertial SLAM: the unknown
stays bounded near $\rho = 0$ even for very distant landmarks.
`InverseDepthBearingFactor`, `InverseRangeProjectionFactor`, and
`StereoInverseRangeFactor` project the **homogeneous point $\rho\,\mathbf{P}$**
so residuals and Jacobians stay finite and smooth **through $\rho = 0$** (optical
infinity), penalizing only non-finite $\rho$. Pair them with
`InverseRangeBarrierFactor` when $\rho < 0$ must be discouraged. (By contrast,
`InverseDepthPlaneFactor` still treats $\rho \le 0$ as a flat
`CHEIRALITY_BASE_PENALTY` with zero Jacobian.)

## 2. The measurement

Four representations coexist, and the crate keeps their units separate:

- **pixels** — `ProjectionFactor`, `SmartProjectionFactor`, `StereoFactor`,
  `InverseDepthFactor`, `InverseRangeProjectionFactor`,
  `StereoInverseRangeFactor`, `ExtrinsicProjectionFactor`,
  `TimeOffsetProjectionFactor`, `RigProjectionFactor`, and
  `ReferenceProjectionFactor`; they project through a `CameraModel` from
  `apex_sensor_models::camera`;
- **depth** — `DepthFactor` (`RegularDepthFactor`, `OneSidedDepthFactor`); takes
  no camera model and constrains camera-frame $z$ depth directly;
- **unit bearings** — `InverseDepthBearingFactor`, `InverseDepthPlaneFactor`,
  and `BearingReprojectionFactor`;
- **epipolar relative pose** — `EssentialMatrixFactor`,
  `EssentialMatrixConstraint`, and `SampsonEssentialFactor`, each over a single
  relative pose block $T_{21}$.

<div class="apx-widget" data-widget="epipolar" data-title="The epipolar constraint, and its residual" data-foot="Move a correspondence off the epipolar line and watch the Sampson distance the estimators threshold."></div>

## 3. The factors, by job

<div class="apx-table">
<span class="apx-title">The geometric visual family (19 factors)</span>

| Factor | Blocks | Residual (dim, whitening) |
|---|---|---|
| `ProjectionFactor<CAM, OP, G = SE3>` | selected by `OP`: `pose (G)`, `landmarks (Rn(3N))`, `K` | $\pi_K(T \odot p_i) - uv_i$ (`2N`, external `NoiseModel`) |
| `SmartProjectionFactor<CAM, G = SE3>` | `N` poses `[T_0..T_{N-1}]` (`G`: `ActsOnPoints3`) | structure-less Schur reprojection (`2N`, `whitens_internally() == true`) |
| `StereoFactor<G = SE3>` | `pose (G)`, `point (Rn(3))` | rectified stereo `(u_L, u_R, v)` (`3`, external `NoiseModel`) |
| `HomogeneousPointFactor` | `hp (Rn(4))` `[x, y, z, w]` | $W(p_{\text{meas}} - hp_{0:3}/w)$ (`3`, `whitens_internally() == true`) |
| `DepthFactor<ONESIDED, G = SE3>` | `T_WS (G)`, `hp_W (Rn(4))`, `T_SC (SE3)` | $\sqrt{\text{info}}(z_{\text{meas}} - p_{\text{cam},z})$ (`1`, `whitens_internally() == true`) |
| `InverseDepthFactor<CAM, G = SE3>` | `pose_i (G)`, `[u, v, d] (Rn(3))`, `pose_j (G)` | $\pi(\text{pose}_j\,\text{pose}_i^{-1} \pi^{-1}(u,v)/d) - uv_{\text{meas}}$ (`2`, external) |
| `InverseDepthPlaneFactor<G>` | `host (G)`, `obs (G)`, `T_bc (SE3)`, `ρ (Rn(1))` | tangent-plane projection on bearing (`2`, `whitens_internally() == true`) |
| `InverseDepthBearingFactor<G>` | `host (G)`, `obs (G)`, `T_bc (SE3)`, `ρ (Rn(1))` | $S\,E(m_{\text{obs}})^\top(n(\rho P) - m_{\text{obs}})$ (`2`, `whitens_internally() == true`) |
| `InverseRangeProjectionFactor<G, CAM>` | `host (G)`, `obs (G)`, `T_b0`, `T_b1`, `ρ`, `K` | $\sigma^{-1}(\pi_K(\rho P) - uv)$ (`2`, `whitens_internally() == true`) |
| `StereoInverseRangeFactor<CAM>` | `T_b0 (SE3)`, `T_b1 (SE3)`, `ρ (Rn(1))`, `K` | same-instant stereo $\sigma^{-1}(\pi_K(\rho P) - uv)$ (`2`, `whitens_internally() == true`) |
| `InverseRangeBarrierFactor` | `ρ (Rn(1))` | $\min(\rho, 0)/\sigma$ (`1`, `whitens_internally() == true`) |
| `BearingReprojectionFactor<G = SE3>` | `T_wc (G)` (**camera-in-world**) | $b_i \times (q_i / \|q_i\|)$ with $q_i = T_{wc}^{-1}\odot p_i$ (`3N`, external) |
| `EssentialMatrixFactor<G = SE3>` | `T_21 (G)` (`HasRotation + HasTranslation3`) | $p_{2,i}^\top [t/\|t\|]_\times R\,p_{1,i}$ (`N`, external) |
| `EssentialMatrixConstraint<G = SE3>` | `T_21 (G)` (`HasRotation + HasTranslation3`) | $[\mathrm{Log}(R_E^\top R);\ t/\|t\| - u_E]$ (`6`, external) |
| `SampsonEssentialFactor<G = SE3>` | `T_21 (G)` (`HasRotation + HasTranslation3`) | first-order Sampson distance (`N`, external) |
| `ExtrinsicProjectionFactor<CAM, G = SE3>` | `T_WB (G)`, `T_BC (SE3)`, `p_world (Rn(3))` | $\pi((T_{WB} T_{BC})^{-1}\odot p_w) - uv$ (`2`, external) |
| `TimeOffsetProjectionFactor<CAM, G = SE23>` | `state (G)`, `T_BC (SE3)`, `p_world`, `t_d (Rn(1))` | $\pi((T_{WB}(t+t_d) T_{BC})^{-1}\odot p_w) - uv$ (`2`, external) |
| `RigProjectionFactor<CAM, G = SE3>` | `T_c0_w (G)`, `T_ci_c0 (SE3)`, `K` | $\pi_K(T_{c_i c_0}\odot(T_{c_0 w}\odot p_w)) - uv_i$ (`2N`, external) |
| `ReferenceProjectionFactor<CAM, G = SE3>` | `T_c0_w (G)`, `K` | $\pi_K(T_{c_0 w}\odot p_w) - uv_i$ (`2N`, external) |

</div>

## 4. Algorithms and edge cases of the core & new factors

### `ProjectionFactor` and `SmartProjectionFactor`
- **`ProjectionFactor<CAM, OP, G = SE3>`** transforms world points via `pose.act(&p_w)` (world-to-camera $p_{\text{cam}} = R p_w + t$) and projects through `CAM`. When `OP::INTRINSIC` is active and `CAM::try_from` fails for the trial intrinsics, it falls back to its stored `camera` and increments `intrinsics_fallback_count()`. Only `ProjectionError::PointBehindCamera` triggers a smooth depth-deficit barrier; other `ProjectionError` variants emit zero residual and zero Jacobian.
- **`SmartProjectionFactor<CAM, G = SE3>`** eliminates the 3-D point inside `linearize`: it triangulates $p^*$ by DLT plus up to 5 Gauss–Newton refinement steps, evaluates $A_i = \sigma_i^{-1}(\partial uv_i / \partial \text{pose}_i)$ and $B_i = \sigma_i^{-1}(\partial uv_i / \partial p)$, and forms the exact Schur-reduced Jacobian $J(i, j) = \delta_{ij} A_i - B_i (\sum_k B_k^\top B_k)^{-1} B_j^\top A_j$. It reports `TriangulationStatus` (`Ok`, `RankDeficient`, `CheiralityViolation`, `InvalidProjection`).

### `HomogeneousPointFactor` and `DepthFactor`
- **`HomogeneousPointFactor`** is a **unary** constraint on `hp = [x, y, z, w] ∈ Rn(4)` with $e = W(p_{\text{meas}} - hp_{0:3}/w)$ and $\partial e/\partial hp = -W[I_3 \mid -p_{\text{est}}]/w$. When $|w| < 10^{-12}$, all three rows return `CHEIRALITY_BASE_PENALTY` ($10^4$) with zero Jacobian.
- **`DepthFactor<ONESIDED, G = SE3>`** projects into the camera via $p_{\text{cam}} = T_{SC}^{-1}\odot(T_{WS}^{-1}\odot(hp_W[0:3]/w))$ and scores $\sqrt{\text{info}}(z_{\text{meas}} - p_{\text{cam},z})$. When `ONESIDED = true` and $p_{\text{cam},z} > z_{\text{meas}}$, both residual and Jacobian are zeroed; $|w| < 10^{-16}$ also zeroes residual and Jacobian.

### Homogeneous inverse-range factors and `InverseRangeBarrierFactor`
- **`InverseDepthBearingFactor<G: RigidPose>`**, **`InverseRangeProjectionFactor<G: RigidPose, CAM>`**, and **`StereoInverseRangeFactor<CAM>`** form the unnormalized camera-frame point $\rho P$:
  - `InverseDepthBearingFactor`: $P_h = R_{bc}^\top\big(R_i^\top(R_k(R_{bc} m_{\text{host}} + p_{bc}\rho) + (p_k - p_i)\rho) - p_{bc}\rho\big)$, normalized to $n = P_h/\|P_h\|$ and projected onto the 2-D tangent plane $E(m_{\text{obs}})$: $r = S\,E^\top(n - m_{\text{obs}})$. Only non-finite $\rho$ triggers `INFEASIBLE_RANGE_PENALTY` (`4.0`); $\|P_h\| < 10^{-16}$ zeroes residual and Jacobian.
  - `InverseRangeProjectionFactor` and `StereoInverseRangeFactor` feed $P_h$ into `CAM::project` (`r = (1/\sigma)(\pi_K(P_h) - uv)`), using `camera.projection_deficit(&P_h)` for a smooth out-of-domain barrier.
- **`InverseRangeBarrierFactor`** attaches to `ρ ∈ Rn(1)` with residual $r = \min(\rho, 0)/\sigma$ (`0` and `J = 0` for $\rho \ge 0$, `ρ/σ` and `J = 1/σ` for $\rho < 0$), yielding a $C^1$ penalty $\tfrac{1}{2}(\rho/\sigma)^2$ against negative inverse range while staying zero for $\rho \ge 0$.

### `BearingReprojectionFactor` (camera-in-world $T_{wc}$)
`BearingReprojectionFactor<G: ActsOnPoints3 = SE3>` optimizes a **camera-in-world** pose `T_wc` (`params[0]`) against fixed world points $p_i$ and validated unit bearings $b_i$:

$$
q_i = T_{wc}^{-1} \odot p_i, \qquad n_i = \frac{q_i}{\|q_i\|}, \qquad e_i = b_i \times n_i \in \mathbb{R}^3.
$$

The Jacobian chains $\partial e_i / \partial q_i = [b_i]_\times (I_3 - n_i n_i^\top)/\|q_i\|$ with `into_anchor(&T_wc, p_i)`. When $\|q_i\| < 10^{-12}$, it writes `DEGENERATE_RESIDUAL = [1/√2, 1/√2, 0]` and zeroes the Jacobian. Because $b_i \times (-n_i) = 0$ as well, this factor does **not** enforce cheirality on its own.

### Epipolar factors: `EssentialMatrixFactor`, `EssentialMatrixConstraint`, `SampsonEssentialFactor`
All three take **one** relative-pose block $T_{21} \in G$ (`G: HasRotation + HasTranslation3 = SE3`):

- **`EssentialMatrixFactor`** evaluates $r_i = p_{2,i}^\top [u]_\times R\,p_{1,i}$ with $u = t/\|t\|$; if $\|t\| < \epsilon$, it writes `1.0` and zeroes the Jacobian.
- **`EssentialMatrixConstraint`** evaluates the 6-D rank-5 pose-graph edge $[\mathrm{Log}(R_E^\top R);\ t/\|t\| - u_E]$.
- **`SampsonEssentialFactor`** evaluates the first-order geometric epipolar error over unit bearings $(b_{1,i}, b_{2,i})$ with $E = [t]_\times R$:
  $$
  g_1 = (I - b_1 b_1^\top) E^\top b_2, \qquad
  g_2 = (I - b_2 b_2^\top) E\,b_1, \qquad
  r_i = \frac{b_2^\top E\,b_1}{\sqrt{\|g_1\|^2 + \|g_2\|^2}}.
  $$
  Because $r_i$ is **exactly scale-invariant** in $\|t\|$, $J^\top J$ has a rank-1 nullspace along $t$; solve it with Levenberg–Marquardt (or add a scale prior), not plain Gauss–Newton. Zero translation ($\|t\| < 10^{-12}$) emits `1.0` with zero Jacobian; points at the epipole ($\text{denom} < 10^{-12}\|t\|$) emit `0.0` with zero Jacobian.

### Multi-camera rig calibration: `RigProjectionFactor` and `ReferenceProjectionFactor`
Used together for intrinsic + extrinsic target calibration across a synchronized camera rig:

- **`ReferenceProjectionFactor<CAM, G = SE3>`** connects `[T_c0_w (G), K (Rn(INTRINSIC_DIM))]` for the reference camera $c_0$, evaluating $\pi_K(T_{c_0 w}\odot p_w) - uv_i$.
- **`RigProjectionFactor<CAM, G = SE3>`** connects `[T_c0_w (G), T_ci_c0 (SE3), K (Rn(INTRINSIC_DIM))]` for secondary camera $c_i$, evaluating $\pi_K(T_{c_i c_0}\odot(T_{c_0 w}\odot p_w)) - uv_i$.

Unlike `ProjectionFactor`, if `CAM::try_from` rejects a trial intrinsic vector, both factors fill `residual` with **`NaN`** and `jacobian` with `0.0` so Levenberg–Marquardt rejects the step instead of falling back to stale intrinsics.

## 5. Worked example

A stereo rig observing a landmark: the point is anchored in the host camera's
frame with an inverse range $\rho$ along its unit ray; the observation in the
other camera is a bearing (`InverseDepthBearingFactor`) or pixel
(`InverseRangeProjectionFactor`). When both observations come from the same
keyframe, the body state cancels completely in `StereoInverseRangeFactor`, leaving
only `[T_b0, T_b1, ρ, K]`. Adding `InverseRangeBarrierFactor` on $\rho$ keeps
the point in front of the host camera while leaving $\rho \ge 0$ unpenalized.

## 6. The catch

<div class="apx-warning">
<span class="apx-title">Warning — pixels and bearings are not interchangeable</span>

A pixel measurement belongs to a calibrated camera; a bearing measurement
belongs to the camera's frame. Mixing them in one graph means the residuals
live in different units, the thresholds mean different things, and a single
Huber scale cannot serve both. Keep note too of pose direction: `ProjectionFactor`
uses world-to-camera $T_{cw}$, whereas `BearingReprojectionFactor` uses
camera-in-world $T_{wc}$.

</div>

<div class="apx-note">
<span class="apx-title">Note — the depth parameterization follows the camera's frame</span>

`InverseDepthFactor` measures depth along the **optical axis**; the inverse-range
family measures inverse *range* along the *ray*. On the axis they agree; at
the rim of a fisheye they differ by $1/\cos\theta$ and diverge.

</div>

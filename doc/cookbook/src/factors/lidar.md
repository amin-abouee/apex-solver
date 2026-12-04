# LiDAR Factors

The LiDAR family is where a solver earns its keep: a sweep brings tens of
thousands of points, and a factor per point would be a factor graph with tens
of thousands of blocks. The crate's answer is a family of factors that take
*many* points at once, with the point-to-plane geometry compressed into a
handful of rows. This chapter is the family, its two topologies, and the
compression that makes it possible.

## 1. Two topologies, deliberately

<div class="apx-table">
<span class="apx-title">The LiDAR module's structure (14 concrete factors)</span>

| Family / Type | Blocks | Residual & whitening |
|---|---|---|
| `IcpFactor<G, F>` (incl. `LidarPlaneFactor<G>`) | `[T_WA (G), T_WB (G)]` | `field(p_A) / (σ · ‖∇field(p_A)‖)` (`whitens_internally() == true`) |
| `LidarEdgeFactor<G>` | `[T_WA (G), T_WB (G)]` | point-to-edge distance (`whitens_internally() == true`) |
| `PointToPlaneFactor<G>`, `PoseToPointFactor<G>` | `[X (G), p_body (Rn(3))]` | unwhitened point-to-plane / point-to-point (`whitens_internally() == false`) |
| `GicpFactor<G>` | `[T_wr (G), p_body (Rn(3))]` | precomputed $C^{-1/2}(X\odot p_{\text{body}} - p_{\text{target}})$ (`whitens_internally() == true`) |
| `LidarMapPlaneFactor<G>` | `[X (G), T_SL (SE3)]` | point-to-map-plane (`whitens_internally() == true`) |
| `LidarMapPlanesFactor<G>` | `[X (G)]` | whole sweep's `PlaneMatch` list, `accumulate_normal` in 512-row chunks (`whitens_internally() == true`) |
| `LidarPlaneBundleFactor<G>` | `[X_1..X_m (G)]` | plane eliminated across frames (`whitens_internally() == true`) |
| `LidarPlaneMomentFactor<G>` | `[X_1..X_m (G)]` | `Moments` baked in, plane eliminated, `4·frames + 4` rows (`whitens_internally() == true`) |
| `LidarSubmapFieldFactor<G, F>` | `[X_a (G), X_k (G), T_SL (SE3)]` | submap occupancy field (`whitens_internally() == true`) |
| `SubmapAlignmentFactor<G, F>` | `[X_a (G), X_b (G)]` | submap-to-submap field (`whitens_internally() == true`) |
| `LidarExtrinsicFactor<G = SE3>`, `PlaneExtrinsicFactor<G = SE3>`, `LineExtrinsicFactor<G = SE3>` | `[X (G)]` | LiDAR extrinsic calibration (`whitens_internally() == true`) |

</div>

`PointToPlaneFactor` and `PoseToPointFactor` are the only two LiDAR factors with
`whitens_internally() == false` (taking an external `NoiseModel`); the other
12 factors whiten internally and require `NoiseModel::null()`.
`PrecomputedPlane::new` and `lidar_plane_factor_isotropic` return `FactorResult`,
rejecting non-finite points or degenerate normals ($\|\mathbf{n}\| \le 10^{-12}$).
`GicpFactor` precomputes its square-root information $C^{-1/2}$ from
$C = C_{\text{target}} + R_{\text{hint}} C_{\text{body}} R_{\text{hint}}^\top$
(clamping eigenvalues at `MIN_EIGENVALUE = 1e-9`) at construction.

The two-pose family treats a measurement as a relation between two poses; the
pose-and-point family treats the point as an unknown in the graph. The
module's own comment calls the coexistence deliberate: the two answer
different questions, and a consumer that registers both must be clear about
which is which.

## 2. The plane factors

The workhorse is a point-to-plane residual:

$$
r_k = \frac{\mathbf{n}_k^\top (X \odot \mathbf{s}_k) + d_k}{\sigma_k},
$$

where $\mathbf{s}_k$ is the point in the body frame, $(\mathbf{n}_k, d_k)$ the
map plane, and $\sigma_k$ the match's uncertainty.

<div class="apx-table">
<span class="apx-title">The plane family</span>

| Factor | Shape |
|---|---|
| `LidarMapPlaneFactor` | one point against one map plane |
| `LidarMapPlanesFactor` | a whole sweep's matches in one factor — `PlaneMatch` list, one block on the pose |
| `LidarPlaneBundleFactor` | one plane over several frames, the plane eliminated |
| `LidarPlaneMomentFactor` | the same, with each frame's points summarized by their moments |
| `PrecomputedPlane`, `Plane`, `LidarPointChain`, `Moments` (`apex_sensor_models::lidar`) | shared plane types, moment accumulator, and point-chain helper |

</div>

<div class="apx-widget" data-widget="plane-fit" data-title="From points to a plane" data-foot="Add points to a voxel and watch the normal lock in; the smallest eigenvalue is the residual thickness."></div>

## 3. The moment compression

`LidarPlaneMomentFactor` is Voxel-SLAM's local-mapping factor, and the
interesting part is its algebra. A frame's points reach the world affinely,
$\mathbf{w}_k = A\mathbf{s}_k + \mathbf{b}$, so the frame's total squared
distance to the plane is a quadratic form in the moments:

$$
\sum_k (\mathbf{n}^\top\mathbf{w}_k + d)^2 = \mathbf{c}^\top M\mathbf{c},
\qquad
M = \sum_k \tilde{\mathbf{s}}_k\tilde{\mathbf{s}}_k^\top .
$$

Centring on the frame's mean $\boldsymbol{\mu}$ kills the cross term, and the
sum splits into a spread term and a mean term:

$$
(A^\top\mathbf{n})^\top S(A^\top\mathbf{n}) + N\,(\mathbf{n}^\top(A\boldsymbol{\mu}+\mathbf{b})+d)^2 ,
$$

with $S$ the centred scatter. Writing $S = LL^\top$, the frame contributes
**four** rows:

$$
\left[\,L^\top A^\top\mathbf{n}\;;\;\sqrt{N}\,(\mathbf{n}^\top(A\boldsymbol{\mu}+\mathbf{b})+d)\,\right]/\sigma ,
$$

whatever the number of points. A leaf carrying 100 000 mapped points
contributes the same four rows per participating frame as one with five.

The plane itself is eliminated — re-fit on every evaluation — which is what
makes the factor's Jacobian exact rather than a linearization about a stale
plane: at the optimum, the derivative through the plane parameters vanishes
(the envelope theorem), so the gradient of the reduced cost is exact.

Two details make the compression usable. First, the moments are **centred** on
the frame's mean: the raw $4 \times 4$ moment matrix of points tens of metres
away spans ten orders of magnitude, and a square root of it is accurate only
to about $10^{-4}$ relative — residuals in the thousands for a plane whose true
cost is around $10^{-2}$. Second, world points of frames already outside the
window ("fixed" frames) contribute the same four residuals with $A = I$,
$b = 0$ and **no Jacobian**, so a frame that has left the window still
constrains the plane.

## 4. Why the action is affine

Every factor that moves a body-frame point into the world needs
$\partial(X\odot\mathbf{s})/\partial X$. The crate computes it from four
group-action evaluations:

$$
\frac{\partial (X\odot\mathbf{s})}{\partial X}
= J(\mathbf{0}) + \sum_j s_j\left(J(\mathbf{e}_j) - J(\mathbf{0})\right),
$$

using the fact that the action's Jacobian is affine in the point for every
group that acts on points. One formula, every group, four evaluations per
factor rather than per point.

## 5. Distance fields and submap fields

Two factors work against a *field* rather than against discrete planes:

- **`IcpFactor<G, F>`** (with the `DistanceField` trait) registers a scan
  against a reference frame's field with residual
  $\text{field}(\mathbf{p}_A) / (\sigma_{\text{measurement}} \cdot \|\nabla \text{field}(\mathbf{p}_A)\|)$.
- **`LidarSubmapFieldFactor`** and **`SubmapAlignmentFactor`** evaluate a
  log-odds submap field $L(\mathbf{p})$. When constructed with
  `with_occupancy_weighting` (backed by `occupancy_sigma`), they scale each
  observation by $L(\mathbf{p}) / \sqrt{L_{\min}^2/9 + \sigma_d^2 \|\nabla L\|^2}$,
  turning a log-odds level set into an approximate metric distance.

## 6. Extrinsic calibration factors (`factors::lidar::extrinsic`)

Three single-block (`params[0]: X ∈ G`, `G: ActsOnPoints3 = SE3`), zero-allocation,
internally-whitened factors calibrate a LiDAR extrinsic transform:

- **`LidarExtrinsicFactor<G = SE3>`** transforms a world plane $(n_w, d_w)$ into a
  fixed `ref_pose` at construction ($n_{\text{ref}} = R_{\text{ref}}^\top n_w$,
  $d_{\text{ref}} = n_w^\top t_{\text{ref}} + d_w$) and evaluates
  $r = \sigma^{-1}\big(n_w^\top(\text{ref\_pose}\odot(X\odot p_{\text{target}})) + d_w\big) \in \mathbb{R}$.
- **`PlaneExtrinsicFactor<G = SE3>`** directly penalizes
  $r = \sigma^{-1}\big(n_{\text{dst}}^\top(X\odot p_{\text{src}}) + d_{\text{dst}}\big) \in \mathbb{R}$
  against a destination `Plane`.
- **`LineExtrinsicFactor<G = SE3>`** projects a source point's offset from a
  destination line $(q_{\text{dst}}, d_{\text{dst}})$ onto the plane
  orthogonal to the unit line direction:
  $r = \sigma^{-1}(I_3 - d_{\text{dst}} d_{\text{dst}}^\top)(X\odot p_{\text{src}} - q_{\text{dst}}) \in \mathbb{R}^3$.

## 7. Worked example

A sweep with 4 000 matches against the map's planes. `LidarMapPlanesFactor`
takes the `PlaneMatch` list and the pose, and produces 4 000 rows with one
block — the whole sweep in one residual block, with the Jacobian accumulated
in 512-row chunks so the matrix is never materialized. The odometry's problem
therefore has one block per sweep rather than one per point, and the
per-iteration linearization cost is bounded by the sweep count, not the point
count.

## 8. The catch

<div class="apx-warning">
<span class="apx-title">Warning — the moment compression changes what the residual means</span>

Four rows per frame are not four measurements; they are a *summary* of
thousands, with the summary's own weighting (the centred scatter). A factor
consumer that wants to weight individual points differently — by range, by
incidence angle, by a learned quality — cannot use the moment factor, and
must use the point-level one and pay the cost. The compression is a
*modelling* choice about which points matter, not a numerical trick.

</div>

<div class="apx-note">
<span class="apx-title">Note — whitening inside the LiDAR factors</span>

Twelve of the fourteen LiDAR factors apply their own weighting (GICP's combined
point covariance, `1/σ` on plane/edge/extrinsic residuals, the occupancy field's
gradient-scaled weight, or the moment factor's $\sigma$) and therefore declare
`whitens_internally() -> true`. Register those twelve with `NoiseModel::null()`;
only `PointToPlaneFactor` and `PoseToPointFactor` take an external `NoiseModel`
(chapter [Noise Models](../core/noise.md)).

</div>

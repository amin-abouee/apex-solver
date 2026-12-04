# Common Utilities

A handful of small pieces are used by more than one factor family. They live
in `factors::common` rather than being re-derived per module, and this
chapter describes what each submodule provides and where the boundaries sit.

## 1. The module

<div class="apx-table">
<span class="apx-title">`factors::common`</span>

| Item | Visibility | Purpose |
|---|---|---|
| `math` | `pub` | `skew` (re-exported from `apex_manifolds::util`) and `tangent_basis` on $S^2$ |
| `cheirality` | `pub` | bounded depth-deficit penalty for points behind the camera (`CHEIRALITY_BASE_PENALTY`, `CHEIRALITY_DEPTH_SCALE`) |
| `group_point` | `pub` | moving points with `ActsOnPoints3` (`into_anchor`, `act_point`, `relative_point`) |
| `validate` | `pub` | parameter-block and constructor-input validators (`FactorResult`) |
| `conformance` | `#[cfg(test)] pub(crate)` | central finite-difference Jacobian parity & bit-parity harness across groups |
| `test_utils` | `#[cfg(test)] pub(crate)` | shared test helpers (`TestResult`, residual/Jacobian evaluation wrappers) |

</div>

(Scalar `sinc` and symmetric square-root inverse live in `apex_sensor_models::imu::math`,
not here.)

## 2. `math`

`factors::common::math` contains two geometric helpers:

- **`pub use apex_manifolds::util::skew;`** — builds $[\mathbf{v}]_\times$ with
  $\mathbf{v} \times \mathbf{w} = [\mathbf{v}]_\times \mathbf{w}$ from one
  canonical definition shared across the workspace.
- **`tangent_basis(n: &Vector3<f64>) -> SMatrix<f64, 3, 2>`** — constructs an
  orthonormal $3\times 2$ basis spanning the tangent plane $T_n(S^2)$ at a
  unit bearing $\mathbf{n}$ by crossing $\mathbf{n}$ with the coordinate axis
  least aligned with it ($\min_k |n_k|$) and normalizing both basis vectors. Used
  by `BearingFactor` and `InverseDepthBearingFactor`.

## 3. `cheirality`

A projection factor cannot evaluate a landmark that is behind the camera:
the projection is undefined, the depth is negative, and the "measurement" is
meaningless. Returning zero there would make an invalid configuration look
*optimal* — the optimizer would move the point behind the camera and stop.

Visual factors therefore emit a **bounded, strictly-decreasing-toward-validity
penalty** when a point violates `PointBehindCamera`:

- `CHEIRALITY_BASE_PENALTY = 1.0e4` (pixel-equivalent, chosen so the penalty
  dominates any plausible in-image residual);
- `CHEIRALITY_DEPTH_SCALE = 1.0e3` per metre of depth violation.

The penalty is large enough to push the solver back into the positive-depth
domain without introducing a $1/z$ singularity.

## 4. `group_point`

Factors generic over `G: ActsOnPoints3` (`SO3`, `SE3`, `SE23`, `Sim3`; max
`MAX_ACT_DOF = 9`) move points through $X \odot \mathbf{p}$ and $X^{-1} \odot \mathbf{p}$
using the group's own `act` and `inverse` Jacobians rather than re-deriving
manifold derivatives:

- `act_point(&group, &p) -> PointAct<G>` computes `world = X ⊙ p` and $\partial\text{world}/\partial X$.
- `into_anchor(&anchor, &p) -> AnchorChain<G>` computes `local = X⁻¹ ⊙ p`, $\partial\text{local}/\partial X$, and $\partial\text{local}/\partial p$.
- `relative_point(&a, &b, &p) -> RelativePoint<G>` chains $A^{-1} \odot (B \odot p)$ with all three Jacobians.

`SGal3` and `SE2` do **not** implement `ActsOnPoints3` (`SGal3::act` adds $t\mathbf{v}$,
which `inverse` does not undo; `SE2` acts in the plane).

## 5. `validate`

`factors::common::validate` is public so custom factors can reuse the crate's
typed registration and constructor checks (`FactorResult`):

- **Registration checks** (inside `Factor::validate_variables`):
  `expect_block_sizes`, `expect_uniform_blocks`, `expect_manifolds`,
  `expect_count`, `expect_manifold`, `expect_size`, `expect_dof`.
- **Constructor checks**:
  `expect_positive`, `expect_finite`, `expect_at_least`, `expect_group_dof`,
  `expect_image`, `expect_point_and_sigma`, `expect_unit_bearings` (`UNIT_TOLERANCE = 1e-9`).

## 6. `conformance` and `test_utils`

`conformance` (`#[cfg(test)]`) provides `Block`, `finite_diff_jacobian_parity`,
`max_jacobian_error`, and `bit_parity` so capability-generic factors can be
checked against central finite differences across every admitted group (`SO3`,
`SE3`, `SE23`, `Sim3`, `SGal3`). `test_utils` holds the thin wrappers that run
`linearize` in tests.

## 7. The catch

<div class="apx-warning">
<span class="apx-title">Warning — `cheirality` constants are scaled for pixel residuals</span>

`CHEIRALITY_BASE_PENALTY` (`1e4`) and `CHEIRALITY_DEPTH_SCALE` (`1e3`) are sized
for pixel-space residuals. A bearing-space or metric-space factor that used
them unscaled would apply a penalty orders of magnitude larger than its normal
residuals; scale or convert to the factor's own units when sharing the pattern.

</div>

<div class="apx-note">
<span class="apx-title">Note — the module's boundaries are deliberate</span>

Manifold derivatives stay in `apex-manifolds`, and sensor-specific helpers (such
as `sinc` and matrix square-root inverses) stay in `apex-sensor-models`. A
factor asks its group or sensor model for derivatives rather than duplicating
them here.

</div>

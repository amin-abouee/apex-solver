# Pose and Prior Factors

Some factors carry no sensor model at all. They express the *topology* or
intrinsic closure of a problem: this pose is relative to that one, this variable
is anchored here, this hand-eye transform conjugates one motion into another. They
are shared by every front end in the ecosystem. This chapter covers the eight
factors in `factors::pose`.

## 1. The family

<div class="apx-table">
<span class="apx-title">`factors::pose`</span>

| Type | Blocks | Residual |
|---|---|---|
| `BetweenFactor<T>` | two states (`T`) | relative state between two nodes |
| `PriorFactor<T>` | one state (`T`) | tangent-space anchor at a reference value |
| `EuclideanPriorFactor` | one `Rn` variable | ambient-space prior on parameters |
| `PoseRotationPrior<G: HasRotation = SE3>` | one pose (`G`) | 3-D rotation part only |
| `PoseTranslationPrior<G: HasTranslation3 = SE3>` | one pose (`G`) | 3-D translation part only |
| `Relative4DofFactor` | two `Rn(4)` nodes | position and heading, no roll or pitch |
| `HandEyeClosureFactor<G: ConstDoF = SE3>` | one transform (`G`) | hand-eye conjugation $A X = X B$, internally whitened |
| `RotationClosureFactor<G: HasRotation = SO3>` | $R_{sg}$ (`G`), $b_g$ (`Rn(3)`), $t_d$ (`Rn(1)`) | preintegrated gyro vs relative rotation, internally whitened |

</div>

## 2. Priors: two different things called "prior"

`PriorFactor` and `EuclideanPriorFactor` look interchangeable and are not.

**`PriorFactor`** is a **tangent-space anchor**: it penalizes the *difference*
between the variable and a reference value, measured on the manifold via
`BetweenFactor::linearize_wrt_second(prior, X)`:

$$
r = \log\!\left(X^{-1} \circ X_{\text{ref}}\right) \in \mathbb{R}^{d},
$$

with $d$ the variable's **DoF**, and the Jacobian
$J = \mathbf{J}_{\log} \cdot \mathbf{J}_{\text{between}}$. The residual vanishes if
and only if $X = X_{\text{ref}}$, and because the error lives in the tangent
space there is no quaternion double-cover ambiguity and the rotation and
translation are coupled the way the manifold couples them — a rotation of
$0.1$ rad is $0.1$ rad whatever the translation, and a translation of
$0.1$ m is $0.1$ m. (Because least squares minimizes $\|r\|^2$, the overall sign
is equivalent to $\log(X_{\text{ref}}^{-1}\circ X)$.)

**`EuclideanPriorFactor`** anchors an `Rn` variable's **parameters**: $r = x -
x_{\text{ref}}$ in ambient coordinates. It is the right tool for a vector
variable (a scale, a time offset, a 4-DoF pose node) and the wrong tool for a
pose, where the parameter difference is not the geometric difference. The
registration path *rejects* any other manifold: the factor is `Rn`-only by
construction, not by convention.

The crate's migration chapter records the 1.5-era change: `PriorFactor` became
the tangent-space anchor, generic over the manifold, and the ambient version
was split out as `EuclideanPriorFactor` (`Rn` only). Code written against the
old ambient `PriorFactor` must change — a pose prior and a parameter prior are
not the same measurement.

## 3. `BetweenFactor`

The pose-graph edge: a measurement of the relative pose between two states
$(T_i, T_j)$, applied in the tangent space via `T_j.between(T_i).compose(T_meas).log()`:

$$
r = \log\!\left(T_j^{-1} \circ T_i \circ T_{\text{meas}}\right),
$$

which equals $(x_i - x_j) + \Delta x_{\text{meas}}$ on $\mathbb{R}^n$.
The factor is generic over the group (`SE3`, `SE2`, `SO3`, `SO2`, `SE23`, `Sim3`,
`SGal3`, `Rn`) with static dispatch, and its analytic Jacobian chains
$\mathbf{J}_{\log} \cdot (\mathbf{J}_{\text{compose}} \cdot \mathbf{J}_{\text{between}})$
in that exact parenthesization. Residual dimensionality follows the group's DoF:
6 for `SE3` (`[ρ_x, ρ_y, ρ_z, θ_x, θ_y, θ_z]`), 3 for `SE2`, 3 for `SO3`.

The measurement carries its own information through the noise model, so the
same factor type serves a tight odometry edge and a loose loop closure — the
weights differ, not the type.

The convention: poses are world-to-camera in the ecosystem's VIO and CV code
(chapter 0), and the factor is indifferent as long as both poses and the
measurement use the same one. What is *not* indifferent is the order of the
two poses in the measurement, and the direction of the residual — both are
properties of the factor's documentation, and both are easy to get backwards.

## 4. `Relative4DofFactor`

A four-degree-of-freedom relative pose: position and heading, with roll and
pitch excluded. This is the factor the SLAM pose graph uses in the VIO stack,
because a visual-inertial odometry observes gravity — its roll and pitch do
not drift — so only position and the heading about gravity are free. A pose
graph that let a loop closure bend roll and pitch too would trade away what
the odometry knows for noise in the loop.

The factor works on **`Rn(4)` nodes** `[x, y, z, ψ]` rather than on poses:
the node's tilt is a *constant of the factor*, so the node's rotation is

$$
R_i = R_z(\psi_i)\,\mathrm{Tilt}_i ,
$$

and the residual is

```
r_t = R_iᵀ (p_j − p_i) − Δp      3 rows, expressed in node i's frame
r_ψ = wrap(ψ_j − ψ_i − Δψ)       1 row
```

Four rows in total. The factor's residual is **raw** — it is registered with
the noise model that whitens `[Δp (m), Δψ (rad)]`, so the two components carry
their own units and their own sigmas.

The VIO stack builds it exactly this way: the odometry edges carry a
`Relative4DofFactor` with the nodes' tilts and a `NoiseModel::from_sigmas`
over the relative position and yaw, the loop closures carry the same factor
type with a looser model and a `HuberLoss`, and the graph's gauge is an
`EuclideanPriorFactor` on the first node.

## 5. Partial priors

`PoseRotationPrior<G: HasRotation = SE3>` and
`PoseTranslationPrior<G: HasTranslation3 = SE3>` anchor *part* of a state across
any compatible 3-D group (`SO3`, `SE3`, `SE23`, `Sim3`, `SGal3` for rotation;
the latter four for translation).

- **`PoseRotationPrior<G>`** takes an `SO3` measurement (`new(SO3)` or
  `from_pose(&G)`), produces the 3-D tangent residual
  $r = \mathrm{Log}(R_{\text{meas}}^{-1} R)$, and writes $\mathbf{J}_r^{-1}(r)$
  into columns `G::ROTATION_OFFSET..G::ROTATION_OFFSET + 3` while zeroing the
  rest.
- **`PoseTranslationPrior<G>`** takes a `Vector3<f64>` (`new(t)` or
  `from_pose(&G)`), produces $r = t - t_{\text{meas}} \in \mathbb{R}^3$, and
  fills the $(3, G::\mathrm{DOF})$ Jacobian via `write_translation_jacobian`
  (accounting for `Sim3`'s scale factor and `SGal3`'s velocity–time column).

Neither whitens internally (`whitens_internally() == false`).

## 6. `HandEyeClosureFactor`

`HandEyeClosureFactor<G: ConstDoF = SE3>` calibrates the rigid extrinsic $X = T_{ab} \in G$
between two rigidly mounted sensors that undergo corresponding motions $A$ and $B$
satisfying $A X = X B$ ($C = X^{-1} A X = B$).

1. Form $C = X^{-1} \circ A \circ X$ and the raw tangent error
   $r_{\text{raw}} = \mathrm{Log}(B^{-1} \circ C) \in \mathbb{R}^{G::\mathrm{DOF}}$.
2. Scale each component by its precomputed inverse sigma $w_k = 1/\sigma_k$:
   $r = W \cdot r_{\text{raw}}$ (`new` takes $\sigma_{\text{rot}}$ and
   $\sigma_{\text{trans}}$ for `SE3`; `new_isotropic` and `with_weights` accept
   any `ConstDoF` group).
3. Write the zero-allocation analytic Jacobian
   $$
   J = W \cdot \mathbf{J}_r^{-1}(r_{\text{raw}}) \cdot \big(I - \mathrm{Ad}(C^{-1})\big).
   $$

It returns `whitens_internally() == true` and must be registered with `NoiseModel::null()`.

## 7. `RotationClosureFactor`

`RotationClosureFactor<G: HasRotation = SO3>` calibrates a gyroscope-to-sensor
rotation $R_{sg}$ (`params[0]: G`), constant gyroscope bias $b_g$
(`params[1]: Rn(3)`), and sensor-to-gyro clock offset $t_d$ (`params[2]: Rn(1)`,
where $t_{\text{gyro}} = t_{\text{sensor}} + t_d$) from a measured relative
sensor rotation $R_{s_0 s_1}$ over $[t_0, t_1]$ and a pre-integrated
`Arc<GyroSeries>`.

1. Query `gyro.delta(t0_s + t_d, t1_s + t_d)` to obtain the nominal increment
   $\Delta_0$, first-order bias Jacobian $S$, and boundary rates
   $\omega_0, \omega_1$. If the shifted interval falls outside the series or
   crosses a sample gap, write zero residual and zero Jacobian so the factor
   drops out smoothly.
2. Evaluate $G(b_g, t_d) = \Delta_0 \cdot \mathrm{Exp}(-S b_g)$ and
   $r = \sigma_{\text{rot}}^{-1}\,\mathrm{Log}\!\big(R_{s_0 s_1}^{-1} R_{sg} G(b_g, t_d) R_{sg}^\top\big) \in \mathbb{R}^3$.
3. With $\mathrm{base} = \mathbf{J}_r^{-1}(r_{\text{raw}}) R_{sg}$, populate the
   $(3, G::\mathrm{DOF} + 4)$ Jacobian scaled by $\sigma_{\text{rot}}^{-1}$:
   - rotation block (`G::ROTATION_OFFSET..+3`): $\mathrm{base}\cdot(G^\top - I)$,
   - bias block (`G::DOF..+3`): $-\mathrm{base}\cdot \mathbf{J}_r(-S b_g)\,S$,
   - time-offset column (`G::DOF + 3`): $\mathrm{base}\cdot\big((\omega_1 - b_g) - G^\top(\omega_0 - b_g)\big)$.

It returns `whitens_internally() == true` and must be registered with `NoiseModel::null()`.

## 8. Worked example

A pose graph over 300 keyframes: 299 odometry edges (`BetweenFactor` with a
tight noise model) and 20 loop closures (the same type with a looser model),
plus one `PriorFactor` anchoring the first keyframe's position and heading —
the gauge. The first keyframe's fixed coordinates could do the same job more
cheaply, but a prior expresses the same intent in a way that survives a
re-initialization.

## 9. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a prior on a gauge direction is a weak prior</span>

Anchoring the first pose with a `PriorFactor` at its initial value is a
*soft* gauge: the graph can move the whole trajectory if the data pull it, and
the prior resists only weakly. Fixing the coordinates (chapter
[The Problem](../core/problem.md)) is a hard gauge: the trajectory cannot move
at all. The two are not interchangeable, and a soft gauge on a graph whose
first pose is not well determined is a common source of slow drift.

</div>

<div class="apx-note">
<span class="apx-title">Note — the same factor type serves very different edges</span>

`BetweenFactor` is the odometry edge and the loop edge; only the noise model
differs. That is a feature — one implementation, one set of tests — and a
hazard when a graph's edges are built from a table: the weight is the only
thing distinguishing a tight edge from a loose one, and a table that forgets
the column produces a graph that looks fine and is wrong everywhere.

</div>

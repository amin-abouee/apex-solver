# Range and Bearing Factors

Not every measurement is a camera. Radar, sonar, UWB, acoustic angle-of-arrival
and laser rangefinders all produce *ranges* and *bearings* — and the bearing
family lives in its own module rather than under `visual`, because a bearing
is not a camera concept. This chapter covers the four factors in
`factors::ranging` and the conventions they share.

## 1. The family

<div class="apx-table">
<span class="apx-title">`factors::ranging`</span>

| Factor | Blocks | Residual (dim, whitening) |
|---|---|---|
| `PosePoseRangeFactor<G: HasTranslation3 = SE3>` | two states (`G`, `G`) | $\|t_i - t_j\| - d_{\text{meas}}$ (1-D, external `NoiseModel`) |
| `PosePointRangeFactor<G: HasTranslation3 = SE3>` | state (`G`), point (`Rn(3)`) | $\|t - p\| - d_{\text{meas}}$ (1-D, external `NoiseModel`) |
| `BearingRangeFactor<G: ActsOnPoints3>` | state (`G`), point (`Rn(3)`) | $[b_{\text{pred}} - b_{\text{meas}};\ \|p - t\| - d_{\text{meas}}]$ (4-D, external `NoiseModel`) |
| `BearingFactor<G: ActsOnPoints3>` | state (`G`), point (`Rn(3)`) | $W E(n_{\text{meas}})^\top (n_{\text{est}} - n_{\text{meas}})$ (2-D, `whitens_internally() == true`) |

</div>

The module's own comment explains the grouping: "Bearing-only measurements
are not camera-specific, so they live here rather than under `visual`; keeping
`bearing` next to `bearing_range` also keeps the two bearing residuals on a
single SE(3) convention."

## 2. The two conventions in one module

A **range** factor measures a distance. A **bearing** factor measures a
direction. Both are usually expressed *relative to a frame's origin* — a
rangefinder measures the distance from the sensor, a radar measures the
direction from the sensor — and the factor's residual is the difference between
that and what the state predicts.

The subtlety is the **frame of the origin**. A radar or camera mounted on a
vehicle measures from the sensor frame, not the vehicle body origin.
`PosePoseRangeFactor`, `PosePointRangeFactor`, and `BearingRangeFactor` assume
the state block itself sits at the measurement origin (no embedded lever arm).
`BearingFactor<G>` supports both: `new` / `new_isotropic` measure from the
state origin, whereas `new_with_extrinsic` / `new_isotropic_with_extrinsic`
embed a fixed body-from-sensor `SE3` transform $T_{bc}$ inside the factor so
the point is mapped into the sensor frame via $T_{bc}^{-1} \odot (X^{-1} \odot p)$.

## 3. `BearingRangeFactor`

`BearingRangeFactor<G: ActsOnPoints3>` pairs a 3-D body-frame unit bearing and a
scalar range to a landmark in one 4-D residual:
$r = [n_{\text{est}} - b_{\text{meas}};\ d - d_{\text{meas}}]$, where
$p_{\text{body}} = X^{-1} \odot p$, $d = \|p_{\text{body}}\|$, and
$n_{\text{est}} = p_{\text{body}} / d$. If $d < 10^{-12}$, the factor writes
$[-b_{\text{meas}};\ -d_{\text{meas}}]$ and zeroes all $4 \times (G::\mathrm{DOF} + 3)$
Jacobian entries cleanly. Because it returns `whitens_internally() == false`, an
external `NoiseModel` weights the three direction rows and the range row
independently.

## 4. Range and bearing capability generics

- **`PosePoseRangeFactor<G: HasTranslation3 = SE3>`** and
  **`PosePointRangeFactor<G: HasTranslation3 = SE3>`** work across `SE3`,
  `SE23`, `Sim3`, and `SGal3`. Both evaluate $r = \|t_i - t_j\| - d_{\text{meas}}$
  (or $\|t - p\| - d_{\text{meas}}$) directly from `translation_vec()` and fill
  the analytic Jacobian via `write_translation_jacobian` with zero heap
  allocations (falling back to $-d_{\text{meas}}$ and a zero Jacobian when
  $\text{dist} < 10^{-12}$).
- **`BearingFactor<G: ActsOnPoints3>`** accepts `SE3`, `SE23`, `Sim3`, and
  `SO3` (without a default type parameter, so write `BearingFactor::<SE3>::...`).
  Instead of a rank-deficient 3-D projector, it projects onto the 2-D tangent
  plane $E(n_{\text{meas}}) \in \mathbb{R}^{3\times 2}$ of the unit sphere and
  whitens with the factor's $2\times 2$ square-root information $W$:
  $$
  r = W\,E(n_{\text{meas}})^\top \left(\frac{p_{\text{cam}}}{\|p_{\text{cam}}\|} - n_{\text{meas}}\right) \in \mathbb{R}^2,
  \qquad \frac{\partial n_{\text{est}}}{\partial p_{\text{cam}}} = \frac{I - n_{\text{est}} n_{\text{est}}^\top}{\|p_{\text{cam}}\|}.
  $$
  If $\|p_{\text{cam}}\| < 10^{-16}$, both residual and Jacobian are zeroed.
  `BearingFactor` returns `whitens_internally() == true` and must be registered
  with `NoiseModel::null()`.

## 5. Worked example

A UWB tag on a backpack: the range factor measures 12.4 m, the bearing factor
measures the direction. The two are registered on the same graph, and their
noise models say how much each is trusted — a UWB range is often good to
10 cm and its *bearing* poor, because the antenna array's baseline is short.
A graph that weights them equally throws away the information the hardware
provides.

## 6. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a range factor is not a point-to-point factor</span>

`PosePoseRangeFactor` measures the distance between two frames' origins and
nothing else: it is invariant to how the two frames are rotated about each
other, and it constrains exactly one scalar per pair. A graph built from
range factors alone has a large null space, and the states it does constrain
can be rotated freely about the baseline. Using range factors as if they were
full relative-pose constraints is a silent way to under-constrain a graph.

</div>

<div class="apx-note">
<span class="apx-title">Note — the same lever-arm trap as the visual factors</span>

Both factors measure from the *frame's origin*, and a sensor is rarely at the
frame's origin. The composition between the sensor frame and the body frame
carries the offset, and a factor that is given the body frame where the
sensor frame belongs will be wrong by exactly that offset, in a way that looks
like a scale error.

</div>

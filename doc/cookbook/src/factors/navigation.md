# Navigation Factors

GNSS and its aids are the measurements that break the gauge. A camera-and-IMU
system is defined up to a global position and a global heading; a GNSS
position fixes the first, a velocity or raw Doppler fixes the second, and
barometric/attitude measurements constrain height, roll, and pitch. This chapter
covers the **eight** factors and **two** capability traits (`Position3`,
`Velocity3`) in `factors::navigation`.

## 1. The family

<div class="apx-table">
<span class="apx-title">`factors::navigation`</span>

| Factor | Blocks | Residual (dim, whitening) |
|---|---|---|
| `GpsFactor<G = SE3, F = G>` | `T_WS (G)`, `T_GW (F)` | $W\big(z_{\text{GPS}} - T_{GW}\odot(T_{WS}\odot r_{SA})\big)$ (`3`, `whitens_internally() == true`) |
| `GpsAsyncFactor<G = SE3, F = SE3>` | `T_WS (G)`, `sb_k (Rn(9))`, `T_GW (F)` | IMU-propagated antenna position error (`3`, `whitens_internally() == true`) |
| `GpsVelocityFactor<V: Velocity3 = Rn>` | `state_or_v (V)` | $v - v_{\text{meas}}$ (`3`, external `NoiseModel`) |
| `PseudorangeFactor<P: Position3 = Rn>` | `pos (P)`, `clock_bias (Rn(1))` | $\|x - s\| + b - \rho_{\text{meas}}$ (`1`, external `NoiseModel`) |
| `DopplerFactor<P = Rn, V = Rn>` | `pos (P)`, `vel (V)` | $\hat{f}^\top(v_s - v_r) - \dot\rho_{\text{meas}}$ (`1`, external `NoiseModel`) |
| `DopplerStateFactor<G: Position3 + Velocity3 = SE23>` | `state (G)` (`SE23`, `SGal3`) | $\hat{f}^\top(v_s - v_r) - \dot\rho_{\text{meas}}$ (`1`, external `NoiseModel`) |
| `BarometricFactor<G: HasTranslation3 = SE3>` | `pose (G)`, `bias (Rn(1))` | $(t_z + b) - h_{\text{meas}}$ (`1`, external `NoiseModel`) |
| `AttitudeFactor<G: HasRotation = SE3>` | `pose (G)` (`SO3`..`SGal3`) | $R\,d_{\text{world}} - d_{\text{body}}$ (`3`, external `NoiseModel`) |

</div>

Two capability traits unify Euclidean and Lie-group GNSS states:

- **`Position3`** (supertrait `LieGroup`, implemented for `Rn(3)`, `SE3`, `SE23`,
  `Sim3`, `SGal3`): extracts world position and writes the 3-row position
  Jacobian into `BLOCK_DOF` columns.
- **`Velocity3`** (supertrait `LieGroup`, implemented for `Rn(3)`, `SE23`,
  `SGal3`): extracts world velocity and writes the 3-row velocity Jacobian into
  `BLOCK_DOF` columns.

## 2. `GpsFactor` and the gauge

`GpsFactor<G: ActsOnPoints3 = SE3, F: ActsOnPoints3 = G>` connects a body pose
`T_WS` and a world-to-global alignment `T_GW` with a fixed antenna lever arm
$r_{SA}$ (`antenna_offset`). It evaluates $r = W\big(z_{\text{GPS}} - T_{GW}\odot(T_{WS}\odot r_{SA})\big)$
with analytic Jacobians chained from `G::act` and `F::act`, returning
`whitens_internally() == true`. Because GNSS fixes are temporally correlated,
inflate the covariance or decouple slow modes when many consecutive fixes are
added.

## 3. `GpsAsyncFactor`

`GpsAsyncFactor<G: RigidPose = SE3, F: ActsOnPoints3 = SE3>` handles a GNSS
fix arriving at $t_g > t_k$ after keyframe $k$ without interpolating between two
keyframes. It connects **one** keyframe state `[T_WS (G), sb_k (Rn(9) SpeedAndBias [v, bg, ba]), T_GW (F)]`
and **forward-propagates** from $t_k$ to $t_g$ using an `ImuPreintegration`
over $[t_k, t_g]$:

1. Apply first-order bias correction in the body frame at $t_k$:
   $\Delta p_{\text{body}} = \Delta p_{\text{nom}} + J^p_{b_g}\delta b_g - J^p_{b_a}\delta b_a$.
2. Propagate body and antenna position in the world frame with gravity
   $g_W = [0, 0, g]^\top$:
   $$
   p_{\text{prop}} = p_k + v_k\Delta t - \tfrac{1}{2} g_W \Delta t^2 + R_k\,\Delta p_{\text{body}},
   \qquad
   t_{\text{ant},W} = p_{\text{prop}} + R_k \Delta R\,r_{SA}.
   $$
3. Evaluate $r = W\big(z_{\text{GPS}} - T_{GW}\odot t_{\text{ant},W}\big)$ with
   `whitens_internally() == true`.

## 4. `PseudorangeFactor`, `DopplerFactor`, and `DopplerStateFactor`

The raw GNSS observables keep fixed satellite position $s$ (and velocity $v_s$)
inside the factor rather than as graph variables:

- **`PseudorangeFactor<P: Position3 = Rn>`** connects `[pos (P), clock_bias_m (Rn(1))]`
  with $r = \|x - s\| + b - \rho_{\text{meas}}$ and Jacobian $[\hat{u}^\top \partial x/\partial\delta,\ 1]$.
- **`DopplerFactor<P = Rn, V = Rn>`** connects separate `[pos (P), vel (V)]`
  blocks; **`DopplerStateFactor<G: Position3 + Velocity3 = SE23>`** connects a
  single coupled state `SE23` or `SGal3` block. Both share `evaluate_doppler_core`:
  with line-of-sight unit vector $\hat{f} = (s - x)/\|s - x\|$,
  $r = \hat{f}^\top(v_s - v_r) - \dot\rho_{\text{meas}}$, and the Jacobian sums
  the position derivative $\partial r/\partial x$ and velocity derivative
  $-\hat{f}^\top \partial v_r/\partial\delta$.

If $\|x - s\| < 10^{-9}$ m, all three raw GNSS factors emit
`GNSS_DEGENERACY_PENALTY` (`1e6`) and zero the Jacobian.

## 5. `GpsVelocityFactor`

`GpsVelocityFactor<V: Velocity3 = Rn>` connects one velocity or inertial-state
block (`Rn(3)`, `SE23`, or `SGal3`) with $r = v - v_{\text{meas}} \in \mathbb{R}^3$,
constraining heading from motion without needing a position change.

## 6. `BarometricFactor` and `AttitudeFactor`

- **`BarometricFactor<G: HasTranslation3 = SE3>`** connects `[pose (G), bias (Rn(1))]`
  across `SE3`, `SE23`, `Sim3`, and `SGal3` with $r = (t_z + b) - h_{\text{meas}}$,
  using `write_translation_jacobian` with zero heap allocations.
- **`AttitudeFactor<G: HasRotation = SE3>`** connects `[pose (G)]` across `SO3`,
  `SE3`, `SE23`, `Sim3`, and `SGal3` with $r = R\,d_{\text{world}} - d_{\text{body}} \in \mathbb{R}^3$
  (rank 2; both directions normalized at construction, rejecting length $\le 10^{-12}$).

## 7. Worked example

A vehicle with a camera, an IMU and a GNSS receiver. The graph carries the
camera factors, the IMU factors, `GpsFactor` / `GpsAsyncFactor` fixes (with the
antenna lever arm and receiver covariance), and `GpsVelocityFactor` (or
`DopplerStateFactor` on `SE23`). The GNSS factors fix the global translation and
yaw gauge; without them the trajectory is determined only up to a global rigid
transformation (or 4-DoF yaw + translation when gravity is observed).

## 8. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a GNSS factor's covariance is not independent of the others</span>

A receiver's errors are temporally correlated, and a graph that treats each
fix as an independent measurement will produce a covariance that is too
optimistic along slow position drift modes. Inflate the measurement
covariance or model the drift in `T_GW` rather than trusting nominal single-epoch
sigmas across dense sequences.

</div>

<div class="apx-note">
<span class="apx-title">Note — antenna lever arms per factor</span>

`GpsFactor` and `GpsAsyncFactor` include `antenna_offset` ($r_{SA}$) directly in
their residual. `PseudorangeFactor`, `DopplerFactor`, `DopplerStateFactor`, and
`GpsVelocityFactor` evaluate at the state origin without an embedded antenna
lever arm.

</div>

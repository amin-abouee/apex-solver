# IMU Factors

An IMU measures angular rate and specific force; the estimator needs the
*relative motion* between two states. The bridge is preintegration: the
measurements between two keyframes are integrated once, into a rotation, a
velocity increment and a position increment, plus the Jacobians that say how
those change when the bias or hardware calibration changes. This chapter covers
that bridge (re-exported from `apex_sensor_models::imu`), the `se23` and `sgal3`
factor families, `CalibratedCombinedImuFactor`, and the lightweight `GyroSeries`
integrator.

## 1. Preintegration

`ImuPreintegration` integrates a sample sequence over $[t_0, t_1]$ with the
midpoint rule, accumulating

$$
\Delta R,\quad \Delta\mathbf{v},\quad \Delta\mathbf{p},
\qquad
\mathbf{C}_1 = \int R\,\mathrm{d}\tau,
\qquad
\mathbf{C}_2 = \int\!\!\int R\,\mathrm{d}\tau^2,
$$

together with the first-order bias Jacobians
$\partial\Delta R/\partial b_g$,
$\partial\Delta\mathbf{v}/\partial b_g$,
$\partial\Delta\mathbf{p}/\partial b_g$ and the accelerometer terms
$-\mathbf{C}_1\,\partial b_a$, $-\mathbf{C}_2\,\partial b_a$.

The two $\mathbf{C}$ integrals are what make the accelerometer bias's effect
on the *position* correct: it enters through $\int\!\!\int R$, not through a
linear $t$.

The factor that uses it is the crate's most reused: Downstream odometry
and vision crates build their IMU factors from it.

## 2. The residual

The interval is compared as a right-minus on the `SE23` group, with gravity
folded into the state so the comparison is a plain group difference:

$$
gc_i = \left(\mathbf{t}_i + \mathbf{v}_i\Delta t - \tfrac12\mathbf{g}\Delta t^2,\;
\mathbf{v}_i - \mathbf{g}\Delta t,\; R_i\right),
\qquad
\mathbf{r} = (gc_i^{-1}\circ X_j)\boxminus\left(\Delta\boxplus\xi(\delta b)\right),
$$

with the first-order bias correction rotated from the body frame at $t_0$ into
$\Delta$'s right-tangent coordinates via $\Delta R^\top$ (and using the
right-tangent gyroscope derivative
$\partial\Delta\theta/\partial b_g = -\Delta R^\top J^\alpha_{b_g}$):

$$
\xi(\delta b) = \begin{bmatrix}
\Delta R^\top\big(J^p_{b_g}\delta b_g - J^p_{b_a}\delta b_a\big) \\
\big(-\Delta R^\top J^\alpha_{b_g}\big)\,\delta b_g \\
\Delta R^\top\big(J^v_{b_g}\delta b_g - J^v_{b_a}\delta b_a\big)
\end{bmatrix}.
$$

Before multiplying by `kinematic_square_root_information()` or
`square_root_information()` (whose covariance $P_\Delta$ lives in the body frame
at $t_0$), the 9-D right-minus kinematic residual $\mathbf{r}$ (in the frame at
$t_1$) is rotated back into frame $t_0$ by
`kinematic_to_t0(preint)` $= \mathrm{blkdiag}(\Delta R, \Delta R, \Delta R)$.

## 3. Two groups

<div class="apx-table">
<span class="apx-title">`se23` and `sgal3`</span>

| | `se23` | `sgal3` |
|---|---|---|
| state | $(R, t, v)$ (9 DoF) | $(R, t, v, s)$ — adds time coordinate (10 DoF) |
| interval | fixed by the keyframes | estimated alongside kinematics (`time_sigma`, default `1e-4` s) |
| residual dim | `ImuFactor`: 9, `CombinedImuFactor`: 15 | `ImuFactor`: 10 `(10, 26)`, `CombinedImuFactor`: 16 `(16, 32)` |
| use when | camera and IMU are synchronized | sensor time-offset or absolute timestamps (`correction_element` cancels $v_{gc}\Delta s$) must be modelled |

</div>

Switch groups (`factors::imu::se23` vs `factors::imu::sgal3`) when you need an
estimated inter-frame time coordinate: `sgal3` appends the scalar time row
$(t_j - t_i) - \Delta t$ weighted by `1 / time_sigma` (configurable via
`.with_time_sigma(...)`) and left-composes `correction_element = SGal3(-v_gc * Δs, 0, I, 0)`
so absolute timestamps do not introduce spurious $v\cdot\Delta s$ translation drift.

## 4. Combined or not

**`ImuFactor`** shares **one** bias variable `[b_g, b_a] ∈ Rn(6)` across the
interval and leaves bias evolution to a separate `bias_random_walk` edge. The
residual is 9 rows in `se23` (`[ρ, θ, ν]`) and 10 rows in `sgal3`.

**`CombinedImuFactor`** takes a bias **per keyframe** and embeds the random
walk in its trailing six rows:
`[b_g_j - b_g_i, b_a_j - b_a_i]` (sign `b_j - b_i`, matching `P_delta`). The
residual is 15 rows in `se23` and 16 rows in `sgal3`.

The module's documentation is explicit about the consequence: "Using both at
once would count that uncertainty twice." The trade is graph size — the
combined factor saves a factor per interval — against the coupling: a
combined factor's two bias blocks and two state blocks share rows, which is
precisely what makes the *marginalization* of a window's first keyframe
ineligible for the Schur path (chapter
[The Schur Complement](../linalg/schur.md)).

## 5. Gravity and scale

Two wrapper factors extend the IMU factor with additional unknowns:

**`GravityFrameImuFactor`** adds a three-degree-of-freedom gravity direction
$R_g \in SO(3)$ to the factor — gravity is $R_g(0,0,-g)$ — and evaluates the
inner factor on the states expressed in the gravity frame,
$X' = T_g^{-1}X$ with $T_g = SE_2(3)(R_g, 0, 0)$. Its columns are

$$
\frac{\partial \mathbf{r}}{\partial \boldsymbol{\psi}}
= \sum_{X'}\frac{\partial \mathbf{r}}{\partial X'}
\left(-\mathrm{Ad}(X'^{-1})\right)_{[:,\,\theta]} ,
\qquad
\boldsymbol{\psi} = (0,\psi,0),
$$

the gravity rotation's effect on the interval residual, propagated through the
states' adjoints. The LIO stack uses it: a map built from a still start
inherits that start's tilt — at rest, an accelerometer bias across gravity is
indistinguishable from tilt — so the world frame stays the map's and gravity's
direction *in it* is a variable. Rotating the rig makes the tilt observable
and the bias separable.

**One warning from the source**: the yaw of $R_g$ is **unobservable**, because
gravity is invariant to it. It must be held or priored.

**`ScaleGravityImuFactor`** adds a **scale** variable on top: the factor sees
$X' = T_g^{-1}S(s)X$ with $S(s)(R, p, v) = (R, s\,p, s\,v)$, where $s$ is a
one-dimensional `Rn` variable. A monocular visual system has no scale *and*
starts in a frame whose vertical is wherever the first image put it; making
the scale and the gravity direction two variables means a global scale change
costs the solver **one coordinate** instead of every pose and every depth.
This is the DM-VIO construction (von Stumberg & Cremers, 2022), and it is
how a simulation-to-reality scale is estimated.

## 6. Calibrated IMU factor and `GyroSeries`

**`se23::CalibratedCombinedImuFactor`** jointly optimizes IMU states, biases,
**26-DoF hardware calibration**, and free world gravity across **6 blocks**
(59 columns total, 15 residual rows, `whitens_internally() == true`):

- `params[0]: SE23 state_i` (9 DoF), `params[1]: Rn(6) bias_i`
- `params[2]: SE23 state_j` (9 DoF), `params[3]: Rn(6) bias_j`
- `params[4]: Rn(26) calib` (`IMU_CALIBRATION_DIM`): `gyro_matrix` (9, row-major $3\times 3$), `accel_scale` (3), `accel_cross` (3), `accel_align` (3), `gyro_temp` (3), `bias_temp` (3), `time_offset` (2, `[dt_cam_imu, dt_acc_gyro]`)
- `params[5]: Rn(3) world_gravity` (`+up` specific force, nominally `[0, 0, g]`)

It corrects the preintegration delta to first order around `preint.calib_ref()`
and `speed_and_biases_ref()`, evaluates the gyro bias random walk with thermal
slope `b_g_j - b_g_i - ΔT_ij · bias_temp`, and whitens by `square_root_information()`.

**`GyroSeries`** (`factors::imu::GyroSeries`, alongside `GyroDelta`,
`GyroOptions`, `GyroError`, `MIN_GYRO_SAMPLES = 2`) provides lightweight
rotation-only gyro integration for calibration factors such as
`RotationClosureFactor`:

1. Construction (`new` / `from_rates`) runs a single midpoint pass
   $R_{k+1} = R_k \mathrm{Exp}(\tfrac{1}{2}(\omega_k + \omega_{k+1})\Delta t_k)$
   and stores trapezoid prefix integrals of $R(t)$ while flagging gaps above
   `max_gap_s` (default `0.05` s).
2. `delta(t0, t1) -> Option<GyroDelta>` answers queries in $O(\log N)$ binary
   search, returning `rotation = R(t0)⁻¹ R(t1)`, the first-order bias Jacobian
   $S = \Delta(0)^\top R(t_0)^\top \int_{t_0}^{t_1} R(t)\,\mathrm{d}t$ (so
   $\Delta(b) \approx \Delta(0)\,\mathrm{Exp}(-S b)$), and linearly interpolated
   boundary rates (`rate_start`, `rate_end`), or `None` when out of bounds or
   crossing a gap.

## 7. The preintegration's API

`ImuPreintegration` and its parameter/measurement types (`ImuParameters`,
`ImuMeasurement`, `ImuSensorReadings`, `SpeedAndBias`, `ImuCalibrationRef`,
`ImuError`, `PreintegrationError`) live in `apex_sensor_models::imu` and are
re-exported directly from `apex_solver::factors::imu` (no `imu::preintegration`
or `imu::types` submodules). See the [Apex Sensor Models Cookbook](https://github.com/amin-abouee/apex-sensor-models)
for the midpoint integration and covariance propagation equations.

```rust
let preint = ImuPreintegration::try_new(
    measurements,          // the samples covering [t0, t1]
    imu_params,            // noise model, gravity, extrinsics
    t0, t1,
    &speed_and_biases,     // the reference state the biases are taken at
)?;
```

`try_new` validates the interval: a non-finite or inverted $[t_0, t_1]$ is
`PreintegrationError::NonPositiveInterval`, and a buffer lying wholly outside
the interval is `PreintegrationError::EmptyIntegration` (the error carries the
count and the first/last timestamps). A *partially* covered interval is not
rejected — the missing part is held — which is why a window with gaps produces
a factor that is quietly wrong over the gap.

<div class="apx apx-table">
<span class="apx-title">What the preintegration exposes</span>

| Accessor | What it is |
|---|---|
| `delta_q`, `acc_integral`, `acc_doubleintegral` | the integrated rotation and the two acceleration integrals |
| `c_integral`, `c_doubleintegral` | $\mathbf{C}_1$ and $\mathbf{C}_2$ — the moments the accelerometer bias's effect on the *position* needs |
| `dv_db_a`, `dp_db_a` | $\partial\Delta\mathbf{v}/\partial b_a$, $\partial\Delta\mathbf{p}/\partial b_a$ |
| `dalpha_db_g`, `dv_db_g`, `dp_db_g` | the three gyroscope-bias Jacobians |
| `delta_se23`, `delta_sgal3` | the interval as a group element, in either group |
| `square_root_information` | the $15 \times 15$ square-root information of the **combined** factor |
| `kinematic_square_root_information` | the $9 \times 9$ square-root information of the kinematic part alone |
| `p_delta` | the transition matrix of the discrete error dynamics |
| `speed_and_biases_ref` | the reference state the biases were taken at |
| `delta_t`, `t0`, `t1`, `num_measurements` | the interval and the sample count |
| `imu_params` | the parameters the integration used |

</div>

Two operations matter most:

- **`redo_preintegration(&mut self, speed_and_biases)`** resets every
  accumulator and re-integrates from the stored samples at a *new* reference
  bias. It returns the number of steps integrated. This is the operation a
  bias-only update loop uses, and it is why the samples are kept: a
  re-integration is cheap compared with keeping the raw samples around.
- **`propagation(...)`** is the free-function form: it propagates a state
  through a set of measurements without building a preintegration, and
  returns the number of steps. It is the "just integrate this" path for a
  consumer that needs no Jacobians.

The `ImuParameters` type carries the noise model and the rig's description:
`use_imu`, `t_bs` (the sensor-to-body extrinsic), `a_max` / `g_max` (the
saturation limits), the continuous and random-walk noise sigmas
(`sigma_g_c`, `sigma_a_c`, `sigma_gw_c`, `sigma_aw_c`, `sigma_bg`, `sigma_ba`),
the gravity magnitude `g`, and the accelerometer's scale matrix `s_a`.

## 8. Whitening

The IMU factors whiten **internally**: the preintegration's information matrix
is part of the measurement, and the factor applies it itself. They must
therefore be registered with `NoiseModel::null()` — the crate rejects the
other combination at registration (chapter [Noise Models](../core/noise.md)).

## 9. Worked example

A keyframe pair 100 ms apart, 10 IMU samples. `ImuPreintegration::try_new`
produces $\Delta R$, $\Delta\mathbf{v}$, $\Delta\mathbf{p}$ at the reference
bias, and the factor's residual compares the state's implied motion against
it, with the bias correction for the difference between the current and
reference biases. The 15 rows of a `CombinedImuFactor` land in the graph as
one block over four variables: $[X_i, b_i, X_j, b_j]$.

## 10. The catch

<div class="apx-warning">
<span class="apx-title">Warning — the interval's IMU samples must actually cover the interval</span>

Preintegration zero-order-holds the nearest sample at each boundary, and a
buffer lying wholly outside $[t_0, t_1]$ would be extrapolated across the
whole span and returned as if it had been measured. The crate rejects that
case (`EmptyIntegration`) rather than integrating nothing. A *partially*
covered interval is not rejected — the missing part is held — which is why a
window with gaps produces a factor that is quietly wrong over the gap.

</div>

<div class="apx-note">
<span class="apx-title">Note — the factor's blocks decide the marginalization's fate</span>

The combined factor's four blocks over two states is what makes a window's
first keyframe ineligible for Schur elimination: the eliminated block is not
block-diagonal. That is a *design* consequence, not a bug, and it is why the
crate has a separate dense marginalization path. Choosing between `ImuFactor`
and `CombinedImuFactor` is therefore also a choice about how the window will be
marginalized.

</div>

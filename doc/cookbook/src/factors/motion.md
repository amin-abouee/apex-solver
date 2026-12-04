# Motion Model Factors

Some constraints come from no sensor at all. They assert what the platform's
*dynamics* must be: a car cannot move sideways, a platform on the ground
cannot roll, a platform that has stopped cannot be accelerating. The module's
documentation is unusually blunt about the hazard, and this chapter repeats it:
these factors are cheap, easy to misapply, and confidently wrong when their
assumption is violated.

## 1. The family

<div class="apx-table">
<span class="apx-title">`factors::motion`</span>

| Factor | Blocks | Residual (dim, whitening) |
|---|---|---|
| `NonholonomicFactor<G: HasVelocity>` | state (`G`: `SE23`, `SGal3`) | $[v_{\text{body},y},\ v_{\text{body},z}]$ (2-D, external `NoiseModel`) |
| `NonholonomicExtrinsicFactor<G: HasRotation = SO3>` | $R_{vs}$ (`G`), lever arm $l$ (`Rn(1)`) | $[(v_y - \omega_z l)/\sigma_v,\ v_z/\sigma_v,\ \omega_x/\sigma_\omega,\ \omega_y/\sigma_\omega]$ (4-D, `whitens_internally() == true`) |
| `PlanarMotionFactor<G: HasRotation + HasTranslation3 = SE3>` | pose/state (`G`) | $[t_z - h,\ e_z^\top R e_x,\ e_z^\top R e_y]$ (3-D, external `NoiseModel`) |
| `ZeroVelocityFactor<G: HasVelocity>` | state (`G`: `SE23`, `SGal3`) | $v_{\text{world}}$ (3-D, external `NoiseModel`) |
| `ZeroAngularRateFactor` | IMU bias `[b_g, b_a]` (`Rn(6)`) | $\omega_{\text{measured}} - b_g$ (3-D, external `NoiseModel`) |

</div>

The first four factors carry no measurement of their own (beyond a stationary
gyro reading in `ZeroAngularRateFactor`), which makes them cheap and dangerous:
each is only valid while its physical assumption holds, so detectors add them
during stationarity or planar contact and remove them once the assumption breaks.

## 2. Weighting and activation

The four state/bias constraints (`NonholonomicFactor`, `PlanarMotionFactor`,
`ZeroVelocityFactor`, `ZeroAngularRateFactor`) return `whitens_internally() == false`
and receive an external `NoiseModel` (for example `NoiseModel::from_sigmas`) at
registration. Setting an overly tight sigma forces the solver to treat the
assumption as near-exact, which corrupts the estimate during a skid, slope, or
slow rotation; removing the factor when the detector stops firing is the
caller's responsibility.

## 3. `NonholonomicFactor` and `NonholonomicExtrinsicFactor`

**`NonholonomicFactor<G: HasVelocity>`** (`SE23`, `SGal3`) enforces no lateral or
vertical slip in the body frame by transforming world velocity with
$R^\top$:

$$
v_{\text{body}} = R^\top v_{\text{world}}, \qquad
r = \begin{bmatrix} v_{\text{body},y} \\ v_{\text{body},z} \end{bmatrix} \in \mathbb{R}^2.
$$

Its Jacobian differentiates $R^\top v_{\text{world}}$ analytically with respect
to the rotation block (`G::ROTATION_AT..+3`, giving $[v_{\text{body}}]_\times$)
and the velocity block (`G::VELOCITY_AT..+3`, giving $R^\top$), selecting rows
1 and 2.

**`NonholonomicExtrinsicFactor<G: HasRotation = SO3>`** calibrates the
sensor-to-vehicle rotation $R_{vs}$ (`params[0]: G`) and scalar rear-axle lever
arm $l$ (`params[1]: Rn(1)`) from a measured sensor velocity $v_s$ and angular
rate $\omega_s$ when the vehicle moves without sideslip or vertical velocity:

$$
v = R_{vs} v_s, \quad \omega = R_{vs} \omega_s, \qquad
r = \begin{bmatrix}
(v_y - \omega_z l)/\sigma_v \\
v_z/\sigma_v \\
\omega_x/\sigma_\omega \\
\omega_y/\sigma_\omega
\end{bmatrix} \in \mathbb{R}^4.
$$

It fills the rotation block (`G::ROTATION_OFFSET..+3`) via `SO3::act` and sets
column `G::DOF` of row 0 to $-\omega_z / \sigma_v$, with zero heap allocations
and `whitens_internally() == true`.

## 4. `PlanarMotionFactor`

`PlanarMotionFactor<G: HasRotation + HasTranslation3 = SE3>` (`SE3`, `SE23`,
`Sim3`, `SGal3`; constructors `new(height)` and `ground()`) constrains three
components — height plus two singularity-free tilt rows measuring the world-$z$
projection of the rotated body $x$ and $y$ axes:

$$
r = \begin{bmatrix}
t_z - h \\
e_z^\top R e_x \\
e_z^\top R e_y
\end{bmatrix} \in \mathbb{R}^3.
$$

It uses closed-form stack evaluation with `write_translation_jacobian` for row
0 and `SO3::act` at `G::ROTATION_OFFSET..+3` for rows 1 and 2.

## 5. The stationarity factors

- **`ZeroVelocityFactor<G: HasVelocity>`** (`SE23`, `SGal3`) constrains
  $r = v_{\text{world}} \in \mathbb{R}^3$ on the state block, placing
  $\mathbf{R}$ at `G::VELOCITY_AT..+3` (matching right-perturbation
  $v \leftarrow v + R\,\delta\nu$).
- **`ZeroAngularRateFactor`** attaches to a single **`Rn(6)` IMU bias block**
  `[b_g, b_a]` (not a pose state) and constrains
  $r = \omega_{\text{measured}} - b_g \in \mathbb{R}^3$, with Jacobian
  $[-I_3 \mid 0_3]$. When stationary, the gyroscope directly observes $b_g$,
  making this cheap — and harmful if triggered while rotating.

## 6. Worked example

A handheld rig that the user sets down for a second. The stationarity
detector fires; `ZeroVelocityFactor` is added with a tight weight and
`ZeroAngularRateFactor` with a looser one (the gyro's bias is known to
$0.01$ rad/s, the motion is not known at all). When the user picks the rig
up, the detector stops firing and the factors are removed. During the stop, the
factors contribute a large fraction of the graph's information — and that is
exactly the point, and exactly the risk.

## 7. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a motion model is a modelling decision, not a measurement</span>

Even when weighted by a `NoiseModel`, a motion-model factor asserts a structural
claim about the platform's dynamics rather than a physical sensor observation.
That makes these factors valuable where their assumption holds and destructive
where it does not. Establishing when to insert and remove them is the caller's
responsibility — continuously, not once.

</div>

<div class="apx-note">
<span class="apx-title">Note — the cheapest factors are the most-used</span>

Because they carry no measurement, motion-model factors are nearly free, and a
graph can be improved by adding several. That is also how a graph acquires
several mutually inconsistent assertions, each of which is individually
plausible and collectively impossible.

</div>

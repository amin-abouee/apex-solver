# SGal(3) — Galilean Group (Pose + Velocity + Time)

$SGal(3)$ is the **special Galilean group**: a rotation, a position, a velocity
(boost), and a time offset. It has $\text{DOF} = 10$ ($\text{REP\_SIZE} = 11$) and
models a full inertial state including the clock, which makes it a convenient
group for continuous-time and IMU-driven estimation.

## Representation

| Storage | Layout |
|---|---|
| Group `SGal3` | `SVector<f64, 11>` = $[\mathbf{t}, q_w, q_x, q_y, q_z, \mathbf{v}, t]$ (position, quaternion, velocity, time) |
| Tangent `SGal3Tangent` | `Vector10<f64>` = $[\boldsymbol{\rho},\ \boldsymbol{\nu},\ \boldsymbol{\theta},\ s]$ |
| Lie algebra | $6\times 6$ matrix (`hat()`), larger than the $5\times 5$ group embedding |

The tangent order is $[\boldsymbol{\rho}, \boldsymbol{\nu}, \boldsymbol{\theta}, s]$
(position, velocity, rotation, time-scalar) — note it differs both from
[SE₂(3)](./se23.md) and from the parameter storage order. The group matrix
(`matrix()`) is the $5\times 5$ homogeneous form

$$
\mathbf{X} = \begin{bmatrix} \mathbf{R} & \mathbf{v} & \mathbf{p} \\ \mathbf{0} & 1 & t \\ \mathbf{0} & 0 & 1 \end{bmatrix},
$$

with the time offset $t$ in the boost row.

## Group Operations

| Operation | Formula | Method |
|---|---|---|
| Identity | $\mathbf{R} = \mathbf{I}$, $\mathbf{p} = \mathbf{v} = \mathbf{0}$, $t = 0$ | `SGal3::identity()` |
| Composition | $(\mathbf{R}_1 \mathbf{R}_2,\ \mathbf{R}_1 \mathbf{p}_2 + \mathbf{p}_1 + \mathbf{v}_1 s_2,\ \mathbf{R}_1 \mathbf{v}_2 + \mathbf{v}_1,\ s_1 + s_2)$ | `compose` |
| Inverse | $(\mathbf{R}^\top,\ -\mathbf{R}^\top(\mathbf{p} - s\mathbf{v}),\ -\mathbf{R}^\top \mathbf{v},\ -s)$ | `inverse` |
| Action | $\mathbf{R}\,\mathbf{x} + \mathbf{p} + t\,\mathbf{v}$ | `act` |

Notice the spacetime velocity coupling in `compose` and `act`: `compose` adds $\mathbf{v}_1 s_2$ (the left
state's velocity persisting over the right operand's elapsed time $s_2$), and `act` shifts the point by
$t\mathbf{v}$. Under right perturbation $\mathbf{X} \boxplus \delta\boldsymbol{\xi}$, the action Jacobians are
$\partial(\mathbf{X} \odot \mathbf{x}) / \partial \delta\boldsymbol{\xi} = [\mathbf{R} \mid t\mathbf{R} \mid -\mathbf{R}[\mathbf{x}]_\times \mid 2\mathbf{v}]$
and $\partial(\mathbf{X} \odot \mathbf{x}) / \partial \mathbf{x} = \mathbf{R}$. (Because `inverse` does not
undo $t\mathbf{v}$ on a point, `SGal3` deliberately does not implement `ActsOnPoints3`.)

## Lie Algebra (Hat / Vee)

`hat()` embeds $\boldsymbol{\tau} = (\boldsymbol{\rho}, \boldsymbol{\nu}, \boldsymbol{\theta}, s)$
into a $6\times 6$ matrix placing $[\boldsymbol{\theta}]_\times$ in rows/cols $0..3$, $\boldsymbol{\rho}$ in
$(0..3, 3)$, $\boldsymbol{\nu}$ in $(0..3, 4)$, and $s$ at $(3, 5)$; `vee` is its inverse.

<a id="exp"></a>
## Exponential Map

Rotation exponentiates as in SO(3) and the time scalar passes through unchanged ($t = s$); velocity maps
through $\mathbf{J}_l(\boldsymbol{\theta})$ and position adds the spacetime coupling $\mathbf{M}(\boldsymbol{\theta})$:

$$
\mathrm{Exp}(\boldsymbol{\tau}) = \Big(\mathrm{Exp}(\boldsymbol{\theta}),\ \ \mathbf{p} = \mathbf{J}_l(\boldsymbol{\theta})\,\boldsymbol{\rho} + s\,\mathbf{M}(\boldsymbol{\theta})\,\boldsymbol{\nu},\ \ \mathbf{v} = \mathbf{J}_l(\boldsymbol{\theta})\,\boldsymbol{\nu},\ \ t = s\Big),
$$

where $w = \|\boldsymbol{\theta}\|$ and the $s\text{--}\boldsymbol{\nu}$ coupling matrix
(`SGal3Tangent::s_nu_coupling`) is

$$
\mathbf{M}(\boldsymbol{\theta}) = \int_0^1 \mathrm{Exp}(\sigma\boldsymbol{\theta})\,\sigma\,\mathrm{d}\sigma
= \tfrac{1}{2}\mathbf{I} + \frac{w - \sin w}{w^3}[\boldsymbol{\theta}]_\times + \frac{w^2 + 2\cos w - 2}{2 w^4}[\boldsymbol{\theta}]_\times^2,
$$

with small-angle series ($w^2 \le \epsilon_\theta$)
$\mathbf{M}(\boldsymbol{\theta}) \approx \tfrac{1}{2}\mathbf{I} + (\tfrac{1}{6} - \tfrac{w^2}{120})[\boldsymbol{\theta}]_\times + (\tfrac{1}{24} - \tfrac{w^2}{720})[\boldsymbol{\theta}]_\times^2$.

<a id="log"></a>
## Logarithmic Map

Inverting the exponential relations yields

$$
\boldsymbol{\theta} = \mathrm{Log}(\mathbf{R}), \qquad
\boldsymbol{\nu} = \mathbf{J}_l^{-1}(\boldsymbol{\theta})\,\mathbf{v}, \qquad
\boldsymbol{\rho} = \mathbf{J}_l^{-1}(\boldsymbol{\theta})\,\big(\mathbf{p} - t\,\mathbf{M}(\boldsymbol{\theta})\,\boldsymbol{\nu}\big), \qquad
s = t.
$$

## Adjoint

With tangent order $[\boldsymbol{\rho}, \boldsymbol{\nu}, \boldsymbol{\theta}, s]$ and $\hat{\mathbf{p}} = [\mathbf{p}]_\times$, $\hat{\mathbf{v}} = [\mathbf{v}]_\times$, the $10\times 10$ adjoint is

$$
\mathrm{Ad}_{\mathbf{X}} =
\begin{bmatrix}
\mathbf{R} & -t\,\mathbf{R} & (\hat{\mathbf{p}} - t\,\hat{\mathbf{v}})\mathbf{R} & \mathbf{v} \\
\mathbf{0} & \mathbf{R} & \hat{\mathbf{v}}\mathbf{R} & \mathbf{0} \\
\mathbf{0} & \mathbf{0} & \mathbf{R} & \mathbf{0} \\
\mathbf{0}^\top & \mathbf{0}^\top & \mathbf{0}^\top & 1
\end{bmatrix}.
$$

<a id="jacobians"></a>
## Jacobians

The $10\times 10$ right Jacobian satisfies $\mathbf{J}_r(\boldsymbol{\xi})\,\delta = \mathrm{Log}\big(\mathrm{Exp}(\boldsymbol{\xi})^{-1}\circ\mathrm{Exp}(\boldsymbol{\xi}+\delta)\big)$. `SGal3Tangent::right_jacobian()` evaluates each column by zero-allocation central differences (`EPS = 1e-6`) through `compose` and `log` so it tracks the exact group law by construction; `left_jacobian()` uses the Lie-group identity $\mathbf{J}_l(\boldsymbol{\xi}) = \mathbf{J}_r(-\boldsymbol{\xi})$. Both inverses (`right_jacobian_inv()`, `left_jacobian_inv()`) invert the $10\times 10$ matrix and fall back to the identity with a rate-limited `tracing::error!` if singular.

## Plus and Minus

$$
\mathbf{X} \oplus \boldsymbol{\tau} = \mathbf{X}\,\mathrm{Exp}(\boldsymbol{\tau}),
\qquad
\mathbf{X}_1 \ominus \mathbf{X}_2 = \mathrm{Log}\!\left(\mathbf{X}_2^{-1}\mathbf{X}_1\right).
$$

## Example

```rust
use apex_manifolds::sgal3::{SGal3, SGal3Tangent};
use apex_manifolds::{LieGroup, Tangent};
use nalgebra::{Vector3, UnitQuaternion};

let state = SGal3::new(
    Vector3::new(1.0, 0.0, 0.0),   // position
    Vector3::new(0.0, 0.0, 9.8),   // velocity
    UnitQuaternion::identity(),     // rotation
    0.1,                            // time
);
let delta = SGal3Tangent::new(
    Vector3::new(0.01, 0.0, 0.0),  // ρ
    Vector3::new(0.0, 0.0, 0.05),  // ν
    Vector3::new(0.0, 0.02, 0.0),  // θ
    0.01,                           // s
);
let updated = state.plus(&delta, None, None);
assert!(state.is_approx(&state.log(None).exp(None), 1e-9));
```

## References

- Kelly, J. (2024). *All About the Galilean Group SGal(3)* / *On the Galilean invariance of inertial navigation*. (Galilean group for state estimation.)
- Solà, J., Deray, J. & Atchuthan, D. (2018). *A micro Lie theory for state estimation in robotics*. arXiv:1812.01537.

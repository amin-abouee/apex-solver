# Visual Factors: Photometric

The photometric family measures *intensities* instead of geometry: a patch of
pixels must look the same in two frames, and the difference between how it
looks is the error. The family's four factor types share three pieces — image
containers (`IntensityImage`, `GradientImage`), point/view descriptors, and
photometric weights — and this chapter covers both the helpers and the four
factors built on them.

## 1. The image container

`IntensityImage` is a single-channel image that returns the intensity and its
gradient in one bilinear lookup:

```rust
pub fn sample(&self, u: f64, v: f64) -> Option<(f64, Vector2<f64>)>;
//                                                       the value and [∂I/∂u, ∂I/∂v]
```

The gradient is the **exact derivative of the same bilinear interpolant** the
intensity comes from. That matters: a residual evaluated with one
interpolation and differentiated with another is inconsistent at the sub-pixel
level, and the inconsistency shows up as a step that drifts along the texture.

`GradientImage` is a separate buffer of `[f32; 3]` triples (intensity and two
gradient components) with `sample(x, y) -> Option<[f64; 3]>`. The two image
types serve different factors: `PhotometricPatchFactor` and
`PhotometricTwoViewFactor` consume `Arc<IntensityImage>` directly, whereas
`PhotometricInverseRangeFactor` consumes `Arc<GradientImage>`.

## 2. Points and weights

<div class="apx-table">
<span class="apx-title">The shared types</span>

| Type | Contents |
|---|---|
| `PhotometricPoint` | a 2-D reference pixel `pixel: [f64; 2]`, the 8 pattern `offsets`, `colors`, and per-pixel `weights` |
| `PhotometricWeights` | per-sample weights: Huber threshold, sigma, dynamic weight, exposure ratio |
| `ReferenceView<G>` | the reference `Arc<IntensityImage>` and the **body pose** `body: G` it was taken at |
| `PlanePoint` | a point on a plane: its world `point` and unit `normal` |

</div>

`ReferenceView` holding a *body* pose is the same design as the visual map's
reference patch: the camera pose is recomposed from the body pose and the
current extrinsic, so an online extrinsic update re-renders the reference
correctly instead of invalidating it.

## 3. The four factors

<div class="apx-table">
<span class="apx-title">`factors::visual`, photometric part</span>

| Factor | What it measures |
|---|---|
| `PhotometricPatchFactor` | a reference patch against the current image, with the pose as the unknown |
| `PhotometricTwoViewFactor` | the same, with **both** views rendered through the extrinsic — what makes online extrinsic calibration honest |
| `PhotometricInverseRangeFactor` | a map point's photometric appearance, with the point's inverse range in the state |
| `AffinePriorFactor` | a prior on the per-frame affine brightness parameters $(a, b)$ |

</div>

**`PhotometricPatchFactor<G: ActsOnPoints3, CAM: CameraModel>`** is the workhorse. Its blocks are
`[X ∈ G, T_SC ∈ SE3]` — the image's state and the camera extrinsic (camera →
body) — and its residual dimension is the number of patch pixels. A reference
patch of intensities is compared with the current image's patch at the
predicted projection, and the residual is the difference, made zero-mean on
both sides so a global brightness offset cancels. It also implements
`Factor::accumulate_normal` via a $2 \times 2$ image-gradient outer product
accumulated directly into `NormalBlocks`.

**`PhotometricTwoViewFactor<G: ActsOnPoints3, CAM: CameraModel>`** exists because the single-view form has a blind
spot. If the reference patch was rendered with the *current* extrinsic, then a
change in the extrinsic changes the reference and the residual with it — the
measurement partly defines its own truth, and an estimate chases its own
references. The two-view form renders **both** views through the same extrinsic
at evaluation time, so the extrinsic's effect is visible in the residual
instead of absorbed by the reference. Its blocks default to `[X ∈ G, T_SC ∈ SE3]`,
or `[X ∈ G, X_ref ∈ G, T_SC ∈ SE3]` when `.with_free_reference()` is enabled;
its Jacobian is evaluated by central differences (`STEP = 1e-6`).

**`PhotometricInverseRangeFactor<G: RigidPose>`** is the **DSO / DM-VIO**
monocular direct visual-inertial factor (Engel, Koltun & Cremers, TPAMI 2018;
von Stumberg & Cremers, RA-L 2022) with **7 variable blocks**:
`[host (G), target (G), T_SC (SE3), ρ (Rn(1)), aff_h (Rn(2)), aff_t (Rn(2)), scale (Rn(1))]`
(`2·G::DOF + 12` columns). Using a fixed pinhole vector `k = [fx, fy, cx, cy]`
and an 8-pixel pattern (`PATTERN_PIXELS = 8`), it warps the host pixel at inverse
range $\rho$ into the target `GradientImage`, applies the affine brightness
transfer $(a, b)$, computes IRLS Huber weights, and exposes `energy(&self, params)`
for outlier rejection.

**`AffinePriorFactor`** is the brightness model made explicit: a prior on each
frame's affine transfer $(a, b)$, keeping the brightness parameters from
drifting into the geometry.

## 4. Weights

`PhotometricWeights` carries the pieces that decide how much a sample counts:

- the Huber threshold, in grey levels;
- the residual scale $\sigma$;
- the **dynamic weight**, the mechanism that tells the solve "this frame's
  residuals are worse than I thought — trust the other measurements more";
- the **exposure ratio** between the two views, which absorbs a brightness
  change that the reference's own normalization cannot.

These are the photometric analogue of a noise model, and they are applied
*inside* the factor: the photometric family whitens internally and must be
registered with `NoiseModel::null()` (chapter [Noise
Models](../core/noise.md)).

## 5. Worked example

A patch factor on an 8-pixel pattern with a 3-level pyramid. The factor
evaluates the pattern at the predicted projection in the current image, samples
the reference pattern (already warped and gain-matched by the consumer), and
writes eight rows. For `G = SE3`, the Jacobian is `8 × 12` across the two blocks
`[X ∈ SE3 (6), T_SC ∈ SE3 (6)]` (or `8 × 6` when `T_SC` is held fixed via
`HeldBlocks`), differentiating each sample's intensity through the projection
and `SE3` action. Eight rows against a 6-DoF pose block is strongly determined
along textured gradients and weak along constant-intensity contours, which
optimizer damping regularizes.

## 6. The catch

<div class="apx-warning">
<span class="apx-title">Warning — brightness constancy is an assumption, not a measurement</span>

Every photometric factor assumes the same physical surface produces the same
intensity (up to the affine transfer) in both views. Specular highlights,
saturation, rolling shutter, and auto-exposure break it, and the residual then
measures the violation rather than the motion. The robust weighting bounds the
damage; the *correct* handling of a violated assumption is to detect it
(an energy gate) and drop the measurement, which the consumer crates do.

</div>

<div class="apx-note">
<span class="apx-title">Note — the two-view form costs a second rendering</span>

`PhotometricTwoViewFactor` renders both views through the extrinsic at every
evaluation, so its cost is roughly double the single-view form's for the same
number of samples. That is the price of an honest extrinsic estimate, and it is
why the LIVO stack uses the single-view form when the extrinsic is held and
the two-view form only when it is estimated.

</div>

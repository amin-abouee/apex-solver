//! SE(2) photometric patch factor for optical-flow tracking.
//!
//! [`Se2PatchFactor`] implements [`Factor`](crate::factors::Factor) and computes:
//!
//! - **Residual** (52-D): normalized intensity difference between the template patch
//!   (extracted from frame 0) and the current patch (sampled from frame 1 at the
//!   SE(2)-warped pattern positions).
//! - **Jacobian** (52×3): `∂residual / ∂[tx, ty, θ]` evaluated at the current SE(2)
//!   estimate using image gradients in frame 1 (forward-compositional formulation).
//!
//! # Parameterization
//!
//! The variable is `params[0] = [tx, ty, θ]` and the Jacobian is taken with respect
//! to those three numbers *additively*, the way a lean Gauss-Newton loop updates
//! them (`state += δ`). It is therefore a three-vector variable: register it as
//! `ManifoldType::RN`, not as `ManifoldType::SE2`, whose `right_plus` rotates the
//! translation step by `R(θ)` and would need the Jacobian composed with that
//! rotation. Given the estimate, the `i`-th pattern point lands in frame 1 at:
//!
//! ```text
//! p_i = [tx, ty] + R(θ) * (PATTERN_RAW[i] / scale_down)
//! ```
//!
//! The Jacobian row for point `i`, with `m` the mean of the sampled current
//! intensities, `Ī_g` the mean of their gradients and `I_i` the sample, is:
//!
//! ```text
//! J[i, :] = (1 / m) * (∇I_i - (I_i / m) * Ī_g) * [[1, 0, -p'_y],
//!                                                  [0, 1,  p'_x]]
//! ```
//!
//! where `p' = R(θ) * (PATTERN_RAW[i] / scale_down)` is the rotated offset before
//! translation. The second term is the derivative of the patch mean; the
//! residual `I_i / m - T_i` depends on the state through `m`, and a Jacobian
//! without that term disagrees with central differences. The dependence of the
//! set of in-bounds samples on the state is neglected: a pixel crossing the
//! border is a discontinuity, not a derivative.
//!
//! `∇I_i` is the two-pixel central-difference gradient of
//! [`image_grad`](super::patch_sampling::image_grad), not the exact derivative of
//! the bilinear intensity, so on 8-bit texture the Jacobian differs from central
//! differences of the residual by about one grey level per pixel (an active test,
//! `normalized_photometric_jacobian_stays_within_the_stencil_mismatch`, pins the
//! measured bound). On a linear ramp the two agree exactly.
//!
//! # Out-of-bounds samples
//!
//! A pattern point whose warped position leaves the image (or whose template
//! sample was invalid) contributes a zero residual row and a zero Jacobian row:
//! `linearize` writes those zeros explicitly, so a caller's buffer need not be
//! pre-zeroed. If fewer than half the points are inbound, or the sampled patch
//! is black, the whole residual and Jacobian are zero.
//!
//! # Images
//!
//! The template frame is borrowed as a [`GrayView`] during construction; the
//! current frame is shared as an `Arc<GrayU8Image>` (see
//! [`patch_sampling`](super::patch_sampling)), so the factor does not depend on
//! the `image` crate.

use std::sync::Arc;

use faer::prelude::ReborrowMut;
use nalgebra::Vector2;

use super::patch_sampling::{
    GrayU8Image, GrayView, PATTERN_RAW, PATTERN52_SIZE, image_grad, inbound,
};
use crate::core::variable::ManifoldVariable;
use crate::factors::common::validate::{expect_manifolds, expect_size};
use crate::factors::{Factor, FactorResult};

/// Photometric patch factor using SE(2) warp.
///
/// Holds the pre-extracted template intensities and a reference to the current frame.
/// The optimizer variable connected to this factor is a single additive
/// `[tx, ty, θ]` three-vector, registered as `ManifoldType::RN` (not
/// `ManifoldType::SE2`; [`Factor::validate_variables`] rejects the latter).
pub struct Se2PatchFactor {
    /// Normalized template patch intensities: `raw[i] / template_mean`.
    /// Zero for invalid (out-of-bounds) points.
    template_data: [f64; PATTERN52_SIZE],
    /// Validity mask for each of the 52 template pattern points.
    template_valid: [bool; PATTERN52_SIZE],
    /// Current frame (frame 1) — sampled in `linearize`.
    current_image: Arc<GrayU8Image>,
    /// `PATTERN_RAW[i][0] / pattern_scale_down`, precomputed once here instead
    /// of on every `linearize` call: neither the pattern nor the scale change
    /// after construction, so it is the same `f64` value every iteration.
    /// (`pattern_scale_down` itself is not otherwise needed post-construction,
    /// so only its effect on the pattern is kept.)
    scaled_dx: [f64; PATTERN52_SIZE],
    /// `PATTERN_RAW[i][1] / pattern_scale_down`, see [`Self::scaled_dx`].
    scaled_dy: [f64; PATTERN52_SIZE],
}

impl Se2PatchFactor {
    /// Construct a `Se2PatchFactor` by extracting a template patch around `center` in `frame0`.
    ///
    /// # Arguments
    /// * `frame0`           — Reference (template) frame.
    /// * `center`           — Patch center in `frame0` pixel coordinates.
    /// * `current_image`    — Current frame to track into.
    /// * `pattern_scale_down` — Divisor for pattern offsets (2.0 matches `patch_tracker` default).
    ///
    /// # Returns
    /// `None` if fewer than half of the 52 pattern points land inside the image or the
    /// template mean is near zero.
    ///
    /// This returns an `Option` rather than a `FactorResult` on purpose: the
    /// tracker builds one factor per point per pyramid level, and a patch near
    /// the border or on a black region is an everyday, expected outcome that
    /// the caller handles by dropping the point. A typed, logged error here
    /// would put an error construction (and a log line) on that hot path for
    /// a case that is not a fault.
    pub fn new(
        frame0: GrayView<'_>,
        center: Vector2<f64>,
        current_image: Arc<GrayU8Image>,
        pattern_scale_down: f64,
    ) -> Option<Self> {
        let cx = center.x as f32;
        let cy = center.y as f32;
        let scale_down = pattern_scale_down as f32;

        let mut raw_template = [0.0f32; PATTERN52_SIZE];
        let mut template_valid = [false; PATTERN52_SIZE];
        let mut sum = 0.0f32;
        let mut num_valid = 0usize;

        for (i, &[dx, dy]) in PATTERN_RAW.iter().enumerate() {
            let px = cx + dx / scale_down;
            let py = cy + dy / scale_down;

            if inbound(frame0, px, py, 2)
                && let Some(val_grad) = image_grad(frame0, px, py)
            {
                raw_template[i] = val_grad[0];
                sum += val_grad[0];
                num_valid += 1;
                template_valid[i] = true;
            }
        }

        // Require at least half of the points to be valid.
        if num_valid < PATTERN52_SIZE / 2 {
            return None;
        }

        let mean = sum / num_valid as f32;
        if mean < f32::EPSILON {
            return None;
        }

        let mut template_data = [0.0f64; PATTERN52_SIZE];
        for i in 0..PATTERN52_SIZE {
            if template_valid[i] {
                template_data[i] = (raw_template[i] / mean) as f64;
            }
        }

        // Same expression `linearize` used to recompute per pattern point on
        // every Gauss-Newton iteration; identical operands and order, just
        // evaluated once here since it does not depend on the SE(2) estimate.
        let mut scaled_dx = [0.0f64; PATTERN52_SIZE];
        let mut scaled_dy = [0.0f64; PATTERN52_SIZE];
        for (i, &[dx, dy]) in PATTERN_RAW.iter().enumerate() {
            scaled_dx[i] = dx as f64 / pattern_scale_down;
            scaled_dy[i] = dy as f64 / pattern_scale_down;
        }

        Some(Self {
            template_data,
            template_valid,
            current_image,
            scaled_dx,
            scaled_dy,
        })
    }
}

/// The current frame sampled at the SE(2)-warped pattern: intensities, image
/// gradients, the rotated (pre-translation) pattern offsets and which points
/// landed inside the image.
struct WarpedSamples {
    intensity: [f64; PATTERN52_SIZE],
    grad_x: [f64; PATTERN52_SIZE],
    grad_y: [f64; PATTERN52_SIZE],
    /// Rotated offsets, needed for `∂/∂θ`.
    rot_px: [f64; PATTERN52_SIZE],
    rot_py: [f64; PATTERN52_SIZE],
    valid: [bool; PATTERN52_SIZE],
    sum: f64,
    num_valid: usize,
}

impl Se2PatchFactor {
    /// Sample the current image at the pattern warped by `[tx, ty, θ]`. Reuses
    /// `image_grad` to get intensity and spatial gradients in one call.
    #[inline]
    fn warp_pattern(&self, tx: f64, ty: f64, theta: f64) -> WarpedSamples {
        let current = self.current_image.view();
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        let mut samples = WarpedSamples {
            intensity: [0.0; PATTERN52_SIZE],
            grad_x: [0.0; PATTERN52_SIZE],
            grad_y: [0.0; PATTERN52_SIZE],
            rot_px: [0.0; PATTERN52_SIZE],
            rot_py: [0.0; PATTERN52_SIZE],
            valid: [false; PATTERN52_SIZE],
            sum: 0.0,
            num_valid: 0,
        };

        for i in 0..PATTERN52_SIZE {
            if !self.template_valid[i] {
                continue;
            }

            let scaled_dx = self.scaled_dx[i];
            let scaled_dy = self.scaled_dy[i];

            // Rotated offset (before translation).
            let rpx = cos_t * scaled_dx - sin_t * scaled_dy;
            let rpy = sin_t * scaled_dx + cos_t * scaled_dy;
            samples.rot_px[i] = rpx;
            samples.rot_py[i] = rpy;

            let wx = (tx + rpx) as f32;
            let wy = (ty + rpy) as f32;

            if inbound(current, wx, wy, 2)
                && let Some(val_grad) = image_grad(current, wx, wy)
            {
                samples.intensity[i] = val_grad[0] as f64;
                samples.grad_x[i] = val_grad[1] as f64;
                samples.grad_y[i] = val_grad[2] as f64;
                samples.sum += samples.intensity[i];
                samples.num_valid += 1;
                samples.valid[i] = true;
            }
        }
        samples
    }

    /// Residual: normalised current intensity minus normalised template.
    #[inline]
    fn write_residual(&self, samples: &WarpedSamples, inv_mean: f64, residual: &mut [f64]) {
        for (dst, ((&intensity, &valid), &template)) in residual.iter_mut().zip(
            samples
                .intensity
                .iter()
                .zip(samples.valid.iter())
                .zip(self.template_data.iter()),
        ) {
            *dst = if valid {
                intensity * inv_mean - template
            } else {
                0.0
            };
        }
    }
}

/// Jacobian (52×3): `∂residual[i] / ∂[tx, ty, θ]`, written into `jac`.
#[inline]
fn write_jacobian(samples: &WarpedSamples, inv_mean: f64, jac: &mut faer::mat::MatMut<'_, f64>) {
    //
    //   r_i  = I_i/m − T_i,     m = (1/N) Σ_j I_j
    //   ∂r_i = (1/m)·∂I_i − (I_i/m²)·∂m
    //        = (1/m)·(∂I_i − (I_i/m)·(1/N) Σ_j ∂I_j)
    //
    // The second term used to be dropped. It is not a small correction:
    // `(1/N) Σ_j ∂I_j` is the patch's *common-mode* gradient, and
    // subtracting it is exactly what makes the linearization agree with a
    // residual that was normalized to be insensitive to a uniform
    // brightness change. Without it the solver reads that common-mode
    // component as motion — worst on the ramps and edges that make a
    // corner trackable at all — so the step is biased along the gradient,
    // and the forward and backward solves are biased in opposite senses,
    // which the round-trip check then charges as error.
    //
    // `∂I_i` is [gx, gy, −rpy·gx + rpx·gy]. The dependence of the *valid
    // set* on the state stays neglected: a pixel crossing the border is a
    // discontinuity, not a derivative.
    let inv_valid = 1.0 / samples.num_valid as f64;
    let (mut mean_gx, mut mean_gy, mut mean_gt) = (0.0f64, 0.0f64, 0.0f64);
    for (((&valid, &gx), &gy), (&rpx, &rpy)) in samples
        .valid
        .iter()
        .zip(samples.grad_x.iter())
        .zip(samples.grad_y.iter())
        .zip(samples.rot_px.iter().zip(samples.rot_py.iter()))
    {
        if !valid {
            continue;
        }
        mean_gx += gx;
        mean_gy += gy;
        mean_gt += -rpy * gx + rpx * gy;
    }
    mean_gx *= inv_valid;
    mean_gy *= inv_valid;
    mean_gt *= inv_valid;

    for (i, ((((&valid, &gx), &gy), (&rpx, &rpy)), &intensity)) in samples
        .valid
        .iter()
        .zip(samples.grad_x.iter())
        .zip(samples.grad_y.iter())
        .zip(samples.rot_px.iter().zip(samples.rot_py.iter()))
        .zip(samples.intensity.iter())
        .enumerate()
    {
        if !valid {
            // Not inbound: no sample, so no derivative. Explicit zeros keep
            // the row defined whatever the caller's buffer held.
            for col in 0..3 {
                *jac.rb_mut().get_mut(i, col) = 0.0;
            }
            continue;
        }
        let normalized = intensity * inv_mean;
        *jac.rb_mut().get_mut(i, 0) = inv_mean * (gx - normalized * mean_gx);
        *jac.rb_mut().get_mut(i, 1) = inv_mean * (gy - normalized * mean_gy);
        *jac.rb_mut().get_mut(i, 2) = inv_mean * ((-rpy * gx + rpx * gy) - normalized * mean_gt);
    }
}

impl Factor for Se2PatchFactor {
    /// Compute the 52-D photometric residual and optional 52×3 Jacobian.
    ///
    /// `params[0]` is the additive `[tx, ty, θ]` vector. Rows of points that
    /// are not inbound are written as zeros, see the module docs.
    fn linearize(
        &self,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let [se2] = params else {
            return;
        };
        let &[tx, ty, theta] = se2 else {
            return;
        };
        let samples = self.warp_pattern(*tx, *ty, *theta);

        // Degenerate case: too few valid points or black patch. A zero residual
        // and zero Jacobian leave the state untouched rather than dragging the
        // solve toward a fabricated minimum.
        if samples.num_valid < PATTERN52_SIZE / 2 || samples.sum < f64::EPSILON {
            residual.fill(0.0);
            if let Some(ref mut jac) = jacobian {
                jac.fill(0.0);
            }
            return;
        }

        let mean_curr = samples.sum / samples.num_valid as f64;
        let inv_mean = 1.0 / mean_curr;

        self.write_residual(&samples, inv_mean, residual);

        let Some(ref mut jac) = jacobian else {
            return;
        };
        write_jacobian(&samples, inv_mean, jac);
    }

    fn residual_dim(&self) -> usize {
        PATTERN52_SIZE
    }

    fn jacobian_shape(&self) -> (usize, usize) {
        (PATTERN52_SIZE, 3)
    }

    /// The variable is one plain 3-vector (`ManifoldType::RN`). An `SE2`
    /// variable has the same three parameters but a different `right_plus`
    /// (it rotates the translation step), so the additive Jacobian would be
    /// silently wrong; it is rejected here instead.
    fn validate_variables(&self, variables: &[&dyn ManifoldVariable]) -> FactorResult<()> {
        const FACTOR: &str = "Se2PatchFactor";
        expect_manifolds(variables, &["Rn"], FACTOR)?;
        expect_size(variables[0], 0, 3, FACTOR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::FactorError;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Create a synthetic gradient image: intensity increases linearly with x.
    fn ramp_image(width: u32, height: u32) -> Result<GrayU8Image, FactorError> {
        GrayU8Image::from_fn(width, height, |x, _y| {
            ((x as f64 / width as f64) * 200.0 + 27.0) as u8
        })
    }

    /// A factor centred in a ramp image, tracking into that same image.
    fn identity_factor() -> Option<Se2PatchFactor> {
        let img = ramp_image(200, 200).ok()?;
        let center = Vector2::new(100.0, 100.0);
        Se2PatchFactor::new(img.view(), center, Arc::new(img.clone()), 2.0)
    }

    /// Adapt the buffer-based [`Factor::linearize`] to a value-returning form.
    fn evaluate(factor: &Se2PatchFactor, se2: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0; factor.residual_dim()];
        let mut jac_buf = vec![0.0; rows * cols];
        let jac = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[se2], &mut residual, Some(jac));
        (residual, jac_buf)
    }

    /// The analytic Jacobian must match central differences of the residual.
    ///
    /// This is the test that was missing: the residual is mean-normalized, so
    /// its derivative carries a common-mode term through `mean`. Dropping that
    /// term leaves a Jacobian that still has the right shape and still points
    /// roughly downhill, which is why only a finite-difference check catches
    /// it. A ramp is the adversarial case — a constant spatial gradient is
    /// pure common mode.
    #[test]
    fn jacobian_matches_finite_differences() -> TestResult {
        let Some(factor) = identity_factor() else {
            return Err("Se2PatchFactor::new should succeed at the image centre".into());
        };
        let (rows, cols) = factor.jacobian_shape();

        // Away from the exact template position, so the mean genuinely moves.
        let base = [101.3_f64, 99.4, 0.05];
        let (_, analytic) = evaluate(&factor, &base);

        // 0.1 px, not 1e-5: the image is sampled in `f32`, so at 128 grey levels
        // a rounding step is ~1e-5 in intensity. A 1e-5 px perturbation moves
        // the residual by ~1e-9 — three orders of magnitude *below* that floor,
        // so the difference measures rounding, not the derivative. A ramp has
        // no second derivative, so the central difference stays exact at 0.1.
        let eps = 0.1;
        for col in 0..cols {
            let mut plus = base;
            let mut minus = base;
            plus[col] += eps;
            minus[col] -= eps;
            let (residual_plus, _) = evaluate(&factor, &plus);
            let (residual_minus, _) = evaluate(&factor, &minus);

            for row in 0..rows {
                let fd = (residual_plus[row] - residual_minus[row]) / (2.0 * eps);
                let value = analytic[col * rows + row];
                let scale = 1.0 + fd.abs().max(value.abs());
                assert!(
                    (fd - value).abs() / scale < 1e-4,
                    "col {col} row {row}: analytic {value:.9}, finite difference {fd:.9}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_patch_factor_new_valid() -> TestResult {
        let img = ramp_image(200, 200)?;
        let center = Vector2::new(100.0, 100.0);
        let factor = Se2PatchFactor::new(img.view(), center, Arc::new(img.clone()), 2.0);
        assert!(
            factor.is_some(),
            "Se2PatchFactor::new should succeed on a valid image region"
        );
        Ok(())
    }

    #[test]
    fn test_patch_factor_new_near_border_fails() -> TestResult {
        let img = ramp_image(200, 200)?;
        // Place center very close to the border so most pattern points are out of bounds.
        let center = Vector2::new(2.0, 2.0);
        let factor = Se2PatchFactor::new(img.view(), center, Arc::new(img.clone()), 2.0);
        assert!(
            factor.is_none(),
            "Se2PatchFactor::new should return None when most points are out of bounds"
        );
        Ok(())
    }

    #[test]
    fn test_residual_identity_warp_near_zero() -> TestResult {
        // When the SE2 is at the template center with zero rotation, the residual
        // should be near zero (both patches sample the same region).
        let Some(factor) = identity_factor() else {
            return Err("Se2PatchFactor::new should succeed at the image centre".into());
        };

        let (residual, _) = evaluate(&factor, &[100.0, 100.0, 0.0]);

        let max_err = residual.iter().fold(0.0f64, |acc, r| acc.max(r.abs()));
        assert!(
            max_err < 1e-6,
            "Residual should be ~0 when current == template; got max |r| = {max_err}"
        );
        Ok(())
    }

    #[test]
    fn test_jacobian_shape() -> TestResult {
        let Some(factor) = identity_factor() else {
            return Err("Se2PatchFactor::new should succeed at the image centre".into());
        };

        let (residual, jac_buf) = evaluate(&factor, &[100.0, 100.0, 0.0]);

        assert_eq!(residual.len(), PATTERN52_SIZE);
        assert_eq!(factor.jacobian_shape(), (PATTERN52_SIZE, 3));
        assert_eq!(jac_buf.len(), PATTERN52_SIZE * 3);
        Ok(())
    }

    #[test]
    fn test_residual_dim() -> TestResult {
        let Some(factor) = identity_factor() else {
            return Err("Se2PatchFactor::new should succeed at the image centre".into());
        };
        assert_eq!(factor.residual_dim(), PATTERN52_SIZE);
        Ok(())
    }
}

#[cfg(test)]
mod numerics_tests {
    use super::*;
    use crate::factors::FactorError;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    // The conformance harness (`factors::common::conformance`) differences with a
    // 1e-6 step. This factor samples the image at `f32` positions, whose spacing
    // near 100 px is ~8e-6, so a 1e-6 step moves nothing and the difference
    // measures rounding. The finite-difference checks here use a 1e-4 px step
    // (and 0.1 px in `jacobian_matches_finite_differences`).

    fn textured(width: u32, height: u32) -> Result<GrayU8Image, FactorError> {
        GrayU8Image::from_fn(width, height, |x, y| {
            let xf = f64::from(x);
            let yf = f64::from(y);
            let value =
                120.0 + 50.0 * (0.17 * xf + 0.07 * yf).sin() + 35.0 * (0.05 * xf - 0.19 * yf).cos();
            value.clamp(1.0, 254.0) as u8
        })
    }

    /// Largest analytic/finite-difference Jacobian gap the gradient stencil mismatch
    /// allows: measured 3.09e-2 on this image and state, bounded with headroom.
    const STENCIL_MISMATCH_BOUND: f64 = 5.0e-2;

    fn evaluate(
        factor: &Se2PatchFactor,
        state: &[f64; 3],
        with_jacobian: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let (rows, columns) = factor.jacobian_shape();
        let mut residual = vec![0.0; rows];
        let mut jacobian_data = vec![0.0; rows * columns];
        if with_jacobian {
            let jacobian =
                faer::mat::MatMut::from_column_major_slice_mut(&mut jacobian_data, rows, columns);
            factor.linearize(&[state], &mut residual, Some(jacobian));
        } else {
            factor.linearize(&[state], &mut residual, None);
        }
        (residual, jacobian_data)
    }

    /// Multiplicative exposure change is the one brightness transformation that
    /// division by the patch mean is intended to remove.
    #[test]
    fn residual_is_stable_under_gain_without_clipping() -> TestResult {
        let source = GrayU8Image::from_fn(160, 120, |x, y| {
            30 + ((3 * x + 5 * y + (x * y) % 17) % 70) as u8
        })?;
        let brighter = GrayU8Image::from_fn(160, 120, |x, y| {
            source
                .view()
                .pixel(x, y)
                .unwrap_or_default()
                .saturating_mul(2)
        })?;
        let center = Vector2::new(80.0, 60.0);
        let factor = Se2PatchFactor::new(source.view(), center, Arc::new(brighter), 2.0)
            .ok_or("failed to construct a valid patch factor")?;
        let (residual, _) = evaluate(&factor, &[center.x, center.y, 0.0], false);
        let maximum = residual.iter().fold(0.0_f64, |value, r| value.max(r.abs()));
        assert!(maximum < 1.0e-6, "gain-only residual is {maximum:.3e}");
        Ok(())
    }

    /// The analytic Jacobian versus central differences of the residual on 8-bit
    /// texture, with the error bound the gradient stencil allows.
    ///
    /// The residual is `I_i / mean(I) - T_i` and the Jacobian carries the
    /// patch-mean term `-(I_i / m^2) * d(mean)/d(state)` (it is exact on a ramp,
    /// see `jacobian_matches_finite_differences`, which fails by 8e-3 when that
    /// term is dropped). What remains is a stencil mismatch: `image_grad` returns
    /// a two-pixel central-difference gradient while the sampled intensity is the
    /// bilinear interpolant, whose per-cell derivative is a one-pixel difference.
    /// On a ramp the two agree; on 8-bit texture they differ by the quantization
    /// and curvature of neighbouring pixels (about one grey level per pixel),
    /// independent of the finite-difference step. Closing it needs the exact
    /// interpolant gradient, which changes the numerics and is deliberately not
    /// part of the move, so this test pins the measured size instead of the
    /// 2e-4 an exact gradient would reach. A regression that drops the mean term
    /// or breaks the rotation column exceeds the bound.
    #[test]
    fn normalized_photometric_jacobian_stays_within_the_stencil_mismatch() -> TestResult {
        let image = textured(200, 180)?;
        let factor = Se2PatchFactor::new(
            image.view(),
            Vector2::new(100.0, 90.0),
            Arc::new(image.clone()),
            2.0,
        )
        .ok_or("failed to construct a valid patch factor")?;
        let state = [100.37, 89.71, 0.021];
        let (_, analytic) = evaluate(&factor, &state, true);
        let rows = factor.residual_dim();
        let epsilon = 1.0e-4_f64;
        let mut maximum_error = 0.0_f64;

        for column in 0..3 {
            let mut plus = state;
            plus[column] += epsilon;
            let mut minus = state;
            minus[column] -= epsilon;
            let (residual_plus, _) = evaluate(&factor, &plus, false);
            let (residual_minus, _) = evaluate(&factor, &minus, false);
            for row in 0..rows {
                let finite_difference =
                    (residual_plus[row] - residual_minus[row]) / (2.0 * epsilon);
                let analytic_value = analytic[column * rows + row];
                maximum_error = maximum_error.max((finite_difference - analytic_value).abs());
            }
        }

        assert!(
            maximum_error < STENCIL_MISMATCH_BOUND,
            "maximum analytic/finite-difference error is {maximum_error:.3e}"
        );
        Ok(())
    }

    /// A black current patch (sum below `f64::EPSILON`) yields a zero residual
    /// and zero Jacobian rather than a fabricated minimum.
    #[test]
    fn a_black_current_patch_gives_zero_residual_and_jacobian() -> TestResult {
        let reference = textured(160, 120)?;
        let black = GrayU8Image::new(160, 120, vec![0u8; 160 * 120])?;
        let factor = Se2PatchFactor::new(
            reference.view(),
            Vector2::new(80.0, 60.0),
            Arc::new(black),
            2.0,
        )
        .ok_or("failed to construct a valid patch factor")?;
        let (residual, jacobian) = evaluate(&factor, &[80.0, 60.0, 0.0], true);
        assert!(residual.iter().all(|&v| v == 0.0));
        assert!(jacobian.iter().all(|&v| v == 0.0));
        Ok(())
    }

    /// An SE(2) variable has three parameters too, but its `right_plus` rotates
    /// the translation step, so the additive Jacobian would be silently wrong:
    /// registration accepts only the plain `RN` vector.
    #[test]
    fn registration_accepts_rn_and_rejects_se2() -> TestResult {
        use crate::core::variable::Variable;
        use apex_manifolds::rn::Rn;
        use apex_manifolds::se2::SE2;

        let image = textured(160, 120)?;
        let factor = Se2PatchFactor::new(
            image.view(),
            Vector2::new(80.0, 60.0),
            Arc::new(image.clone()),
            2.0,
        )
        .ok_or("failed to construct a valid patch factor")?;

        let rn: Variable<Rn> =
            Variable::new(Rn::new(nalgebra::DVector::from_vec(vec![80.0, 60.0, 0.0])));
        let rn2: Variable<Rn> = Variable::new(Rn::new(nalgebra::DVector::zeros(2)));
        let se2: Variable<SE2> = Variable::new(SE2::from_xy_angle(80.0, 60.0, 0.0));
        assert!(factor.validate_variables(&[&rn]).is_ok());
        assert!(factor.validate_variables(&[&se2]).is_err());
        assert!(factor.validate_variables(&[&rn2]).is_err());
        assert!(factor.validate_variables(&[]).is_err());
        assert!(factor.validate_variables(&[&rn, &rn]).is_err());
        Ok(())
    }

    /// Rows of samples that are not inbound are written as zeros even when the
    /// caller's buffers held other values.
    #[test]
    fn out_of_bounds_rows_are_written_as_zeros() -> TestResult {
        let image = textured(160, 120)?;
        let factor = Se2PatchFactor::new(
            image.view(),
            Vector2::new(80.0, 60.0),
            Arc::new(image.clone()),
            2.0,
        )
        .ok_or("failed to construct a valid patch factor")?;
        // Shifted so the left part of the pattern leaves the image but more
        // than half of it stays inbound.
        let state = [3.0, 60.0, 0.0];
        let rows = factor.residual_dim();
        let mut residual = vec![9.0; rows];
        let mut data = vec![9.0; rows * 3];
        let jacobian = faer::mat::MatMut::from_column_major_slice_mut(&mut data, rows, 3);
        factor.linearize(&[&state], &mut residual, Some(jacobian));
        let zero_rows: Vec<usize> = (0..rows).filter(|&i| residual[i] == 0.0).collect();
        assert!(
            !zero_rows.is_empty() && zero_rows.len() < rows / 2,
            "expected some, but fewer than half, out-of-bounds rows: {}",
            zero_rows.len()
        );
        for &i in &zero_rows {
            for col in 0..3 {
                assert_eq!(data[col * rows + i], 0.0, "row {i} col {col}");
            }
        }
        Ok(())
    }

    /// A wrong number of blocks or a short parameter block leaves the output
    /// untouched instead of panicking.
    #[test]
    fn malformed_parameters_are_ignored() -> TestResult {
        let image = textured(160, 120)?;
        let factor = Se2PatchFactor::new(
            image.view(),
            Vector2::new(80.0, 60.0),
            Arc::new(image.clone()),
            2.0,
        )
        .ok_or("failed to construct a valid patch factor")?;
        let mut residual = vec![7.0; PATTERN52_SIZE];
        factor.linearize(&[&[80.0, 60.0]], &mut residual, None);
        factor.linearize(&[], &mut residual, None);
        assert!(residual.iter().all(|&v| v == 7.0));
        Ok(())
    }
}

#[cfg(test)]
mod linearize_equality_tests {
    use super::*;
    use crate::factors::FactorError;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Pre-hoisting reference: recomputes `dx / scale_down` inside the loop
    /// on every call instead of reading the precomputed `scaled_dx`/`scaled_dy`
    /// fields — same expression and operand order, just evaluated at a
    /// different time. Kept only to check the hoisted fast path against it
    /// bit for bit.
    fn linearize_reference(
        factor: &Se2PatchFactor,
        scale_down: f64,
        params: &[&[f64]],
        residual: &mut [f64],
        mut jacobian: Option<faer::mat::MatMut<'_, f64>>,
    ) {
        let [se2] = params else {
            return;
        };
        let &[tx, ty, theta] = se2 else {
            return;
        };
        let current = factor.current_image.view();
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        let mut current_intensity = [0.0f64; PATTERN52_SIZE];
        let mut grad_x = [0.0f64; PATTERN52_SIZE];
        let mut grad_y = [0.0f64; PATTERN52_SIZE];
        let mut rot_px = [0.0f64; PATTERN52_SIZE];
        let mut rot_py = [0.0f64; PATTERN52_SIZE];
        let mut current_valid = [false; PATTERN52_SIZE];
        let mut sum_curr = 0.0f64;
        let mut num_valid_curr = 0usize;

        for (i, &[dx, dy]) in PATTERN_RAW.iter().enumerate() {
            if !factor.template_valid[i] {
                continue;
            }

            let scaled_dx = dx as f64 / scale_down;
            let scaled_dy = dy as f64 / scale_down;

            let rpx = cos_t * scaled_dx - sin_t * scaled_dy;
            let rpy = sin_t * scaled_dx + cos_t * scaled_dy;
            rot_px[i] = rpx;
            rot_py[i] = rpy;

            let wx = (tx + rpx) as f32;
            let wy = (ty + rpy) as f32;

            if inbound(current, wx, wy, 2)
                && let Some(val_grad) = image_grad(current, wx, wy)
            {
                current_intensity[i] = val_grad[0] as f64;
                grad_x[i] = val_grad[1] as f64;
                grad_y[i] = val_grad[2] as f64;
                sum_curr += current_intensity[i];
                num_valid_curr += 1;
                current_valid[i] = true;
            }
        }

        if num_valid_curr < PATTERN52_SIZE / 2 || sum_curr < f64::EPSILON {
            residual.fill(0.0);
            if let Some(ref mut jac) = jacobian {
                jac.fill(0.0);
            }
            return;
        }

        let mean_curr = sum_curr / num_valid_curr as f64;
        let inv_mean = 1.0 / mean_curr;

        for (dst, ((&intensity, &valid), &template)) in residual.iter_mut().zip(
            current_intensity
                .iter()
                .zip(current_valid.iter())
                .zip(factor.template_data.iter()),
        ) {
            *dst = if valid {
                intensity * inv_mean - template
            } else {
                0.0
            };
        }

        let Some(ref mut jac) = jacobian else {
            return;
        };

        let inv_valid = 1.0 / num_valid_curr as f64;
        let (mut mean_gx, mut mean_gy, mut mean_gt) = (0.0f64, 0.0f64, 0.0f64);
        for (((&valid, &gx), &gy), (&rpx, &rpy)) in current_valid
            .iter()
            .zip(grad_x.iter())
            .zip(grad_y.iter())
            .zip(rot_px.iter().zip(rot_py.iter()))
        {
            if !valid {
                continue;
            }
            mean_gx += gx;
            mean_gy += gy;
            mean_gt += -rpy * gx + rpx * gy;
        }
        mean_gx *= inv_valid;
        mean_gy *= inv_valid;
        mean_gt *= inv_valid;

        for (i, ((((&valid, &gx), &gy), (&rpx, &rpy)), &intensity)) in current_valid
            .iter()
            .zip(grad_x.iter())
            .zip(grad_y.iter())
            .zip(rot_px.iter().zip(rot_py.iter()))
            .zip(current_intensity.iter())
            .enumerate()
        {
            if !valid {
                continue;
            }
            let normalized = intensity * inv_mean;
            *jac.rb_mut().get_mut(i, 0) = inv_mean * (gx - normalized * mean_gx);
            *jac.rb_mut().get_mut(i, 1) = inv_mean * (gy - normalized * mean_gy);
            *jac.rb_mut().get_mut(i, 2) =
                inv_mean * ((-rpy * gx + rpx * gy) - normalized * mean_gt);
        }
    }

    /// Deterministic, non-flat texture at frequencies incommensurate with the
    /// pattern spacing, so every warped sample sees genuinely different pixels.
    fn textured(width: u32, height: u32) -> Result<GrayU8Image, FactorError> {
        GrayU8Image::from_fn(width, height, |x, y| {
            let xf = f64::from(x);
            let yf = f64::from(y);
            let value = 120.0
                + 55.0 * (0.19 * xf + 0.09 * yf).sin()
                + 35.0 * (0.07 * xf - 0.21 * yf).cos()
                + 12.0 * (0.4 * xf).sin() * (0.4 * yf).cos();
            value.clamp(1.0, 254.0) as u8
        })
    }

    fn evaluate_new(factor: &Se2PatchFactor, se2: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0; rows];
        let mut jac_buf = vec![0.0; rows * cols];
        let jac = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        factor.linearize(&[se2], &mut residual, Some(jac));
        (residual, jac_buf)
    }

    fn evaluate_reference(
        factor: &Se2PatchFactor,
        scale_down: f64,
        se2: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let (rows, cols) = factor.jacobian_shape();
        let mut residual = vec![0.0; rows];
        let mut jac_buf = vec![0.0; rows * cols];
        let jac = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_buf, rows, cols);
        linearize_reference(factor, scale_down, &[se2], &mut residual, Some(jac));
        (residual, jac_buf)
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Residual and Jacobian must match the pre-hoisting reference bit for
    /// bit across a dense grid of SE(2) values (translation and rotation),
    /// well inside the image where the full pattern stays valid.
    #[test]
    fn matches_reference_across_many_se2_values() -> TestResult {
        let template = textured(200, 160)?;
        let current = textured(200, 160)?;
        let center = Vector2::new(100.0, 80.0);
        let scale_down = 2.0;
        let factor = Se2PatchFactor::new(template.view(), center, Arc::new(current), scale_down)
            .ok_or("Se2PatchFactor::new should succeed at the image centre")?;

        let txs = [96.0, 98.5, 100.0, 100.37, 101.9, 103.4];
        let tys = [76.0, 78.2, 80.0, 80.71, 82.6, 84.1];
        let thetas = [-0.3, -0.1, -0.02, 0.0, 0.017, 0.09, 0.25];

        let mut checked = 0usize;
        for &tx in &txs {
            for &ty in &tys {
                for &theta in &thetas {
                    let se2 = [tx, ty, theta];
                    let (residual_new, jac_new) = evaluate_new(&factor, &se2);
                    let (residual_ref, jac_ref) = evaluate_reference(&factor, scale_down, &se2);
                    assert_eq!(
                        bits(&residual_new),
                        bits(&residual_ref),
                        "residual mismatch at tx={tx}, ty={ty}, theta={theta}"
                    );
                    assert_eq!(
                        bits(&jac_new),
                        bits(&jac_ref),
                        "jacobian mismatch at tx={tx}, ty={ty}, theta={theta}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 200, "too few SE2 samples: {checked}");
        Ok(())
    }

    /// The residual-only call path (`jacobian = None`) skips the Jacobian
    /// loop entirely; check it separately since it is a distinct early return.
    #[test]
    fn matches_reference_without_jacobian() -> TestResult {
        let template = textured(200, 160)?;
        let current = textured(200, 160)?;
        let center = Vector2::new(100.0, 80.0);
        let scale_down = 2.0;
        let factor = Se2PatchFactor::new(template.view(), center, Arc::new(current), scale_down)
            .ok_or("Se2PatchFactor::new should succeed at the image centre")?;

        let se2 = [101.3, 79.4, 0.05];
        let rows = factor.residual_dim();

        let mut residual_new = vec![0.0; rows];
        factor.linearize(&[&se2], &mut residual_new, None);

        let mut residual_ref = vec![0.0; rows];
        linearize_reference(&factor, scale_down, &[&se2], &mut residual_ref, None);

        assert_eq!(bits(&residual_new), bits(&residual_ref));
        Ok(())
    }

    /// Degenerate branch: warp the patch almost entirely out of bounds so
    /// `num_valid_curr < PATTERN52_SIZE / 2` fires and both implementations
    /// take the zero-fill path instead of the normalized-residual one.
    #[test]
    fn matches_reference_in_degenerate_out_of_bounds_case() -> TestResult {
        let template = textured(200, 160)?;
        let current = textured(200, 160)?;
        let center = Vector2::new(100.0, 80.0);
        let scale_down = 2.0;
        let factor = Se2PatchFactor::new(template.view(), center, Arc::new(current), scale_down)
            .ok_or("Se2PatchFactor::new should succeed at the image centre")?;

        let se2 = [-500.0, -500.0, 0.4];
        let (rows, cols) = factor.jacobian_shape();

        let mut residual_new = vec![1.0; rows];
        let mut jac_new_buf = vec![1.0; rows * cols];
        let jac_new = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_new_buf, rows, cols);
        factor.linearize(&[&se2], &mut residual_new, Some(jac_new));

        let mut residual_ref = vec![1.0; rows];
        let mut jac_ref_buf = vec![1.0; rows * cols];
        let jac_ref = faer::mat::MatMut::from_column_major_slice_mut(&mut jac_ref_buf, rows, cols);
        linearize_reference(
            &factor,
            scale_down,
            &[&se2],
            &mut residual_ref,
            Some(jac_ref),
        );

        assert_eq!(bits(&residual_new), bits(&residual_ref));
        assert_eq!(bits(&jac_new_buf), bits(&jac_ref_buf));
        assert!(
            residual_new.iter().all(|&v| v == 0.0),
            "expected the zero-fill degenerate branch to have fired"
        );
        Ok(())
    }
}

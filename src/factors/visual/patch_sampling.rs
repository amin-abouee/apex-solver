//! Sampling support for the SE(2) optical-flow patch factor: the 52-point
//! diamond pattern, bounds checking and bilinear intensity-and-gradient
//! sampling on 8-bit grey images.
//!
//! # Image types
//!
//! The sampling code reads raw row-major `u8` pixels and does not depend on
//! the `image` crate, so enabling it costs no downstream user an image
//! dependency. Two small types carry the pixels:
//!
//! - [`GrayView`] borrows a `&[u8]` plus its size, validated once at
//!   construction. It is `Copy`, so [`inbound`] and [`image_grad`] take it by
//!   value and nothing is copied per call.
//! - [`GrayU8Image`] owns a `Vec<u8>`. A factor outlives any borrow (it is
//!   boxed into a `Problem`), so it holds an `Arc<GrayU8Image>`, which the
//!   factors of one pyramid level share.
//!
//! A caller that holds an `image::GrayImage` builds a view with
//! `GrayView::new(img.width(), img.height(), img.as_raw())`, which is
//! zero-copy, and an owned image with `GrayU8Image::new(w, h, img.into_raw())`,
//! which moves the buffer when the `GrayImage` is not needed afterwards.
//! Implementing a trait of this crate for `GrayImage` would break the orphan
//! rule downstream, which is why the pixels travel as a slice.
//!
//! These helpers are reached through this module,
//! `apex_solver::factors::visual::patch_sampling`; only the image types and the
//! factor are re-exported flat from `factors::visual`.
//!
//! The arithmetic is the `f32` bilinear scheme of the original apex-cv
//! implementation, unchanged, so results are bit-identical to it.

use crate::error::ErrorLogging;
use crate::factors::{FactorError, FactorResult};

/// Number of points in the 52-point diamond patch pattern.
pub const PATTERN52_SIZE: usize = 52;

/// Raw (unscaled) offsets for the 52-point diamond pattern.
///
/// Each entry is `[dx, dy]` in half-pixel units (divide by `pattern_scale_down`,
/// typically `2.0`, to get pixel offsets).
pub const PATTERN_RAW: [[f32; 2]; PATTERN52_SIZE] = [
    [-3.0, 7.0],
    [-1.0, 7.0],
    [1.0, 7.0],
    [3.0, 7.0],
    [-5.0, 5.0],
    [-3.0, 5.0],
    [-1.0, 5.0],
    [1.0, 5.0],
    [3.0, 5.0],
    [5.0, 5.0],
    [-7.0, 3.0],
    [-5.0, 3.0],
    [-3.0, 3.0],
    [-1.0, 3.0],
    [1.0, 3.0],
    [3.0, 3.0],
    [5.0, 3.0],
    [7.0, 3.0],
    [-7.0, 1.0],
    [-5.0, 1.0],
    [-3.0, 1.0],
    [-1.0, 1.0],
    [1.0, 1.0],
    [3.0, 1.0],
    [5.0, 1.0],
    [7.0, 1.0],
    [-7.0, -1.0],
    [-5.0, -1.0],
    [-3.0, -1.0],
    [-1.0, -1.0],
    [1.0, -1.0],
    [3.0, -1.0],
    [5.0, -1.0],
    [7.0, -1.0],
    [-7.0, -3.0],
    [-5.0, -3.0],
    [-3.0, -3.0],
    [-1.0, -3.0],
    [1.0, -3.0],
    [3.0, -3.0],
    [5.0, -3.0],
    [7.0, -3.0],
    [-5.0, -5.0],
    [-3.0, -5.0],
    [-1.0, -5.0],
    [1.0, -5.0],
    [3.0, -5.0],
    [5.0, -5.0],
    [-3.0, -7.0],
    [-1.0, -7.0],
    [1.0, -7.0],
    [3.0, -7.0],
];

fn check_pixels(width: u32, height: u32, len: usize) -> FactorResult<()> {
    let expected = (width as usize).checked_mul(height as usize);
    if expected == Some(len) {
        return Ok(());
    }
    Err(FactorError::DimensionMismatch {
        factor: "GrayView",
        what: "pixel buffer",
        expected: expected.unwrap_or(usize::MAX),
        actual: len,
    }
    .log())
}

/// A borrowed 8-bit grey image: row-major, no row padding, so pixel
/// `(x, y)` is `pixels[y * width + x]`.
///
/// `Copy`; sampling through a view reads the borrowed buffer directly.
#[derive(Clone, Copy, Debug)]
pub struct GrayView<'a> {
    width: u32,
    height: u32,
    pixels: &'a [u8],
}

impl<'a> GrayView<'a> {
    /// A view over `pixels`. An empty image (`0 × 0`) is allowed; it simply
    /// has no inbound pixel.
    ///
    /// # Errors
    ///
    /// `pixels` is not `width · height` long.
    pub fn new(width: u32, height: u32, pixels: &'a [u8]) -> FactorResult<Self> {
        check_pixels(width, height, pixels.len())?;
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The row-major pixel buffer.
    pub fn as_raw(&self) -> &'a [u8] {
        self.pixels
    }

    /// Pixel `(x, y)`, or `None` outside the image.
    pub fn pixel(&self, x: u32, y: u32) -> Option<u8> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.pixels
            .get(y as usize * self.width as usize + x as usize)
            .copied()
    }
}

/// An owned 8-bit grey image: row-major, no row padding.
#[derive(Clone, Debug)]
pub struct GrayU8Image {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl GrayU8Image {
    /// An image from row-major pixels. An empty image (`0 × 0`) is allowed.
    ///
    /// # Errors
    ///
    /// `pixels` is not `width · height` long.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> FactorResult<Self> {
        check_pixels(width, height, pixels.len())?;
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// An image from a function of the pixel coordinates `(x, y)`.
    ///
    /// # Errors
    ///
    /// `width · height` overflows `usize` (reachable on 32-bit targets); it is
    /// checked before any pixel is generated. Otherwise the buffer has exactly
    /// `width · height` entries and construction cannot fail.
    pub fn from_fn(width: u32, height: u32, pixel: impl Fn(u32, u32) -> u8) -> FactorResult<Self> {
        if (width as usize).checked_mul(height as usize).is_none() {
            check_pixels(width, height, 0)?;
        }
        let pixels = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| pixel(x, y))
            .collect();
        Self::new(width, height, pixels)
    }

    /// Image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The row-major pixel buffer.
    pub fn as_raw(&self) -> &[u8] {
        &self.pixels
    }

    /// Give the pixel buffer back.
    pub fn into_raw(self) -> Vec<u8> {
        self.pixels
    }

    /// A borrowed view of this image.
    pub fn view(&self) -> GrayView<'_> {
        GrayView {
            width: self.width,
            height: self.height,
            pixels: &self.pixels,
        }
    }
}

/// Returns `true` if pixel `(x, y)` (rounded to nearest integer) is at least
/// `radius` pixels away from all four image borders.
///
/// An image no wider (or taller) than `2 · radius` has no such pixel. A NaN
/// coordinate, or one that rounds to a negative pixel (`x <= -0.5`), is never
/// inbound, for any `radius`, including `0`: the explicit check matters there,
/// because the `as u32` cast saturates negative and NaN values to `0`, which
/// `radius = 0` would otherwise accept.
pub fn inbound(image: GrayView<'_>, x: f32, y: f32, radius: u32) -> bool {
    // False for NaN as well.
    if !(x > -0.5 && y > -0.5) {
        return false;
    }
    let xi = x.round() as u32;
    let yi = y.round() as u32;
    xi >= radius
        && yi >= radius
        && xi < image.width().saturating_sub(radius)
        && yi < image.height().saturating_sub(radius)
}

/// Sample intensity and spatial gradients at sub-pixel position `(x, y)`.
///
/// Returns `[intensity, dx, dy]` where:
/// - `intensity` is bilinearly interpolated from the 2×2 pixel neighbourhood,
/// - `dx` and `dy` are half-pixel central differences, each computed via two
///   bilinear samples at `x±1` (resp. `y±1`).
///
/// `None` when the 4×4 neighbourhood the samples read (columns `⌊x⌋−1 ..=
/// ⌊x⌋+2`, rows `⌊y⌋−1 ..= ⌊y⌋+2`) leaves the image, or for a non-finite
/// coordinate. Every position [`inbound`] accepts with `radius = 2` has its
/// neighbourhood inside, so callers that check that first always get `Some`.
///
/// The buffer is row-major with no padding, so after the one bounds check this
/// indexes the raw buffer directly instead of twelve bounds-checked pixel
/// reads.
pub fn image_grad(image: GrayView<'_>, x: f32, y: f32) -> Option<[f32; 3]> {
    // Also false for NaN.
    if !(x >= 1.0 && y >= 1.0) {
        return None;
    }
    let ix = x.floor() as u32;
    let iy = y.floor() as u32;
    let (width, height) = (image.width(), image.height());
    if ix.checked_add(2)? >= width || iy.checked_add(2)? >= height {
        return None;
    }

    let dx = x - ix as f32;
    let dy = y - iy as f32;
    let ddx = 1.0 - dx;
    let ddy = 1.0 - dy;

    let stride = image.width() as usize;
    let raw = image.as_raw();
    let base = iy as usize * stride + ix as usize;
    let row_m1 = base - stride;
    let row_p1 = base + stride;
    let row_p2 = base + 2 * stride;

    let p = |i: usize| raw[i] as f32;

    let px0y0 = p(base);
    let px1y0 = p(base + 1);
    let px0y1 = p(row_p1);
    let px1y1 = p(row_p1 + 1);

    let intensity = ddx * ddy * px0y0 + ddx * dy * px0y1 + dx * ddy * px1y0 + dx * dy * px1y1;

    // dx: central difference at x±1
    let pxm1y0 = p(base - 1);
    let pxm1y1 = p(row_p1 - 1);
    let res_mx = ddx * ddy * pxm1y0 + ddx * dy * pxm1y1 + dx * ddy * px0y0 + dx * dy * px0y1;

    let px2y0 = p(base + 2);
    let px2y1 = p(row_p1 + 2);
    let res_px = ddx * ddy * px1y0 + ddx * dy * px1y1 + dx * ddy * px2y0 + dx * dy * px2y1;

    let grad_x = 0.5 * (res_px - res_mx);

    // dy: central difference at y±1
    let px0ym1 = p(row_m1);
    let px1ym1 = p(row_m1 + 1);
    let res_my = ddx * ddy * px0ym1 + ddx * dy * px0y0 + dx * ddy * px1ym1 + dx * dy * px1y0;

    let px0y2 = p(row_p2);
    let px1y2 = p(row_p2 + 1);
    let res_py = ddx * ddy * px0y1 + ddx * dy * px0y2 + dx * ddy * px1y1 + dx * dy * px1y2;

    let grad_y = 0.5 * (res_py - res_my);

    Some([intensity, grad_x, grad_y])
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Pre-optimization reference: twelve bounds-checked pixel reads instead
    /// of raw-buffer indexing, but the exact same arithmetic. Kept only so the
    /// fast path can be checked against it bit for bit.
    fn image_grad_reference(image: GrayView<'_>, x: f32, y: f32) -> [f32; 3] {
        let ix = x.floor() as u32;
        let iy = y.floor() as u32;

        let dx = x - ix as f32;
        let dy = y - iy as f32;
        let ddx = 1.0 - dx;
        let ddy = 1.0 - dy;

        let p = |col: u32, row: u32| image.pixel(col, row).map_or(0.0, f32::from);

        let px0y0 = p(ix, iy);
        let px1y0 = p(ix + 1, iy);
        let px0y1 = p(ix, iy + 1);
        let px1y1 = p(ix + 1, iy + 1);

        let intensity = ddx * ddy * px0y0 + ddx * dy * px0y1 + dx * ddy * px1y0 + dx * dy * px1y1;

        let pxm1y0 = p(ix - 1, iy);
        let pxm1y1 = p(ix - 1, iy + 1);
        let res_mx = ddx * ddy * pxm1y0 + ddx * dy * pxm1y1 + dx * ddy * px0y0 + dx * dy * px0y1;

        let px2y0 = p(ix + 2, iy);
        let px2y1 = p(ix + 2, iy + 1);
        let res_px = ddx * ddy * px1y0 + ddx * dy * px1y1 + dx * ddy * px2y0 + dx * dy * px2y1;

        let grad_x = 0.5 * (res_px - res_mx);

        let px0ym1 = p(ix, iy - 1);
        let px1ym1 = p(ix + 1, iy - 1);
        let res_my = ddx * ddy * px0ym1 + ddx * dy * px0y0 + dx * ddy * px1ym1 + dx * dy * px1y0;

        let px0y2 = p(ix, iy + 2);
        let px1y2 = p(ix + 1, iy + 2);
        let res_py = ddx * ddy * px0y1 + ddx * dy * px0y2 + dx * ddy * px1y1 + dx * dy * px1y2;

        let grad_y = 0.5 * (res_py - res_my);

        [intensity, grad_x, grad_y]
    }

    /// Deterministic, non-flat texture: two sinusoids at incommensurate
    /// frequencies so bilinear interpolation and both central differences
    /// each see genuinely different pixel values everywhere in the grid.
    fn textured(width: u32, height: u32) -> Result<GrayU8Image, FactorError> {
        GrayU8Image::from_fn(width, height, |x, y| {
            let xf = f64::from(x);
            let yf = f64::from(y);
            let value = 120.0
                + 60.0 * (0.21 * xf + 0.11 * yf).sin()
                + 40.0 * (0.09 * xf - 0.23 * yf).cos()
                + 15.0 * (0.5 * xf).sin() * (0.5 * yf).cos();
            value.clamp(1.0, 254.0) as u8
        })
    }

    fn bits(a: [f32; 3]) -> [u32; 3] {
        [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()]
    }

    /// Dense grid over sub-pixel offsets (including exact integer positions)
    /// at every inbound integer base of a textured image: the raw-index fast
    /// path must reproduce the bounds-checked reference bit for bit.
    #[test]
    fn matches_reference_on_dense_subpixel_grid() -> TestResult {
        let owned = textured(64, 48)?;
        let image = owned.view();
        let fracs = [0.0f32, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.999];
        let mut checked = 0usize;
        for iy in 2..(image.height() - 3) {
            for ix in 2..(image.width() - 3) {
                for &fx in &fracs {
                    for &fy in &fracs {
                        let x = ix as f32 + fx;
                        let y = iy as f32 + fy;
                        if !inbound(image, x, y, 2) {
                            continue;
                        }
                        let fast = image_grad(image, x, y).unwrap_or_default();
                        let reference = image_grad_reference(image, x, y);
                        assert_eq!(bits(fast), bits(reference), "mismatch at x={x}, y={y}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 10_000, "grid too sparse: only {checked} samples");
        Ok(())
    }

    /// Positions right at the `inbound(.., radius = 2)` limit: the corners of
    /// the valid region, where `image_grad` reads pixels closest to the border
    /// and off-by-one stride arithmetic would show up first.
    #[test]
    fn matches_reference_near_inbound_limit() -> TestResult {
        let owned = textured(64, 48)?;
        let image = owned.view();
        let (w, h) = (image.width(), image.height());
        let fracs = [0.0f32, 0.001, 0.25, 0.499, 0.5, 0.501, 0.75, 0.999];
        let xs = [2.0f32, 3.0, (w - 4) as f32, (w - 3) as f32];
        let ys = [2.0f32, 3.0, (h - 4) as f32, (h - 3) as f32];
        let mut checked = 0usize;
        for &bx in &xs {
            for &by in &ys {
                for &fx in &fracs {
                    for &fy in &fracs {
                        let x = bx + fx;
                        let y = by + fy;
                        if !inbound(image, x, y, 2) {
                            continue;
                        }
                        let fast = image_grad(image, x, y).unwrap_or_default();
                        let reference = image_grad_reference(image, x, y);
                        assert_eq!(bits(fast), bits(reference), "mismatch at x={x}, y={y}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked > 50,
            "boundary grid too sparse: only {checked} samples"
        );
        Ok(())
    }

    /// Exact integer coordinates are the `dx == dy == 0.0` corner of the
    /// bilinear weights, worth its own explicit check.
    #[test]
    fn matches_reference_on_integer_coordinates() -> TestResult {
        let owned = textured(32, 32)?;
        let image = owned.view();
        let mut checked = 0usize;
        for iy in 2..(image.height() - 3) {
            for ix in 2..(image.width() - 3) {
                let (x, y) = (ix as f32, iy as f32);
                let fast = image_grad(image, x, y).unwrap_or_default();
                let reference = image_grad_reference(image, x, y);
                assert_eq!(bits(fast), bits(reference), "mismatch at x={x}, y={y}");
                checked += 1;
            }
        }
        assert!(checked > 500, "grid too sparse: only {checked} samples");
        Ok(())
    }

    /// Out-of-image and non-finite positions are refused instead of reading
    /// out of bounds.
    #[test]
    fn positions_whose_neighbourhood_leaves_the_image_are_refused() -> TestResult {
        let owned = textured(16, 12)?;
        let image = owned.view();
        for (x, y) in [
            (0.5, 5.0),
            (5.0, 0.2),
            (-3.0, 5.0),
            (14.0, 5.0),
            (5.0, 10.0),
            (f32::NAN, 5.0),
            (f32::INFINITY, 5.0),
            (1e12, 5.0),
        ] {
            assert!(image_grad(image, x, y).is_none(), "({x}, {y})");
        }
        assert!(image_grad(image, 1.0, 1.0).is_some());
        assert!(image_grad(image, 13.9, 9.9).is_some());
        Ok(())
    }

    /// An image no wider than twice the radius has no inbound pixel.
    #[test]
    fn a_tiny_image_has_no_inbound_pixel() -> TestResult {
        let owned = textured(3, 3)?;
        for x in [0.0f32, 1.0, 1.5, 2.0] {
            assert!(!inbound(owned.view(), x, x, 2));
        }
        let empty = GrayU8Image::new(0, 0, Vec::new())?;
        assert!(!inbound(empty.view(), 0.0, 0.0, 0));
        Ok(())
    }

    /// With `radius = 0` the `as u32` cast alone would accept a negative or NaN
    /// coordinate (it saturates to 0); the explicit check refuses them.
    #[test]
    fn radius_zero_refuses_negative_and_nan_coordinates() -> TestResult {
        let owned = textured(16, 12)?;
        let image = owned.view();
        for (x, y) in [
            (-0.5, 5.0),
            (-3.0, 5.0),
            (5.0, -0.6),
            (f32::NAN, 5.0),
            (5.0, f32::NAN),
            (f32::NEG_INFINITY, 5.0),
            (f32::INFINITY, 5.0),
        ] {
            assert!(!inbound(image, x, y, 0), "({x}, {y})");
        }
        // -0.4 rounds to pixel 0, which is inside.
        assert!(inbound(image, -0.4, 0.0, 0));
        assert!(inbound(image, 0.0, 0.0, 0));
        Ok(())
    }

    #[test]
    fn a_buffer_of_the_wrong_length_is_rejected() {
        assert!(GrayView::new(4, 3, &[0u8; 11]).is_err());
        assert!(GrayU8Image::new(4, 3, vec![0u8; 13]).is_err());
        assert!(GrayView::new(4, 3, &[0u8; 12]).is_ok());
    }

    #[test]
    fn pixel_reads_are_row_major_and_bounds_checked() -> TestResult {
        let image = GrayU8Image::new(3, 2, vec![1, 2, 3, 4, 5, 6])?;
        let view = image.view();
        assert_eq!(view.pixel(2, 0), Some(3));
        assert_eq!(view.pixel(0, 1), Some(4));
        assert_eq!(view.pixel(3, 0), None);
        assert_eq!(view.pixel(0, 2), None);
        assert_eq!(image.into_raw(), vec![1, 2, 3, 4, 5, 6]);
        Ok(())
    }

    #[test]
    fn the_diamond_pattern_has_52_distinct_points() {
        assert_eq!(PATTERN_RAW.len(), PATTERN52_SIZE);
        for (i, a) in PATTERN_RAW.iter().enumerate() {
            for b in &PATTERN_RAW[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}

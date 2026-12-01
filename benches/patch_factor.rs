//! Criterion benchmark for the SE(2) optical-flow patch factor.
//!
//! - `patch_factor/linearize_at_origin`: one residual-and-Jacobian evaluation of
//!   a 52-point patch, the call a tracker makes once per point, per pyramid
//!   level and per Gauss-Newton iteration.
//!
//! ```bash
//! cargo bench --bench patch_factor
//! ```
//!
//! The images are a deterministic sinusoidal texture and a copy shifted by a
//! few pixels, so every run times the same arithmetic. Absolute numbers are not
//! comparable with apex-cv's blob fixture; compare runs of this benchmark with
//! each other.

use std::hint::black_box;
use std::sync::Arc;

use apex_solver::factors::Factor;
use apex_solver::factors::visual::{GrayU8Image, Se2PatchFactor};
use criterion::{Criterion, criterion_group, criterion_main};
use nalgebra::Vector2;

fn texture(x: f64, y: f64) -> u8 {
    let value = 120.0
        + 55.0 * (0.19 * x + 0.09 * y).sin()
        + 35.0 * (0.07 * x - 0.21 * y).cos()
        + 12.0 * (0.4 * x).sin() * (0.4 * y).cos();
    value.clamp(1.0, 254.0) as u8
}

fn bench_patch_factor(c: &mut Criterion) {
    let images = GrayU8Image::from_fn(640, 480, |x, y| texture(f64::from(x), f64::from(y)))
        .and_then(|frame0| {
            let moved = GrayU8Image::from_fn(640, 480, |x, y| {
                texture(f64::from(x) - 2.5, f64::from(y) - 1.5)
            })?;
            Ok((frame0, moved))
        });
    let Ok((frame0, moved)) = images else {
        tracing::error!("patch_factor: image construction failed");
        return;
    };
    let Some(factor) = Se2PatchFactor::new(
        frame0.view(),
        Vector2::new(200.0, 150.0),
        Arc::new(moved),
        2.0,
    ) else {
        tracing::error!("patch_factor: construction failed on the fixture");
        return;
    };

    let mut group = c.benchmark_group("patch_factor");
    group.bench_function("linearize_at_origin", |b| {
        b.iter(|| {
            let params = [0.0_f64, 0.0, 0.0];
            let mut residual = [0.0_f64; 52];
            let mut jacobian = [[0.0_f64; 3]; 52];
            let flat = jacobian.as_flattened_mut();
            factor.linearize(
                &[&params],
                &mut residual,
                Some(faer::mat::MatMut::from_row_major_slice_mut(flat, 52, 3)),
            );
            black_box((residual, jacobian))
        })
    });
    group.finish();
}

criterion_group!(benches, bench_patch_factor);
criterion_main!(benches);

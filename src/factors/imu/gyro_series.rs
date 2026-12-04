//! [`GyroSeries`]: a gyroscope recording integrated once, queried for the
//! rotation over any time interval in constant time.
//!
//! Camera-IMU and LiDAR-IMU rotation estimation (and anything else that
//! compares the gyro with another sensor's rotation) asks the same question
//! thousands of times, at times that shift while the time offset is being
//! fitted: *how did the body turn between `t0` and `t1`, and how much would a
//! gyro bias change that?* This type answers it from a single pass over the
//! samples.
//!
//! # Integration
//!
//! Between samples `k` and `k + 1` the rate is taken as the mean
//! `(w_k + w_{k+1}) / 2` (midpoint rule), so the orientation at sample `k + 1`
//! is `R_{k+1} = R_k Exp((w_k + w_{k+1}) / 2 * dt_k)`. The cumulative
//! orientations `R_k` start at the identity at the first sample; only their
//! ratios mean anything. Between samples the orientation follows the same
//! constant mean rate, so [`GyroSeries::delta`] is exact for the integrated
//! signal at any query time, not only at sample times.
//!
//! The rotation of the body over `[t0, t1]` is the body-frame increment
//! `R(t0)^-1 R(t1)`: the rotation taking body coordinates at `t1` into body
//! coordinates at `t0`. Integrating the rotation (not the rate vector)
//! keeps the non-commutative terms that reach a tenth of a degree over a
//! 3-degree interval of a handheld recording.
//!
//! # Bias sensitivity
//!
//! A constant gyro bias `b` (rad/s, the correction is `w - b`) turns the
//! increment into `Delta(b) = Delta(0) Exp(-S b)` to first order, with
//!
//! ```text
//! S = Delta(0)^T R(t0)^T  integral_{t0}^{t1} R(t) dt.
//! ```
//!
//! (A bias error `b dt` made at time `t` is carried to the end of the interval
//! by `R(t -> t1)^T`.) The integral is kept as prefix sums of the trapezoid
//! rule over the cumulative orientations, so `S` costs the same two lookups as
//! the increment. The first-order step is exact to `(|b| dt)^2`, about 1e-7
//! rad for the 0.1 rad/s biases of a consumer gyro over 50 ms.
//!
//! # Gaps
//!
//! A sample interval longer than [`GyroOptions::max_gap_s`] is a gap: the
//! integration still runs across it (there is nothing better to do), but a
//! query that touches one returns `None` instead of a rotation made of a
//! guess. 50 ms is the default, ten 200 Hz samples.

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use thiserror::Error;

use super::ImuMeasurement;
use crate::error::ErrorLogging;

/// Fewest samples a [`GyroSeries`] needs: one interval.
pub const MIN_GYRO_SAMPLES: usize = 2;

/// Errors from building a [`GyroSeries`].
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum GyroError {
    /// Fewer samples than one interval needs.
    #[error("{got} gyro samples, need at least {required}")]
    TooFewSamples {
        /// Samples given.
        got: usize,
        /// Samples needed.
        required: usize,
    },

    /// Times and rates are not the same length.
    #[error("{times} gyro times but {rates} rates")]
    LengthMismatch {
        /// Number of times.
        times: usize,
        /// Number of rates.
        rates: usize,
    },

    /// A sample time does not follow its predecessor.
    #[error("gyro sample {index} does not come after sample {}", .index - 1)]
    NonMonotonicTimes {
        /// The offending index.
        index: usize,
    },

    /// A time or a rate is NaN or infinite.
    #[error("gyro sample {index} is not finite")]
    NonFinite {
        /// The offending index.
        index: usize,
    },

    /// The gap threshold is not a positive finite time.
    #[error("the gap threshold must be finite and positive, got {value}")]
    InvalidGap {
        /// The rejected value, seconds.
        value: f64,
    },
}

/// Options of [`GyroSeries`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GyroOptions {
    /// A sample interval longer than this is a gap that no query may touch,
    /// seconds. Finite and positive.
    pub max_gap_s: f64,
}

impl Default for GyroOptions {
    fn default() -> Self {
        Self { max_gap_s: 0.05 }
    }
}

/// The rotation of the body over a time interval and what moves it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GyroDelta {
    /// The increment `R(t0)^-1 R(t1)` of the gyro as recorded (no bias
    /// correction): the rotation taking body coordinates at `t1` into those
    /// at `t0`.
    pub rotation: UnitQuaternion<f64>,
    /// `S` of the module docs: with a bias `b` removed, the increment is
    /// `rotation * Exp(-S b)` to first order.
    pub bias_jacobian: Matrix3<f64>,
    /// The recorded rate at `t0`, rad/s, interpolated linearly (bias not
    /// removed).
    pub rate_start: Vector3<f64>,
    /// The recorded rate at `t1`, rad/s, interpolated linearly.
    pub rate_end: Vector3<f64>,
}

impl GyroDelta {
    /// The increment with the constant bias `bias` (rad/s) removed from the
    /// recorded rates, to first order in `bias * (t1 - t0)`.
    pub fn rotation_with_bias(&self, bias: &Vector3<f64>) -> UnitQuaternion<f64> {
        self.rotation * UnitQuaternion::from_scaled_axis(-(self.bias_jacobian * bias))
    }
}

/// A gyroscope recording with its cumulative midpoint integration.
///
/// See the module docs. Sample times are seconds on any common origin shared
/// with whatever the series is compared against (a camera's frame times, a
/// LiDAR's scan times); only differences matter to this type.
#[derive(Debug, Clone)]
pub struct GyroSeries {
    times: Vec<f64>,
    rates: Vec<Vector3<f64>>,
    /// `R_k`, the cumulative orientation at sample `k`.
    orientations: Vec<UnitQuaternion<f64>>,
    /// `R_k` as a matrix, kept so the interval sums need no conversion.
    matrices: Vec<Matrix3<f64>>,
    /// `W_k`, the trapezoid integral of `R(t)` from the first sample to `k`.
    integrals: Vec<Matrix3<f64>>,
    /// Number of gap intervals among the first `k` intervals.
    gaps_before: Vec<usize>,
    max_gap_s: f64,
}

impl GyroSeries {
    /// Integrate the gyroscopes of `samples`, timestamped in seconds.
    ///
    /// # Errors
    ///
    /// As [`Self::from_rates`].
    pub fn new(samples: &[ImuMeasurement], options: GyroOptions) -> Result<Self, GyroError> {
        let times: Vec<f64> = samples.iter().map(|s| s.timestamp).collect();
        let rates: Vec<Vector3<f64>> = samples.iter().map(|s| s.measurement.gyroscopes).collect();
        Self::from_rates(&times, &rates, options)
    }

    /// Integrate angular rates `rates` (rad/s, body frame) sampled at `times`
    /// (seconds, strictly increasing).
    ///
    /// # Errors
    ///
    /// [`GyroError::LengthMismatch`], [`GyroError::TooFewSamples`] for fewer
    /// than [`MIN_GYRO_SAMPLES`], [`GyroError::NonMonotonicTimes`] and
    /// [`GyroError::NonFinite`] for a bad sample and [`GyroError::InvalidGap`]
    /// for a bad gap threshold.
    pub fn from_rates(
        times: &[f64],
        rates: &[Vector3<f64>],
        options: GyroOptions,
    ) -> Result<Self, GyroError> {
        if !(options.max_gap_s.is_finite() && options.max_gap_s > 0.0) {
            return Err(GyroError::InvalidGap {
                value: options.max_gap_s,
            }
            .log());
        }
        if times.len() != rates.len() {
            return Err(GyroError::LengthMismatch {
                times: times.len(),
                rates: rates.len(),
            }
            .log());
        }
        if times.len() < MIN_GYRO_SAMPLES {
            return Err(GyroError::TooFewSamples {
                got: times.len(),
                required: MIN_GYRO_SAMPLES,
            }
            .log());
        }
        for (index, (time, rate)) in times.iter().zip(rates).enumerate() {
            if !(time.is_finite() && rate.iter().all(|v| v.is_finite())) {
                return Err(GyroError::NonFinite { index }.log());
            }
            if index > 0 && *time <= times[index - 1] {
                return Err(GyroError::NonMonotonicTimes { index }.log());
            }
        }

        let n = times.len();
        let mut orientations = Vec::with_capacity(n);
        let mut matrices = Vec::with_capacity(n);
        let mut integrals = Vec::with_capacity(n);
        let mut gaps_before = Vec::with_capacity(n);
        let mut orientation = UnitQuaternion::identity();
        let mut integral = Matrix3::zeros();
        let mut gaps = 0;
        for k in 0..n {
            let matrix = orientation.to_rotation_matrix().into_inner();
            orientations.push(orientation);
            matrices.push(matrix);
            integrals.push(integral);
            gaps_before.push(gaps);
            if let (Some(next_time), Some(next_rate)) = (times.get(k + 1), rates.get(k + 1)) {
                let dt = next_time - times[k];
                orientation *=
                    UnitQuaternion::from_scaled_axis((rates[k] + next_rate) * (0.5 * dt));
                let next_matrix = orientation.to_rotation_matrix().into_inner();
                integral += (matrix + next_matrix) * (0.5 * dt);
                gaps += usize::from(dt > options.max_gap_s);
            }
        }
        Ok(Self {
            times: times.to_vec(),
            rates: rates.to_vec(),
            orientations,
            matrices,
            integrals,
            gaps_before,
            max_gap_s: options.max_gap_s,
        })
    }

    /// Number of samples.
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Whether the series has no samples (never true: a series has at least
    /// [`MIN_GYRO_SAMPLES`]).
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// First and last sample time, seconds.
    pub fn time_range(&self) -> (f64, f64) {
        let last = self.times.len().saturating_sub(1);
        (
            self.times.first().copied().unwrap_or(0.0),
            self.times.get(last).copied().unwrap_or(0.0),
        )
    }

    /// The gap threshold, seconds.
    pub fn max_gap_s(&self) -> f64 {
        self.max_gap_s
    }

    /// Number of gap intervals in the recording.
    pub fn gap_count(&self) -> usize {
        self.gaps_before.last().copied().unwrap_or(0)
    }

    /// Index `k` of the sample interval `[t_k, t_{k+1}]` containing `t`
    /// (`t_k <= t < t_{k+1}`), clamped to the last interval; `None` outside
    /// the recording.
    fn interval_of(&self, t: f64) -> Option<usize> {
        let (first, last) = self.time_range();
        if !(t >= first && t <= last) {
            return None;
        }
        let after = self.times.partition_point(|&s| s <= t);
        Some(
            after
                .saturating_sub(1)
                .min(self.times.len().saturating_sub(2)),
        )
    }

    /// As [`Self::interval_of`] but a query time on a sample belongs to the
    /// interval that ends there: the interval a range ends in.
    fn interval_ending_at(&self, t: f64) -> Option<usize> {
        let (first, last) = self.time_range();
        if !(t >= first && t <= last) {
            return None;
        }
        let before = self.times.partition_point(|&s| s < t);
        Some(before.saturating_sub(1))
    }

    /// The recorded mean rate over interval `k` (the rate the orientation
    /// follows inside it).
    fn mean_rate(&self, k: usize) -> Vector3<f64> {
        (self.rates[k] + self.rates[k + 1]) * 0.5
    }

    /// Orientation, its matrix and the prefix integral of `R` at time `t`
    /// inside interval `k`.
    fn state_at(&self, k: usize, t: f64) -> (UnitQuaternion<f64>, Matrix3<f64>, Matrix3<f64>) {
        let s = t - self.times[k];
        let orientation =
            self.orientations[k] * UnitQuaternion::from_scaled_axis(self.mean_rate(k) * s);
        let matrix = orientation.to_rotation_matrix().into_inner();
        let integral = self.integrals[k] + (self.matrices[k] + matrix) * (0.5 * s);
        (orientation, matrix, integral)
    }

    /// The recorded angular rate at `t`, interpolated linearly between
    /// samples, rad/s; `None` outside the recording or inside a gap.
    pub fn rate_at(&self, t: f64) -> Option<Vector3<f64>> {
        let k = self.interval_of(t)?;
        if self.gaps_before[k + 1] != self.gaps_before[k] {
            return None;
        }
        let u = (t - self.times[k]) / (self.times[k + 1] - self.times[k]);
        Some(self.rates[k] * (1.0 - u) + self.rates[k + 1] * u)
    }

    /// The rotation over `[t0, t1]`: [`GyroDelta`].
    ///
    /// `None` when the interval is empty or reversed, reaches outside the
    /// recording, or touches a gap (a sample interval longer than
    /// [`GyroOptions::max_gap_s`]).
    pub fn delta(&self, t0: f64, t1: f64) -> Option<GyroDelta> {
        if !(t0.is_finite() && t1.is_finite()) || t1 <= t0 {
            return None;
        }
        let k0 = self.interval_of(t0)?;
        let k1 = self.interval_ending_at(t1)?.max(k0);
        if self.gaps_before[k1 + 1] != self.gaps_before[k0] {
            return None;
        }
        let (q0, m0, p0) = self.state_at(k0, t0);
        let (q1, _, p1) = self.state_at(k1, t1);
        let rotation = q0.inverse() * q1;
        let bias_jacobian =
            rotation.to_rotation_matrix().into_inner().transpose() * m0.transpose() * (p1 - p0);
        let rate = |k: usize, t: f64| {
            let u = (t - self.times[k]) / (self.times[k + 1] - self.times[k]);
            self.rates[k] * (1.0 - u) + self.rates[k + 1] * u
        };
        Some(GyroDelta {
            rotation,
            bias_jacobian,
            rate_start: rate(k0, t0),
            rate_end: rate(k1, t1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// A smooth three-axis rate, rad/s.
    fn rate(t: f64) -> Vector3<f64> {
        Vector3::new(
            0.9 * (1.3 * t).sin(),
            0.7 * (0.9 * t + 1.0).cos(),
            0.5 * (2.1 * t).sin() + 0.2,
        )
    }

    fn series(hz: f64, seconds: f64) -> Result<GyroSeries, GyroError> {
        let n = (hz * seconds) as usize;
        let times: Vec<f64> = (0..n).map(|k| k as f64 / hz).collect();
        let rates: Vec<Vector3<f64>> = times.iter().map(|&t| rate(t)).collect();
        GyroSeries::from_rates(&times, &rates, GyroOptions::default())
    }

    /// The rotation of the exact rate, by fine ordered integration.
    fn exact(t0: f64, t1: f64, bias: &Vector3<f64>) -> UnitQuaternion<f64> {
        let steps = 20_000;
        let dt = (t1 - t0) / steps as f64;
        let mut q = UnitQuaternion::identity();
        for i in 0..steps {
            let t = t0 + (i as f64 + 0.5) * dt;
            q *= UnitQuaternion::from_scaled_axis((rate(t) - bias) * dt);
        }
        q
    }

    #[test]
    fn the_increment_matches_a_fine_integration_at_any_time() -> TestResult {
        let gyro = series(200.0, 10.0)?;
        for &(t0, t1) in &[(1.0013, 1.0511), (3.2004, 3.2499), (7.777, 7.8)] {
            let delta = gyro.delta(t0, t1).ok_or("inside the recording")?;
            let error = (delta.rotation.inverse() * exact(t0, t1, &Vector3::zeros()))
                .angle()
                .to_degrees();
            assert!(
                error < 0.01,
                "increment off by {error} deg over [{t0}, {t1}]"
            );
        }
        Ok(())
    }

    #[test]
    fn the_first_order_bias_correction_matches_a_biased_integration() -> TestResult {
        let gyro = series(200.0, 10.0)?;
        let bias = Vector3::new(0.04, -0.03, 0.05);
        let (t0, t1) = (2.0031, 2.0522);
        let delta = gyro.delta(t0, t1).ok_or("inside the recording")?;
        let corrected = delta.rotation_with_bias(&bias);
        let truth = exact(t0, t1, &bias);
        let error = (corrected.inverse() * truth).angle();
        // The uncorrected increment is off by about |b| dt = 3.8e-3 rad.
        let uncorrected = (delta.rotation.inverse() * truth).angle();
        assert!(uncorrected > 2e-3, "the bias should matter: {uncorrected}");
        assert!(error < 2e-5, "first-order correction off by {error} rad");
        Ok(())
    }

    #[test]
    fn a_query_outside_the_recording_or_reversed_is_none() -> TestResult {
        let gyro = series(200.0, 2.0)?;
        assert!(gyro.delta(-0.1, 0.5).is_none());
        assert!(gyro.delta(0.5, 2.5).is_none());
        assert!(gyro.delta(1.0, 1.0).is_none());
        assert!(gyro.delta(1.2, 1.0).is_none());
        Ok(())
    }

    #[test]
    fn a_query_over_a_gap_is_none_and_the_rest_still_answers() -> TestResult {
        let hz = 200.0;
        // Samples 101..=111 are missing: a 60 ms hole, over the 50 ms limit.
        let times: Vec<f64> = (0..400)
            .filter(|k| !(101..112).contains(k))
            .map(|k| f64::from(k) / hz)
            .collect();
        let rates: Vec<Vector3<f64>> = times.iter().map(|&t| rate(t)).collect();
        let gyro = GyroSeries::from_rates(&times, &rates, GyroOptions::default())?;
        assert_eq!(gyro.gap_count(), 1);
        assert!(gyro.delta(0.45, 0.60).is_none(), "spans the gap");
        assert!(
            gyro.delta(0.46, 0.50).is_some(),
            "ends where the gap starts"
        );
        assert!(
            gyro.delta(0.56, 0.60).is_some(),
            "starts where the gap ends"
        );
        assert!(gyro.delta(1.0, 1.2).is_some());
        assert!(gyro.rate_at(0.53).is_none());
        Ok(())
    }

    #[test]
    fn bad_samples_are_refused() {
        let rates = [Vector3::zeros(), Vector3::zeros()];
        let opts = GyroOptions::default();
        assert!(matches!(
            GyroSeries::from_rates(&[0.0], &rates[..1], opts),
            Err(GyroError::TooFewSamples { .. })
        ));
        assert!(matches!(
            GyroSeries::from_rates(&[0.0, 1.0, 2.0], &rates, opts),
            Err(GyroError::LengthMismatch { .. })
        ));
        assert!(matches!(
            GyroSeries::from_rates(&[0.0, 0.0], &rates, opts),
            Err(GyroError::NonMonotonicTimes { index: 1 })
        ));
        assert!(matches!(
            GyroSeries::from_rates(&[0.0, f64::NAN], &rates, opts),
            Err(GyroError::NonFinite { index: 1 })
        ));
        assert!(matches!(
            GyroSeries::from_rates(&[0.0, 1.0], &rates, GyroOptions { max_gap_s: 0.0 }),
            Err(GyroError::InvalidGap { .. })
        ));
    }
}

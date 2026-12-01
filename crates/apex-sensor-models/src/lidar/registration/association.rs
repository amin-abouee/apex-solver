//! Associating a timestamped trajectory with another by time.
//!
//! Ground truth and an estimate are sampled at different instants, so before
//! two trajectories can be aligned or compared, one is read off at the other's
//! stamps. A reference with a gap in it — motion capture that lost the
//! platform for minutes — has nothing to say inside the gap: interpolating
//! across it would compare against a straight line the platform never took.
//! Every function here therefore takes the longest spacing that still counts
//! as covered, and refuses to answer inside anything longer.
//!
//! Samples must be sorted by time. Any type can be a sample by implementing
//! [`Timestamped`] (and [`TimedPosition`] for interpolation); plain `f64`
//! times and `(f64, Vector3<f64>)` pairs already are.

use std::ops::Range;

use nalgebra::Vector3;

/// Something that happened at a time \[s\].
pub trait Timestamped {
    /// The time \[s\].
    fn timestamp(&self) -> f64;
}

/// A position at a time.
pub trait TimedPosition: Timestamped {
    /// The position.
    fn position(&self) -> Vector3<f64>;
}

impl Timestamped for f64 {
    fn timestamp(&self) -> f64 {
        *self
    }
}

impl Timestamped for (f64, Vector3<f64>) {
    fn timestamp(&self) -> f64 {
        self.0
    }
}

impl TimedPosition for (f64, Vector3<f64>) {
    fn position(&self) -> Vector3<f64> {
        self.1
    }
}

/// The samples bracketing `t`: `(i, i)` when `t` falls on sample `i`,
/// `(i - 1, i)` when it falls between them, `None` outside the series.
fn bracket<S: Timestamped>(samples: &[S], t: f64) -> Option<(usize, usize)> {
    let after = samples.partition_point(|sample| sample.timestamp() < t);
    if samples.get(after)?.timestamp() == t {
        return Some((after, after));
    }
    Some((after.checked_sub(1)?, after))
}

/// Whether `t` lies on a sample, or between two consecutive samples at most
/// `max_gap` apart.
pub fn covers<S: Timestamped>(samples: &[S], t: f64, max_gap: f64) -> bool {
    span_within(samples, t, max_gap).is_some()
}

/// [`bracket`], kept only when the bracketing samples are at most `max_gap`
/// apart.
fn span_within<S: Timestamped>(samples: &[S], t: f64, max_gap: f64) -> Option<(usize, usize)> {
    let (before, after) = bracket(samples, t)?;
    let span = samples.get(after)?.timestamp() - samples.get(before)?.timestamp();
    (span <= max_gap).then_some((before, after))
}

/// The position at `t`, linearly interpolated between the two samples
/// bracketing it.
///
/// `None` where [`covers`] is false: outside the series, or inside a gap
/// longer than `max_gap`.
pub fn position_at<S: TimedPosition>(samples: &[S], t: f64, max_gap: f64) -> Option<Vector3<f64>> {
    let (before, after) = span_within(samples, t, max_gap)?;
    let (before, after) = (samples.get(before)?, samples.get(after)?);
    let span = after.timestamp() - before.timestamp();
    if span <= 0.0 {
        return Some(before.position());
    }
    let alpha = (t - before.timestamp()) / span;
    Some(before.position() + (after.position() - before.position()) * alpha)
}

/// Index of the sample closest to `t`, if it is within `tolerance` of it.
pub fn nearest<S: Timestamped>(samples: &[S], t: f64, tolerance: f64) -> Option<usize> {
    let after = samples.partition_point(|sample| sample.timestamp() < t);
    let distance = |index: usize| {
        samples
            .get(index)
            .map(|sample| (sample.timestamp() - t).abs())
    };
    let closest = match (after.checked_sub(1), distance(after)) {
        (Some(before), Some(next)) if distance(before).is_some_and(|prior| prior < next) => before,
        (Some(before), None) => before,
        _ => after,
    };
    distance(closest)
        .is_some_and(|gap| gap <= tolerance)
        .then_some(closest)
}

/// The runs of samples with no spacing longer than `max_gap`, as index
/// ranges, in order. A lone sample is a run of one.
pub fn covered_runs<S: Timestamped>(samples: &[S], max_gap: f64) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    let mut start = 0;
    for (index, pair) in samples.windows(2).enumerate() {
        if pair[1].timestamp() - pair[0].timestamp() > max_gap {
            runs.push(start..index + 1);
            start = index + 1;
        }
    }
    if start < samples.len() {
        runs.push(start..samples.len());
    }
    runs
}

/// Relative translation error over `delta` seconds, as an RMS \[m\].
///
/// For every sample `i`, the first sample `j` at least `delta` later is its
/// partner; the error is how far the estimate's displacement `e_j − e_i`
/// differs from the reference's `t_j − t_i` rotated into the estimate's frame
/// by `rotation` (the alignment's rotation; translation cancels). Unlike the
/// absolute error it measures drift per `delta`, not accumulated drift.
///
/// `times`, `truth` and `estimate` are parallel and sorted by time. `None`
/// when no pair is `delta` apart or the slices differ in length.
pub fn relative_translation_rmse(
    times: &[f64],
    truth: &[Vector3<f64>],
    estimate: &[Vector3<f64>],
    rotation: &nalgebra::UnitQuaternion<f64>,
    delta: f64,
) -> Option<f64> {
    if truth.len() != times.len()
        || estimate.len() != times.len()
        || !delta.is_finite()
        || delta <= 0.0
    {
        return None;
    }
    let mut squared = 0.0;
    let mut pairs = 0usize;
    let mut j = 0usize;
    for (i, &start) in times.iter().enumerate() {
        let target = start + delta;
        while j < times.len() && times[j] < target {
            j += 1;
        }
        let (Some(truth_j), Some(estimate_j)) = (truth.get(j), estimate.get(j)) else {
            break;
        };
        let reference = rotation * (truth_j - truth[i]);
        squared += ((estimate_j - estimate[i]) - reference).norm_squared();
        pairs += 1;
    }
    (pairs > 0).then(|| (squared / pairs as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// 100 Hz for one second, nothing for 200 s, 100 Hz for one second —
    /// the shape of a TUM VI corridor's ground truth.
    fn with_gap() -> Vec<(f64, Vector3<f64>)> {
        let mut samples: Vec<(f64, Vector3<f64>)> = (0..100)
            .map(|k| (0.01 * f64::from(k), Vector3::new(f64::from(k), 0.0, 0.0)))
            .collect();
        samples.extend((0..100).map(|k| {
            (
                201.0 + 0.01 * f64::from(k),
                Vector3::new(0.0, f64::from(k), 0.0),
            )
        }));
        samples
    }

    #[test]
    fn short_gaps_are_covered_and_long_ones_are_not() {
        let times = [0.0, 0.01, 0.02, 0.4, 5.0, 5.01];
        assert!(covers(&times, 0.015, 0.5));
        assert!(covers(&times, 0.2, 0.5));
        assert!(!covers(&times, 2.0, 0.5));
        assert!(covers(&times, 5.0, 0.5));
        assert!(covers(&times, 5.005, 0.5));
        assert!(!covers(&times, -1.0, 0.5));
        assert!(!covers(&times, 6.0, 0.5));
    }

    #[test]
    fn positions_are_interpolated_but_never_across_a_gap() -> TestResult {
        let samples = with_gap();
        let inside = position_at(&samples, 0.505, 0.5).ok_or("a covered stamp must resolve")?;
        assert!((inside.x - 50.5).abs() <= 1e-9);
        let on_sample = position_at(&samples, 201.0, 0.5).ok_or("a sample must resolve")?;
        assert!((on_sample.y - 0.0).abs() <= 1e-12);
        if position_at(&samples, 100.0, 0.5).is_some() {
            return Err("a stamp inside the gap must not resolve".into());
        }
        if position_at(&samples, -1.0, 0.5).is_some() || position_at(&samples, 300.0, 0.5).is_some()
        {
            return Err("a stamp outside the series must not resolve".into());
        }
        Ok(())
    }

    /// Wherever `position_at` answers, `covers` agrees, and the other way round.
    #[test]
    fn position_at_answers_exactly_where_covers_holds() {
        let samples = with_gap();
        let times: Vec<f64> = samples.iter().map(|&(t, _)| t).collect();
        for k in -10..2200 {
            let t = 0.1 * f64::from(k);
            assert_eq!(
                position_at(&samples, t, 0.5).is_some(),
                covers(&times, t, 0.5),
                "t = {t}"
            );
        }
    }

    #[test]
    fn the_nearest_sample_must_be_within_tolerance() {
        let times = [0.0, 0.01, 0.02, 0.4];
        assert_eq!(nearest(&times, 0.012, 0.005), Some(1));
        assert_eq!(nearest(&times, 0.018, 0.005), Some(2));
        assert_eq!(nearest(&times, 0.2, 0.005), None);
        assert_eq!(nearest(&times, 0.2, f64::INFINITY), Some(2));
        assert_eq!(nearest(&times, 9.0, f64::INFINITY), Some(3));
        assert_eq!(nearest(&times, -9.0, f64::INFINITY), Some(0));
        assert_eq!(nearest::<f64>(&[], 0.0, f64::INFINITY), None);
    }

    #[test]
    fn a_gap_splits_the_series_into_runs() {
        let times: Vec<f64> = with_gap().iter().map(|&(t, _)| t).collect();
        assert_eq!(covered_runs(&times, 0.5), vec![0..100, 100..200]);
        assert_eq!(covered_runs(&times, 1000.0), vec![0..200]);
        assert_eq!(covered_runs::<f64>(&[], 0.5), Vec::<Range<usize>>::new());
        assert_eq!(covered_runs(&[1.0], 0.5), vec![0..1]);
    }

    /// A constant velocity error of 1 cm/s reads as 1 cm over one second, an
    /// exact estimate as zero, whatever the rotation between the frames.
    #[test]
    fn relative_error_is_drift_per_delta() {
        let rotation = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.4);
        let times: Vec<f64> = (0..40).map(|k| 0.25 * f64::from(k)).collect();
        let truth: Vec<Vector3<f64>> = times.iter().map(|&t| Vector3::new(t, t * t, 0.0)).collect();
        let exact: Vec<Vector3<f64>> = truth.iter().map(|p| rotation * p).collect();
        let drifting: Vec<Vector3<f64>> = times
            .iter()
            .zip(&exact)
            .map(|(&t, p)| p + Vector3::new(0.0, 0.0, 0.01 * t))
            .collect();
        let zero = relative_translation_rmse(&times, &truth, &exact, &rotation, 1.0);
        assert!(zero.is_some_and(|e| e < 1e-12));
        let drift = relative_translation_rmse(&times, &truth, &drifting, &rotation, 1.0);
        assert!(drift.is_some_and(|e| (e - 0.01).abs() < 1e-9), "{drift:?}");
        assert!(relative_translation_rmse(&times, &truth, &exact, &rotation, 100.0).is_none());
        assert!(relative_translation_rmse(&times[1..], &truth, &exact, &rotation, 1.0).is_none());
        assert!(relative_translation_rmse(&times, &truth, &exact, &rotation, 0.0).is_none());
        assert!(relative_translation_rmse(&times, &truth, &exact, &rotation, -1.0).is_none());
        assert!(relative_translation_rmse(&times, &truth, &exact, &rotation, f64::NAN).is_none());
    }
}

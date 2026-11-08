//! Streams of an Aria recording for visual-inertial odometry: the valid IMU
//! samples, and the two SLAM cameras paired into stereo frames.
//!
//! Both are what the LaMAria benchmark feeds a SLAM system: `camera-slam-left`
//! and `camera-slam-right` (hardware-synchronized, 20 Hz) and `imu-right`
//! (about 1 kHz). Times are the integer `capture_ns` of the records, which the
//! LaMAria ground truth and its evaluation key on; all streams share one device
//! clock.
//!
//! ```no_run
//! use apex_io::vrs::aria::{AriaRecording, AriaSensor};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut recording = AriaRecording::open("R_11_5cp.vrs")?;
//! let imu = recording.imu_samples(AriaSensor::ImuRight)?;
//! for pair in recording.into_stereo_pairs(1_000_000) {
//!     let pair = pair?;
//!     let _ = (pair.left.capture_ns, pair.right.map(|r| r.capture_ns), imu.len());
//! }
//! # Ok(())
//! # }
//! ```

use super::aria::{AriaRecording, AriaSensor, ImageFrame, ImuSample, Sample};
use super::error::Result;
use super::format::StreamId;
use super::reader::Cursor;
use crate::error::ErrorLogging;

/// A stereo frame: the left camera's frame and, when the right camera's frame
/// of the same instant exists, that one.
#[derive(Debug, Clone, PartialEq)]
pub struct StereoPair {
    /// The left frame.
    pub left: ImageFrame,
    /// The right frame within the pairing tolerance of the left one.
    pub right: Option<ImageFrame>,
}

/// Pairs a time-ordered stream of left and right frames.
///
/// The two cameras are hardware-synchronized but their stamps differ by tens of
/// microseconds in either direction, so the right frame of a pair may come
/// before the left one in a time-ordered merge. A frame within `tolerance_ns`
/// of the pending frame of the other camera is its partner, whichever comes
/// first. A left frame that no right frame reaches is emitted alone; a right
/// frame that no left frame reaches is dropped. Both cases are counted.
#[derive(Debug, Clone)]
pub struct StereoPairer {
    tolerance_ns: i64,
    pending_left: Option<ImageFrame>,
    pending_right: Option<ImageFrame>,
    unpaired_left: usize,
    unpaired_right: usize,
}

impl StereoPairer {
    /// A pairer matching stamps within `tolerance_ns` (inclusive).
    #[must_use]
    pub fn new(tolerance_ns: i64) -> Self {
        Self {
            tolerance_ns,
            pending_left: None,
            pending_right: None,
            unpaired_left: 0,
            unpaired_right: 0,
        }
    }

    fn within(&self, a: &ImageFrame, b: &ImageFrame) -> bool {
        (a.capture_ns - b.capture_ns).abs() <= self.tolerance_ns
    }

    /// Hold a right frame for a left frame that may follow it; an older held
    /// right frame had its chance and is dropped.
    fn hold_right(&mut self, frame: ImageFrame) {
        if self.pending_right.replace(frame).is_some() {
            self.unpaired_right += 1;
        }
    }

    /// Feed the next frame in time order; returns the pair it completes, if any.
    pub fn push(&mut self, frame: ImageFrame, is_left: bool) -> Option<StereoPair> {
        if is_left {
            if let Some(right) = self.pending_right.take() {
                if self.within(&frame, &right) {
                    return Some(StereoPair {
                        left: frame,
                        right: Some(right),
                    });
                }
                // The held right frame is too early for this left frame.
                self.unpaired_right += 1;
            }
            let previous = self.pending_left.replace(frame)?;
            // A left frame overtaken by the next left one never got a right one.
            self.unpaired_left += 1;
            return Some(StereoPair {
                left: previous,
                right: None,
            });
        }
        match self.pending_left.take() {
            Some(left) if self.within(&left, &frame) => Some(StereoPair {
                left,
                right: Some(frame),
            }),
            Some(left) => {
                // The right frame is past the tolerance of the pending left
                // frame, which no right frame can reach any more.
                self.unpaired_left += 1;
                self.hold_right(frame);
                Some(StereoPair { left, right: None })
            }
            None => {
                self.hold_right(frame);
                None
            }
        }
    }

    /// The end of the stream: a pending left frame has no partner, a held right
    /// frame is dropped.
    pub fn finish(&mut self) -> Option<StereoPair> {
        if self.pending_right.take().is_some() {
            self.unpaired_right += 1;
        }
        let left = self.pending_left.take()?;
        self.unpaired_left += 1;
        Some(StereoPair { left, right: None })
    }

    /// Left frames emitted without a partner so far.
    #[must_use]
    pub fn unpaired_left(&self) -> usize {
        self.unpaired_left
    }

    /// Right frames dropped without a partner so far.
    #[must_use]
    pub fn unpaired_right(&self) -> usize {
        self.unpaired_right
    }
}

/// The lazy stereo stream of [`AriaRecording::into_stereo_pairs`]: one pair per
/// item, in time order.
pub struct StereoPairs {
    recording: AriaRecording,
    cursor: Cursor,
    left: StreamId,
    pairer: StereoPairer,
    finished: bool,
}

impl StereoPairs {
    /// Left frames emitted without a partner so far.
    #[must_use]
    pub fn unpaired_left(&self) -> usize {
        self.pairer.unpaired_left()
    }

    /// Right frames dropped without a partner so far.
    #[must_use]
    pub fn unpaired_right(&self) -> usize {
        self.pairer.unpaired_right()
    }
}

impl Iterator for StereoPairs {
    type Item = Result<StereoPair>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        loop {
            match self.recording.next_sample(&mut self.cursor) {
                Err(error) => {
                    self.finished = true;
                    return Some(Err(error.log()));
                }
                Ok(None) => {
                    self.finished = true;
                    return self.pairer.finish().map(Ok);
                }
                Ok(Some(Sample::Image(frame))) => {
                    let is_left = frame.stream == self.left;
                    if let Some(pair) = self.pairer.push(frame, is_left) {
                        return Some(Ok(pair));
                    }
                }
                Ok(Some(_)) => {}
            }
        }
    }
}

impl AriaRecording {
    /// The valid samples of an IMU stream, in time order: those the device
    /// flagged valid for **both** the accelerometer and the gyroscope. The
    /// samples are as recorded (m/s², rad/s), not rectified.
    ///
    /// # Errors
    ///
    /// [`VrsError`](super::error::VrsError) when a record cannot be decoded.
    pub fn imu_samples(&mut self, sensor: AriaSensor) -> Result<Vec<ImuSample>> {
        let mut cursor = self.cursor(&[sensor]);
        let mut samples = Vec::with_capacity(self.sample_count(sensor));
        while let Some(sample) = self.next_sample(&mut cursor)? {
            if let Sample::Imu(imu) = sample
                && imu.accel.is_some()
                && imu.gyro.is_some()
            {
                samples.push(imu);
            }
        }
        Ok(samples)
    }

    /// The left and right SLAM cameras as a stream of stereo pairs, matching
    /// capture stamps within `tolerance_ns`. The stream owns the recording; read
    /// the IMU first.
    #[must_use]
    pub fn into_stereo_pairs(self, tolerance_ns: i64) -> StereoPairs {
        let cursor = self.cursor(&[AriaSensor::SlamLeft, AriaSensor::SlamRight]);
        StereoPairs {
            recording: self,
            cursor,
            left: AriaSensor::SlamLeft.stream_id(),
            pairer: StereoPairer::new(tolerance_ns),
            finished: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(capture_ns: i64, left: bool) -> ImageFrame {
        ImageFrame {
            stream: if left {
                AriaSensor::SlamLeft.stream_id()
            } else {
                AriaSensor::SlamRight.stream_id()
            },
            time_s: capture_ns as f64 * 1e-9,
            capture_ns,
            frame_number: 0,
            exposure_s: 0.0,
            gain: 0.0,
            temperature_c: 0.0,
            jpeg: Vec::new(),
        }
    }

    fn run(frames: &[(i64, bool)], tolerance_ns: i64) -> (Vec<(i64, Option<i64>)>, StereoPairer) {
        let mut pairer = StereoPairer::new(tolerance_ns);
        let mut pairs = Vec::new();
        for &(ns, left) in frames {
            if let Some(pair) = pairer.push(frame(ns, left), left) {
                pairs.push((pair.left.capture_ns, pair.right.map(|r| r.capture_ns)));
            }
        }
        if let Some(pair) = pairer.finish() {
            pairs.push((pair.left.capture_ns, pair.right.map(|r| r.capture_ns)));
        }
        (pairs, pairer)
    }

    #[test]
    fn synchronized_cameras_pair_one_to_one() {
        let (pairs, pairer) = run(
            &[
                (100, true),
                (100, false),
                (150, true),
                (151, false),
                (200, true),
                (200, false),
            ],
            1,
        );
        assert_eq!(
            pairs,
            vec![(100, Some(100)), (150, Some(151)), (200, Some(200))]
        );
        assert_eq!((pairer.unpaired_left(), pairer.unpaired_right()), (0, 0));
    }

    #[test]
    fn a_right_frame_stamped_before_its_left_frame_still_pairs() {
        // The real LaMAria case: right 19 us before left, so the merged stream
        // delivers the right frame first.
        let (pairs, pairer) = run(
            &[
                (100, false),
                (119, true),
                (150, false),
                (150, true),
                (200, true),
                (201, false),
            ],
            1_000,
        );
        assert_eq!(
            pairs,
            vec![(119, Some(100)), (150, Some(150)), (200, Some(201))]
        );
        assert_eq!((pairer.unpaired_left(), pairer.unpaired_right()), (0, 0));
    }

    #[test]
    fn the_tolerance_is_inclusive_and_a_miss_is_counted() {
        let (pairs, pairer) = run(&[(100, true), (102, false), (150, true), (153, false)], 2);
        assert_eq!(pairs, vec![(100, Some(102)), (150, None)]);
        assert_eq!((pairer.unpaired_left(), pairer.unpaired_right()), (1, 1));
    }

    #[test]
    fn a_dropped_right_frame_leaves_its_left_frame_alone() {
        let (pairs, pairer) = run(
            &[
                (100, true),
                (150, true),
                (150, false),
                (200, true),
                (200, false),
            ],
            1,
        );
        assert_eq!(pairs, vec![(100, None), (150, Some(150)), (200, Some(200))]);
        assert_eq!((pairer.unpaired_left(), pairer.unpaired_right()), (1, 0));
    }

    #[test]
    fn a_right_frame_before_any_left_one_is_dropped_and_the_last_left_frame_is_emitted() {
        let (pairs, pairer) = run(&[(90, false), (100, true), (100, false), (150, true)], 1);
        assert_eq!(pairs, vec![(100, Some(100)), (150, None)]);
        assert_eq!((pairer.unpaired_left(), pairer.unpaired_right()), (1, 1));
    }
}

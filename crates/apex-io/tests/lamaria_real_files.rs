//! Checks the LaMAria readers against the dataset on disk.
//!
//! Skipped unless `APEX_LAMARIA_ROOT` points at the directory holding
//! `training/` and `test/`, e.g.
//!
//! ```text
//! APEX_LAMARIA_ROOT=/data/lamaria \
//!   cargo test -p apex-io --features vrs --release --test lamaria_real_files
//! ```

use std::io::Write as _;
use std::path::{Path, PathBuf};

use apex_io::lamaria::Calibration;
use apex_io::vrs::aria::{AriaRecording, AriaSensor};
use apex_io::{TrajectoryLoader, TumNanosLoader};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn root() -> Option<PathBuf> {
    std::env::var("APEX_LAMARIA_ROOT").ok().map(PathBuf::from)
}

/// Every `<split>/<sequence>` directory.
fn sequences(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for split in ["training", "test"] {
        let Ok(entries) = std::fs::read_dir(root.join(split)) else {
            continue;
        };
        found.extend(entries.filter_map(|e| e.ok()).map(|e| e.path()));
    }
    found.sort();
    found
}

fn name(sequence: &Path) -> std::result::Result<String, Box<dyn std::error::Error>> {
    Ok(sequence
        .file_name()
        .ok_or("missing value")?
        .to_string_lossy()
        .into_owned())
}

#[test]
fn every_calibration_file_parses() -> TestResult {
    let Some(root) = root() else {
        writeln!(
            std::io::stderr().lock(),
            "APEX_LAMARIA_ROOT not set; skipping"
        )?;
        return Ok(());
    };
    let sequences = sequences(&root);
    assert!(!sequences.is_empty(), "no sequences under {root:?}");
    for sequence in &sequences {
        let file = sequence
            .join("aria_calibrations")
            .join(format!("{}.json", name(sequence)?));
        let calibration = Calibration::load(&file).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(calibration.cam0.params.len(), 16, "{file:?}");
        assert_eq!(calibration.cam1.params.len(), 16, "{file:?}");
        assert!(calibration.imu.imu_rate > 0.0, "{file:?}");
    }
    writeln!(
        std::io::stdout().lock(),
        "{} calibration files parsed",
        sequences.len()
    )?;
    Ok(())
}

/// The ground truth loads, is in time order, and lies inside the recording's
/// own time range: which also settles that its unit is nanoseconds.
#[test]
fn ground_truth_loads_and_lies_inside_the_recording() -> TestResult {
    let Some(root) = root() else {
        writeln!(
            std::io::stderr().lock(),
            "APEX_LAMARIA_ROOT not set; skipping"
        )?;
        return Ok(());
    };
    let mut checked = 0;
    for sequence in sequences(&root) {
        let id = name(&sequence)?;
        let truth = sequence.join("ground_truth/pGT").join(format!("{id}.txt"));
        if !truth.exists() {
            continue;
        }
        let trajectory = TumNanosLoader::load(&truth).unwrap_or_else(|e| panic!("{e}"));
        assert!(trajectory.len() > 100, "{id}: {} poses", trajectory.len());
        let (first, last) = trajectory.time_span_seconds().ok_or("missing value")?;

        let vrs = sequence.join("raw_data").join(format!("{id}.vrs"));
        let recording = AriaRecording::open(&vrs).unwrap_or_else(|e| panic!("{id}: {e}"));
        let (start, end) = recording
            .time_range(AriaSensor::ImuRight)
            .ok_or("missing value")?;
        writeln!(
            std::io::stdout().lock(),
            "{id}: truth {first:.2}..{last:.2} s, imu {start:.2}..{end:.2} s"
        )?;
        assert!(
            first >= start - 1.0 && last <= end + 1.0,
            "{id}: ground truth {first}..{last} s outside the recording {start}..{end} s"
        );
        checked += 1;
    }
    assert!(checked > 0, "no sequence with ground truth under {root:?}");
    Ok(())
}

/// Every recording's two SLAM cameras pair one to one within the stamp
/// tolerance of the official evaluation (1 ms), and the IMU stream has no
/// invalid sample dropped without notice.
#[test]
fn slam_cameras_pair_one_to_one_and_the_imu_is_ordered() -> TestResult {
    let Some(root) = root() else {
        writeln!(
            std::io::stderr().lock(),
            "APEX_LAMARIA_ROOT not set; skipping"
        )?;
        return Ok(());
    };
    for sequence in sequences(&root)
        .iter()
        .filter(|s| s.starts_with(root.join("training")))
    {
        let name = name(sequence)?;
        let vrs = sequence.join("raw_data").join(format!("{name}.vrs"));
        let mut recording = AriaRecording::open(&vrs)?;
        let left = recording.sample_count(AriaSensor::SlamLeft);
        let right = recording.sample_count(AriaSensor::SlamRight);
        assert_eq!(left, right, "{name}: {left} left frames, {right} right");

        let imu = recording.imu_samples(AriaSensor::ImuRight)?;
        let stamps: Vec<i64> = imu.iter().map(|s| s.capture_ns).collect();
        assert!(
            stamps.windows(2).all(|w| w[0] < w[1]),
            "{name}: IMU not increasing"
        );
        let total = recording.sample_count(AriaSensor::ImuRight);
        assert!(
            imu.len() * 100 >= total * 99,
            "{name}: {} of {total} IMU samples valid",
            imu.len()
        );

        let mut pairs = recording.into_stereo_pairs(1_000_000);
        let mut count = 0usize;
        let mut worst_gap_ns = 0i64;
        for pair in pairs.by_ref() {
            let pair = pair?;
            let right = pair.right.as_ref().ok_or_else(|| {
                format!(
                    "{name}: left frame {} at {} ns has no partner within 1 ms",
                    pair.left.frame_number, pair.left.capture_ns
                )
            })?;
            worst_gap_ns = worst_gap_ns.max((right.capture_ns - pair.left.capture_ns).abs());
            count += 1;
        }
        assert_eq!(count, left, "{name}");
        assert_eq!(pairs.unpaired_left() + pairs.unpaired_right(), 0, "{name}");
        writeln!(
            std::io::stdout().lock(),
            "{name}: {count} stereo pairs, worst left-right gap {:.0} us, {} of {total} IMU samples",
            worst_gap_ns as f64 / 1e3,
            imu.len()
        )?;
    }
    Ok(())
}

/// Every recording carries a usable factory calibration of the right IMU, and
/// rectified accelerometer samples average to about one g over the first seconds.
#[test]
fn every_recording_has_a_factory_imu_calibration() -> TestResult {
    let Some(root) = root() else {
        writeln!(
            std::io::stderr().lock(),
            "APEX_LAMARIA_ROOT not set; skipping"
        )?;
        return Ok(());
    };
    for sequence in sequences(&root)
        .iter()
        .filter(|s| s.starts_with(root.join("training")))
    {
        let name = name(sequence)?;
        let vrs = sequence.join("raw_data").join(format!("{name}.vrs"));
        let mut recording = AriaRecording::open(&vrs)?;
        let calibration = recording.imu_rectification(AriaSensor::ImuRight)?;
        let imu = recording.imu_samples(AriaSensor::ImuRight)?;
        let head: Vec<_> = imu.iter().take(2000).collect();
        let mean_norm = |rectify: bool| {
            let total: f64 = head
                .iter()
                .filter_map(|s| s.accel)
                .map(|raw| {
                    if rectify {
                        calibration.accelerometer(raw).norm()
                    } else {
                        nalgebra::Vector3::new(
                            f64::from(raw[0]),
                            f64::from(raw[1]),
                            f64::from(raw[2]),
                        )
                        .norm()
                    }
                })
                .sum();
            total / head.len() as f64
        };
        let (raw, rectified) = (mean_norm(false), mean_norm(true));
        assert!(
            (9.0..10.6).contains(&rectified),
            "{name}: rectified |a| {rectified}"
        );
        writeln!(
            std::io::stdout().lock(),
            "{name}: first 2000 samples |a| raw {raw:.4}, rectified {rectified:.4}; gyro bias {:.4} {:.4} {:.4}; time offsets accel {:.2} ms gyro {:.2} ms",
            calibration.gyroscope.bias.x,
            calibration.gyroscope.bias.y,
            calibration.gyroscope.bias.z,
            1e3 * calibration.accelerometer.time_offset_s,
            1e3 * calibration.gyroscope.time_offset_s,
        )?;
    }
    Ok(())
}

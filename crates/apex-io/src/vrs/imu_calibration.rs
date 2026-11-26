//! The factory calibration of an Aria IMU, from the recording's `calib_json`
//! tag, and the rectification of raw samples with it.
//!
//! The VRS stream holds **raw** accelerometer and gyroscope samples. Meta's
//! calibration models each sensor as `raw = M · true + bias`, so the rectified
//! (true) value is `M⁻¹ · (raw − bias)`, the same as the Project Aria tools'
//! `raw_to_rectified`. `M` is a nearly-identity scale and misalignment matrix
//! (the factory values here are up to 1.5 % off the identity on the gyroscope);
//! the biases are a few hundredths of m/s² and a few thousandths of rad/s.
//!
//! The calibration also gives each sensor's time offset to the device clock.
//! They are reported but not applied here.

use nalgebra::{Matrix3, Vector3};
use serde::Deserialize;

use super::aria::{AriaRecording, AriaSensor};
use super::error::{Result, VrsError};
use crate::error::ErrorLogging;

/// One sensor axis group (accelerometer or gyroscope): `raw = M · true + bias`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuChannelCalibration {
    /// The scale and misalignment matrix `M`.
    pub rectification: Matrix3<f64>,
    /// The constant bias.
    pub bias: Vector3<f64>,
    /// Time offset of the channel to the device clock \[s\].
    pub time_offset_s: f64,
}

impl ImuChannelCalibration {
    /// `M⁻¹ · (raw − bias)`.
    #[must_use]
    pub fn rectify(&self, raw: [f32; 3]) -> Option<Vector3<f64>> {
        let raw = Vector3::new(f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2]));
        let inverse = self.rectification.try_inverse()?;
        Some(inverse * (raw - self.bias))
    }
}

/// The factory calibration of one IMU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuRectification {
    /// The accelerometer.
    pub accelerometer: ImuChannelCalibration,
    /// The gyroscope.
    pub gyroscope: ImuChannelCalibration,
    /// Rigid transform `T_Device_Imu` mapping IMU-frame vectors/points into the Aria device frame.
    pub device_from_imu: Option<nalgebra::Isometry3<f64>>,
}

#[derive(Deserialize)]
struct RawFile {
    #[serde(rename = "ImuCalibrations")]
    imus: Vec<RawImu>,
}

#[derive(Deserialize)]
struct RawImu {
    #[serde(rename = "Label")]
    label: String,
    #[serde(rename = "Accelerometer")]
    accelerometer: RawChannel,
    #[serde(rename = "Gyroscope")]
    gyroscope: RawChannel,
    #[serde(rename = "T_Device_Imu", default)]
    t_device_imu: Option<RawTransform>,
}

#[derive(Deserialize)]
struct RawTransform {
    #[serde(rename = "Translation")]
    translation: [f64; 3],
    #[serde(rename = "UnitQuaternion")]
    unit_quaternion: (f64, [f64; 3]),
}

impl RawTransform {
    fn into_isometry(self) -> nalgebra::Isometry3<f64> {
        let (w, [x, y, z]) = self.unit_quaternion;
        let rotation =
            nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(w, x, y, z));
        let translation = nalgebra::Translation3::new(
            self.translation[0],
            self.translation[1],
            self.translation[2],
        );
        nalgebra::Isometry3::from_parts(translation, rotation)
    }
}

#[derive(Deserialize)]
struct RawChannel {
    #[serde(rename = "Bias")]
    bias: RawBias,
    #[serde(rename = "Model")]
    model: RawModel,
    #[serde(
        rename = "TimeOffsetSec_Device_Accel",
        alias = "TimeOffsetSec_Device_Gyro",
        default
    )]
    time_offset_s: f64,
}

#[derive(Deserialize)]
struct RawBias {
    #[serde(rename = "Offset")]
    offset: [f64; 3],
}

#[derive(Deserialize)]
struct RawModel {
    #[serde(rename = "RectificationMatrix")]
    matrix: [[f64; 3]; 3],
}

impl RawChannel {
    fn into_calibration(self) -> ImuChannelCalibration {
        let m = self.model.matrix;
        ImuChannelCalibration {
            rectification: Matrix3::new(
                m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
            ),
            bias: Vector3::from(self.bias.offset),
            time_offset_s: self.time_offset_s,
        }
    }
}

impl ImuRectification {
    /// Read the calibration of the IMU labelled `label` (e.g. `imu-right`) from
    /// the `calib_json` text.
    ///
    /// # Errors
    ///
    /// [`VrsError::FactoryCalibration`] for text that is not the calibration, an
    /// IMU not in it, or a singular rectification matrix.
    pub fn parse(calibration_json: &str, label: &str, sensor: &'static str) -> Result<Self> {
        let fail = |reason: String| VrsError::FactoryCalibration { sensor, reason }.log();
        let file: RawFile = serde_json::from_str(calibration_json)
            .map_err(|e| fail(format!("the calibration JSON does not parse: {e}")))?;
        let imu = file
            .imus
            .into_iter()
            .find(|imu| imu.label == label)
            .ok_or_else(|| fail(format!("no {label} entry")))?;
        let calibration = Self {
            accelerometer: imu.accelerometer.into_calibration(),
            gyroscope: imu.gyroscope.into_calibration(),
            device_from_imu: imu.t_device_imu.map(RawTransform::into_isometry),
        };
        for (name, channel) in [
            ("accelerometer", calibration.accelerometer),
            ("gyroscope", calibration.gyroscope),
        ] {
            if channel.rectification.try_inverse().is_none() {
                return Err(fail(format!("the {name} rectification matrix is singular")));
            }
        }
        Ok(calibration)
    }

    /// A raw accelerometer sample \[m/s²\] as the true specific force.
    #[must_use]
    pub fn accelerometer(&self, raw: [f32; 3]) -> Vector3<f64> {
        self.accelerometer
            .rectify(raw)
            .unwrap_or_else(Vector3::zeros)
    }

    /// A raw gyroscope sample \[rad/s\] as the true angular rate.
    #[must_use]
    pub fn gyroscope(&self, raw: [f32; 3]) -> Vector3<f64> {
        self.gyroscope.rectify(raw).unwrap_or_else(Vector3::zeros)
    }
}

impl AriaRecording {
    /// The factory calibration of an IMU, to rectify its raw samples with.
    ///
    /// # Errors
    ///
    /// [`VrsError::FactoryCalibration`] when the recording carries no
    /// calibration or none for this sensor.
    pub fn imu_rectification(&self, sensor: AriaSensor) -> Result<ImuRectification> {
        let text = self.calibration_json().ok_or_else(|| {
            VrsError::FactoryCalibration {
                sensor: sensor.label(),
                reason: "the recording has no calib_json tag".to_string(),
            }
            .log()
        })?;
        ImuRectification::parse(text, sensor.label(), sensor.label())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALIBRATION: &str = r#"{"ImuCalibrations": [
      {"Label": "imu-right",
       "Accelerometer": {"Bias": {"Name": "Constant", "Offset": [0.01, -0.06, 0.05]},
         "Model": {"Name": "Linear", "RectificationMatrix": [[1.0, 0.0, 0.0], [0.0, 1.001, -0.003], [0.0, 0.0, 1.0]]},
         "TimeOffsetSec_Device_Accel": 0.0026},
       "Gyroscope": {"Bias": {"Name": "Constant", "Offset": [0.002, 0.0045, 0.0]},
         "Model": {"Name": "Linear", "RectificationMatrix": [[1.0015, 0.0008, -0.0013], [-0.0011, 0.996, -0.0036], [0.0021, 0.0031, 1.0011]]},
         "TimeOffsetSec_Device_Gyro": 0.0041}},
      {"Label": "imu-left",
       "Accelerometer": {"Bias": {"Name": "Constant", "Offset": [0.0, 0.0, 0.0]},
         "Model": {"Name": "Linear", "RectificationMatrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}},
       "Gyroscope": {"Bias": {"Name": "Constant", "Offset": [0.0, 0.0, 0.0]},
         "Model": {"Name": "Linear", "RectificationMatrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}}}
    ]}"#;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn rectifying_inverts_the_model_raw_equals_m_true_plus_bias() -> TestResult {
        let calibration = ImuRectification::parse(CALIBRATION, "imu-right", "imu-right")?;
        let truth = Vector3::new(0.3, -9.7, 1.2);
        let raw = calibration.accelerometer.rectification * truth + calibration.accelerometer.bias;
        let recovered = calibration.accelerometer([raw.x as f32, raw.y as f32, raw.z as f32]);
        assert!((recovered - truth).norm() < 1e-5, "{recovered}");
        let gyro_truth = Vector3::new(0.1, -0.4, 0.25);
        let raw = calibration.gyroscope.rectification * gyro_truth + calibration.gyroscope.bias;
        let recovered = calibration.gyroscope([raw.x as f32, raw.y as f32, raw.z as f32]);
        assert!((recovered - gyro_truth).norm() < 1e-6, "{recovered}");
        Ok(())
    }

    #[test]
    fn the_time_offsets_and_the_right_imu_are_picked() -> TestResult {
        let calibration = ImuRectification::parse(CALIBRATION, "imu-right", "imu-right")?;
        assert!((calibration.accelerometer.time_offset_s - 0.0026).abs() < 1e-12);
        assert!((calibration.gyroscope.time_offset_s - 0.0041).abs() < 1e-12);
        assert!(calibration.device_from_imu.is_none());
        let left = ImuRectification::parse(CALIBRATION, "imu-left", "imu-left")?;
        assert_eq!(left.accelerometer.rectification, Matrix3::identity());
        assert!(ImuRectification::parse(CALIBRATION, "imu-none", "imu-none").is_err());
        assert!(ImuRectification::parse("not json", "imu-right", "imu-right").is_err());
        Ok(())
    }

    #[test]
    fn parses_optional_t_device_imu_pose() -> TestResult {
        let json = r#"{
            "ImuCalibrations": [
                {
                    "Label": "imu-right",
                    "T_Device_Imu": {
                        "Translation": [0.005, -0.102, -0.086],
                        "UnitQuaternion": [0.6, [-0.8, 0.0, 0.0]]
                    },
                    "Accelerometer": {
                        "Bias": { "Offset": [0.0, 0.0, 0.0] },
                        "Model": { "RectificationMatrix": [[1,0,0],[0,1,0],[0,0,1]] }
                    },
                    "Gyroscope": {
                        "Bias": { "Offset": [0.0, 0.0, 0.0] },
                        "Model": { "RectificationMatrix": [[1,0,0],[0,1,0],[0,0,1]] }
                    }
                }
            ]
        }"#;
        let calibration = ImuRectification::parse(json, "imu-right", "imu-right")?;
        let pose = calibration
            .device_from_imu
            .ok_or("expected T_Device_Imu to parse")?;
        assert!((pose.translation.vector - Vector3::new(0.005, -0.102, -0.086)).norm() < 1e-12);
        assert!((pose.rotation.w - 0.6).abs() < 1e-12);
        assert!((pose.rotation.i - (-0.8)).abs() < 1e-12);
        Ok(())
    }
}

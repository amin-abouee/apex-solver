//! The factory calibration of an IMU, and the rectification of raw samples
//! with it.
//!
//! Meta's Aria calibration models each sensor as `raw = M · true + bias`, so
//! the rectified (true) value is `M⁻¹ · (raw − bias)`, the same as the Project
//! Aria tools' `raw_to_rectified`. `M` is a nearly-identity scale and
//! misalignment matrix (the factory values are up to 1.5 % off the identity on
//! the gyroscope); the biases are a few hundredths of m/s² and a few
//! thousandths of rad/s.
//!
//! The calibration also gives each sensor's time offset to the device clock.
//! They are reported but not applied here.
//!
//! `ImuRectification::parse` reads the `calib_json` text and needs the `json`
//! feature. Pulling that text out of a VRS recording stays in `apex-io`.

use nalgebra::{Isometry3, Matrix3, Vector3};

/// Precomputed `M⁻¹` and bias for rectifying many samples without inverting
/// `M` on every reading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuChannelRectifier {
    inverse: Matrix3<f64>,
    bias: Vector3<f64>,
}

impl ImuChannelRectifier {
    /// Rectify one raw sample as `M⁻¹ · (raw − bias)`.
    #[inline]
    #[must_use]
    pub fn rectify(&self, raw: [f32; 3]) -> Vector3<f64> {
        let raw = Vector3::new(f64::from(raw[0]), f64::from(raw[1]), f64::from(raw[2]));
        self.inverse * (raw - self.bias)
    }
}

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
    /// Build a reusable rectifier with `M⁻¹` precomputed, or `None` if `M` is
    /// singular.
    #[must_use]
    pub fn try_rectifier(&self) -> Option<ImuChannelRectifier> {
        Some(ImuChannelRectifier {
            inverse: self.rectification.try_inverse()?,
            bias: self.bias,
        })
    }

    /// `M⁻¹ · (raw − bias)`, or `None` if `M` is singular.
    #[must_use]
    pub fn rectify(&self, raw: [f32; 3]) -> Option<Vector3<f64>> {
        self.try_rectifier().map(|r| r.rectify(raw))
    }
}

/// The factory calibration of one IMU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuRectification {
    /// The accelerometer.
    pub accelerometer: ImuChannelCalibration,
    /// The gyroscope.
    pub gyroscope: ImuChannelCalibration,
    /// Rigid transform `T_Device_Imu` mapping IMU-frame vectors/points into the
    /// Aria device frame.
    pub device_from_imu: Option<Isometry3<f64>>,
}

impl ImuRectification {
    /// A raw accelerometer sample \[m/s²\] as the true specific force.
    ///
    /// Zero if the rectification matrix is singular, which `Self::parse`
    /// rejects up front.
    #[must_use]
    pub fn accelerometer(&self, raw: [f32; 3]) -> Vector3<f64> {
        self.accelerometer
            .rectify(raw)
            .unwrap_or_else(Vector3::zeros)
    }

    /// A raw gyroscope sample \[rad/s\] as the true angular rate.
    ///
    /// Zero if the rectification matrix is singular, which `Self::parse`
    /// rejects up front.
    #[must_use]
    pub fn gyroscope(&self, raw: [f32; 3]) -> Vector3<f64> {
        self.gyroscope.rectify(raw).unwrap_or_else(Vector3::zeros)
    }
}

#[cfg(feature = "json")]
mod json {
    use nalgebra::{Isometry3, Matrix3, Quaternion, Translation3, UnitQuaternion, Vector3};
    use serde::Deserialize;

    use super::{ImuChannelCalibration, ImuRectification};
    use crate::imu::error::{ImuError, ImuResult, LogError};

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
        fn into_isometry(self) -> Isometry3<f64> {
            let (w, [x, y, z]) = self.unit_quaternion;
            let rotation = UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z));
            let translation = Translation3::new(
                self.translation[0],
                self.translation[1],
                self.translation[2],
            );
            Isometry3::from_parts(translation, rotation)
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
        /// Read the calibration of the IMU labelled `label` (e.g. `imu-right`)
        /// from the `calib_json` text. `sensor` names the sensor in errors.
        ///
        /// # Errors
        ///
        /// [`ImuError::FactoryCalibration`] for text that is not the
        /// calibration, an IMU not in it, or a singular rectification matrix.
        pub fn parse(calibration_json: &str, label: &str, sensor: &'static str) -> ImuResult<Self> {
            let fail = |reason: String| ImuError::FactoryCalibration { sensor, reason }.log();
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn channel(rectification: Matrix3<f64>, bias: Vector3<f64>) -> ImuChannelCalibration {
        ImuChannelCalibration {
            rectification,
            bias,
            time_offset_s: 0.0,
        }
    }

    #[test]
    fn rectify_inverts_raw_equals_m_true_plus_bias() -> Result<(), &'static str> {
        let m = Matrix3::new(
            1.0015, 0.0008, -0.0013, -0.0011, 0.996, -0.0036, 0.0021, 0.0031, 1.0011,
        );
        let c = channel(m, Vector3::new(0.002, 0.0045, 0.0));
        let truth = Vector3::new(0.1, -0.4, 0.25);
        let raw = m * truth + c.bias;
        let recovered = c
            .rectify([raw.x as f32, raw.y as f32, raw.z as f32])
            .ok_or("non-singular M must rectify")?;
        assert!((recovered - truth).norm() < 1e-6, "{recovered}");
        Ok(())
    }

    #[test]
    fn a_singular_matrix_does_not_rectify_and_reads_as_zero() {
        let c = channel(Matrix3::zeros(), Vector3::zeros());
        assert!(c.try_rectifier().is_none());
        assert!(c.rectify([1.0, 2.0, 3.0]).is_none());
        let imu = ImuRectification {
            accelerometer: c,
            gyroscope: c,
            device_from_imu: None,
        };
        assert_eq!(imu.accelerometer([1.0, 2.0, 3.0]), Vector3::zeros());
        assert_eq!(imu.gyroscope([1.0, 2.0, 3.0]), Vector3::zeros());
    }

    #[test]
    fn precomputed_rectifier_matches_channel_rectify() -> Result<(), &'static str> {
        let m = Matrix3::new(
            1.0015, 0.0008, -0.0013, -0.0011, 0.996, -0.0036, 0.0021, 0.0031, 1.0011,
        );
        let c = channel(m, Vector3::new(0.002, 0.0045, 0.0));
        let rectifier = c.try_rectifier().ok_or("non-singular M")?;
        let raw = [0.15_f32, -0.32, 0.48];
        assert_eq!(Some(rectifier.rectify(raw)), c.rectify(raw));
        Ok(())
    }

    #[cfg(feature = "json")]
    mod json {
        use super::super::*;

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
            let raw =
                calibration.accelerometer.rectification * truth + calibration.accelerometer.bias;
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
        fn a_singular_rectification_matrix_is_rejected() {
            let json = CALIBRATION.replace(
                "[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}},\n           \"Gyroscope\"",
                "[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}},\n           \"Gyroscope\"",
            );
            assert_ne!(json, CALIBRATION, "the fixture edit must apply");
            assert!(ImuRectification::parse(&json, "imu-left", "imu-left").is_err());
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
}

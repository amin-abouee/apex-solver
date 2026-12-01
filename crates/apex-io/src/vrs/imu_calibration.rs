//! The factory calibration of an Aria IMU, from the recording's `calib_json`
//! tag.
//!
//! The rectification math and the JSON parser live in
//! [`apex_sensor_models::imu`]; this module re-exports its types and reads the
//! tag out of the recording.

pub use apex_sensor_models::imu::{ImuChannelCalibration, ImuRectification};

use super::aria::{AriaRecording, AriaSensor};
use super::error::{Result, VrsError};
use crate::error::ErrorLogging;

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
        Ok(ImuRectification::parse(
            text,
            sensor.label(),
            sensor.label(),
        )?)
    }
}

//! IMU parameters, measurements, preintegration and rectification.
//!
//! Sensor-side only: the preintegrated increments, their covariance and their
//! first-order bias/calibration Jacobians. The factors that turn a
//! preintegration into residuals live in the solver.

pub mod bias;
pub mod calibration;
pub mod error;
pub mod math;
pub mod preintegration;
pub mod rectification;
pub mod types;

pub use bias::{BIAS_DIM, bias_random_walk_sigmas};
pub use calibration::{IMU_CALIBRATION_DIM, ImuCalibrationRef};
pub use error::{ImuError, ImuResult};
pub use preintegration::ImuPreintegration;
pub use rectification::{ImuChannelCalibration, ImuChannelRectifier, ImuRectification};
pub use types::{
    ImuMeasurement, ImuParameters, ImuSensorReadings, PreintegrationError, SpeedAndBias,
    SpeedAndBiasExt,
};

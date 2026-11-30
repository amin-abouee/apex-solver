//! Errors of the IMU module.
//!
//! [`ImuError`] is the root. Preintegration keeps its own
//! [`PreintegrationError`] (returned by the `try_new*` constructors) and lifts
//! into the root with `?`. Every error is logged once, with the caller's
//! location, where it is built.

use std::panic::Location;

use super::types::PreintegrationError;

/// Result type for any fallible IMU operation that is not preintegration.
pub type ImuResult<T> = Result<T, ImuError>;

/// Root error of the IMU module.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum ImuError {
    /// A preintegration interval that could not be built.
    #[error(transparent)]
    Preintegration(#[from] PreintegrationError),

    /// A scalar parameter outside its admissible range.
    #[error("{owner} {param} must be {requirement}, got {value}")]
    InvalidParameter {
        /// What the parameter belongs to.
        owner: &'static str,
        /// The parameter's name.
        param: &'static str,
        /// What it must satisfy.
        requirement: &'static str,
        /// The value it had.
        value: f64,
    },

    /// A factory IMU calibration that is missing or has no usable entry for
    /// the sensor.
    #[error("factory calibration of {sensor}: {reason}")]
    FactoryCalibration {
        /// The sensor's label.
        sensor: &'static str,
        /// What is wrong.
        reason: String,
    },
}

/// Log an error at `error` level, with the caller's location, and return it.
pub(crate) trait LogError: std::error::Error + Sized {
    #[track_caller]
    fn log(self) -> Self {
        let at = Location::caller();
        tracing::error!(file = at.file(), line = at.line(), "{self}");
        self
    }
}

impl LogError for ImuError {}
impl LogError for PreintegrationError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_parameter_message_names_owner_param_and_value() {
        let err = ImuError::InvalidParameter {
            owner: "bias random walk",
            param: "dt",
            requirement: "finite and positive",
            value: -1.0,
        };
        assert_eq!(
            err.to_string(),
            "bias random walk dt must be finite and positive, got -1"
        );
    }

    #[test]
    fn preintegration_error_lifts_transparently() {
        let err: ImuError = PreintegrationError::NonPositiveInterval { t0: 1.0, t1: 0.0 }.into();
        assert_eq!(
            err.to_string(),
            "preintegration interval must satisfy t1 > t0, got t0 = 1 s, t1 = 0 s"
        );
    }
}

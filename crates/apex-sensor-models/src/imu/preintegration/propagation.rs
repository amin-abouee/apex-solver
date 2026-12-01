//! Dead-reckoning propagation of a pose and velocity through IMU samples.

use nalgebra::{UnitQuaternion, Vector3};

use super::ImuPreintegration;
use crate::imu::math::sinc;
use crate::imu::types::{ImuMeasurement, ImuParameters, SpeedAndBias, SpeedAndBiasExt};

impl ImuPreintegration {
    /// Propagate state forward using IMU measurements (static utility).
    ///
    /// Integrates over `[t_start, t_end]`, updating `t_ws` and `speed_and_biases`
    /// in-place.  Gravity is `[0, 0, g]` in world frame.
    pub fn propagation(
        measurements: &[ImuMeasurement],
        imu_params: &ImuParameters,
        t_ws: &mut apex_manifolds::se3::SE3,
        speed_and_biases: &mut SpeedAndBias,
        t_start: f64,
        t_end: f64,
    ) -> usize {
        let b_g = speed_and_biases.gyro_bias();
        let b_a = speed_and_biases.accel_bias();
        let g_w = Vector3::new(0.0, 0.0, imu_params.g);

        let mut delta_q = UnitQuaternion::identity();
        let mut acc_integral = Vector3::zeros();
        let mut acc_doubleintegral = Vector3::zeros();

        let mut num_steps = 0;
        let mut has_started = false;
        let mut time = t_start;

        let n = measurements.len();
        if n < 2 {
            return 0;
        }

        let r_bs = imu_params.rotation_body_from_sensor();

        for i in 0..(n - 1) {
            let raw_omega_0 = measurements[i].measurement.gyroscopes;
            let raw_acc_0 = measurements[i].measurement.accelerometers;
            let mut omega_s_0 = raw_omega_0;
            let mut omega_s_1 = measurements[i + 1].measurement.gyroscopes;
            let mut acc_s_0 = raw_acc_0;
            let mut acc_s_1 = measurements[i + 1].measurement.accelerometers;

            let t0_meas = measurements[i].timestamp;
            let t1_meas = measurements[i + 1].timestamp;

            if t1_meas <= t_start {
                continue;
            }

            if !has_started {
                has_started = true;
                let interval = t1_meas - t0_meas;
                if interval > 1e-12 {
                    let r = (t_start - t0_meas) / interval;
                    if r > 0.0 {
                        omega_s_0 = (1.0 - r) * raw_omega_0 + r * omega_s_1;
                        acc_s_0 = (1.0 - r) * raw_acc_0 + r * acc_s_1;
                    }
                }
                time = if t0_meas > t_start { t0_meas } else { t_start };
            }

            let next_time = t1_meas;
            let dt = if next_time > t_end {
                let interval = next_time - t0_meas;
                if interval > 1e-12 {
                    let r = (t_end - t0_meas) / interval;
                    omega_s_1 = (1.0 - r) * raw_omega_0 + r * omega_s_1;
                    acc_s_1 = (1.0 - r) * raw_acc_0 + r * acc_s_1;
                }
                t_end - time
            } else {
                next_time - time
            };

            if dt < 1e-12 {
                time = next_time;
                continue;
            }

            let omega_true = r_bs * (0.5 * (omega_s_0 + omega_s_1) - b_g);
            let acc_true = r_bs * (0.5 * (acc_s_0 + acc_s_1) - b_a).component_div(&imu_params.s_a);

            let theta_half = omega_true.norm() * 0.5 * dt;
            let dq = {
                let w = theta_half.cos();
                let s = sinc(theta_half);
                let v = s * omega_true * 0.5 * dt;
                UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, v.x, v.y, v.z))
            };

            let c_before = delta_q.to_rotation_matrix().into_inner();
            let delta_q_new = delta_q * dq;
            let c_after = delta_q_new.to_rotation_matrix().into_inner();
            let c_mid = 0.5 * (c_before + c_after);

            let acc_integral_old = acc_integral;
            // See `integrate_from`: `c_mid` is an average, so the quadratic
            // term carries 0.5 rather than OKVIS's sum-form 0.25.
            acc_doubleintegral += acc_integral_old * dt + 0.5 * c_mid * acc_true * dt * dt;
            acc_integral += c_mid * acc_true * dt;
            delta_q = delta_q_new;
            time = next_time;
            num_steps += 1;

            if next_time >= t_end {
                break;
            }
        }

        let c_ws = t_ws.rotation_quaternion().to_rotation_matrix().into_inner();
        let dt_total = t_end - t_start;
        let v = speed_and_biases.velocity();

        let new_pos = t_ws.translation() + v * dt_total + c_ws * acc_doubleintegral
            - 0.5 * g_w * dt_total * dt_total;
        let new_vel = v + c_ws * acc_integral - g_w * dt_total;
        let new_q = t_ws.rotation_quaternion() * delta_q;

        *t_ws = apex_manifolds::se3::SE3::new(new_pos, new_q);
        speed_and_biases[0] = new_vel.x;
        speed_and_biases[1] = new_vel.y;
        speed_and_biases[2] = new_vel.z;

        num_steps
    }
}

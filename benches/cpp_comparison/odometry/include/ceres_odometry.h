#pragma once

#include <ceres/autodiff_cost_function.h>
#include <ceres/autodiff_manifold.h>
#include <ceres/cost_function.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <string>

#include "../../common/include/benchmark_utils.h"
#include "../../common/include/read_g2o.h"

namespace ceres_odometry {

constexpr double kPi = 3.14159265358979323846;

template <typename T>
inline T NormalizeAngle(const T& angle_radians) {
    T two_pi(2.0 * kPi);
    return angle_radians - two_pi * ceres::floor((angle_radians + T(kPi)) / two_pi);
}

// Ceres AutoDiffManifold for S^1 angles in [-pi, pi)
class AngleManifold {
public:
    template <typename T>
    bool Plus(const T* x_radians, const T* delta_radians, T* x_plus_delta_radians) const {
        *x_plus_delta_radians = NormalizeAngle(*x_radians + *delta_radians);
        return true;
    }

    template <typename T>
    bool Minus(const T* y_radians, const T* x_radians, T* y_minus_x_radians) const {
        *y_minus_x_radians = NormalizeAngle(*y_radians - *x_radians);
        return true;
    }

    static ceres::Manifold* Create() {
        return new ceres::AutoDiffManifold<AngleManifold, 1, 1>();
    }
};

}  // namespace ceres_odometry

// Templated cost functor for SE2 pose graph optimization (using AngleManifold on theta)
// Must be in header due to C++ template requirements
class PoseGraph2DErrorTerm {
public:
    PoseGraph2DErrorTerm(double x, double y, double theta, const Eigen::Matrix3d& sqrt_information)
        : x_(x), y_(y), theta_(theta), sqrt_information_(sqrt_information) {}

    template <typename T>
    bool operator()(const T* const pos_a, const T* const theta_a,
                   const T* const pos_b, const T* const theta_b,
                   T* residuals_ptr) const {
        const T cos_theta_a = ceres::cos(*theta_a);
        const T sin_theta_a = ceres::sin(*theta_a);

        T delta_x = pos_b[0] - pos_a[0];
        T delta_y = pos_b[1] - pos_a[1];

        T h_x = cos_theta_a * delta_x + sin_theta_a * delta_y;
        T h_y = -sin_theta_a * delta_x + cos_theta_a * delta_y;

        // Error in measurement frame: T_meas^{-1} * T_a^{-1} * T_b
        T diff_x = h_x - T(x_);
        T diff_y = h_y - T(y_);
        const double cos_m = std::cos(theta_);
        const double sin_m = std::sin(theta_);
        T err_x = T(cos_m) * diff_x + T(sin_m) * diff_y;
        T err_y = T(-sin_m) * diff_x + T(cos_m) * diff_y;

        // Normalize angle residual using the S^1 manifold convention
        T d_theta = ceres_odometry::NormalizeAngle((*theta_b - *theta_a) - T(theta_));

        // Compute residual [tx, ty, theta]
        Eigen::Map<Eigen::Matrix<T, 3, 1>> residuals(residuals_ptr);
        residuals[0] = err_x;
        residuals[1] = err_y;
        residuals[2] = d_theta;

        // Apply sqrt information
        residuals.applyOnTheLeft(sqrt_information_.template cast<T>());

        return true;
    }

    static ceres::CostFunction* Create(double x, double y, double theta,
                                       const Eigen::Matrix3d& sqrt_information) {
        return new ceres::AutoDiffCostFunction<PoseGraph2DErrorTerm, 3, 2, 1, 2, 1>(
            new PoseGraph2DErrorTerm(x, y, theta, sqrt_information));
    }

private:
    const double x_;
    const double y_;
    const double theta_;
    const Eigen::Matrix3d sqrt_information_;
};

// Templated cost functor for SE3 pose graph optimization
// Must be in header due to C++ template requirements
class PoseGraph3DErrorTerm {
public:
    PoseGraph3DErrorTerm(const g2o_reader::Pose3D& measurement,
                        const Eigen::Matrix<double, 6, 6>& sqrt_information)
        : measurement_(measurement), sqrt_information_(sqrt_information) {}

    template <typename T>
    bool operator()(const T* const pose_a_quat, const T* const pose_a_trans,
                   const T* const pose_b_quat, const T* const pose_b_trans,
                   T* residuals_ptr) const {
        // Parameter blocks use ceres::QuaternionManifold layout [qw, qx, qy, qz]
        // and translation [tx, ty, tz]. Construct Eigen::Quaternion<T>(w,x,y,z)
        // explicitly instead of Eigen::Map (whose memory layout is [x,y,z,w]).
        Eigen::Quaternion<T> q_a(pose_a_quat[0], pose_a_quat[1], pose_a_quat[2], pose_a_quat[3]);
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> t_a(pose_a_trans);
        Eigen::Quaternion<T> q_b(pose_b_quat[0], pose_b_quat[1], pose_b_quat[2], pose_b_quat[3]);
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> t_b(pose_b_trans);

        // Predicted relative transformation: T_ab = T_a^{-1} * T_b
        Eigen::Quaternion<T> q_a_inv = q_a.conjugate();
        Eigen::Quaternion<T> q_ab = q_a_inv * q_b;
        Eigen::Matrix<T, 3, 1> t_ab = q_a_inv * (t_b - t_a);

        // Error in measurement frame: T_meas^{-1} * T_ab
        Eigen::Quaternion<T> q_m_inv = measurement_.rotation.conjugate().template cast<T>();
        Eigen::Matrix<T, 3, 1> t_m = measurement_.translation.template cast<T>();

        Eigen::Quaternion<T> q_error = q_m_inv * q_ab;
        Eigen::Matrix<T, 3, 1> t_error = q_m_inv * (t_ab - t_m);

        // Canonicalize quaternion hemisphere so qw >= 0 (shortest-arc rotation log)
        T qw = q_error.w();
        T qx = q_error.x();
        T qy = q_error.y();
        T qz = q_error.z();
        if (qw < T(0)) {
            qw = -qw;
            qx = -qx;
            qy = -qy;
            qz = -qz;
        }

        // Convert quaternion error to SO(3) tangent vector (angle-axis).
        // Branch on squared imaginary norm BEFORE calling ceres::sqrt to keep
        // Jet derivatives finite when q_error == identity.
        T sq_norm = qx * qx + qy * qy + qz * qz;
        T coef;
        if (sq_norm < T(1e-14)) {
            coef = T(2.0) / qw;
        } else {
            T sin_half = ceres::sqrt(sq_norm);
            T theta = T(2.0) * ceres::atan2(sin_half, qw);
            coef = theta / sin_half;
        }

        // Residuals ordered [tx, ty, tz, rx, ry, rz] to match .g2o information matrices
        Eigen::Map<Eigen::Matrix<T, 6, 1>> residuals(residuals_ptr);
        residuals[0] = t_error[0];
        residuals[1] = t_error[1];
        residuals[2] = t_error[2];
        residuals[3] = coef * qx;
        residuals[4] = coef * qy;
        residuals[5] = coef * qz;

        // Apply sqrt information
        residuals.applyOnTheLeft(sqrt_information_.template cast<T>());

        return true;
    }

    static ceres::CostFunction* Create(const g2o_reader::Pose3D& measurement,
                                       const Eigen::Matrix<double, 6, 6>& sqrt_information) {
        return new ceres::AutoDiffCostFunction<PoseGraph3DErrorTerm, 6, 4, 3, 4, 3>(
            new PoseGraph3DErrorTerm(measurement, sqrt_information));
    }

private:
    const g2o_reader::Pose3D measurement_;
    const Eigen::Matrix<double, 6, 6> sqrt_information_;
};

// Function declarations for benchmark functions
benchmark_utils::BenchmarkResult BenchmarkSE2(const std::string& dataset_name,
                                             const std::string& filepath);

benchmark_utils::BenchmarkResult BenchmarkSE3(const std::string& dataset_name,
                                             const std::string& filepath);

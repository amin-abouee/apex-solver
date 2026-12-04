// GTSAM Bundle Adjustment Benchmark using native GTSAM BAL reader
// Uses SfmData and GeneralSFMFactor for proper BAL camera model handling

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Cal3Bundler.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/sfm/SfmData.h>
#include <gtsam/slam/GeneralSFMFactor.h>
#include <gtsam/inference/Symbol.h>

#include "../../common/include/ba_benchmark_utils.h"
#include "../include/gtsam_ba.h"

#include <cmath>

namespace {

struct GtsamBAMetrics {
    double huber_rmse;
    double l2_rmse;
};

// Evaluate reprojection residuals directly in GTSAM's camera convention so
// Huber-RMSE and L2-RMSE match `ba_cost::ComputeMetrics` without factor-2 scaling errors.
GtsamBAMetrics ComputeGtsamMetrics(const gtsam::SfmData& sfm_data,
                                   const gtsam::Values& values,
                                   double huber_delta = 1.0) {
    double total_huber = 0.0;
    double total_l2 = 0.0;
    size_t valid_count = 0;
    const double delta2 = huber_delta * huber_delta;

    std::vector<SfmCamera> cams(sfm_data.numberCameras());
    for (size_t i = 0; i < sfm_data.numberCameras(); ++i) {
        cams[i] = values.at<SfmCamera>(C(i));
    }

    for (size_t j = 0; j < sfm_data.numberTracks(); ++j) {
        const gtsam::SfmTrack& track = sfm_data.tracks[j];
        const gtsam::Point3 pt = values.at<gtsam::Point3>(P(j));
        for (size_t k = 0; k < track.numberMeasurements(); ++k) {
            const auto& measurement = track.measurements[k];
            const SfmCamera& cam = cams[measurement.first];
            if (cam.pose().transformTo(pt).z() <= 0.0) {
                continue;
            }
            try {
                const gtsam::Point2 predicted = cam.project2(pt);
                const gtsam::Vector2 residual = predicted - measurement.second;
                const double s = residual.squaredNorm();
                total_l2 += s;
                total_huber += (s <= delta2) ? s : (2.0 * huber_delta * std::sqrt(s) - delta2);
                valid_count++;
            } catch (const std::exception&) {
                continue;
            }
        }
    }

    if (valid_count == 0) {
        return GtsamBAMetrics{0.0, 0.0};
    }
    return GtsamBAMetrics{
        std::sqrt(total_huber / static_cast<double>(valid_count)),
        std::sqrt(total_l2 / static_cast<double>(valid_count)),
    };
}

}  // namespace


// Type aliases and using declarations moved to gtsam_ba.h

benchmark_utils::BenchmarkResult BenchmarkGTSAM(const std::string& dataset_path) {
    using namespace benchmark_utils;
    BenchmarkResult result;
    result.dataset = "problem-1723-156502-pre";
    result.solver = "GTSAM";
    result.language = "C++";

    // Use GTSAM's native BAL reader which handles camera model conventions correctly
    SfmData sfm_data;

    try {
        sfm_data = SfmData::FromBalFile(dataset_path);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load BAL file: " << e.what() << std::endl;
        result.status = "LOAD_FAILED";
        return result;
    }

    result.num_cameras = sfm_data.numberCameras();
    result.num_points = sfm_data.numberTracks();

    // Count total observations
    size_t total_obs = 0;
    for (size_t j = 0; j < sfm_data.numberTracks(); ++j) {
        total_obs += sfm_data.tracks[j].numberMeasurements();
    }
    result.num_observations = static_cast<int>(total_obs);

    // Build factor graph using GeneralSFMFactor (optimizes full camera including calibration)
    NonlinearFactorGraph graph;
    Values initial;

    // Add camera variables
    for (size_t i = 0; i < sfm_data.numberCameras(); ++i) {
        initial.insert(C(i), sfm_data.cameras[i]);
    }

    // Add point variables and projection factors
    // Measurement noise with Huber robust loss
    auto noise = noiseModel::Robust::Create(
        noiseModel::mEstimator::Huber::Create(1.0),
        noiseModel::Isotropic::Sigma(2, 1.0));

    // Define the factor type
    using SfmFactor = GeneralSFMFactor<SfmCamera, Point3>;

    for (size_t j = 0; j < sfm_data.numberTracks(); ++j) {
        const SfmTrack& track = sfm_data.tracks[j];

        // Add 3D point
        initial.insert(P(j), track.point3());

        // Add projection factors for each measurement
        for (size_t k = 0; k < track.numberMeasurements(); ++k) {
            const auto& measurement = track.measurements[k];
            size_t camera_idx = measurement.first;
            Point2 uv = measurement.second;

            graph.emplace_shared<SfmFactor>(uv, noise, C(camera_idx), P(j));
        }
    }

    // Fix first camera for gauge freedom
    // Use a strong prior on the first camera (all 9 DOF: 6 pose + 3 calibration)
    auto prior_noise = noiseModel::Diagonal::Sigmas(
        (Vector(9) << 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6).finished());
    graph.addPrior(C(0), sfm_data.cameras[0], prior_noise);

    // Also add prior on first point to fix scale
    auto point_prior_noise = noiseModel::Isotropic::Sigma(3, 1e-6);
    graph.addPrior(P(0), sfm_data.tracks[0].point3(), point_prior_noise);

    // Configure optimizer (fair shared budget & tolerances)
    LevenbergMarquardtParams params;
    params.setVerbosityLM("SILENT");
    params.setMaxIterations(20);
    params.setAbsoluteErrorTol(1e-6);
    params.setRelativeErrorTol(1e-6);
    // Start with higher damping to take smaller, safer steps
    params.setlambdaInitial(1.0);
    params.setlambdaFactor(2.0);  // More gradual lambda changes
    params.setlambdaUpperBound(1e10);
    params.setlambdaLowerBound(1e-10);
    // Use diagonal damping for better conditioning
    params.setDiagonalDamping(true);

    // Compute initial metrics directly from reprojection errors
    const GtsamBAMetrics init_metrics = ComputeGtsamMetrics(sfm_data, initial, 1.0);
    result.initial_huber_rmse = init_metrics.huber_rmse;
    result.initial_l2_rmse = init_metrics.l2_rmse;

    // Optimize
    Timer timer;

    try {
        LevenbergMarquardtOptimizer optimizer(graph, initial, params);
        Values optimized = optimizer.optimize();
        result.time_ms = timer.elapsed_ms();
        result.iterations = optimizer.iterations();

        const GtsamBAMetrics final_metrics = ComputeGtsamMetrics(sfm_data, optimized, 1.0);
        result.final_huber_rmse = final_metrics.huber_rmse;
        result.final_l2_rmse = final_metrics.l2_rmse;

        result.status = "CONVERGED";
    } catch (const std::exception& e) {
        std::cerr << "Optimization failed: " << e.what() << std::endl;
        result.time_ms = timer.elapsed_ms();
        result.status = "FAILED";
        result.final_huber_rmse = result.initial_huber_rmse;
        result.final_l2_rmse = result.initial_l2_rmse;
    }

    return result;
}

int main(int argc, char** argv) {
    std::string dataset_path = "../../../data/bundle_adjustment/ladybug/problem-1723-156502-pre.txt";

    if (argc > 1) {
        dataset_path = argv[1];
    }

    std::vector<benchmark_utils::BenchmarkResult> results;
    results.push_back(BenchmarkGTSAM(dataset_path));

    std::string csv_path = "gtsam_ba_benchmark_results.csv";
    if (!benchmark_utils::WriteResultsToCSV(csv_path, results)) {
        std::cerr << "Failed to write CSV results" << std::endl;
        return 1;
    }

    return 0;
}

#pragma once

#include <memory>
#include <vector>

#include "hch_slam/common/frontend_types.hpp"
#include "hch_slam/common/params.hpp"
#include "hch_slam/frontend/imu_preintegration.hpp"
#include "hch_slam/interfaces/residual_builder.hpp"
#include "hch_slam/interfaces/submap.hpp"

namespace hch
{
/// Result of one scan.
struct ScanSolution
{
    NavState state;    // state j (end of the scan), local frame
    Vec3 gravity;
    bool lidar_ok = false;  // false: IMU prediction only, the scan must not enter the submap
    LidarLinearization lidar;
    std::vector<PropagatedPose> trajectory;  // poses over the scan (deskew)
    std::vector<Vec3> body;                  // deskewed source points, body frame at the end of the scan
};

/**
 * The Ceres problem of the frontend: state i (previous scan), state j (current scan) and gravity.
 *
 *   PriorFactor(i, g) + ImuFactor(i, j, g) + GravityFactor(j, g) + LidarFactor(j)
 *
 * Every residual / Jacobian is hand-derived in `hch_slam/factors/`. Optimize() runs
 *   predict + deskew -> add factors -> [linearize LiDAR -> solve] until converged -> marginalize state i,
 * which leaves the prior for the next scan.
 */
class LioOptimizer
{
public:
    LioOptimizer(const SystemParams& params, std::unique_ptr<IResidualBuilder> residual);

    /// Prior of the first state, from the configured initial sigmas.
    void ResetPrior();

    /// Estimates the state at the end of `scan`. Fills the solver / quality fields of `out` and the timings.
    ScanSolution Optimize(const Scan& scan, const std::vector<ImuInterval>& imu, const NavState& state_i,
                          const Vec3& gravity, const ISubmap& map, FrontendTimings& tm, FrameResult& out);

private:
    using Mat17 = Eigen::Matrix<double, 17, 17>;
    struct ScanProblem;  // Ceres problem + parameter blocks (defined in the .cpp)

    void PredictAndDeskew(const Scan& scan, ScanProblem& sp) const;
    void AddParameterBlocks(ScanProblem& sp) const;
    void AddPriorFactor(ScanProblem& sp) const;
    void AddImuFactor(ScanProblem& sp) const;
    bool AddGravityFactor(ScanProblem& sp) const;
    bool ReplaceLidarFactor(ScanProblem& sp, const LidarLinearization& lin, const Pose& T) const;
    void Solve(const Scan& scan, const ISubmap& map, ScanProblem& sp, FrontendTimings& tm, FrameResult& out) const;
    void EvaluateQuality(const ScanProblem& sp, FrameResult& out) const;
    void Marginalize(ScanProblem& sp, FrameResult& out);

    SystemParams params_;
    std::unique_ptr<IResidualBuilder> residual_;
    Pose T_il_;                                  // LiDAR -> IMU
    Mat17 prior_sqrt_info_ = Mat17::Identity();  // on [state(15), gravity tangent(2)]
};

}  // namespace hch

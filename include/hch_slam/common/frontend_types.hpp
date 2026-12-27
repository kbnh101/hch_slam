#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "hch_slam/common/types.hpp"

namespace hch
{
/// Residual type chosen for one source point.
enum class Correspondence : uint8_t
{
    kNone = 0,
    kPlane = 1,
    kDistribution = 2
};

/**
 * Gauss-Newton linearization of the LiDAR cost at a pose T = (R, t), with the world-frame
 * (left) increment delta = [dphi; dt]:  cost(delta) ~= c + g^T delta + 1/2 delta^T H delta.
 * H_pl / H_pd (g_pl / g_pd) are the point-to-plane and point-to-distribution parts;
 * H, g are the blended totals that enter the estimator.
 */
struct LidarLinearization
{
    Mat6 H_pl = Mat6::Zero(), H_pd = Mat6::Zero(), H = Mat6::Zero();
    Vec6 g_pl = Vec6::Zero(), g_pd = Vec6::Zero(), g = Vec6::Zero();
    double cost_pl = 0.0, cost_pd = 0.0, cost = 0.0;
    int n_pl = 0, n_pd = 0, n_none = 0;
    double alpha = 0.0;
    Pose linearization_point;
    std::vector<Correspondence> labels;  // per source point (optional)
};

struct FrontendTimings
{
    double preprocess = 0, deskew = 0, residual = 0, matching = 0, quality = 0, keyframe = 0, map = 0, total = 0;
};

/// Keyframe handed from the frontend to the backend and the loop detector.
struct Keyframe
{
    int id = -1;
    int frame = -1;
    double stamp = 0.0;
    Pose T_odom;             // pose in the continuous local odometry frame
    Pose T_orig;             // same as T_odom (the local frame is never corrected)
    Pose T_rel_prev;         // relative pose from the previous keyframe (consistent frame)
    int epoch = 0;
    double travelled = 0.0;  // path length since the first keyframe
    bool degenerate = false;
    std::shared_ptr<const std::vector<Vec3f>> cloud;  // body frame, downsampled
};

/// Everything the odometry reports about one processed scan.
struct FrameResult
{
    bool initialized_frame = false;  // first frame: map initialized, no estimation
    int frame = -1;
    NavState state;                // map frame (local estimate moved by map_from_local)
    Vec3 gravity = Vec3::Zero();   // map frame
    Pose T_orig;                   // local odometry pose (continuous, never corrected)
    Pose map_from_local;           // smoothed backend correction applied to the outputs
    int epoch = 0;                 // number of backend corrections received
    FrontendTimings time;
    std::size_t n_raw = 0, n_filtered = 0, n_source = 0;
    int n_plane = 0, n_dist = 0, n_none = 0;
    double alpha = 0.0;
    int outer_iterations = 0, solver_iterations = 0;
    double final_cost = 0.0;
    Vec6 hdiag_pl = Vec6::Zero(), hdiag_pd = Vec6::Zero(), hdiag_all = Vec6::Zero();  // heading frame
    double eig_min_rot = 0.0, eig_min_trans = 0.0;
    bool degenerate = false;
    bool gravity_factor_used = false;
    std::optional<Keyframe> keyframe;
    /// Keyframes only: all filtered points of the scan, deskewed, body frame, not downsampled (global map).
    std::shared_ptr<const std::vector<Vec3f>> keyframe_dense;
    std::vector<Vec3> world_points;  // deskewed, final pose, map frame
    std::vector<Correspondence> labels;
};

}  // namespace hch

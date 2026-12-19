#pragma once

#include <string>
#include <utility>
#include <vector>

#include "hch_slam/common/types.hpp"

namespace hch
{
/// Loop constraint from the loop detector to the backend.
struct LoopConstraint
{
    int cand_id;   // older keyframe i
    int query_id;  // newer keyframe j
    Pose T_ij;     // pose of j in i
    double sigma_trans;
    double sigma_rot;
};

struct GraphSnapshot
{
    std::vector<int> ids;
    std::vector<Pose> poses;
    std::vector<double> stamps;
    std::vector<std::pair<int, int>> lio_edges;
    std::vector<std::pair<int, int>> loop_edges;
    int version = 0;  // increments whenever existing poses move (loop / BA)
};

struct BackendEvent
{
    double wall;
    std::string event;
    double duration_ms;
    int n_nodes;
    int n_loops;
    std::string info;
};

/// One loop-closure attempt (accepted or with the reason it was rejected).
struct LoopRecord
{
    double wall = 0;
    int query_id = -1, cand_id = -1;
    double query_stamp = 0, cand_stamp = 0;
    int votes = 0, tri_inliers = 0;
    double plane_overlap = 0;     // forward patch registration inlier fraction
    double reverse_overlap = -1;  // backward registration
    bool accepted = false;
    std::string reason;
    Pose T;
};

}  // namespace hch

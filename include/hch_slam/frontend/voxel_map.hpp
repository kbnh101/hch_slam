#pragma once

#include <unordered_map>
#include <vector>

#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/submap.hpp"

namespace hch
{
/**
 * ISubmap as a hash map of voxel distributions (mean / covariance only, no points).
 * Voxels farther than `max_distance` from the sensor are dropped on every update.
 */
class VoxelDistributionMap final : public ISubmap
{
public:
    VoxelDistributionMap(const MapParams& map, const MatchParams& match);

    /// Insert world-frame points, then drop voxels farther than max_distance from the sensor.
    void Update(const std::vector<Vec3>& world_points, const Vec3& sensor_position) override;

    /// Nearest usable voxel (by distance to its mean) among the voxel of p and its neighbours.
    const VoxelDistribution* FindNearest(const Vec3& p) const override;

    std::size_t Size() const override { return voxels_.size(); }
    bool Empty() const override { return voxels_.empty(); }
    void ForEach(const std::function<void(const VoxelDistribution&)>& f) const override
    {
        for (const auto& kv : voxels_)
            f(kv.second);
    }

    void RemoveFar(const Vec3& sensor_position);
    /// Recompute PCA of all dirty voxels (done by Update; FindNearest is then const-safe).
    void RefreshPca();

private:
    MapParams map_params_;
    MatchParams match_params_;
    double inv_size_;
    std::unordered_map<VoxelKey, VoxelDistribution, VoxelKeyHash> voxels_;
    std::vector<VoxelKey> offsets_;
};

}  // namespace hch

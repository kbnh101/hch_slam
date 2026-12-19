#include "hch_slam/frontend/voxel_map.hpp"

#include <Eigen/Eigenvalues>
#include <limits>

namespace hch
{
VoxelDistributionMap::VoxelDistributionMap(const MapParams& map, const MatchParams& match)
    : map_params_(map), match_params_(match), inv_size_(1.0 / map.voxel_size)
{
    offsets_.push_back({0, 0, 0});
    if (map.search_neighbors >= 7)
    {
        offsets_.push_back({1, 0, 0});
        offsets_.push_back({-1, 0, 0});
        offsets_.push_back({0, 1, 0});
        offsets_.push_back({0, -1, 0});
        offsets_.push_back({0, 0, 1});
        offsets_.push_back({0, 0, -1});
    }
    if (map.search_neighbors >= 27)
    {
        for (int x = -1; x <= 1; ++x)
            for (int y = -1; y <= 1; ++y)
                for (int z = -1; z <= 1; ++z)
                    if (std::abs(x) + std::abs(y) + std::abs(z) >= 2)
                        offsets_.push_back({x, y, z});
    }
}

void VoxelDistributionMap::Update(const std::vector<Vec3>& world_points, const Vec3& sensor_position)
{
    for (const Vec3& p : world_points)
    {
        auto& v = voxels_[ToKey(p, inv_size_)];
        if (v.n < map_params_.max_points_per_voxel)
            v.Add(p);
    }
    RemoveFar(sensor_position);
    RefreshPca();
}

void VoxelDistributionMap::RemoveFar(const Vec3& sensor_position)
{
    const double max_d2 = map_params_.max_distance * map_params_.max_distance;
    for (auto it = voxels_.begin(); it != voxels_.end();)
    {
        if ((it->second.mean - sensor_position).squaredNorm() > max_d2)
            it = voxels_.erase(it);
        else
            ++it;
    }
}

void VoxelDistributionMap::RefreshPca()
{
    for (auto& kv : voxels_)
        if (kv.second.n >= map_params_.min_points_per_voxel)
            kv.second.UpdatePca(match_params_);
}

const VoxelDistribution* VoxelDistributionMap::FindNearest(const Vec3& p) const
{
    const VoxelKey k = ToKey(p, inv_size_);
    const VoxelDistribution* best = nullptr;
    double best_d2 = match_params_.max_correspondence_distance * match_params_.max_correspondence_distance;
    for (const VoxelKey& o : offsets_)
    {
        auto it = voxels_.find({k.x + o.x, k.y + o.y, k.z + o.z});
        if (it == voxels_.end() || it->second.n < map_params_.min_points_per_voxel || it->second.dirty)
            continue;
        const double d2 = (it->second.mean - p).squaredNorm();
        if (d2 < best_d2)
        {
            best_d2 = d2;
            best = &it->second;
        }
    }
    return best;
}

}  // namespace hch

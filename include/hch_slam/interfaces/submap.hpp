#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "hch_slam/common/types.hpp"
#include "hch_slam/common/voxel_distribution.hpp"

namespace hch
{
/// Local map the frontend registers against (continuous local frame; never moved by the backend).
/// Cells are point distributions (mean / covariance).
class ISubmap
{
public:
    virtual ~ISubmap() = default;

    /// Insert world-frame points observed from `sensor_position`.
    virtual void Update(const std::vector<Vec3>& world_points, const Vec3& sensor_position) = 0;

    /// Nearest usable cell for a world point, nullptr if none within the gate. PCA is valid on return.
    virtual const VoxelDistribution* FindNearest(const Vec3& p) const = 0;

    virtual std::size_t Size() const = 0;
    virtual bool Empty() const = 0;
    virtual void ForEach(const std::function<void(const VoxelDistribution&)>& f) const = 0;
};

}  // namespace hch

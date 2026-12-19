#pragma once

#include <vector>

#include "hch_slam/common/frontend_types.hpp"
#include "hch_slam/interfaces/submap.hpp"

namespace hch
{
/// Builds the LiDAR cost (Hessian / gradient) of body-frame points against the submap at pose T.
class IResidualBuilder
{
public:
    virtual ~IResidualBuilder() = default;
    virtual LidarLinearization Build(const std::vector<Vec3>& body_points, const Pose& T, const ISubmap& map,
                                     bool keep_labels) const = 0;
};

}  // namespace hch

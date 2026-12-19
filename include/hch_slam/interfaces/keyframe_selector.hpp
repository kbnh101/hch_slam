#pragma once

#include "hch_slam/common/types.hpp"

namespace hch
{
/// Decides whether the current frame becomes a keyframe.
class IKeyframeSelector
{
public:
    virtual ~IKeyframeSelector() = default;
    /// `T_last` / `t_last`: last keyframe (same frame as `T`); `degenerate`: LiDAR was degenerate.
    virtual bool IsKeyframe(const Pose& T_last, double t_last, const Pose& T, double t, bool degenerate) const = 0;
};

}  // namespace hch

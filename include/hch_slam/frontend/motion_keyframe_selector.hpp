#pragma once

#include <cmath>

#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/keyframe_selector.hpp"

namespace hch
{
/// IKeyframeSelector: new keyframe after `distance` metres, `angle_deg` degrees or `time` seconds,
/// only on well-matched (non-degenerate) frames.
class MotionKeyframeSelector final : public IKeyframeSelector
{
public:
    explicit MotionKeyframeSelector(const KeyframeParams& params) : params_(params) {}

    bool IsKeyframe(const Pose& T_last, double t_last, const Pose& T, double t, bool degenerate) const override
    {
        if (degenerate)
            return false;  // never anchor the graph / loop database on a poorly matched frame
        const Pose rel = T_last.Inverse() * T;
        const double ang = LogQuat(rel.q).norm() * 180.0 / M_PI;
        return rel.p.norm() > params_.distance || ang > params_.angle_deg || t - t_last > params_.time;
    }

private:
    KeyframeParams params_;
};

}  // namespace hch

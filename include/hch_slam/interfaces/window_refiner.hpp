#pragma once

#include <memory>
#include <string>
#include <vector>

#include "hch_slam/common/frontend_types.hpp"

namespace hch
{
/// Per-keyframe data a refiner extracts once, when the keyframe arrives (dense clouds are dropped after).
struct KeyframeFeatures
{
    virtual ~KeyframeFeatures() = default;
};

struct WindowFrame
{
    int id = -1;
    Pose T;  // current map pose
    std::shared_ptr<const KeyframeFeatures> features;  // from Prepare() of the same refiner (may be null)
};

/// Relative-pose prior between window frames `a` and `b` (window indices), T_a^-1 T_b ~ meas.
struct WindowPrior
{
    int a, b;
    Pose meas;
    Mat6 sqrt_info;
};

struct WindowResult
{
    bool accepted = false;
    std::vector<Pose> poses;  // refined poses, one per window frame (frame 0 is the gauge)
    std::string info;
};

/// Backend local refinement of the most recent keyframes (e.g. plane bundle adjustment).
class IWindowRefiner
{
public:
    virtual ~IWindowRefiner() = default;
    virtual std::shared_ptr<const KeyframeFeatures> Prepare(const Keyframe& kf) const = 0;
    virtual WindowResult Refine(const std::vector<WindowFrame>& frames, const std::vector<WindowPrior>& priors) const = 0;
};

}  // namespace hch

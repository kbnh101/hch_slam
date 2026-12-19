#pragma once

#include "hch_slam/backend/btc.hpp"
#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/window_refiner.hpp"

namespace hch
{
/// Per-keyframe BTC descriptor (PCA patches + triangles) of the keyframe cloud.
struct BtcPlaneFeatures final : KeyframeFeatures
{
    BtcDescriptor desc;
};

/**
 * IWindowRefiner: plane bundle adjustment over the newest keyframes.
 *  - planes   : PCA patches of the newest (anchor) keyframe that stand within `ba_support_radius`
 *               (xy) of one of its BTC triangle vertices, i.e. real structure around the poles /
 *               trunks / corners the triangles are built on (the projection triangle itself lies on
 *               the ground and is not a measured surface)
 *  - matching : each window keyframe's closest patch with a parallel normal and small offset
 *  - unknowns : 6-DoF pose increments + per-plane (2 tangent, 1 offset) increments; first frame fixed
 *  - priors   : the window's LIO edges
 * Planes seen by fewer than `ba_min_observations` keyframes are skipped.
 */
class BtcPlaneBundleAdjuster final : public IWindowRefiner
{
public:
    explicit BtcPlaneBundleAdjuster(const SystemParams& params) : params_(params) {}

    std::shared_ptr<const KeyframeFeatures> Prepare(const Keyframe& kf) const override;
    WindowResult Refine(const std::vector<WindowFrame>& frames, const std::vector<WindowPrior>& priors) const override;

private:
    SystemParams params_;
};

}  // namespace hch

#pragma once

#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/residual_builder.hpp"

namespace hch
{
/**
 * IResidualBuilder: point-to-plane | point-to-distribution, chosen per point by the PCA of its
 * nearest submap cell, blended by alpha = n_pl / (n_pl + n_pd).
 *
 * For a source point x (body frame) with world point y = R x + t and its nearest cell (mu, Sigma):
 *   plane        e = n^T (y - mu) / sigma_pl,                J = n^T [-[y - t]x, I] / sigma_pl
 *   distribution e = Sigma_reg^{-1/2} (y - mu)  (whitened),  J = Sigma_reg^{-1/2} [-[y - t]x, I]
 * A Huber IRLS weight w is applied on |e|. Then
 *   H = alpha H_pl + (1 - alpha) H_pd,  g = alpha g_pl + (1 - alpha) g_pd   (times lidar_info_scale)
 */
class PlaneDistributionResidualBuilder final : public IResidualBuilder
{
public:
    explicit PlaneDistributionResidualBuilder(const MatchParams& params) : params_(params) {}

    LidarLinearization Build(const std::vector<Vec3>& body_points, const Pose& T, const ISubmap& map,
                             bool keep_labels) const override;

private:
    MatchParams params_;
};

}  // namespace hch

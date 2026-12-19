#include "hch_slam/common/voxel_distribution.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace hch
{
void VoxelDistribution::UpdatePca(const MatchParams& mp)
{
    if (!dirty)
        return;
    dirty = false;
    const Mat3 cov = Covariance();
    Eigen::SelfAdjointEigenSolver<Mat3> es;
    es.computeDirect(cov);
    eigenvalues = es.eigenvalues().cwiseMax(0.0);
    const Mat3 U = es.eigenvectors();
    normal = U.col(0);
    const double l0 = eigenvalues(0), l1 = eigenvalues(1);
    is_plane = l1 > 0.0 && l0 < mp.plane_eig_ratio * l1 && std::sqrt(l0) < mp.plane_max_thickness;
    // Whitening of the regularized covariance: eigenvalues floored at sigma_floor^2.
    const double floor2 = mp.sigma_dist_floor * mp.sigma_dist_floor;
    Vec3 inv_sqrt;
    for (int k = 0; k < 3; ++k)
        inv_sqrt(k) = 1.0 / std::sqrt(std::max(eigenvalues(k), floor2));
    whitening = U * inv_sqrt.asDiagonal() * U.transpose();
}

}  // namespace hch

// Residual and Jacobian of ONE LiDAR point against its submap voxel (mean mu, covariance Sigma).
//
// Point x (body frame), pose (R, t), world point y = R x + t. With the left increment d = [dphi; dt]:
//   dy/dd = G = [ -[R x]x , I ]
//
// PlaneDistributionResidualBuilder sums these over the scan; LidarFactor passes the sum to Ceres.
#pragma once

#include "hch_slam/common/math.hpp"
#include "hch_slam/common/voxel_distribution.hpp"

namespace hch
{
/// dy/d[dphi; dt] of y = R x + t
inline Eigen::Matrix<double, 3, 6> PointJacobian(const Vec3& Rx)
{
    Eigen::Matrix<double, 3, 6> G;
    G.leftCols<3>() = -Skew(Rx);
    G.rightCols<3>().setIdentity();
    return G;
}

/// Point-to-plane (planar voxel):  e = n^T (y - mu) / sigma,  J = n^T G / sigma
struct PointToPlaneResidual
{
    double e;
    Eigen::Matrix<double, 1, 6> J;

    PointToPlaneResidual(const Vec3& y, const Eigen::Matrix<double, 3, 6>& G, const VoxelDistribution& v,
                         double inv_sigma)
        : e(v.normal.dot(y - v.mean) * inv_sigma), J(v.normal.transpose() * G * inv_sigma)
    {
    }
};

/// Point-to-distribution (any other voxel):  e = Sigma^-1/2 (y - mu),  J = Sigma^-1/2 G
struct PointToDistributionResidual
{
    Vec3 e;
    Eigen::Matrix<double, 3, 6> J;

    PointToDistributionResidual(const Vec3& y, const Eigen::Matrix<double, 3, 6>& G, const VoxelDistribution& v)
        : e(v.whitening * (y - v.mean)), J(v.whitening * G)
    {
    }
};

}  // namespace hch

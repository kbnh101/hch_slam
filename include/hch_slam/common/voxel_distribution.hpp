#pragma once

#include "hch_slam/common/params.hpp"
#include "hch_slam/common/types.hpp"

namespace hch
{
/**
 * Point distribution of one map cell: count, mean and scatter matrix, accumulated with Welford's
 * update (~100 bytes per cell no matter how many scans hit it). PCA (plane test, normal,
 * whitening matrix) is recomputed lazily when the statistics change.
 * This is the cell type every ISubmap implementation hands to residual builders.
 */
struct VoxelDistribution
{
    int n = 0;
    Vec3 mean = Vec3::Zero();
    Mat3 scatter = Mat3::Zero();  // sum (x - mean)(x - mean)^T

    // cached PCA
    bool dirty = true;
    bool is_plane = false;
    Vec3 normal = Vec3::UnitZ();
    Vec3 eigenvalues = Vec3::Zero();    // ascending
    Mat3 whitening = Mat3::Identity();  // Sigma_reg^{-1/2}

    void Add(const Vec3& x)
    {
        ++n;
        const Vec3 d = x - mean;
        mean += d / static_cast<double>(n);
        scatter += d * (x - mean).transpose();
        dirty = true;
    }
    Mat3 Covariance() const { return n > 1 ? Mat3(scatter / static_cast<double>(n - 1)) : Mat3::Zero(); }
    void UpdatePca(const MatchParams& mp);
};

}  // namespace hch

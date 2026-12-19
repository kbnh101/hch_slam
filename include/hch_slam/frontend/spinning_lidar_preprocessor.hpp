#pragma once

#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/point_preprocessor.hpp"

namespace hch
{
/**
 * IPointPreprocessor for spinning multi-beam LiDARs:
 * ring selection -> elevation correction -> min/max range -> point time restoration -> voxel downsample.
 *
 * Time restoration (messages without a per-point time field): a spinning LiDAR's acquisition
 * time is linear in azimuth. With `clockwise` the azimuth atan2(y,x) decreases with time
 * (Velodyne), the sweep begins at `start_azimuth_deg` and the header stamp sits at
 * `stamp_fraction` of the sweep (KITTI: begins facing backwards, stamp when facing forward = 0.5).
 *   s = wrap((start - az) / 2pi) in [0,1)       (clockwise; counter-clockwise flips the sign)
 *   t = stamp + (s - stamp_fraction) * scan_period
 */
class SpinningLidarPreprocessor final : public IPointPreprocessor
{
public:
    explicit SpinningLidarPreprocessor(const PreprocessParams& params) : params_(params) {}
    Scan Process(const RawScan& raw) const override;
    double EndTime(const RawScan& raw) const override
    {
        return raw.stamp + (1.0 - params_.stamp_fraction) * params_.scan_period;
    }

private:
    PreprocessParams params_;
};

}  // namespace hch

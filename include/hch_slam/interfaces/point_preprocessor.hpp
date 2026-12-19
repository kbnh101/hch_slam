#pragma once

#include "hch_slam/common/types.hpp"

namespace hch
{
/// Raw sensor scan -> filtered, time-stamped source points (LiDAR frame).
class IPointPreprocessor
{
public:
    virtual ~IPointPreprocessor() = default;

    /// `Scan::points` are the (downsampled) source points, `Scan::filtered` all points that passed
    /// the filters; every point carries its acquisition time.
    virtual Scan Process(const RawScan& raw) const = 0;

    /// Acquisition time of the last point of `raw` (IMU data must cover it before processing).
    virtual double EndTime(const RawScan& raw) const = 0;
};

}  // namespace hch

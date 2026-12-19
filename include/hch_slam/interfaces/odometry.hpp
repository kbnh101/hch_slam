#pragma once

#include "hch_slam/common/frontend_types.hpp"
#include "hch_slam/interfaces/submap.hpp"

namespace hch
{
/// Frontend: LiDAR(-inertial) odometry. All methods except Process may be called from other threads.
class IOdometry
{
public:
    virtual ~IOdometry() = default;

    virtual void AddImu(const ImuSample& s) = 0;
    /// Time up to which IMU data must be available to process `raw`.
    virtual double RequiredImuTime(const RawScan& raw) const = 0;
    virtual double LatestImuTime() const = 0;
    virtual double EarliestImuTime() const = 0;

    /// Process one scan. Returns false if the scan was skipped (no IMU yet, too few points).
    virtual bool Process(const RawScan& raw, FrameResult& out) = 0;

    /// Backend correction: keyframe `kf_id` should be at `T_map` (applied before the next scan).
    virtual void RequestCorrection(int kf_id, const Pose& T_map) = 0;

    virtual const ISubmap& Map() const = 0;
    virtual const Pose& Extrinsic() const = 0;  // LiDAR -> IMU (body)
    virtual bool Initialized() const = 0;
};

}  // namespace hch

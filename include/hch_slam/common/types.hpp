#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "hch_slam/common/math.hpp"

namespace hch
{
/// Raw LiDAR point as read from the message (sensor frame).
struct RawPoint
{
    float x, y, z, intensity;
    int ring;        // -1 if the message has no ring field
    double time;     // absolute time [s]; NaN if the message has no per-point time
};

struct RawScan
{
    double stamp = 0.0;  // header stamp
    std::vector<RawPoint> points;
};

/// Preprocessed point: sensor/body coordinates + absolute acquisition time.
struct Point
{
    Vec3 p;
    double t;
    float intensity;
};

struct Scan
{
    double stamp = 0.0;    // header stamp
    double t_begin = 0.0;  // earliest point time
    double t_end = 0.0;    // latest point time (= frame state time)
    std::size_t n_raw = 0;
    std::size_t n_filtered = 0;
    std::vector<Point> points;    // downsampled, LiDAR frame
    std::vector<Point> filtered;  // every point that passed the filters (no downsampling), LiDAR frame
};

struct ImuSample
{
    double t;
    Vec3 acc;
    Vec3 gyr;
    Quat orientation{1, 0, 0, 0};
    bool has_orientation = false;
};

/// Navigation state of the IMU/body frame in the (odom) world frame.
struct NavState
{
    double t = 0.0;
    Quat q{1, 0, 0, 0};
    Vec3 p = Vec3::Zero();
    Vec3 v = Vec3::Zero();
    Vec3 bg = Vec3::Zero();
    Vec3 ba = Vec3::Zero();
};

struct Pose
{
    Quat q{1, 0, 0, 0};
    Vec3 p = Vec3::Zero();

    Pose() = default;
    Pose(const Quat& q_, const Vec3& p_) : q(q_.normalized()), p(p_) {}
    Pose operator*(const Pose& o) const { return Pose(q * o.q, q * o.p + p); }
    Vec3 operator*(const Vec3& x) const { return q * x + p; }
    Pose Inverse() const
    {
        const Quat qi = q.conjugate();
        return Pose(qi, -(qi * p));
    }
    Eigen::Matrix4d Matrix() const
    {
        Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
        m.topLeftCorner<3, 3>() = q.toRotationMatrix();
        m.topRightCorner<3, 1>() = p;
        return m;
    }
};

/// Right perturbation: R Exp(d.head<3>()), p + d.tail<3>().
inline Pose PlusDelta(const Pose& T, const Vec6& d)
{
    return Pose(T.q * ExpQuat(d.head<3>()), T.p + d.tail<3>());
}

class ScopedTimer
{
public:
    explicit ScopedTimer(double& accumulate_ms) : acc_(accumulate_ms), start_(std::chrono::steady_clock::now()) {}
    ~ScopedTimer()
    {
        acc_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    double& acc_;
    std::chrono::steady_clock::time_point start_;
};

inline double NowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// Integer voxel key with a fast hash.
struct VoxelKey
{
    int x, y, z;
    bool operator==(const VoxelKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct VoxelKeyHash
{
    std::size_t operator()(const VoxelKey& k) const
    {
        return (static_cast<std::size_t>(k.x) * 73856093u) ^ (static_cast<std::size_t>(k.y) * 19349669u) ^
               (static_cast<std::size_t>(k.z) * 83492791u);
    }
};

inline VoxelKey ToKey(const Vec3& p, double inv_size)
{
    return {static_cast<int>(std::floor(p.x() * inv_size)), static_cast<int>(std::floor(p.y() * inv_size)),
            static_cast<int>(std::floor(p.z() * inv_size))};
}

}  // namespace hch

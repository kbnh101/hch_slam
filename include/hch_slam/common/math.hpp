// HCH-SLAM: SO(3) / SE(3) helpers. Convention everywhere: rotations are perturbed on the LEFT (world side),
//   R = Exp(dphi) * R0,  p = p0 + dp,
// so a 6-D pose increment is [dphi; dp] expressed in the world frame.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

namespace hch
{
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Quat = Eigen::Quaterniond;
using Vec3f = Eigen::Vector3f;

inline Mat3 Skew(const Vec3& v)
{
    Mat3 m;
    m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return m;
}

inline Mat3 ExpSO3(const Vec3& w)
{
    const double theta = w.norm();
    if (theta < 1e-10)
        return Mat3::Identity() + Skew(w);
    const Vec3 a = w / theta;
    return Eigen::AngleAxisd(theta, a).toRotationMatrix();
}

inline Vec3 LogSO3(const Mat3& R)
{
    Eigen::AngleAxisd aa(R);
    Vec3 v = aa.axis() * aa.angle();
    if (!v.allFinite())
        return Vec3::Zero();
    return v;
}

inline Vec3 LogQuat(Quat q)
{
    q.normalize();
    if (q.w() < 0.0)
        q.coeffs() *= -1.0;
    const double n = q.vec().norm();
    if (n < 1e-12)
        return 2.0 * q.vec() / q.w();
    return 2.0 * std::atan2(n, q.w()) / n * q.vec();
}

inline Quat ExpQuat(const Vec3& w)
{
    const double theta = w.norm();
    if (theta < 1e-12)
        return Quat(1.0, 0.5 * w.x(), 0.5 * w.y(), 0.5 * w.z()).normalized();
    const double h = 0.5 * theta;
    const double k = std::sin(h) / theta;
    return Quat(std::cos(h), k * w.x(), k * w.y(), k * w.z());
}

/// Right Jacobian of SO(3): Exp(w + dw) ~= Exp(w) Exp(Jr(w) dw)
inline Mat3 RightJacobianSO3(const Vec3& w)
{
    const double theta = w.norm();
    if (theta < 1e-6)
        return Mat3::Identity() - 0.5 * Skew(w);
    const Mat3 W = Skew(w);
    return Mat3::Identity() - (1.0 - std::cos(theta)) / (theta * theta) * W +
           (theta - std::sin(theta)) / (theta * theta * theta) * W * W;
}

/// Inverse right Jacobian: Log(Exp(w) Exp(d)) ~= w + Jr^-1(w) d
inline Mat3 RightJacobianInverseSO3(const Vec3& w)
{
    const double theta = w.norm();
    const double h = 0.5 * theta;
    const double k = theta < 1e-4 ? 1.0 / 12.0 : (1.0 - h / std::tan(h)) / (theta * theta);
    const Mat3 W = Skew(w);
    return Mat3::Identity() + 0.5 * W + k * W * W;
}

/// Inverse left Jacobian: Log(Exp(d) Exp(w)) ~= w + Jl^-1(w) d
inline Mat3 LeftJacobianInverseSO3(const Vec3& w)
{
    return RightJacobianInverseSO3(-w);
}

}  // namespace hch

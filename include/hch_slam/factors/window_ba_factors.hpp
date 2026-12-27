#pragma once

#include <ceres/sized_cost_function.h>

#include "hch_slam/common/types.hpp"
#include "hch_slam/factors/manifolds.hpp"
#include "hch_slam/factors/relative_pose_factor.hpp"

namespace hch
{
// Factors of the window plane BA. Unlike the other factors, the unknown of a frame is one 6-D increment
// x = [w; dp] on its initial pose T0, w on the RIGHT:  T(x) = PlusDelta(T0, x) = (R0 Exp(w), p0 + dp).
// Chain rule from the left (world) tangent dphi at T(x) to w:  d(dphi)/dw = R(x) Jr(w).

/// J w.r.t. the left tangent at T = T(x) -> J w.r.t. x.
template <int Rows>
Eigen::Matrix<double, Rows, 6> ToIncrementJacobian(Eigen::Matrix<double, Rows, 6> J, const Pose& T, const double* x)
{
    const Mat3 chain = T.q.toRotationMatrix() * RightJacobianSO3(ReadVec3(x));
    J.template leftCols<3>() = (J.template leftCols<3>() * chain).eval();
    return J;
}

/// LIO edge between window frames a and b: same error as RelativePoseFactor. Parameters: xa(6), xb(6)
class WindowOdometryFactor final : public ceres::SizedCostFunction<6, 6, 6>
{
public:
    WindowOdometryFactor(const Pose& Ta, const Pose& Tb, const Pose& meas, const Mat6& sqrt_info)
        : Ta_(Ta), Tb_(Tb), meas_(meas), S_(sqrt_info)
    {
    }

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Pose Ta = PlusDelta(Ta_, Eigen::Map<const Vec6>(x[0]));
        const Pose Tb = PlusDelta(Tb_, Eigen::Map<const Vec6>(x[1]));
        const RelativePoseError err(Ta, Tb, meas_);

        // ---- residual
        Eigen::Map<Vec6> r(residuals);
        r = S_ * err.e;

        // ---- Jacobians
        if (jacobians == nullptr)
            return true;
        if (jacobians[0] != nullptr)
        {
            RowMatrixMap<6, 6> J(jacobians[0]);
            J = ToIncrementJacobian<6>(S_ * err.Ji, Ta, x[0]);
        }
        if (jacobians[1] != nullptr)
        {
            RowMatrixMap<6, 6> J(jacobians[1]);
            J = ToIncrementJacobian<6>(S_ * err.Jj, Tb, x[1]);
        }
        return true;
    }

private:
    Pose Ta_, Tb_, meas_;
    Mat6 S_;
};

/**
 * Patch (centre c, normal m; body frame) of one frame against a shared plane (3-D).
 * Plane unknowns y = [y0, y1, y2] around (n0, centre), with u, v spanning the plane:
 *
 *   m_w = R m,  c_w = R c + p,  n = normalize(n0 + y0 u + y1 v)
 *   r0  = 10 ( n^T (c_w - centre) - y2 )     offset, ~10 cm
 *   r1  = 5 u^T (m_w - n),  r2 = 5 v^T (m_w - n)     direction, ~0.2 rad
 *
 * Parameters: x(6) frame increment, y(3) plane
 */
class WindowPlaneFactor final : public ceres::SizedCostFunction<3, 6, 3>
{
public:
    WindowPlaneFactor(const Pose& T, const Vec3& patch_center, const Vec3& patch_normal, const Vec3& n0, const Vec3& u,
                      const Vec3& v, const Vec3& plane_center)
        : T_(T), c_(patch_center), m_(patch_normal), n0_(n0), center_(plane_center)
    {
        uv_ << u, v;
    }

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Pose T = PlusDelta(T_, Eigen::Map<const Vec6>(x[0]));
        const double* y = x[1];
        const Vec3 raw = n0_ + uv_ * Eigen::Vector2d(y[0], y[1]);
        const Vec3 n = raw.normalized();
        const Vec3 Rc = T.q * c_, Rm = T.q * m_;
        const Vec3 offset = Rc + T.p - center_;

        // ---- residual
        Eigen::Map<Vec3> r(residuals);
        r(0) = kOffsetWeight * (n.dot(offset) - y[2]);
        r.tail<2>() = kNormalWeight * uv_.transpose() * (Rm - n);

        // ---- Jacobians
        if (jacobians == nullptr)
            return true;
        if (jacobians[0] != nullptr)
        {
            Eigen::Matrix<double, 3, 6> D = Eigen::Matrix<double, 3, 6>::Zero();
            D.block<1, 3>(0, 0) = -kOffsetWeight * n.transpose() * Skew(Rc);
            D.block<1, 3>(0, 3) = kOffsetWeight * n.transpose();
            D.block<2, 3>(1, 0) = -kNormalWeight * uv_.transpose() * Skew(Rm);
            RowMatrixMap<3, 6> J(jacobians[0]);
            J = ToIncrementJacobian<3>(D, T, x[0]);
        }
        if (jacobians[1] != nullptr)
        {
            const Eigen::Matrix<double, 3, 2> dn = (Mat3::Identity() - n * n.transpose()) * uv_ / raw.norm();
            RowMatrixMap<3, 3> J(jacobians[1]);
            J.setZero();
            J.block<1, 2>(0, 0) = kOffsetWeight * offset.transpose() * dn;
            J(0, 2) = -kOffsetWeight;
            J.block<2, 2>(1, 0) = -kNormalWeight * uv_.transpose() * dn;
        }
        return true;
    }

private:
    static constexpr double kOffsetWeight = 10.0;
    static constexpr double kNormalWeight = 5.0;

    Pose T_;
    Vec3 c_, m_;
    Vec3 n0_;
    Eigen::Matrix<double, 3, 2> uv_;
    Vec3 center_;
};

}  // namespace hch

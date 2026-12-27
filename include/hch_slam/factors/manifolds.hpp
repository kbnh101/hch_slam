// Parameter blocks and manifolds shared by every Ceres factor of HCH-SLAM.
//
//   block      size  layout                    manifold            tangent
//   q          4     x, y, z, w                SO3LeftManifold     dphi (world frame), q = Exp(dphi) q0
//   p          3     position                  -
//   sb         9     v, bg, ba                 -
//   g          3     gravity vector            S2Manifold          2-D, |g| is preserved
//
// Jacobian rule: the factors derive dr/d(dphi). Ceres wants dr/dq (4 columns, "ambient") and multiplies
// it by PlusJacobian (4x3) itself. Because MinusJacobian * PlusJacobian = I, every factor writes
//   dr/dq = dr/d(dphi) * SO3LeftManifold::MinusJacobianAt(q).
#pragma once

#include <ceres/manifold.h>

#include <algorithm>

#include "hch_slam/common/math.hpp"

namespace hch
{
/// Ceres stores Jacobians row-major.
template <int Rows, int Cols>
using RowMatrix = Eigen::Matrix<double, Rows, Cols, Eigen::RowMajor>;
template <int Rows, int Cols>
using RowMatrixMap = Eigen::Map<RowMatrix<Rows, Cols>>;

inline Quat ReadQuat(const double* q)
{
    return Quat(q[3], q[0], q[1], q[2]);
}

inline Vec3 ReadVec3(const double* x)
{
    return Vec3(x[0], x[1], x[2]);
}

// ------------------------------------------------------------------------------- SO(3)
class SO3LeftManifold final : public ceres::Manifold
{
public:
    int AmbientSize() const override { return 4; }
    int TangentSize() const override { return 3; }

    /// q_out = Exp(delta) q
    bool Plus(const double* x, const double* delta, double* out) const override
    {
        const Quat q = (ExpQuat(ReadVec3(delta)) * ReadQuat(x)).normalized();
        out[0] = q.x(), out[1] = q.y(), out[2] = q.z(), out[3] = q.w();
        return true;
    }
    /// delta = Log(y x^-1)
    bool Minus(const double* y, const double* x, double* out) const override
    {
        Eigen::Map<Vec3> d(out);
        d = LogQuat(ReadQuat(y) * ReadQuat(x).conjugate());
        return true;
    }
    bool PlusJacobian(const double* x, double* jacobian) const override
    {
        RowMatrixMap<4, 3> J(jacobian);
        J = PlusJacobianAt(ReadQuat(x));
        return true;
    }
    bool MinusJacobian(const double* x, double* jacobian) const override
    {
        RowMatrixMap<3, 4> J(jacobian);
        J = MinusJacobianAt(ReadQuat(x));
        return true;
    }

    /// d(Exp(d) q)/dd at d = 0:  vec = 1/2 (w I - [v]x) d,  w = -1/2 v^T d
    static Eigen::Matrix<double, 4, 3> PlusJacobianAt(const Quat& q)
    {
        Eigen::Matrix<double, 4, 3> J;
        J.topRows<3>() = 0.5 * (q.w() * Mat3::Identity() - Skew(q.vec()));
        J.row(3) = -0.5 * q.vec().transpose();
        return J;
    }
    /// Left inverse of PlusJacobianAt (its columns are orthogonal with norm 1/2).
    static Eigen::Matrix<double, 3, 4> MinusJacobianAt(const Quat& q)
    {
        return 4.0 * PlusJacobianAt(q).transpose();
    }
};

// ------------------------------------------------------------------------------- S2 (gravity)
class S2Manifold final : public ceres::Manifold
{
public:
    int AmbientSize() const override { return 3; }
    int TangentSize() const override { return 2; }

    /// g_out = Exp(B(g) delta) g
    bool Plus(const double* x, const double* delta, double* out) const override
    {
        const Vec3 g = ReadVec3(x);
        Eigen::Map<Vec3> o(out);
        o = ExpQuat(Basis(g) * Eigen::Map<const Eigen::Vector2d>(delta)) * g;
        return true;
    }
    bool Minus(const double* y, const double* x, double* out) const override
    {
        Eigen::Map<Eigen::Vector2d> d(out);
        d = Difference(ReadVec3(y), ReadVec3(x), nullptr);
        return true;
    }
    /// d(Exp(B d) g)/dd = -[g]x B
    bool PlusJacobian(const double* x, double* jacobian) const override
    {
        const Vec3 g = ReadVec3(x);
        RowMatrixMap<3, 2> J(jacobian);
        J = -Skew(g) * Basis(g);
        return true;
    }
    bool MinusJacobian(const double* x, double* jacobian) const override
    {
        const Vec3 g = ReadVec3(x);
        Eigen::Matrix<double, 2, 3> D;
        Difference(g, g, &D);
        RowMatrixMap<2, 3> J(jacobian);
        J = D;
        return true;
    }

    /// Deterministic orthonormal tangent basis [b1 b2] of the sphere at g.
    static Eigen::Matrix<double, 3, 2> Basis(const Vec3& g)
    {
        const Vec3 n = g.normalized();
        const Vec3 a = std::abs(n.x()) < 0.8 ? Vec3::UnitX() : Vec3::UnitY();
        Eigen::Matrix<double, 3, 2> B;
        B.col(0) = (a - n * n.dot(a)).normalized();
        B.col(1) = n.cross(B.col(0));
        return B;
    }

    /// Tangent coordinates of y at x: B(x)^T w, w = rotation vector taking x to y. `J` = d/dy (optional).
    static Eigen::Vector2d Difference(const Vec3& y, const Vec3& x, Eigen::Matrix<double, 2, 3>* J)
    {
        const Eigen::Matrix<double, 3, 2> B = Basis(x);
        const Vec3 xn = x.normalized(), yn = y.normalized();
        const Vec3 c = xn.cross(yn);  // sin(theta) * axis
        const double s = c.norm(), k = xn.dot(yn);
        Vec3 w = c;
        double f = 1.0;  // w = f c, f = theta / sin(theta)
        if (s > 1e-12)
        {
            f = std::atan2(s, k) / s;
            w = f * c;
        }
        else if (k <= 0.0)
        {
            w = M_PI * B.col(0);  // antipodal: any axis orthogonal to x, maximal error
        }
        if (J != nullptr)
        {
            const Mat3 dc = Skew(xn);  // dc / dyn
            Mat3 dw = f * dc;
            if (s > 1e-12)
            {
                const Eigen::RowVector3d ds = c.transpose() * dc / s;
                const Eigen::RowVector3d dtheta = k * ds - s * xn.transpose();
                dw += c * (dtheta - f * ds) / s;
            }
            *J = B.transpose() * dw * (Mat3::Identity() - yn * yn.transpose()) / y.norm();
        }
        return B.transpose() * w;
    }
};

}  // namespace hch

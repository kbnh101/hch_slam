// Ceres manifolds and cost functions of HCH-SLAM.
//
// Parameter blocks: rotation q[4] (Eigen order x,y,z,w) on SO3LeftManifold (tangent = world-frame
// rotation vector, q = Exp(d) q0), position p[3], speed-bias sb[9] = [v, bg, ba], gravity g[3] on
// S2Manifold (norm preserved), plane normal n[3] on S2Manifold and plane offset d[1].
#pragma once

#include <ceres/ceres.h>


#include "hch_slam/common/math.hpp"
#include "hch_slam/frontend/imu_preintegration.hpp"

namespace hch
{
// ------------------------------------------------------------------------------- manifolds
struct SO3LeftFunctor
{
    template <typename T>
    bool Plus(const T* x, const T* delta, T* out) const
    {
        Eigen::Map<const TQuat<T>> q(x);
        const TVec3<T> w(delta[0], delta[1], delta[2]);
        Eigen::Map<TQuat<T>> o(out);
        o = (TExpQuat<T>(w) * q).normalized();
        return true;
    }
    template <typename T>
    bool Minus(const T* y, const T* x, T* out) const
    {
        Eigen::Map<const TQuat<T>> qy(y), qx(x);
        const TVec3<T> w = TLogQuat<T>(qy * qx.conjugate());
        out[0] = w[0];
        out[1] = w[1];
        out[2] = w[2];
        return true;
    }
};
using SO3LeftManifold = ceres::AutoDiffManifold<SO3LeftFunctor, 4, 3>;

/// Deterministic orthonormal tangent basis (b1, b2) of the sphere at g.
template <typename T>
void S2Basis(const TVec3<T>& g, TVec3<T>& b1, TVec3<T>& b2)
{
    const TVec3<T> n = g.normalized();
    TVec3<T> a = TVec3<T>::Zero();
    using std::abs;
    if (abs(n.x()) < T(0.8))
        a.x() = T(1.0);
    else
        a.y() = T(1.0);
    b1 = (a - n * n.dot(a)).normalized();
    b2 = n.cross(b1);
}

template <typename T>
TVec3<T> RotateVec(const TVec3<T>& w, const TVec3<T>& x)
{
    return TExpQuat<T>(w) * x;
}

/// Tangent coordinates of y at x (rotation that takes x to y, expressed in the basis at x).
template <typename T>
void S2Minus(const TVec3<T>& y, const TVec3<T>& x, T* out)
{
    using std::atan2;
    using std::sqrt;
    TVec3<T> b1, b2;
    S2Basis<T>(x, b1, b2);
    const TVec3<T> xn = x.normalized(), yn = y.normalized();
    const TVec3<T> c = xn.cross(yn);
    const T s2 = c.squaredNorm();
    TVec3<T> w;
    if (s2 > T(1e-24))
    {
        const T s = sqrt(s2);
        w = c * (atan2(s, xn.dot(yn)) / s);
    }
    else if (xn.dot(yn) > T(0.0))
    {
        w = c;
    }
    else
    {
        w = b1 * T(M_PI);  // antipodal: any axis orthogonal to x, maximal error
    }
    out[0] = b1.dot(w);
    out[1] = b2.dot(w);
}

struct S2Functor
{
    template <typename T>
    bool Plus(const T* x, const T* delta, T* out) const
    {
        const TVec3<T> g(x[0], x[1], x[2]);
        TVec3<T> b1, b2;
        S2Basis<T>(g, b1, b2);
        const TVec3<T> w = b1 * delta[0] + b2 * delta[1];
        const TVec3<T> r = RotateVec<T>(w, g);
        out[0] = r[0];
        out[1] = r[1];
        out[2] = r[2];
        return true;
    }
    template <typename T>
    bool Minus(const T* y, const T* x, T* out) const
    {
        S2Minus<T>(TVec3<T>(y[0], y[1], y[2]), TVec3<T>(x[0], x[1], x[2]), out);
        return true;
    }
};
using S2Manifold = ceres::AutoDiffManifold<S2Functor, 3, 2>;

// ------------------------------------------------------------------------------- frontend factors
/// Prior on (q, p, v, bg, ba) from marginalization: r = S [Log(q q0^-1); p - p0; v - v0; bg - bg0; ba - ba0].
struct StatePriorFactor
{
    using Mat15 = Eigen::Matrix<double, 15, 15>;
    StatePriorFactor(const Quat& q0, const Vec3& p0, const Eigen::Matrix<double, 9, 1>& sb0, const Mat15& sqrt_info)
        : q0_(q0), p0_(p0), sb0_(sb0), S_(sqrt_info)
    {
    }
    template <typename T>
    bool operator()(const T* q, const T* p, const T* sb, T* res) const
    {
        Eigen::Map<const TQuat<T>> qq(q);
        Eigen::Matrix<T, 15, 1> e;
        e.template head<3>() = TLogQuat<T>(qq * q0_.conjugate().cast<T>());
        for (int k = 0; k < 3; ++k)
            e(3 + k) = p[k] - T(p0_(k));
        for (int k = 0; k < 9; ++k)
            e(6 + k) = sb[k] - T(sb0_(k));
        Eigen::Map<Eigen::Matrix<T, 15, 1>> r(res);
        r = S_.cast<T>() * e;
        return true;
    }
    static ceres::CostFunction* Create(const Quat& q0, const Vec3& p0, const Eigen::Matrix<double, 9, 1>& sb0,
                                       const Mat15& S)
    {
        return new ceres::AutoDiffCostFunction<StatePriorFactor, 15, 4, 3, 9>(new StatePriorFactor(q0, p0, sb0, S));
    }
    Quat q0_;
    Vec3 p0_;
    Eigen::Matrix<double, 9, 1> sb0_;
    Mat15 S_;
};

/// Joint marginalization prior on (q, p, v, bg, ba, g):
///   r = S [Log(q q0^-1); p - p0; v - v0; bg - bg0; ba - ba0; Minus_S2(g, g0)]   (17-D)
struct StateGravityPriorFactor
{
    using Mat17 = Eigen::Matrix<double, 17, 17>;
    StateGravityPriorFactor(const Quat& q0, const Vec3& p0, const Eigen::Matrix<double, 9, 1>& sb0, const Vec3& g0,
                            const Mat17& S)
        : q0_(q0), p0_(p0), sb0_(sb0), g0_(g0), S_(S)
    {
    }
    template <typename T>
    bool operator()(const T* q, const T* p, const T* sb, const T* g, T* res) const
    {
        Eigen::Map<const TQuat<T>> qq(q);
        Eigen::Matrix<T, 17, 1> e;
        e.template head<3>() = TLogQuat<T>(qq * q0_.conjugate().cast<T>());
        for (int k = 0; k < 3; ++k)
            e(3 + k) = p[k] - T(p0_(k));
        for (int k = 0; k < 9; ++k)
            e(6 + k) = sb[k] - T(sb0_(k));
        T d[2];
        S2Minus<T>(TVec3<T>(g[0], g[1], g[2]), g0_.cast<T>(), d);
        e(15) = d[0];
        e(16) = d[1];
        Eigen::Map<Eigen::Matrix<T, 17, 1>> r(res);
        r = S_.cast<T>() * e;
        return true;
    }
    static ceres::CostFunction* Create(const Quat& q0, const Vec3& p0, const Eigen::Matrix<double, 9, 1>& sb0,
                                       const Vec3& g0, const Mat17& S)
    {
        return new ceres::AutoDiffCostFunction<StateGravityPriorFactor, 17, 4, 3, 9, 3>(
            new StateGravityPriorFactor(q0, p0, sb0, g0, S));
    }
    Quat q0_;
    Vec3 p0_;
    Eigen::Matrix<double, 9, 1> sb0_;
    Vec3 g0_;
    Mat17 S_;
};

/**
 * Gravity factor: the accelerometer as a gravity sensor over a low-dynamics interval. With the
 * mean specific force f (body), f = R^T (a - g) + ba and a ~= 0, so
 *   r = (R^T g + f - ba) / sigma        (3-D, parameters q, sb, g)
 * Only added when the interval's estimated acceleration and rotation rate are small.
 */
struct GravityFactor
{
    GravityFactor(const Vec3& f_mean, double sigma) : f_(f_mean), w_(1.0 / sigma) {}
    template <typename T>
    bool operator()(const T* q, const T* sb, const T* g, T* res) const
    {
        Eigen::Map<const TQuat<T>> qq(q);
        const TVec3<T> gv(g[0], g[1], g[2]);
        const TVec3<T> ba(sb[6], sb[7], sb[8]);
        const TVec3<T> e = qq.conjugate() * gv + f_.cast<T>() - ba;
        for (int k = 0; k < 3; ++k)
            res[k] = T(w_) * e[k];
        return true;
    }
    static ceres::CostFunction* Create(const Vec3& f_mean, double sigma)
    {
        return new ceres::AutoDiffCostFunction<GravityFactor, 3, 4, 9, 3>(new GravityFactor(f_mean, sigma));
    }
    Vec3 f_;
    double w_;
};

/// Preintegrated IMU factor between states i and j (15-D: [r_R, r_v, r_p, r_bg, r_ba]).
struct ImuFactor
{
    using Mat15 = Eigen::Matrix<double, 15, 15>;
    ImuFactor(const ImuPreintegration& pre, const Mat15& sqrt_info) : pre_(pre), S_(sqrt_info) {}

    template <typename T>
    bool operator()(const T* qi_, const T* pi_, const T* sbi, const T* qj_, const T* pj_, const T* sbj, const T* g_,
                    T* res) const
    {
        Eigen::Map<const TQuat<T>> qi(qi_), qj(qj_);
        const TVec3<T> pi(pi_[0], pi_[1], pi_[2]), pj(pj_[0], pj_[1], pj_[2]);
        const TVec3<T> vi(sbi[0], sbi[1], sbi[2]), vj(sbj[0], sbj[1], sbj[2]);
        const TVec3<T> bgi(sbi[3], sbi[4], sbi[5]), bai(sbi[6], sbi[7], sbi[8]);
        const TVec3<T> bgj(sbj[3], sbj[4], sbj[5]), baj(sbj[6], sbj[7], sbj[8]);
        const TVec3<T> g(g_[0], g_[1], g_[2]);
        const T dt = T(pre_.sum_dt);

        const TVec3<T> dbg = bgi - pre_.bg_lin.cast<T>();
        const TVec3<T> dba = bai - pre_.ba_lin.cast<T>();
        const TQuat<T> dR = pre_.dR.cast<T>() * TExpQuat<T>(pre_.J_R_bg.cast<T>() * dbg);
        const TVec3<T> dv = pre_.dv.cast<T>() + pre_.J_v_bg.cast<T>() * dbg + pre_.J_v_ba.cast<T>() * dba;
        const TVec3<T> dp = pre_.dp.cast<T>() + pre_.J_p_bg.cast<T>() * dbg + pre_.J_p_ba.cast<T>() * dba;

        const TQuat<T> qi_inv = qi.conjugate();
        Eigen::Matrix<T, 15, 1> e;
        e.template segment<3>(0) = TLogQuat<T>(dR.conjugate() * (qi_inv * qj));
        e.template segment<3>(3) = qi_inv * (vj - vi - g * dt) - dv;
        e.template segment<3>(6) = qi_inv * (pj - pi - vi * dt - T(0.5) * g * dt * dt) - dp;
        e.template segment<3>(9) = bgj - bgi;
        e.template segment<3>(12) = baj - bai;
        Eigen::Map<Eigen::Matrix<T, 15, 1>> r(res);
        r = S_.cast<T>() * e;
        return true;
    }
    static ceres::CostFunction* Create(const ImuPreintegration& pre, const Mat15& S)
    {
        return new ceres::AutoDiffCostFunction<ImuFactor, 15, 4, 3, 9, 4, 3, 9, 3>(new ImuFactor(pre, S));
    }
    ImuPreintegration pre_;
    Mat15 S_;
};

/**
 * Aggregated LiDAR factor: the whole scan's Gauss-Newton model c + g^T d + 1/2 d^T H d around the
 * linearization pose (q0, p0), with H = L L^T, compressed into ONE 6-D residual
 *   r(d) = L^T d + L^{-1} g,   1/2 |r|^2 = 1/2 d^T H d + g^T d + const,
 * where d = [Log(q q0^-1); p - p0]. It is rebuilt (re-associated) every outer iteration.
 */
struct LidarAggregateFactor
{
    LidarAggregateFactor(const Quat& q0, const Vec3& p0, const Mat6& Lt, const Vec6& b) : q0_(q0), p0_(p0), Lt_(Lt), b_(b) {}
    template <typename T>
    bool operator()(const T* q, const T* p, T* res) const
    {
        Eigen::Map<const TQuat<T>> qq(q);
        Eigen::Matrix<T, 6, 1> d;
        d.template head<3>() = TLogQuat<T>(qq * q0_.conjugate().cast<T>());
        for (int k = 0; k < 3; ++k)
            d(3 + k) = p[k] - T(p0_(k));
        Eigen::Map<Eigen::Matrix<T, 6, 1>> r(res);
        r = Lt_.cast<T>() * d + b_.cast<T>();
        return true;
    }
    /// H = U L U^T; modes with eigenvalue below rel_eps * max are dropped (zero rows), so no
    /// fictitious information is created:  r = sqrt(L) U^T d + L^{-1/2} U^T g.
    static ceres::CostFunction* Create(const Pose& lin, const Mat6& H, const Vec6& g, double rel_eps = 1e-9)
    {
        const Mat6 Hs = 0.5 * (H + H.transpose());
        Eigen::SelfAdjointEigenSolver<Mat6> es(Hs);
        const Vec6 lam = es.eigenvalues();
        if (!lam.allFinite() || lam.maxCoeff() <= 0.0)
            return nullptr;
        Mat6 Lt = Mat6::Zero();
        Vec6 b = Vec6::Zero();
        const Mat6 U = es.eigenvectors();
        for (int k = 0; k < 6; ++k)
        {
            if (lam(k) <= rel_eps * lam.maxCoeff())
                continue;
            const double s = std::sqrt(lam(k));
            Lt.row(k) = s * U.col(k).transpose();
            b(k) = U.col(k).dot(g) / s;
        }
        return new ceres::AutoDiffCostFunction<LidarAggregateFactor, 6, 4, 3>(
            new LidarAggregateFactor(lin.q, lin.p, Lt, b));
    }
    Quat q0_;
    Vec3 p0_;
    Mat6 Lt_;
    Vec6 b_;
};

// ------------------------------------------------------------------------------- backend factors
/// Relative pose edge: r = S [Log(q_m^-1 q_i^-1 q_j); R_i^T (p_j - p_i) - t_m].
struct RelativePoseFactor
{
    RelativePoseFactor(const Pose& meas, const Mat6& sqrt_info) : m_(meas), S_(sqrt_info) {}
    template <typename T>
    bool operator()(const T* qi_, const T* pi_, const T* qj_, const T* pj_, T* res) const
    {
        Eigen::Map<const TQuat<T>> qi(qi_), qj(qj_);
        const TVec3<T> pi(pi_[0], pi_[1], pi_[2]), pj(pj_[0], pj_[1], pj_[2]);
        const TQuat<T> qi_inv = qi.conjugate();
        Eigen::Matrix<T, 6, 1> e;
        e.template head<3>() = TLogQuat<T>(m_.q.conjugate().cast<T>() * (qi_inv * qj));
        e.template tail<3>() = qi_inv * (pj - pi) - m_.p.cast<T>();
        Eigen::Map<Eigen::Matrix<T, 6, 1>> r(res);
        r = S_.cast<T>() * e;
        return true;
    }
    static ceres::CostFunction* Create(const Pose& meas, const Mat6& S)
    {
        return new ceres::AutoDiffCostFunction<RelativePoseFactor, 6, 4, 3, 4, 3>(new RelativePoseFactor(meas, S));
    }
    Pose m_;
    Mat6 S_;
};

}  // namespace hch

// Hand-derived residual Jacobians vs. central differences on the manifold.
// (ceres::GradientChecker is not used: it passes Eigen matrices between libceres and this -march=native
// code, whose Eigen alignments differ, and crashes when they are freed.)
#include <ceres/cost_function.h>
#include <gtest/gtest.h>

#include <random>

#include "hch_slam/factors/gravity_factor.hpp"
#include "hch_slam/factors/imu_factor.hpp"
#include "hch_slam/factors/lidar_factor.hpp"
#include "hch_slam/factors/point_residuals.hpp"
#include "hch_slam/factors/prior_factor.hpp"
#include "hch_slam/factors/relative_pose_factor.hpp"
#include "hch_slam/factors/window_ba_factors.hpp"

using namespace hch;

namespace
{
constexpr double kTolerance = 1e-6;  // relative to the largest entry of the block
constexpr int kTrials = 50;

const SO3LeftManifold kSO3;
const S2Manifold kS2;

using Block = std::vector<double>;

/// Random states; every call returns new values.
struct Random
{
    std::mt19937 rng{7};
    double U(double a) { return std::uniform_real_distribution<double>(-a, a)(rng); }
    Vec3 V(double a) { return Vec3(U(a), U(a), U(a)); }
    Quat Q(double angle = 1.7) { return ExpQuat(V(angle)); }
    Pose P(double range = 20.0) { return Pose(Q(), V(range)); }
    Vec3 G() { return Vec3(U(2.0), U(2.0), -9.7).normalized() * 9.80665; }
    template <int N>
    Eigen::Matrix<double, N, N> S()
    {
        Eigen::Matrix<double, N, N> m;
        for (int i = 0; i < N * N; ++i)
            m.data()[i] = U(1.0);
        return m + 2.0 * Eigen::Matrix<double, N, N>::Identity();
    }
};

Block ToBlock(const Quat& q)
{
    return {q.x(), q.y(), q.z(), q.w()};
}
template <typename Derived>
Block ToBlock(const Eigen::MatrixBase<Derived>& v)
{
    Block b(v.size());
    for (int i = 0; i < v.size(); ++i)
        b[i] = v(i);
    return b;
}
Block SpeedBias(Random& r)
{
    Eigen::Matrix<double, 9, 1> sb;
    sb << r.V(10.0), r.V(0.02), r.V(0.3);
    return ToBlock(sb);
}

/// Compares J_ambient * PlusJacobian (what Ceres uses) with d r(Plus(x, d)) / dd. nullptr = Euclidean block.
void CheckJacobians(const ceres::CostFunction& f, const std::vector<const ceres::Manifold*>& manifolds,
                    const std::vector<Block>& x)
{
    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const int R = f.num_residuals(), N = static_cast<int>(x.size());
    ASSERT_EQ(static_cast<int>(f.parameter_block_sizes().size()), N);
    std::vector<const double*> ptr;
    std::vector<RowMat> J;
    std::vector<double*> jac;
    for (int b = 0; b < N; ++b)
    {
        ASSERT_EQ(f.parameter_block_sizes()[b], static_cast<int>(x[b].size()));
        ptr.push_back(x[b].data());
        J.emplace_back(R, x[b].size());
    }
    for (RowMat& m : J)
        jac.push_back(m.data());
    Eigen::VectorXd r(R), r_only(R);
    ASSERT_TRUE(f.Evaluate(ptr.data(), r.data(), jac.data()));
    ASSERT_TRUE(f.Evaluate(ptr.data(), r_only.data(), nullptr));
    EXPECT_EQ((r - r_only).norm(), 0.0);

    for (int b = 0; b < N; ++b)
    {
        const ceres::Manifold* m = manifolds[b];
        const int A = static_cast<int>(x[b].size()), T = m != nullptr ? m->TangentSize() : A;
        RowMat analytic = J[b];
        if (m != nullptr)
        {
            RowMat P(A, T);
            m->PlusJacobian(x[b].data(), P.data());
            analytic = J[b] * P;
        }
        auto residual = [&](int c, double h) {
            Block moved = x[b];
            Eigen::VectorXd d = Eigen::VectorXd::Zero(T);
            d(c) = h;
            if (m != nullptr)
                m->Plus(x[b].data(), d.data(), moved.data());
            else
                moved[c] += h;
            std::vector<const double*> q = ptr;
            q[b] = moved.data();
            Eigen::VectorXd out(R);
            f.Evaluate(q.data(), out.data(), nullptr);
            return out;
        };
        RowMat numeric(R, T);
        const double h = 1e-3;  // 4th-order central difference
        for (int c = 0; c < T; ++c)
            numeric.col(c) = (8.0 * (residual(c, h) - residual(c, -h)) - (residual(c, 2 * h) - residual(c, -2 * h))) / (12.0 * h);
        const double scale = std::max(1.0, numeric.cwiseAbs().maxCoeff());
        EXPECT_LT((analytic - numeric).cwiseAbs().maxCoeff() / scale, kTolerance)
            << "parameter block " << b << "\nanalytic\n" << analytic << "\nnumeric\n" << numeric;

        // a constant block has a null Jacobian pointer
        std::vector<double*> without = jac;
        without[b] = nullptr;
        EXPECT_TRUE(f.Evaluate(ptr.data(), r_only.data(), without.data()));
    }
}
}  // namespace

TEST(FactorJacobian, Manifolds)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        const std::vector<std::pair<const ceres::Manifold*, Block>> cases = {{&kSO3, ToBlock(r.Q())}, {&kS2, ToBlock(r.G())}};
        for (const auto& [m, x] : cases)
        {
            const int A = m->AmbientSize(), T = m->TangentSize();
            Eigen::Matrix<double, -1, -1, Eigen::RowMajor> P(A, T), M(T, A);
            Eigen::MatrixXd N(A, T);
            m->PlusJacobian(x.data(), P.data());
            m->MinusJacobian(x.data(), M.data());
            const double h = 1e-6;
            for (int c = 0; c < T; ++c)
            {
                Eigen::VectorXd d = Eigen::VectorXd::Zero(T), a(A), b(A);
                d(c) = h;
                m->Plus(x.data(), d.data(), a.data());
                d(c) = -h;
                m->Plus(x.data(), d.data(), b.data());
                N.col(c) = (a - b) / (2.0 * h);
            }
            EXPECT_LT((P - N).norm(), 1e-7);
            EXPECT_LT((M * P - Eigen::MatrixXd::Identity(T, T)).norm(), 1e-12);
        }
    }
}

TEST(FactorJacobian, Prior)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        PriorFactor::Vec9 sb0 = Eigen::Map<const PriorFactor::Vec9>(SpeedBias(r).data());
        const Quat q0 = r.Q();
        const Vec3 g0 = r.G();
        const PriorFactor f(q0, r.V(10.0), sb0, g0, r.S<17>());
        CheckJacobians(f, {&kSO3, nullptr, nullptr, &kS2}, {ToBlock(r.Q(0.5) * q0), ToBlock(r.V(10.0)), SpeedBias(r), ToBlock(r.G())});
        // at the linearization point (what the solver sees first)
        CheckJacobians(f, {&kSO3, nullptr, nullptr, &kS2}, {ToBlock(q0), ToBlock(r.V(10.0)), SpeedBias(r), ToBlock(g0)});
    }
}

TEST(FactorJacobian, Imu)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        ImuPreintegration pre(r.V(0.01), r.V(0.1), ImuParams());
        for (int n = 0; n < 10; ++n)
            pre.Integrate({n * 0.01, 0.01, Vec3(0.0, 0.0, 9.8) + r.V(2.0), r.V(1.0)});
        const ImuFactor f(pre, r.S<15>());
        const Quat qi = r.Q();
        CheckJacobians(f, {&kSO3, nullptr, nullptr, &kSO3, nullptr, nullptr, &kS2},
                       {ToBlock(qi), ToBlock(r.V(10.0)), SpeedBias(r), ToBlock(qi * r.Q(0.2)), ToBlock(r.V(10.0)),
                        SpeedBias(r), ToBlock(r.G())});
    }
}

TEST(FactorJacobian, Gravity)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
        CheckJacobians(GravityFactor(Vec3(0.0, 0.0, 9.8) + r.V(0.5), 0.3), {&kSO3, nullptr, &kS2},
                       {ToBlock(r.Q()), SpeedBias(r), ToBlock(r.G())});
}

TEST(FactorJacobian, Lidar)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        const Mat6 A = r.S<6>();
        Vec6 g;
        g << r.V(1.0), r.V(1.0);
        const Pose lin = r.P();
        const std::unique_ptr<LidarFactor> f(LidarFactor::Create(lin, A * A.transpose(), g));
        ASSERT_TRUE(f);
        CheckJacobians(*f, {&kSO3, nullptr}, {ToBlock(r.Q(0.3) * lin.q), ToBlock(Vec3(lin.p + r.V(0.5)))});
        CheckJacobians(*f, {&kSO3, nullptr}, {ToBlock(lin.q), ToBlock(lin.p)});
    }
}

TEST(FactorJacobian, RelativePose)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        const Pose Ti = r.P(), Tj = r.P();
        const Pose meas = Ti.Inverse() * Tj * Pose(r.Q(0.3), r.V(0.5));
        CheckJacobians(RelativePoseFactor(meas, r.S<6>()), {&kSO3, nullptr, &kSO3, nullptr},
                       {ToBlock(Ti.q), ToBlock(Ti.p), ToBlock(Tj.q), ToBlock(Tj.p)});
    }
}

TEST(FactorJacobian, WindowBa)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        const double size = k % 2 == 0 ? 0.3 : 1e-7;  // the solver starts at a zero increment
        auto increment = [&] {
            Vec6 x;
            x << r.V(size), r.V(size);
            return ToBlock(x);
        };
        const Pose Ta = r.P(), Tb = r.P();
        const Pose meas = Ta.Inverse() * Tb * Pose(r.Q(0.1), r.V(0.2));
        CheckJacobians(WindowOdometryFactor(Ta, Tb, meas, r.S<6>()), {nullptr, nullptr}, {increment(), increment()});

        const Vec3 c = r.V(20.0), m = r.V(1.0).normalized();
        const Vec3 n = (Ta.q * m + r.V(0.05)).normalized();
        const Vec3 u = n.unitOrthogonal(), v = n.cross(u);
        CheckJacobians(WindowPlaneFactor(Ta, c, m, n, u, v, Ta * c + r.V(0.1)), {nullptr, nullptr},
                       {increment(), ToBlock(r.V(size))});
    }
}

TEST(FactorJacobian, LidarPoints)
{
    Random r;
    for (int k = 0; k < kTrials; ++k)
    {
        const Pose T = r.P();
        const Vec3 x = r.V(40.0);
        VoxelDistribution v;
        v.mean = T * x + r.V(0.3);
        v.normal = r.V(1.0).normalized();
        v.whitening = r.S<3>();
        const auto G = PointJacobian(T.q * x);
        const PointToPlaneResidual pl(T * x, G, v, 20.0);
        const PointToDistributionResidual pd(T * x, G, v);
        const double h = 1e-6;
        for (int c = 0; c < 6; ++c)
        {
            auto at = [&](double s) {
                Vec6 d = Vec6::Zero();
                d(c) = s;
                return Vec3(ExpQuat(d.head<3>()) * (T.q * x) + T.p + d.tail<3>());
            };
            const Vec3 yp = at(h), ym = at(-h);
            EXPECT_NEAR(pl.J(c), (PointToPlaneResidual(yp, G, v, 20.0).e - PointToPlaneResidual(ym, G, v, 20.0).e) / (2 * h), 1e-4);
            EXPECT_LT((pd.J.col(c) - (PointToDistributionResidual(yp, G, v).e - PointToDistributionResidual(ym, G, v).e) / (2 * h)).norm(), 1e-4);
        }
    }
}

#include <gtest/gtest.h>

#include <random>

#include "hch_slam/backend/btc.hpp"
#include "hch_slam/backend/btc_loop_detector.hpp"
#include "hch_slam/factors/imu_factor.hpp"
#include "hch_slam/factors/lidar_factor.hpp"
#include "hch_slam/frontend/imu_preintegration.hpp"
#include "hch_slam/frontend/plane_distribution_residual.hpp"
#include "hch_slam/frontend/voxel_map.hpp"

using namespace hch;

namespace
{
/// Synthetic "street": ground, two walls, poles and boxes.
std::vector<Vec3> MakeScene(std::mt19937& rng, double noise = 0.01, double step = 0.25)
{
    std::normal_distribution<double> n(0.0, noise);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<Vec3> pts;
    for (double x = -40; x < 40; x += step)
        for (double y = -12; y < 12; y += step)
            pts.emplace_back(x, y, -1.8 + 0.01 * x + n(rng));
    for (double x = -40; x < 40; x += step)
        for (double z = -1.8; z < 6; z += step)
        {
            pts.emplace_back(x, 10.0 + 0.05 * std::sin(x) + n(rng), z);
            if (std::fmod(x + 40, 17) > 4)  // gaps in the second wall
                pts.emplace_back(x, -9.0 + n(rng), z);
        }
    std::uniform_real_distribution<double> px(-35, 35), py(-7, 7);
    for (int k = 0; k < 25; ++k)
    {
        const Vec3 c(px(rng), py(rng), -1.8);
        const double h = 1.0 + 6.0 * u(rng), r = 0.15 + 0.6 * u(rng);
        for (double z = 0; z < h; z += 0.1)
            for (double a = 0; a < 2 * M_PI; a += 0.3)
                pts.push_back(c + Vec3(r * std::cos(a), r * std::sin(a), z) + Vec3(n(rng), n(rng), n(rng)));
    }
    return pts;
}
}  // namespace

TEST(Manifold, SO3PlusMinus)
{
    SO3LeftManifold f;
    const Quat q = ExpQuat(Vec3(0.3, -0.2, 1.0));
    const Vec3 d(0.05, 0.02, -0.03);
    double x[4] = {q.x(), q.y(), q.z(), q.w()}, y[4], back[3];
    f.Plus(x, d.data(), y);
    f.Minus(y, x, back);
    EXPECT_LT((Vec3(back[0], back[1], back[2]) - d).norm(), 1e-12);
    const Quat qy(y[3], y[0], y[1], y[2]);
    EXPECT_LT((qy.toRotationMatrix() - ExpSO3(d) * q.toRotationMatrix()).norm(), 1e-12);
}

TEST(Manifold, S2PlusMinus)
{
    S2Manifold f;
    const Vec3 g = Vec3(0.1, -0.2, -9.7).normalized() * 9.80665;
    const double d[2] = {0.03, -0.01};
    double y[3], back[2];
    f.Plus(g.data(), d, y);
    EXPECT_NEAR(Vec3(y[0], y[1], y[2]).norm(), 9.80665, 1e-10);
    f.Minus(y, g.data(), back);
    EXPECT_NEAR(back[0], d[0], 1e-12);
    EXPECT_NEAR(back[1], d[1], 1e-12);
}

TEST(Imu, PreintegrationMatchesStrapdownAndFactorIsZero)
{
    ImuParams ip;
    const Vec3 g(0, 0, -9.80665);
    // Ground-truth motion: constant body rate and constant body specific force.
    NavState s0;
    s0.q = ExpQuat(Vec3(0.02, -0.01, 0.4));
    s0.v = Vec3(5.0, 0.3, 0.0);
    s0.bg = Vec3(0.001, -0.002, 0.0005);
    s0.ba = Vec3(0.02, -0.01, 0.03);
    std::vector<ImuInterval> in;
    for (int k = 0; k < 10; ++k)
        in.push_back({k * 0.01, 0.01, Vec3(0.3, 0.1, 9.7) + s0.ba, Vec3(0.01, 0.02, 0.3) + s0.bg});
    const auto seq = Propagate(s0, g, in);
    ImuPreintegration pre(s0.bg, s0.ba, ip);
    pre.IntegrateAll(in);
    const NavState s1 = pre.Predict(s0, g);
    EXPECT_LT((s1.p - seq.back().p).norm(), 1e-9);
    EXPECT_LT((s1.v - seq.back().v).norm(), 1e-9);
    EXPECT_LT(LogQuat(s1.q.conjugate() * seq.back().q).norm(), 1e-9);

    // Factor residual at the truth is zero; bias Jacobian gives first-order consistency.
    ImuFactor fac(pre, Eigen::Matrix<double, 15, 15>::Identity());
    double qi[4] = {s0.q.x(), s0.q.y(), s0.q.z(), s0.q.w()}, pi[3] = {s0.p.x(), s0.p.y(), s0.p.z()};
    double sbi[9] = {s0.v.x(), s0.v.y(), s0.v.z(), s0.bg.x(), s0.bg.y(), s0.bg.z(), s0.ba.x(), s0.ba.y(), s0.ba.z()};
    double qj[4] = {s1.q.x(), s1.q.y(), s1.q.z(), s1.q.w()}, pj[3] = {s1.p.x(), s1.p.y(), s1.p.z()};
    double sbj[9] = {s1.v.x(), s1.v.y(), s1.v.z(), s0.bg.x(), s0.bg.y(), s0.bg.z(), s0.ba.x(), s0.ba.y(), s0.ba.z()};
    double gg[3] = {g.x(), g.y(), g.z()}, r[15];
    const double* blocks[7] = {qi, pi, sbi, qj, pj, sbj, gg};
    fac.Evaluate(blocks, r, nullptr);
    EXPECT_LT((Eigen::Map<Eigen::Matrix<double, 15, 1>>(r).norm()), 1e-9);

    // Change the bias: corrected deltas must match a full re-integration to first order.
    const Vec3 dbg(2e-3, -1e-3, 1e-3), dba(0.05, 0.02, -0.03);
    ImuPreintegration re(s0.bg + dbg, s0.ba + dba, ip);
    re.IntegrateAll(in);
    EXPECT_LT(LogQuat(pre.CorrectedDR(s0.bg + dbg).conjugate() * re.dR).norm(), 1e-6);
    EXPECT_LT((pre.CorrectedDV(s0.bg + dbg, s0.ba + dba) - re.dv).norm(), 1e-5);
    EXPECT_LT((pre.CorrectedDP(s0.bg + dbg, s0.ba + dba) - re.dp).norm(), 1e-6);
    EXPECT_TRUE(pre.cov.allFinite());
    EXPECT_GT(pre.cov.diagonal().minCoeff(), 0.0);
}

TEST(Lidar, FactorReproducesQuadraticModel)
{
    std::mt19937 rng(1);
    Mat6 A = Mat6::Random();
    const Mat6 H = A * A.transpose() + Mat6::Identity();
    const Vec6 gvec = Vec6::Random();
    const Pose lin(ExpQuat(Vec3(0.1, 0.2, -0.3)), Vec3(1, 2, 3));
    std::unique_ptr<ceres::CostFunction> cf(LidarFactor::Create(lin, H, gvec, 0.0));
    ASSERT_TRUE(cf);
    auto cost = [&](const Vec6& d) {
        const Quat q = ExpQuat(d.head<3>()) * lin.q;
        const Vec3 p = lin.p + d.tail<3>();
        double qq[4] = {q.x(), q.y(), q.z(), q.w()}, pp[3] = {p.x(), p.y(), p.z()}, r[6];
        const double* params[2] = {qq, pp};
        cf->Evaluate(params, r, nullptr);
        return 0.5 * Eigen::Map<Vec6>(r).squaredNorm();
    };
    const double c0 = cost(Vec6::Zero());
    for (int k = 0; k < 5; ++k)
    {
        const Vec6 d = 0.01 * Vec6::Random();
        EXPECT_NEAR(cost(d) - c0, gvec.dot(d) + 0.5 * d.dot(H * d), 1e-6);
    }
}

TEST(Lidar, ScanToMapRegistrationConverges)
{
    std::mt19937 rng(2);
    const auto scene = MakeScene(rng);
    MapParams mp;
    MatchParams mt;
    mt.threads = 2;
    VoxelDistributionMap map(mp, mt);
    map.Update(scene, Vec3::Zero());
    const Pose truth(ExpQuat(Vec3(0.01, -0.02, 0.05)), Vec3(0.4, -0.3, 0.1));
    // source points in body frame: truth^-1 * scene (subsampled)
    std::vector<Vec3> body;
    for (std::size_t i = 0; i < scene.size(); i += 7)
        body.push_back(truth.Inverse() * scene[i]);
    PlaneDistributionResidualBuilder rb(mt);
    Pose T;  // identity guess
    int npl = 0, npd = 0;
    for (int it = 0; it < 20; ++it)
    {
        const auto lin = rb.Build(body, T, map, false);
        npl = lin.n_pl, npd = lin.n_pd;
        const Vec6 dx = -lin.H.ldlt().solve(lin.g);
        T.q = (ExpQuat(dx.head<3>()) * T.q).normalized();
        T.p += dx.tail<3>();
    }
    EXPECT_GT(npl, 0);
    EXPECT_GT(npd, 0);
    EXPECT_LT((T.p - truth.p).norm(), 0.02);
    EXPECT_LT(LogQuat(T.q.conjugate() * truth.q).norm(), 0.002);
}

/// Street scene plus two cross facades (x-facing planes) so that every translation axis is observable.
std::vector<Vec3> MakeClosedScene(std::mt19937& rng, double noise, double step)
{
    auto pts = MakeScene(rng, noise, step);
    std::normal_distribution<double> n(0.0, noise);
    for (double y = -8.5; y < 9.5; y += step)
        for (double z = -1.8; z < 5.0; z += step)
        {
            pts.emplace_back(27.0 + n(rng), y, z);
            if (y < 2.0)
                pts.emplace_back(-31.0 + n(rng), y, z);
        }
    return pts;
}

std::vector<Vec3f> ToBody(const std::vector<Vec3>& world, const Pose& T, double range)
{
    std::vector<Vec3f> out;
    const Pose Ti = T.Inverse();
    for (const auto& p : world)
        if ((p - T.p).norm() < range)
            out.push_back((Ti * p).cast<float>());
    return out;
}

TEST(Btc, LoopRecognitionRecoversRelativePose)
{
    std::mt19937 rng(4);
    const auto scene = MakeClosedScene(rng, 0.02, 0.2);
    BtcParams bp;
    LoopParams lp;
    lp.min_index_gap = 0;
    const Pose T_cand;                                                            // reference keyframe
    const Pose T_query(ExpQuat(Vec3(0.01, 0.0, 2.5)), Vec3(3.0, -2.0, 0.1));    // revisit, turned around
    BtcLoopDetector::Entry ref, query;
    ref.id = 0;
    ref.T = T_cand;
    ref.desc = DescribeBtc(ToBody(scene, T_cand, 60.0), bp);
    query.id = 1;
    query.T = Pose(ExpQuat(Vec3(0.0, 0.0, 0.08)) * T_query.q, T_query.p + Vec3(1.5, -1.0, 0.0));  // drifted odometry
    query.desc = DescribeBtc(ToBody(scene, T_query, 60.0), bp);
    ASSERT_GT(ref.desc.patches.size(), 50u);
    ASSERT_GT(ref.desc.triangles.size(), 20u);
    ASSERT_GE(MatchTriangles(query.desc, ref.desc, lp.side_tolerance, lp.bit_similarity).size(),
              static_cast<std::size_t>(lp.min_votes));
    LoopRecord rec;
    ASSERT_TRUE(BtcLoopDetector::Recognize(lp, {ref}, query, rec)) << rec.reason;
    const Pose truth = T_cand.Inverse() * T_query;
    EXPECT_LT((rec.T.p - truth.p).norm(), 0.1);
    EXPECT_LT(LogQuat(rec.T.q.conjugate() * truth.q).norm(), 0.01);

    // A place that was never visited must not match.
    BtcLoopDetector::Entry other;
    other.id = 2;
    other.T = Pose(Quat::Identity(), Vec3(200.0, 0.0, 0.0));
    other.desc = query.desc;
    EXPECT_FALSE(BtcLoopDetector::Recognize(lp, {other}, query, rec));  // outside the odometry search radius
}

#include "hch_slam/core/factory.hpp"
#include "hch_slam/core/slam_system.hpp"

TEST(Backend, PlaneBaKeepsExactPoses)
{
    std::mt19937 rng(5);
    std::normal_distribution<double> n(0.0, 0.01);
    const auto scene = MakeClosedScene(rng, 0.0, 0.1);
    SystemParams sp;
    sp.correct_frontend = false;
    const auto backend = CreateBackend(sp);  // pose_graph + btc_plane_ba
    IBackend& be = *backend;
    be.Start();
    std::vector<Pose> truth;
    Pose prev;
    for (int k = 0; k < 20; ++k)
    {
        const Pose T(ExpQuat(Vec3(0.0, 0.0, 0.02 * k)), Vec3(-15.0 + 1.5 * k, 0.3 * std::sin(0.3 * k), 0.0));
        truth.push_back(T);
        auto cloud = std::make_shared<std::vector<Vec3f>>();
        const Pose Ti = T.Inverse();
        for (std::size_t i = 0; i < scene.size(); ++i)
            if ((scene[i] - T.p).norm() < 30.0 && (i + k) % 4 == 0)  // different samples per keyframe
                cloud->push_back((Ti * scene[i] + Vec3(n(rng), n(rng), n(rng))).cast<float>());
        Keyframe kf;
        kf.id = k;
        kf.frame = k;
        kf.stamp = k;
        kf.T_odom = T;
        kf.T_orig = T;
        kf.T_rel_prev = k == 0 ? Pose() : prev.Inverse() * T;
        kf.cloud = cloud;
        be.AddKeyframe(kf);
        prev = T;
    }
    be.Flush();
    const auto ev = be.Events();
    int ba_runs = 0;
    for (const auto& e : ev)
        if (e.event == "ba")
        {
            ++ba_runs;
            std::cout << "BA: " << e.info << std::endl;
        }
    EXPECT_GT(ba_runs, 0);
    const GraphSnapshot g = be.Snapshot();
    double max_err = 0;
    for (std::size_t k = 0; k < g.poses.size(); ++k)
        max_err = std::max(max_err, (g.poses[k].p - truth[k].p).norm());
    EXPECT_LT(max_err, 0.02);
    be.Stop();
}

// ------------------------------------------------------------------------------ factory / swapping
TEST(Factory, BuildsDefaultSystem)
{
    SystemParams sp;
    sp.backend_enable = false;
    SlamSystem sys(sp);
    EXPECT_FALSE(sys.Odometry().Initialized());
    EXPECT_TRUE(sys.Odometry().Map().Empty());
    EXPECT_EQ(sys.Backend().NumLoops(), 0);
}

TEST(Factory, UnknownImplementationThrows)
{
    SystemParams sp;
    sp.component.residual = "does_not_exist";
    EXPECT_THROW(CreateResidualBuilder(sp), std::invalid_argument);
    sp.component.residual = "plane_distribution";
    EXPECT_NO_THROW(CreateResidualBuilder(sp));
}

namespace
{
class EveryFrameSelector final : public IKeyframeSelector
{
public:
    bool IsKeyframe(const Pose&, double, const Pose&, double, bool) const override { return true; }
};
}  // namespace

TEST(Factory, CustomImplementationIsSelectedByName)
{
    KeyframeSelectorRegistry::Instance().Register(
        "every_frame", [](const SystemParams&) { return std::make_unique<EveryFrameSelector>(); });
    SystemParams sp;
    sp.component.keyframe_selector = "every_frame";
    const auto sel = CreateKeyframeSelector(sp);
    ASSERT_NE(dynamic_cast<EveryFrameSelector*>(sel.get()), nullptr);
    EXPECT_TRUE(sel->IsKeyframe(Pose(), 0.0, Pose(), 0.0, false));
    sp.component.loop_detector = "none";
    EXPECT_TRUE(CreateLoopDetector(sp, nullptr)->Records().empty());
    sp.component.window_refiner = "none";
    EXPECT_EQ(CreateWindowRefiner(sp), nullptr);
}

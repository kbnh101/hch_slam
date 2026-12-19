#include "hch_slam/backend/btc_plane_ba.hpp"

#include <ceres/ceres.h>

#include <algorithm>
#include <array>
#include <deque>
#include <sstream>

namespace hch
{
namespace
{
using Delta = std::array<double, 6>;

Pose Shifted(const Pose& T, const double* x)
{
    return PlusDelta(T, Eigen::Map<const Vec6>(x));
}

/// LIO prior between two window frames: S [Log(z^-1 dR); d.p - z.p], d = (Ta+xa)^-1 (Tb+xb).
struct RelativeDelta
{
    Pose a, b, z;
    Mat6 S;
    bool operator()(const double* xa, const double* xb, double* r) const
    {
        const Pose d = Shifted(a, xa).Inverse() * Shifted(b, xb);
        Vec6 e;
        e << LogQuat(z.q.conjugate() * d.q), d.p - z.p;
        Eigen::Map<Vec6> out(r);
        out = S * e;
        return true;
    }
};

/// Patch (p, m) of a frame against a shared plane (normal n0 + y0 u + y1 v, offset y2 from `center`).
struct PlaneObservation
{
    Pose T;
    BtcPlane patch;
    Vec3 n0, u, v, center;
    bool operator()(const double* x, const double* y, double* r) const
    {
        const Pose t = Shifted(T, x);
        const Vec3 normal = (n0 + y[0] * u + y[1] * v).normalized();
        const Vec3 a = t.q * patch.n;
        r[0] = 10.0 * (normal.dot(t * patch.p - center) - y[2]);  // ~10 cm
        r[1] = 5.0 * u.dot(a - normal);                           // ~0.2 rad
        r[2] = 5.0 * v.dot(a - normal);
        return true;
    }
};

const BtcDescriptor& DescriptorOf(const WindowFrame& f)
{
    static const BtcDescriptor kEmpty;
    const auto* feat = dynamic_cast<const BtcPlaneFeatures*>(f.features.get());
    return feat != nullptr ? feat->desc : kEmpty;
}
}  // namespace

std::shared_ptr<const KeyframeFeatures> BtcPlaneBundleAdjuster::Prepare(const Keyframe& kf) const
{
    auto f = std::make_shared<BtcPlaneFeatures>();
    if (kf.cloud)
        f->desc = DescribeBtc(*kf.cloud, params_.btc);
    return f;
}

WindowResult BtcPlaneBundleAdjuster::Refine(const std::vector<WindowFrame>& frames,
                                            const std::vector<WindowPrior>& priors) const
{
    const auto& bp = params_.backend;
    const int W = static_cast<int>(frames.size());
    WindowResult result;
    if (W < 2)
        return result;

    std::vector<Delta> x(W);
    for (auto& d : x)
        d.fill(0.0);
    ceres::Problem problem;
    for (const WindowPrior& pr : priors)
    {
        if (pr.a < 0 || pr.b < 0 || pr.a >= W || pr.b >= W)
            continue;
        auto* cost = new ceres::NumericDiffCostFunction<RelativeDelta, ceres::CENTRAL, 6, 6, 6>(
            new RelativeDelta{frames[pr.a].T, frames[pr.b].T, pr.meas, pr.sqrt_info});
        problem.AddResidualBlock(cost, nullptr, x[pr.a].data(), x[pr.b].data());
    }

    // ---- planes: anchor patches around the anchor's BTC vertices
    const WindowFrame& anchor = frames.back();
    const BtcDescriptor& ad = DescriptorOf(anchor);
    std::vector<Vec3> support;
    for (const BtcTriangle& t : ad.triangles)
        for (const BtcVertex& v : t.v)
            if (std::none_of(support.begin(), support.end(), [&](const Vec3& s) { return (s - v.p).squaredNorm() < 0.01; }))
                support.push_back(v.p);
    const double r2 = bp.ba_support_radius * bp.ba_support_radius;
    const double match2 = bp.ba_match_distance * bp.ba_match_distance;
    std::deque<std::array<double, 3>> planes;  // stable addresses
    int n_obs = 0;
    for (const BtcPlane& p : ad.patches)
    {
        if (std::none_of(support.begin(), support.end(), [&](const Vec3& s) { return (s - p.p).head<2>().squaredNorm() < r2; }))
            continue;
        const Vec3 center = anchor.T * p.p, n = anchor.T.q * p.n;
        const Vec3 u = n.unitOrthogonal(), v = n.cross(u);
        std::vector<std::pair<int, BtcPlane>> observations;
        for (int i = 0; i < W; ++i)
        {
            const Pose inv = frames[i].T.Inverse();
            const Vec3 target = inv * center, axis = inv.q * n;
            double best = match2;
            BtcPlane chosen;
            for (const BtcPlane& q : DescriptorOf(frames[i]).patches)
            {
                const Vec3 diff = q.p - target;
                const double d2 = diff.squaredNorm(), dot = q.n.dot(axis);
                if (d2 < best && std::abs(dot) > bp.ba_normal_dot && std::abs(axis.dot(diff)) < bp.ba_max_plane_offset)
                {
                    best = d2;
                    chosen = {q.p, dot < 0.0 ? Vec3(-q.n) : q.n};
                }
            }
            if (best < match2)
                observations.emplace_back(i, chosen);
        }
        if (static_cast<int>(observations.size()) < bp.ba_min_observations)
            continue;
        planes.push_back({0.0, 0.0, 0.0});
        for (const auto& [i, patch] : observations)
        {
            auto* cost = new ceres::NumericDiffCostFunction<PlaneObservation, ceres::CENTRAL, 3, 6, 3>(
                new PlaneObservation{frames[i].T, patch, n, u, v, center});
            problem.AddResidualBlock(cost, new ceres::HuberLoss(1.0), x[i].data(), planes.back().data());
            ++n_obs;
        }
    }
    if (planes.empty())
        return result;  // nothing to refine (no event)

    problem.SetParameterBlockConstant(x[0].data());
    ceres::Solver::Options opt;
    opt.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    opt.max_num_iterations = bp.ba_iterations;
    opt.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(opt, &problem, &summary);

    result.poses.resize(W);
    double max_dt = 0.0, max_dr = 0.0;
    for (int k = 0; k < W; ++k)
    {
        result.poses[k] = Shifted(frames[k].T, x[k].data());
        const Pose d = frames[k].T.Inverse() * result.poses[k];
        max_dt = std::max(max_dt, d.p.norm());
        max_dr = std::max(max_dr, LogQuat(d.q).norm());
    }
    std::ostringstream info;
    info << "planes=" << planes.size() << " obs=" << n_obs << " max_dt=" << max_dt << " max_dr=" << max_dr
         << " cost=" << summary.initial_cost << "->" << summary.final_cost;
    // guard against a diverged window (moves far beyond odometry drift between keyframes)
    result.accepted = summary.IsSolutionUsable() && max_dt <= 0.5 && max_dr <= 0.035;
    result.info = (result.accepted ? "" : "rejected ") + info.str();
    return result;
}

}  // namespace hch

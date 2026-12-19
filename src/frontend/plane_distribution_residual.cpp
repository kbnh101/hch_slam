#include "hch_slam/frontend/plane_distribution_residual.hpp"

#include <algorithm>
#include <thread>

namespace hch
{
namespace
{
struct Accumulator
{
    Mat6 H_pl = Mat6::Zero(), H_pd = Mat6::Zero();
    Vec6 g_pl = Vec6::Zero(), g_pd = Vec6::Zero();
    double c_pl = 0.0, c_pd = 0.0;
    int n_pl = 0, n_pd = 0, n_none = 0;
};

inline double HuberWeight(double r, double delta)
{
    return r <= delta ? 1.0 : delta / r;
}

inline double HuberCost(double r, double delta)
{
    return r <= delta ? 0.5 * r * r : delta * (r - 0.5 * delta);
}
}  // namespace

LidarLinearization PlaneDistributionResidualBuilder::Build(const std::vector<Vec3>& body_points, const Pose& T,
                                                           const ISubmap& map, bool keep_labels) const
{
    LidarLinearization out;
    out.linearization_point = T;
    if (keep_labels)
        out.labels.assign(body_points.size(), Correspondence::kNone);

    const Mat3 R = T.q.toRotationMatrix();
    const double inv_sigma_pl = 1.0 / params_.sigma_plane;
    const double hd = params_.huber_delta;
    const int threads = std::max(1, params_.threads);
    std::vector<Accumulator> acc(threads);

    auto work = [&](int tid) {
        Accumulator& a = acc[tid];
        const std::size_t n = body_points.size();
        const std::size_t begin = n * tid / threads, end = n * (tid + 1) / threads;
        Eigen::Matrix<double, 3, 6> G;
        G.rightCols<3>().setIdentity();
        for (std::size_t i = begin; i < end; ++i)
        {
            const Vec3 rx = R * body_points[i];
            const Vec3 y = rx + T.p;
            const VoxelDistribution* v = map.FindNearest(y);
            if (v == nullptr)
            {
                ++a.n_none;
                continue;
            }
            G.leftCols<3>() = -Skew(rx);
            const Vec3 d = y - v->mean;
            if (v->is_plane)
            {
                const double e = v->normal.dot(d) * inv_sigma_pl;
                const Eigen::Matrix<double, 1, 6> J = v->normal.transpose() * G * inv_sigma_pl;
                const double w = HuberWeight(std::abs(e), hd);
                a.H_pl.noalias() += w * J.transpose() * J;
                a.g_pl.noalias() += w * J.transpose() * e;
                a.c_pl += HuberCost(std::abs(e), hd);
                ++a.n_pl;
                if (keep_labels)
                    out.labels[i] = Correspondence::kPlane;
            }
            else
            {
                const Vec3 e = v->whitening * d;
                const Eigen::Matrix<double, 3, 6> J = v->whitening * G;
                const double r = e.norm();
                const double w = HuberWeight(r, hd);
                a.H_pd.noalias() += w * J.transpose() * J;
                a.g_pd.noalias() += w * J.transpose() * e;
                a.c_pd += HuberCost(r, hd);
                ++a.n_pd;
                if (keep_labels)
                    out.labels[i] = Correspondence::kDistribution;
            }
        }
    };

    if (threads == 1)
    {
        work(0);
    }
    else
    {
        std::vector<std::thread> pool;
        pool.reserve(threads - 1);
        for (int t = 1; t < threads; ++t)
            pool.emplace_back(work, t);
        work(0);
        for (auto& th : pool)
            th.join();
    }

    for (const Accumulator& a : acc)
    {
        out.H_pl += a.H_pl;
        out.H_pd += a.H_pd;
        out.g_pl += a.g_pl;
        out.g_pd += a.g_pd;
        out.cost_pl += a.c_pl;
        out.cost_pd += a.c_pd;
        out.n_pl += a.n_pl;
        out.n_pd += a.n_pd;
        out.n_none += a.n_none;
    }
    const int total = out.n_pl + out.n_pd;
    out.alpha = total > 0 ? static_cast<double>(out.n_pl) / total : 0.0;
    const double s = params_.lidar_info_scale;
    out.H = s * (out.alpha * out.H_pl + (1.0 - out.alpha) * out.H_pd);
    out.g = s * (out.alpha * out.g_pl + (1.0 - out.alpha) * out.g_pd);
    out.cost = s * (out.alpha * out.cost_pl + (1.0 - out.alpha) * out.cost_pd);
    return out;
}

}  // namespace hch

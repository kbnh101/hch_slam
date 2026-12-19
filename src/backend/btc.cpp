#include "hch_slam/backend/btc.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <map>
#include <unordered_map>

#include "hch_slam/common/voxel_distribution.hpp"

namespace hch
{
namespace
{
int Bits(uint64_t a)
{
    return __builtin_popcountll(a);
}

BtcTriangle Canonical(const BtcVertex& a, const BtcVertex& b, const BtcVertex& c)
{
    const BtcVertex v[] = {a, b, c};
    const double d[] = {(b.p - c.p).norm(), (a.p - c.p).norm(), (a.p - b.p).norm()};  // d[k] opposite v[k]
    int order[] = {0, 1, 2};
    std::sort(order, order + 3, [&](int i, int j) { return d[i] < d[j]; });
    BtcTriangle t;
    for (int i = 0; i < 3; ++i)
    {
        t.v[i] = v[order[i]];
        t.sides[i] = d[order[i]];
    }
    return t;
}
}  // namespace

double BitSimilarity(uint64_t a, uint64_t b)
{
    const int na = Bits(a), nb = Bits(b);
    return na + nb == 0 ? 0.0 : 2.0 * Bits(a & b) / static_cast<double>(na + nb);
}

BtcDescriptor DescribeBtc(const std::vector<Vec3f>& cloud, const BtcParams& p)
{
    BtcDescriptor d;
    // ---- 1. PCA patches; ground patches near the vehicle give the projection plane
    std::unordered_map<VoxelKey, VoxelDistribution, VoxelKeyHash> cells;
    const double inv_cell = 1.0 / p.patch_cell;
    for (const Vec3f& x : cloud)
        cells[ToKey(x.cast<double>(), inv_cell)].Add(x.cast<double>());
    Vec3 up = Vec3::Zero();
    double offset = 0.0;
    int weight = 0;
    for (const auto& kv : cells)
    {
        const VoxelDistribution& c = kv.second;
        if (c.n < p.patch_min_points)
            continue;
        Eigen::SelfAdjointEigenSolver<Mat3> es;
        es.computeDirect(c.Covariance());
        const Vec3 ev = es.eigenvalues();
        if (!(ev(1) > p.patch_min_mid_eig && ev(0) < p.patch_eig_ratio * ev(1)))
            continue;
        Vec3 n = es.eigenvectors().col(0);
        if (n.z() < 0.0)
            n = -n;
        d.patches.push_back({c.mean, n});
        if (n.z() > p.ground_min_normal_z && c.mean.z() < p.ground_max_height &&
            c.mean.head<2>().norm() < p.ground_radius)
        {
            up += n * c.n;
            offset += n.dot(c.mean) * c.n;
            weight += c.n;
        }
    }
    if (weight == 0)
        return d;

    // ---- 2. binary height image above the ground plane
    up.normalize();
    const Vec3 origin = up * (offset / weight);
    const Vec3 ax = (Vec3::UnitX() - up.x() * up).normalized();
    const Vec3 ay = up.cross(ax);
    std::map<std::pair<int, int>, uint64_t> image;  // ordered: deterministic vertex order
    for (const Vec3f& xf : cloud)
    {
        const Vec3 x = xf.cast<double>();
        const int h = static_cast<int>(std::floor((x - origin).dot(up) / p.height_resolution));
        if (h < 1 || h >= 64)
            continue;
        image[{static_cast<int>(std::floor(x.dot(ax) / p.grid)), static_cast<int>(std::floor(x.dot(ay) / p.grid))}] |=
            uint64_t(1) << h;
    }

    // ---- 3. vertices: most occupied cells first, thinned by distance
    std::vector<BtcVertex> peaks, vertices;
    for (const auto& [k, b] : image)
        if (Bits(b) >= p.min_bits)
            peaks.push_back({origin + ax * ((k.first + 0.5) * p.grid) + ay * ((k.second + 0.5) * p.grid), b});
    std::stable_sort(peaks.begin(), peaks.end(), [](const BtcVertex& a, const BtcVertex& b) { return Bits(a.bits) > Bits(b.bits); });
    const double min_d2 = p.vertex_min_distance * p.vertex_min_distance;
    for (const BtcVertex& v : peaks)
    {
        if (std::none_of(vertices.begin(), vertices.end(), [&](const BtcVertex& u) { return (u.p - v.p).squaredNorm() < min_d2; }))
            vertices.push_back(v);
        if (static_cast<int>(vertices.size()) == p.max_vertices)
            break;
    }

    // ---- 4. triangles with distinct, bounded sides
    for (std::size_t i = 0; i < vertices.size(); ++i)
        for (std::size_t j = i + 1; j < vertices.size(); ++j)
            for (std::size_t k = j + 1; k < vertices.size(); ++k)
            {
                const BtcTriangle t = Canonical(vertices[i], vertices[j], vertices[k]);
                const Vec3& s = t.sides;
                if (s[0] > p.side_min && s[2] < p.side_max && s[0] + s[1] > s[2] + 1.0 &&
                    s[1] - s[0] > p.side_min_gap && s[2] - s[1] > p.side_min_gap)
                    d.triangles.push_back(t);
            }
    std::sort(d.triangles.begin(), d.triangles.end(),
              [](const BtcTriangle& a, const BtcTriangle& b) { return a.sides[2] < b.sides[2]; });
    return d;
}

std::vector<TrianglePair> MatchTriangles(const BtcDescriptor& query, const BtcDescriptor& ref, double side_tol,
                                         double min_similarity)
{
    std::vector<TrianglePair> out;
    for (const BtcTriangle& a : query.triangles)
    {
        auto it = std::lower_bound(ref.triangles.begin(), ref.triangles.end(), a.sides.z() - side_tol,
                                   [](const BtcTriangle& t, double v) { return t.sides.z() < v; });
        for (; it != ref.triangles.end() && it->sides.z() < a.sides.z() + side_tol; ++it)
        {
            if ((a.sides - it->sides).cwiseAbs().maxCoeff() > side_tol)
                continue;
            bool similar = true;
            for (int k = 0; k < 3 && similar; ++k)
                similar = BitSimilarity(a.v[k].bits, it->v[k].bits) > min_similarity;
            if (similar)
                out.push_back({&a, &*it});
        }
    }
    return out;
}

Pose AlignTriangles(const BtcTriangle& a, const BtcTriangle& b)
{
    auto basis = [](const BtcTriangle& t) {
        Mat3 R;
        R.col(0) = (t.v[1].p - t.v[0].p).normalized();
        R.col(2) = R.col(0).cross(t.v[2].p - t.v[0].p).normalized();
        R.col(1) = R.col(2).cross(R.col(0));
        return R;
    };
    const Mat3 R = basis(b) * basis(a).transpose();
    return Pose(Quat(R), b.v[0].p - R * a.v[0].p);
}

bool FitRigid(const std::vector<Vec3>& src, const std::vector<Vec3>& dst, Pose& T)
{
    const std::size_t n = src.size();
    if (n < 3 || dst.size() != n)
        return false;
    Vec3 ms = Vec3::Zero(), md = Vec3::Zero();
    for (std::size_t i = 0; i < n; ++i)
        ms += src[i], md += dst[i];
    ms /= static_cast<double>(n);
    md /= static_cast<double>(n);
    Mat3 C = Mat3::Zero();
    for (std::size_t i = 0; i < n; ++i)
        C += (dst[i] - md) * (src[i] - ms).transpose();
    Eigen::JacobiSVD<Mat3> svd(C, Eigen::ComputeFullU | Eigen::ComputeFullV);
    if (svd.singularValues()(1) < 1e-6 * std::max(1.0, svd.singularValues()(0)))
        return false;  // collinear
    Mat3 D = Mat3::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0)
        D(2, 2) = -1.0;
    const Mat3 R = svd.matrixU() * D * svd.matrixV().transpose();
    T = Pose(Quat(R), md - R * ms);
    return true;
}

double RegisterPatches(const BtcDescriptor& src, const BtcDescriptor& dst, Pose& T)
{
    // 8 Gauss-Newton steps: 4 coarse (2 m / 0.7 m gates), 4 fine (1.5 m / 0.25 m), Cauchy-like weights.
    constexpr int kSteps = 8;
    for (int step = 0; step < kSteps; ++step)
    {
        const bool coarse = step < kSteps / 2;
        Mat6 H = Mat6::Zero();
        Vec6 b = Vec6::Zero();
        int n = 0;
        double cost = 0.0;
        const Mat3 R = T.q.toRotationMatrix();
        for (const BtcPlane& s : src.patches)
        {
            const Vec3 x = T * s.p, normal = R * s.n;
            const BtcPlane* q = nullptr;
            double best = coarse ? 4.0 : 2.25;  // squared association radius
            for (const BtcPlane& c : dst.patches)
            {
                const double d2 = (c.p - x).squaredNorm();
                if (d2 < best && std::abs(normal.dot(c.n)) > 0.94)
                {
                    q = &c;
                    best = d2;
                }
            }
            if (q == nullptr)
                continue;
            const double e = q->n.dot(x - q->p);
            if (std::abs(e) > (coarse ? 0.7 : 0.25))
                continue;
            Vec6 J;
            J << s.p.cross(R.transpose() * q->n), q->n;
            const double w = 1.0 / (1.0 + 25.0 * e * e);
            H.noalias() += w * J * J.transpose();
            b += w * J * e;
            cost += e * e;
            ++n;
        }
        if (n < 28)
            return 0.0;
        Eigen::SelfAdjointEigenSolver<Mat3> et(H.bottomRightCorner<3, 3>());
        if (et.eigenvalues()(0) < 1.5)
            return 0.0;  // translation not observable
        const Vec6 delta = -H.ldlt().solve(b);
        if (!delta.allFinite() || delta.head<3>().norm() > 0.15 || delta.tail<3>().norm() > 1.5)
            return 0.0;
        T = PlusDelta(T, delta);
        if (step == kSteps - 1 && std::sqrt(cost / n) < 0.13)
            return static_cast<double>(n) / static_cast<double>(src.patches.size());
    }
    return 0.0;
}

}  // namespace hch

#include "hch_slam/frontend/imu_preintegration.hpp"

#include <algorithm>

namespace hch
{
namespace
{
ImuSample Lerp(const ImuSample& a, const ImuSample& b, double t)
{
    const double span = b.t - a.t;
    const double s = span > 1e-9 ? std::clamp((t - a.t) / span, 0.0, 1.0) : 0.0;
    ImuSample out;
    out.t = t;
    out.acc = (1.0 - s) * a.acc + s * b.acc;
    out.gyr = (1.0 - s) * a.gyr + s * b.gyr;
    return out;
}
}  // namespace

bool BuildImuIntervals(const std::deque<ImuSample>& buffer, double t0, double t1, std::vector<ImuInterval>& out)
{
    out.clear();
    if (buffer.empty() || t1 <= t0 || buffer.back().t < t1 || buffer.front().t > t0 + 0.02)
        return false;
    // Samples strictly inside (t0, t1), plus interpolated end points.
    std::vector<ImuSample> pts;
    auto it = std::lower_bound(buffer.begin(), buffer.end(), t0,
                               [](const ImuSample& s, double t) { return s.t < t; });
    if (it == buffer.begin())
    {
        ImuSample first = buffer.front();
        first.t = t0;
        pts.push_back(first);  // hold the first measurement backwards
    }
    else
    {
        pts.push_back(Lerp(*(it - 1), *it, t0));
    }
    for (; it != buffer.end() && it->t < t1; ++it)
        if (it->t > t0)
            pts.push_back(*it);
    // it now points to the first sample >= t1 (exists because back().t >= t1)
    pts.push_back(Lerp(*(it - 1 >= buffer.begin() ? it - 1 : it), *it, t1));

    for (std::size_t k = 0; k + 1 < pts.size(); ++k)
    {
        const double dt = pts[k + 1].t - pts[k].t;
        if (dt <= 1e-9)
            continue;
        out.push_back({pts[k].t, dt, 0.5 * (pts[k].acc + pts[k + 1].acc), 0.5 * (pts[k].gyr + pts[k + 1].gyr)});
    }
    return !out.empty();
}

ImuPreintegration::ImuPreintegration(const Vec3& bg, const Vec3& ba, const ImuParams& p)
    : bg_lin(bg), ba_lin(ba), params(p)
{
}

void ImuPreintegration::Integrate(const ImuInterval& in)
{
    intervals.push_back(in);
    const double dt = in.dt;
    const Vec3 a = in.acc - ba_lin;
    const Vec3 w = in.gyr - bg_lin;
    const Mat3 R = dR.toRotationMatrix();
    const Mat3 Ra = R * Skew(a);
    const Vec3 wdt = w * dt;
    const Mat3 dR_inc = ExpSO3(wdt);
    const Mat3 Jr = RightJacobianSO3(wdt);

    // Covariance propagation, state [dphi, dv, dp].
    Eigen::Matrix<double, 9, 9> A = Eigen::Matrix<double, 9, 9>::Identity();
    A.block<3, 3>(0, 0) = dR_inc.transpose();
    A.block<3, 3>(3, 0) = -Ra * dt;
    A.block<3, 3>(6, 0) = -0.5 * Ra * dt * dt;
    A.block<3, 3>(6, 3) = Mat3::Identity() * dt;
    Eigen::Matrix<double, 9, 3> Bg = Eigen::Matrix<double, 9, 3>::Zero();
    Eigen::Matrix<double, 9, 3> Ba = Eigen::Matrix<double, 9, 3>::Zero();
    Bg.block<3, 3>(0, 0) = Jr * dt;
    Ba.block<3, 3>(3, 0) = R * dt;
    Ba.block<3, 3>(6, 0) = 0.5 * R * dt * dt;
    const double qg = params.gyro_noise * params.gyro_noise / dt;
    const double qa = params.accel_noise * params.accel_noise / dt;
    cov = A * cov * A.transpose() + qg * Bg * Bg.transpose() + qa * Ba * Ba.transpose();

    // Bias Jacobians (use old R and J_R_bg).
    J_p_ba += J_v_ba * dt - 0.5 * R * dt * dt;
    J_p_bg += J_v_bg * dt - 0.5 * Ra * J_R_bg * dt * dt;
    J_v_ba += -R * dt;
    J_v_bg += -Ra * J_R_bg * dt;
    J_R_bg = dR_inc.transpose() * J_R_bg - Jr * dt;

    // Deltas.
    dp += dv * dt + 0.5 * R * a * dt * dt;
    dv += R * a * dt;
    dR = Quat(R * dR_inc).normalized();
    sum_dt += dt;
}

void ImuPreintegration::IntegrateAll(const std::vector<ImuInterval>& in)
{
    for (const auto& x : in)
        Integrate(x);
}

void ImuPreintegration::Repropagate(const Vec3& bg, const Vec3& ba)
{
    std::vector<ImuInterval> saved;
    saved.swap(intervals);
    *this = ImuPreintegration(bg, ba, params);
    IntegrateAll(saved);
}

Quat ImuPreintegration::CorrectedDR(const Vec3& bg) const
{
    return (dR * ExpQuat(J_R_bg * (bg - bg_lin))).normalized();
}

Vec3 ImuPreintegration::CorrectedDV(const Vec3& bg, const Vec3& ba) const
{
    return dv + J_v_bg * (bg - bg_lin) + J_v_ba * (ba - ba_lin);
}

Vec3 ImuPreintegration::CorrectedDP(const Vec3& bg, const Vec3& ba) const
{
    return dp + J_p_bg * (bg - bg_lin) + J_p_ba * (ba - ba_lin);
}

NavState ImuPreintegration::Predict(const NavState& i, const Vec3& g) const
{
    NavState j = i;
    const double T = sum_dt;
    j.t = i.t + T;
    j.q = (i.q * CorrectedDR(i.bg)).normalized();
    j.v = i.v + g * T + i.q * CorrectedDV(i.bg, i.ba);
    j.p = i.p + i.v * T + 0.5 * g * T * T + i.q * CorrectedDP(i.bg, i.ba);
    return j;
}

std::vector<PropagatedPose> Propagate(const NavState& s, const Vec3& g, const std::vector<ImuInterval>& in)
{
    std::vector<PropagatedPose> out;
    out.reserve(in.size() + 1);
    Quat q = s.q;
    Vec3 p = s.p, v = s.v;
    double t = s.t;
    out.push_back({t, q, p, v});
    for (const auto& x : in)
    {
        const Vec3 a_w = q * (x.acc - s.ba) + g;
        p += v * x.dt + 0.5 * a_w * x.dt * x.dt;
        v += a_w * x.dt;
        q = (q * ExpQuat((x.gyr - s.bg) * x.dt)).normalized();
        t = x.t + x.dt;
        out.push_back({t, q, p, v});
    }
    return out;
}

Pose InterpolatePose(const std::vector<PropagatedPose>& seq, double t)
{
    if (seq.empty())
        return Pose();
    if (t <= seq.front().t)
    {
        const auto& a = seq.front();
        return Pose(a.q, a.p + a.v * (t - a.t));
    }
    if (t >= seq.back().t)
    {
        const auto& a = seq.back();
        return Pose(a.q, a.p + a.v * (t - a.t));
    }
    auto it = std::upper_bound(seq.begin(), seq.end(), t, [](double x, const PropagatedPose& s) { return x < s.t; });
    const auto& b = *it;
    const auto& a = *(it - 1);
    const double s = (t - a.t) / std::max(b.t - a.t, 1e-12);
    return Pose(a.q.slerp(s, b.q), (1.0 - s) * a.p + s * b.p);
}

std::vector<Vec3> DeskewPoints(const std::vector<Point>& points, const std::vector<PropagatedPose>& seq,
                               const Pose& T_il)
{
    std::vector<Vec3> out;
    out.reserve(points.size());
    const Pose T_end_inv = Pose(seq.back().q, seq.back().p).Inverse();
    for (const Point& pt : points)
    {
        const Pose T_t = InterpolatePose(seq, pt.t);
        out.push_back(T_end_inv * (T_t * (T_il * pt.p)));
    }
    return out;
}

}  // namespace hch

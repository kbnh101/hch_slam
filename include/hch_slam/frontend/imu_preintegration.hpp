#pragma once

#include <deque>
#include <vector>

#include "hch_slam/common/params.hpp"
#include "hch_slam/common/types.hpp"

namespace hch
{
/// One piecewise-constant IMU interval [t, t + dt) with (bias-uncorrected) measurements.
struct ImuInterval
{
    double t;
    double dt;
    Vec3 acc;
    Vec3 gyr;
};

/// Intervals covering [t0, t1], measurements linearly interpolated at the boundaries and
/// averaged (mid-point) inside each interval. Returns false if the buffer does not cover t1.
bool BuildImuIntervals(const std::deque<ImuSample>& buffer, double t0, double t1, std::vector<ImuInterval>& out);

/**
 * On-manifold preintegration (Forster et al. 2017) between states i and j:
 *   dR = prod Exp((w - bg) dt),  dv = sum dR (a - ba) dt,  dp = sum dv dt + 1/2 dR (a - ba) dt^2
 * with first-order bias Jacobians and the 9x9 covariance of [dphi, dv, dp] (right perturbation of dR).
 * Bias random walk is added separately in the factor.
 */
class ImuPreintegration
{
public:
    ImuPreintegration() = default;
    ImuPreintegration(const Vec3& bg, const Vec3& ba, const ImuParams& params);

    void Integrate(const ImuInterval& in);
    void IntegrateAll(const std::vector<ImuInterval>& in);
    void Repropagate(const Vec3& bg, const Vec3& ba);

    /// Bias-corrected deltas (first order).
    Quat CorrectedDR(const Vec3& bg) const;
    Vec3 CorrectedDV(const Vec3& bg, const Vec3& ba) const;
    Vec3 CorrectedDP(const Vec3& bg, const Vec3& ba) const;

    /// Predict state j from state i.
    NavState Predict(const NavState& i, const Vec3& gravity) const;

    double sum_dt = 0.0;
    Quat dR{1, 0, 0, 0};
    Vec3 dv = Vec3::Zero();
    Vec3 dp = Vec3::Zero();
    Mat3 J_R_bg = Mat3::Zero();
    Mat3 J_v_bg = Mat3::Zero();
    Mat3 J_v_ba = Mat3::Zero();
    Mat3 J_p_bg = Mat3::Zero();
    Mat3 J_p_ba = Mat3::Zero();
    Eigen::Matrix<double, 9, 9> cov = Eigen::Matrix<double, 9, 9>::Zero();
    Vec3 bg_lin = Vec3::Zero();
    Vec3 ba_lin = Vec3::Zero();
    ImuParams params;
    std::vector<ImuInterval> intervals;
};

/// Strapdown propagation sample used for deskewing.
struct PropagatedPose
{
    double t;
    Quat q;
    Vec3 p;
    Vec3 v;
};

/// Propagate a state through intervals (bias from the state), returning a pose at every boundary.
std::vector<PropagatedPose> Propagate(const NavState& start, const Vec3& gravity, const std::vector<ImuInterval>& in);

/// Pose at time t from a propagated sequence (lerp / slerp, constant-velocity extrapolation outside).
Pose InterpolatePose(const std::vector<PropagatedPose>& seq, double t);

/// LiDAR-frame points at their own times -> body frame at the end of `seq`. T_il: LiDAR -> IMU.
std::vector<Vec3> DeskewPoints(const std::vector<Point>& points, const std::vector<PropagatedPose>& seq,
                               const Pose& T_il);

}  // namespace hch

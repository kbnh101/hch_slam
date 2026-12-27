#pragma once

#include <ceres/sized_cost_function.h>

#include "hch_slam/common/types.hpp"
#include "hch_slam/factors/manifolds.hpp"

namespace hch
{
/**
 * Pose graph edge (LIO edge or loop closure) with measurement (Rm, tm) of pose j in i (6-D).
 *
 *   e_R = Log( Rm^T Ri^T Rj ),   e_t = Ri^T (pj - pi) - tm,   r = S [e_R; e_t]
 *
 * Jacobian de/d[dphi; p]:   i -> [ -Jr^-1(e_R) Rj^T, 0; Ri^T [pj - pi]x, -Ri^T ]
 *                           j -> [  Jr^-1(e_R) Rj^T, 0; 0,                Ri^T ]
 */
struct RelativePoseError
{
    Vec6 e;
    Mat6 Ji, Jj;

    RelativePoseError(const Pose& Ti, const Pose& Tj, const Pose& meas)
    {
        const Mat3 RiT = Ti.q.toRotationMatrix().transpose();
        const Vec3 dp = Tj.p - Ti.p;
        const Vec3 e_R = LogQuat(meas.q.conjugate() * (Ti.q.conjugate() * Tj.q));
        const Mat3 dR = RightJacobianInverseSO3(e_R) * Tj.q.toRotationMatrix().transpose();
        e << e_R, RiT * dp - meas.p;
        Ji << -dR, Mat3::Zero(), RiT * Skew(dp), -RiT;
        Jj << dR, Mat3::Zero(), Mat3::Zero(), RiT;
    }
};

/// Parameters: qi(4), pi(3), qj(4), pj(3)
class RelativePoseFactor final : public ceres::SizedCostFunction<6, 4, 3, 4, 3>
{
public:
    RelativePoseFactor(const Pose& meas, const Mat6& sqrt_info) : meas_(meas), S_(sqrt_info) {}

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Pose Ti(ReadQuat(x[0]), ReadVec3(x[1])), Tj(ReadQuat(x[2]), ReadVec3(x[3]));
        const RelativePoseError err(Ti, Tj, meas_);

        // ---- residual
        Eigen::Map<Vec6> r(residuals);
        r = S_ * err.e;

        // ---- Jacobians
        if (jacobians == nullptr)
            return true;
        WriteBlocks(S_ * err.Ji, Ti.q, jacobians[0], jacobians[1]);
        WriteBlocks(S_ * err.Jj, Tj.q, jacobians[2], jacobians[3]);
        return true;
    }

private:
    static void WriteBlocks(const Mat6& J, const Quat& q, double* jac_q, double* jac_p)
    {
        if (jac_q != nullptr)
        {
            RowMatrixMap<6, 4> Jq(jac_q);
            Jq = J.leftCols<3>() * SO3LeftManifold::MinusJacobianAt(q);
        }
        if (jac_p != nullptr)
        {
            RowMatrixMap<6, 3> Jp(jac_p);
            Jp = J.rightCols<3>();
        }
    }

    Pose meas_;
    Mat6 S_;
};

}  // namespace hch

#pragma once

#include <ceres/sized_cost_function.h>

#include "hch_slam/factors/manifolds.hpp"
#include "hch_slam/frontend/imu_preintegration.hpp"

namespace hch
{
/**
 * Frontend factor 2/4: IMU preintegration between states i and j, plus bias random walk (15-D).
 * With the bias-corrected deltas dR, dv, dp of `ImuPreintegration` and T = sum_dt:
 *
 *   e_R  = Log( dR^T Ri^T Rj )
 *   e_v  = Ri^T (vj - vi - g T) - dv
 *   e_p  = Ri^T (pj - pi - vi T - 1/2 g T^2) - dp
 *   e_bg = bgj - bgi,   e_ba = baj - bai
 *   r    = S [e_R; e_v; e_p; e_bg; e_ba]
 *
 * Parameters: qi(4), pi(3), sbi(9), qj(4), pj(3), sbj(9), g(3)
 */
class ImuFactor final : public ceres::SizedCostFunction<15, 4, 3, 9, 4, 3, 9, 3>
{
public:
    using Mat15 = Eigen::Matrix<double, 15, 15>;

    ImuFactor(const ImuPreintegration& pre, const Mat15& sqrt_info) : pre_(pre), S_(sqrt_info) {}

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Quat qi = ReadQuat(x[0]), qj = ReadQuat(x[3]);
        const Vec3 pi = ReadVec3(x[1]), pj = ReadVec3(x[4]);
        const Vec3 vi = ReadVec3(x[2]), bgi = ReadVec3(x[2] + 3), bai = ReadVec3(x[2] + 6);
        const Vec3 vj = ReadVec3(x[5]), bgj = ReadVec3(x[5] + 3), baj = ReadVec3(x[5] + 6);
        const Vec3 g = ReadVec3(x[6]);
        const double T = pre_.sum_dt;

        // ---- residual
        const Vec3 xi = pre_.J_R_bg * (bgi - pre_.bg_lin);  // gyro bias correction of dR
        const Vec3 dV = vj - vi - g * T;                    // world frame
        const Vec3 dP = pj - pi - vi * T - 0.5 * g * T * T;
        const Mat3 RiT = qi.toRotationMatrix().transpose();
        const Vec3 e_R = LogQuat(pre_.CorrectedDR(bgi).conjugate() * (qi.conjugate() * qj));
        Eigen::Matrix<double, 15, 1> e;
        e << e_R, RiT * dV - pre_.CorrectedDV(bgi, bai), RiT * dP - pre_.CorrectedDP(bgi, bai), bgj - bgi, baj - bai;
        Eigen::Map<Eigen::Matrix<double, 15, 1>> r(residuals);
        r = S_ * e;

        // ---- Jacobians: D = de/d(tangent), rows R 0, v 3, p 6, bg 9, ba 12
        if (jacobians == nullptr)
            return true;
        const Mat3 I = Mat3::Identity();
        const Mat3 dR_dphi = RightJacobianInverseSO3(e_R) * qj.toRotationMatrix().transpose();  // de_R/dphi_j
        if (jacobians[0] != nullptr)  // qi
        {
            Eigen::Matrix<double, 15, 3> D = Eigen::Matrix<double, 15, 3>::Zero();
            D.middleRows<3>(0) = -dR_dphi;
            D.middleRows<3>(3) = RiT * Skew(dV);
            D.middleRows<3>(6) = RiT * Skew(dP);
            RowMatrixMap<15, 4> J(jacobians[0]);
            J = S_ * D * SO3LeftManifold::MinusJacobianAt(qi);
        }
        if (jacobians[1] != nullptr)  // pi
        {
            RowMatrixMap<15, 3> J(jacobians[1]);
            J = -S_.middleCols<3>(6) * RiT;
        }
        if (jacobians[2] != nullptr)  // vi, bgi, bai
        {
            Eigen::Matrix<double, 15, 9> D = Eigen::Matrix<double, 15, 9>::Zero();
            D.block<3, 3>(3, 0) = -RiT;
            D.block<3, 3>(6, 0) = -RiT * T;
            D.block<3, 3>(0, 3) = -LeftJacobianInverseSO3(e_R) * RightJacobianSO3(xi) * pre_.J_R_bg;
            D.block<3, 3>(3, 3) = -pre_.J_v_bg;
            D.block<3, 3>(6, 3) = -pre_.J_p_bg;
            D.block<3, 3>(9, 3) = -I;
            D.block<3, 3>(3, 6) = -pre_.J_v_ba;
            D.block<3, 3>(6, 6) = -pre_.J_p_ba;
            D.block<3, 3>(12, 6) = -I;
            RowMatrixMap<15, 9> J(jacobians[2]);
            J = S_ * D;
        }
        if (jacobians[3] != nullptr)  // qj
        {
            RowMatrixMap<15, 4> J(jacobians[3]);
            J = S_.middleCols<3>(0) * dR_dphi * SO3LeftManifold::MinusJacobianAt(qj);
        }
        if (jacobians[4] != nullptr)  // pj
        {
            RowMatrixMap<15, 3> J(jacobians[4]);
            J = S_.middleCols<3>(6) * RiT;
        }
        if (jacobians[5] != nullptr)  // vj, bgj, baj
        {
            RowMatrixMap<15, 9> J(jacobians[5]);
            J.leftCols<3>() = S_.middleCols<3>(3) * RiT;
            J.rightCols<6>() = S_.middleCols<6>(9);
        }
        if (jacobians[6] != nullptr)  // g
        {
            RowMatrixMap<15, 3> J(jacobians[6]);
            J = -(S_.middleCols<3>(3) * T + S_.middleCols<3>(6) * (0.5 * T * T)) * RiT;
        }
        return true;
    }

private:
    ImuPreintegration pre_;
    Mat15 S_;
};

}  // namespace hch

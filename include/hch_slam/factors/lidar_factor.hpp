#pragma once

#include <ceres/sized_cost_function.h>

#include <Eigen/Eigenvalues>

#include "hch_slam/common/types.hpp"
#include "hch_slam/factors/manifolds.hpp"

namespace hch
{
/**
 * Frontend factor 4/4: all LiDAR points of one scan, compressed into one 6-D residual.
 *
 * The per-point residuals and Jacobians are in point_residuals.hpp; PlaneDistributionResidualBuilder
 * sums them at the pose (q0, p0) into H = sum w J^T J and g = sum w J^T e. With d = [Log(q q0^-1); p - p0]
 * the cost g^T d + 1/2 d^T H d (+ const) is reproduced exactly by
 *
 *   r = A d + b,   A = L^1/2 U^T,  b = L^-1/2 U^T g,   H = U L U^T
 *
 * Parameters: q(4), p(3)
 * Jacobian: dphi -> A_phi Jl^-1(d_phi),  p -> A_p
 * Rebuilt at every outer iteration (new correspondences).
 */
class LidarFactor final : public ceres::SizedCostFunction<6, 4, 3>
{
public:
    /// Eigen-modes of H below rel_eps * max are dropped (zero rows), so no fictitious information is
    /// created. Returns nullptr if H carries no information.
    static LidarFactor* Create(const Pose& lin, const Mat6& H, const Vec6& g, double rel_eps = 1e-9)
    {
        const Mat6 Hs = 0.5 * (H + H.transpose());
        const Eigen::SelfAdjointEigenSolver<Mat6> es(Hs);
        const Vec6 lam = es.eigenvalues();
        if (!lam.allFinite() || lam.maxCoeff() <= 0.0)
            return nullptr;
        const Mat6 U = es.eigenvectors();
        Mat6 A = Mat6::Zero();
        Vec6 b = Vec6::Zero();
        for (int k = 0; k < 6; ++k)
        {
            if (lam(k) <= rel_eps * lam.maxCoeff())
                continue;
            const double s = std::sqrt(lam(k));
            A.row(k) = s * U.col(k).transpose();
            b(k) = U.col(k).dot(g) / s;
        }
        return new LidarFactor(lin, A, b);
    }

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Quat q = ReadQuat(x[0]);
        const Vec3 p = ReadVec3(x[1]);

        // ---- residual
        const Vec3 d_phi = LogQuat(q * q0_.conjugate());
        Vec6 d;
        d << d_phi, p - p0_;
        Eigen::Map<Vec6> r(residuals);
        r = A_ * d + b_;

        // ---- Jacobians
        if (jacobians == nullptr)
            return true;
        if (jacobians[0] != nullptr)
        {
            RowMatrixMap<6, 4> J(jacobians[0]);
            J = A_.leftCols<3>() * LeftJacobianInverseSO3(d_phi) * SO3LeftManifold::MinusJacobianAt(q);
        }
        if (jacobians[1] != nullptr)
        {
            RowMatrixMap<6, 3> J(jacobians[1]);
            J = A_.rightCols<3>();
        }
        return true;
    }

private:
    LidarFactor(const Pose& lin, const Mat6& A, const Vec6& b) : q0_(lin.q), p0_(lin.p), A_(A), b_(b) {}

    Quat q0_;
    Vec3 p0_;
    Mat6 A_;
    Vec6 b_;
};

}  // namespace hch

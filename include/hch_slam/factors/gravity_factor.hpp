#pragma once

#include <ceres/sized_cost_function.h>

#include "hch_slam/factors/manifolds.hpp"

namespace hch
{
/**
 * Frontend factor 3/4: the accelerometer as a gravity sensor over a low-dynamics interval (3-D).
 * The mean specific force f (body) is f = R^T (a - g) + ba with a ~= 0, so
 *
 *   r = (R^T g + f - ba) / sigma
 *
 * Parameters: q(4), sb(9), g(3)
 * Jacobian (times 1/sigma): dphi -> R^T [g]x,  ba -> -I,  g -> R^T
 */
class GravityFactor final : public ceres::SizedCostFunction<3, 4, 9, 3>
{
public:
    GravityFactor(const Vec3& mean_specific_force, double sigma) : f_(mean_specific_force), w_(1.0 / sigma) {}

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Quat q = ReadQuat(x[0]);
        const Vec3 ba = ReadVec3(x[1] + 6);
        const Vec3 g = ReadVec3(x[2]);
        const Mat3 RT = q.toRotationMatrix().transpose();

        // ---- residual
        Eigen::Map<Vec3> r(residuals);
        r = w_ * (RT * g + f_ - ba);

        // ---- Jacobians
        if (jacobians == nullptr)
            return true;
        if (jacobians[0] != nullptr)
        {
            RowMatrixMap<3, 4> J(jacobians[0]);
            J = w_ * RT * Skew(g) * SO3LeftManifold::MinusJacobianAt(q);
        }
        if (jacobians[1] != nullptr)
        {
            RowMatrixMap<3, 9> J(jacobians[1]);
            J.setZero();
            J.rightCols<3>() = -w_ * Mat3::Identity();
        }
        if (jacobians[2] != nullptr)
        {
            RowMatrixMap<3, 3> J(jacobians[2]);
            J = w_ * RT;
        }
        return true;
    }

private:
    Vec3 f_;
    double w_;
};

}  // namespace hch

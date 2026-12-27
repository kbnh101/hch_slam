#pragma once

#include <ceres/sized_cost_function.h>

#include "hch_slam/factors/manifolds.hpp"

namespace hch
{
/**
 * Frontend factor 1/4: marginalization prior on state i and gravity (17-D).
 *
 *   e = [ Log(q q0^-1); p - p0; sb - sb0; Minus_S2(g, g0) ],   r = S e
 *
 * Parameters: q(4), p(3), sb(9), g(3)
 * Jacobian de: dphi -> Jl^-1(e_phi),  p -> I,  sb -> I,  g -> S2Manifold::Difference
 */
class PriorFactor final : public ceres::SizedCostFunction<17, 4, 3, 9, 3>
{
public:
    using Mat17 = Eigen::Matrix<double, 17, 17>;
    using Vec9 = Eigen::Matrix<double, 9, 1>;

    PriorFactor(const Quat& q0, const Vec3& p0, const Vec9& sb0, const Vec3& g0, const Mat17& sqrt_info)
        : q0_(q0), p0_(p0), sb0_(sb0), g0_(g0), S_(sqrt_info)
    {
    }

    bool Evaluate(double const* const* x, double* residuals, double** jacobians) const override
    {
        const Quat q = ReadQuat(x[0]);
        const Vec3 p = ReadVec3(x[1]);
        const Vec9 sb = Eigen::Map<const Vec9>(x[2]);
        const Vec3 g = ReadVec3(x[3]);

        // ---- residual
        const Vec3 e_phi = LogQuat(q * q0_.conjugate());
        Eigen::Matrix<double, 2, 3> dg;
        Eigen::Matrix<double, 17, 1> e;
        e << e_phi, p - p0_, sb - sb0_, S2Manifold::Difference(g, g0_, &dg);
        Eigen::Map<Eigen::Matrix<double, 17, 1>> r(residuals);
        r = S_ * e;

        // ---- Jacobians
        if (jacobians == nullptr)
            return true;
        if (jacobians[0] != nullptr)
        {
            RowMatrixMap<17, 4> J(jacobians[0]);
            J = S_.middleCols<3>(0) * LeftJacobianInverseSO3(e_phi) * SO3LeftManifold::MinusJacobianAt(q);
        }
        if (jacobians[1] != nullptr)
        {
            RowMatrixMap<17, 3> J(jacobians[1]);
            J = S_.middleCols<3>(3);
        }
        if (jacobians[2] != nullptr)
        {
            RowMatrixMap<17, 9> J(jacobians[2]);
            J = S_.middleCols<9>(6);
        }
        if (jacobians[3] != nullptr)
        {
            RowMatrixMap<17, 3> J(jacobians[3]);
            J = S_.middleCols<2>(15) * dg;
        }
        return true;
    }

private:
    Quat q0_;
    Vec3 p0_;
    Vec9 sb0_;
    Vec3 g0_;
    Mat17 S_;
};

}  // namespace hch

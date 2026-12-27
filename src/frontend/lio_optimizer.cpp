#include "hch_slam/frontend/lio_optimizer.hpp"

#include <ceres/ceres.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <stdexcept>

#include "hch_slam/factors/gravity_factor.hpp"
#include "hch_slam/factors/imu_factor.hpp"
#include "hch_slam/factors/lidar_factor.hpp"
#include "hch_slam/factors/prior_factor.hpp"

namespace hch
{
namespace
{
using Mat15 = Eigen::Matrix<double, 15, 15>;

/// Upper-triangular S with S^T S = info (info is symmetrized and slightly regularized).
template <int N>
Eigen::Matrix<double, N, N> SqrtInfo(const Eigen::Matrix<double, N, N>& info)
{
    Eigen::Matrix<double, N, N> sym = 0.5 * (info + info.transpose());
    Eigen::LLT<Eigen::Matrix<double, N, N>> llt(sym);
    if (llt.info() != Eigen::Success)
    {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> es(sym);
        Eigen::Matrix<double, N, 1> ev = es.eigenvalues().cwiseMax(1e-9 * std::max(1.0, es.eigenvalues().maxCoeff()));
        sym = es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
        llt.compute(sym);
    }
    return llt.matrixU();
}

Eigen::MatrixXd ToDense(const ceres::CRSMatrix& m)
{
    Eigen::MatrixXd d = Eigen::MatrixXd::Zero(m.num_rows, m.num_cols);
    for (int r = 0; r < m.num_rows; ++r)
        for (int k = m.rows[r]; k < m.rows[r + 1]; ++k)
            d(r, m.cols[k]) = m.values[k];
    return d;
}

bool AllFinite(const double* x, int n)
{
    for (int k = 0; k < n; ++k)
        if (!std::isfinite(x[k]))
            return false;
    return true;
}

ceres::Problem::Options ProblemOptions()
{
    ceres::Problem::Options o;
    o.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    return o;
}
}  // namespace

// ==================================================================================== ScanProblem
/// Ceres parameter blocks of state i (previous scan) and j (current scan) plus gravity.
/// Layout: q = [x y z w], p, sb = [v, bg, ba] (see factors/manifolds.hpp).
struct LioOptimizer::ScanProblem
{
    struct StateBlocks
    {
        double q[4], p[3], sb[9];

        void Set(const NavState& s)
        {
            q[0] = s.q.x(), q[1] = s.q.y(), q[2] = s.q.z(), q[3] = s.q.w();
            for (int k = 0; k < 3; ++k)
            {
                p[k] = s.p(k);
                sb[k] = s.v(k);
                sb[3 + k] = s.bg(k);
                sb[6 + k] = s.ba(k);
            }
        }
        NavState Get(double t) const
        {
            NavState s;
            s.t = t;
            s.q = Quat(q[3], q[0], q[1], q[2]).normalized();
            s.p = Vec3(p[0], p[1], p[2]);
            s.v = Vec3(sb[0], sb[1], sb[2]);
            s.bg = Vec3(sb[3], sb[4], sb[5]);
            s.ba = Vec3(sb[6], sb[7], sb[8]);
            return s;
        }
        Pose GetPose() const { return Pose(Quat(q[3], q[0], q[1], q[2]), Vec3(p[0], p[1], p[2])); }
        bool Finite() const { return AllFinite(q, 4) && AllFinite(p, 3) && AllFinite(sb, 9); }
    };

    ScanProblem(const std::vector<ImuInterval>& imu_, const NavState& state_i_, const Vec3& gravity_)
        : problem(ProblemOptions()), imu(imu_), state_i(state_i_), gravity_i(gravity_)
    {
    }

    void SetGravity(const Vec3& v)
    {
        for (int k = 0; k < 3; ++k)
            g[k] = v(k);
    }
    Vec3 Gravity() const { return Vec3(g[0], g[1], g[2]); }

    ceres::Problem problem;
    StateBlocks i, j;
    double g[3];
    ceres::ResidualBlockId lidar_block = nullptr;

    // inputs
    const std::vector<ImuInterval>& imu;
    const NavState state_i;  // previous estimate = mean of the prior
    const Vec3 gravity_i;

    // intermediate results
    ImuPreintegration pre;
    NavState pred;                    // IMU prediction of state j
    std::vector<PropagatedPose> seq;  // strapdown poses over the scan (deskew)
    std::vector<Vec3> body;           // deskewed source points, body frame at t_end
    LidarLinearization lin;           // last LiDAR linearization
    bool lidar_ok = false;
    bool solve_failed = false;
};

// ==================================================================================== interface
LioOptimizer::LioOptimizer(const SystemParams& params, std::unique_ptr<IResidualBuilder> residual)
    : params_(params), residual_(std::move(residual)), T_il_(Quat(params.est.extrinsic_R), params.est.extrinsic_t)
{
    if (!residual_)
        throw std::invalid_argument("LioOptimizer: residual builder must be set");
}

void LioOptimizer::ResetPrior()
{
    Eigen::Matrix<double, 15, 1> sig;
    const auto& e = params_.est;
    sig << Vec3::Constant(e.init_rot_sigma), Vec3::Constant(e.init_pos_sigma), Vec3::Constant(e.init_vel_sigma),
        Vec3::Constant(e.init_bg_sigma), Vec3::Constant(e.init_ba_sigma);
    prior_sqrt_info_.setZero();
    prior_sqrt_info_.topLeftCorner<15, 15>() = sig.cwiseInverse().asDiagonal();
    prior_sqrt_info_.bottomRightCorner<2, 2>() = Eigen::Matrix2d::Identity() / e.init_gravity_sigma;
}

ScanSolution LioOptimizer::Optimize(const Scan& scan, const std::vector<ImuInterval>& imu, const NavState& state_i,
                                    const Vec3& gravity, const ISubmap& map, FrontendTimings& tm, FrameResult& out)
{
    ScanProblem sp(imu, state_i, gravity);
    {
        ScopedTimer t(tm.deskew);
        PredictAndDeskew(scan, sp);
    }

    AddParameterBlocks(sp);
    AddPriorFactor(sp);
    AddImuFactor(sp);
    out.gravity_factor_used = AddGravityFactor(sp);
    Solve(scan, map, sp, tm, out);  // adds and refreshes the LiDAR factor
    {
        ScopedTimer t(tm.quality);
        EvaluateQuality(sp, out);
        Marginalize(sp, out);
    }

    ScanSolution sol;
    sol.state = sp.j.Get(scan.t_end);
    sol.gravity = sp.Gravity();
    sol.lidar_ok = sp.lidar_ok;
    sol.lidar = std::move(sp.lin);
    sol.trajectory = std::move(sp.seq);
    sol.body = std::move(sp.body);
    return sol;
}

// ==================================================================================== prediction
void LioOptimizer::PredictAndDeskew(const Scan& scan, ScanProblem& sp) const
{
    sp.pre = ImuPreintegration(sp.state_i.bg, sp.state_i.ba, params_.imu);
    sp.pre.IntegrateAll(sp.imu);
    sp.pred = sp.pre.Predict(sp.state_i, sp.gravity_i);
    sp.seq = Propagate(sp.state_i, sp.gravity_i, sp.imu);
    sp.body = DeskewPoints(scan.points, sp.seq, T_il_);

    sp.i.Set(sp.state_i);
    sp.j.Set(sp.pred);  // the prediction pre-transforms the points (initial guess)
    sp.SetGravity(sp.gravity_i);
}

// ==================================================================================== factors
void LioOptimizer::AddParameterBlocks(ScanProblem& sp) const
{
    static SO3LeftManifold so3;
    static S2Manifold s2;
    sp.problem.AddParameterBlock(sp.i.q, 4, &so3);
    sp.problem.AddParameterBlock(sp.j.q, 4, &so3);
    sp.problem.AddParameterBlock(sp.g, 3, &s2);
    if (!params_.est.estimate_gravity)
        sp.problem.SetParameterBlockConstant(sp.g);
}

/// 1/4: state i + gravity, from the previous marginalization
void LioOptimizer::AddPriorFactor(ScanProblem& sp) const
{
    const NavState& s = sp.state_i;
    PriorFactor::Vec9 sb0;
    sb0 << s.v, s.bg, s.ba;
    sp.problem.AddResidualBlock(new PriorFactor(s.q, s.p, sb0, sp.gravity_i, prior_sqrt_info_), nullptr,  //
                                sp.i.q, sp.i.p, sp.i.sb, sp.g);
}

/// 2/4: IMU preintegration i -> j (+ bias random walk)
void LioOptimizer::AddImuFactor(ScanProblem& sp) const
{
    const double dt = sp.pre.sum_dt;
    Mat15 cov = Mat15::Zero();
    cov.topLeftCorner<9, 9>() = sp.pre.cov;
    cov.block<3, 3>(9, 9) = Mat3::Identity() * params_.imu.gyro_bias_rw * params_.imu.gyro_bias_rw * dt;
    cov.block<3, 3>(12, 12) = Mat3::Identity() * params_.imu.accel_bias_rw * params_.imu.accel_bias_rw * dt;
    cov.diagonal().array() += 1e-12;
    sp.problem.AddResidualBlock(new ImuFactor(sp.pre, SqrtInfo<15>(cov.inverse())), nullptr,  //
                                sp.i.q, sp.i.p, sp.i.sb, sp.j.q, sp.j.p, sp.j.sb, sp.g);
}

/// 3/4: accelerometer as gravity sensor, only in low-dynamics intervals. Returns true if added.
bool LioOptimizer::AddGravityFactor(ScanProblem& sp) const
{
    const auto& e = params_.est;
    const double dt = sp.pre.sum_dt;
    if (!e.estimate_gravity || e.gravity_factor_sigma <= 0.0 || dt <= 0.0)
        return false;
    const NavState& s = sp.state_i;
    Vec3 f = Vec3::Zero(), w = Vec3::Zero();
    for (const auto& x : sp.imu)
        f += x.acc * x.dt, w += (x.gyr - s.bg) * x.dt;
    f /= dt;
    w /= dt;
    const double acc = (sp.pred.v - s.v).norm() / dt;
    if (acc >= e.gravity_factor_max_acc || w.norm() >= e.gravity_factor_max_gyro || s.v.norm() <= 0.0)
        return false;
    sp.problem.AddResidualBlock(new GravityFactor(f, e.gravity_factor_sigma), nullptr, sp.j.q, sp.j.sb, sp.g);
    return true;
}

/// 4/4: LiDAR, linearized at pose T. Replaces the one of the previous iteration; false if there are too
/// few correspondences or no information.
bool LioOptimizer::ReplaceLidarFactor(ScanProblem& sp, const LidarLinearization& lin, const Pose& T) const
{
    if (sp.lidar_block != nullptr)
    {
        sp.problem.RemoveResidualBlock(sp.lidar_block);
        sp.lidar_block = nullptr;
    }
    if (lin.n_pl + lin.n_pd < params_.match.min_correspondences)
        return false;
    LidarFactor* factor = LidarFactor::Create(T, lin.H, lin.g);
    if (factor == nullptr)
        return false;
    sp.lidar_block = sp.problem.AddResidualBlock(factor, nullptr, sp.j.q, sp.j.p);
    return true;
}

// ==================================================================================== solve
void LioOptimizer::Solve(const Scan& scan, const ISubmap& map, ScanProblem& sp, FrontendTimings& tm,
                         FrameResult& out) const
{
    ceres::Solver::Options sopt;
    sopt.linear_solver_type = ceres::DENSE_QR;
    sopt.max_num_iterations = params_.match.max_solver_iterations;
    sopt.num_threads = 1;
    sopt.minimizer_progress_to_stdout = false;
    sopt.logging_type = ceres::SILENT;

    const int passes = 1 + std::max(0, params_.est.redeskew_iterations);
    for (int pass = 0; pass < passes; ++pass)
    {
        if (pass > 0)
        {
            // Re-deskew with the refined start state (velocity / biases).
            ScopedTimer t(tm.deskew);
            sp.seq = Propagate(sp.i.Get(sp.state_i.t), sp.Gravity(), sp.imu);
            sp.body = DeskewPoints(scan.points, sp.seq, T_il_);
        }
        for (int it = 0; it < params_.match.max_outer_iterations; ++it)
        {
            const Pose Tj = sp.j.GetPose();
            {
                // per-point residuals / Jacobians -> H, g
                ScopedTimer t(tm.residual);
                sp.lin = residual_->Build(sp.body, Tj, map, true);
            }
            sp.lidar_ok = ReplaceLidarFactor(sp, sp.lin, Tj);
            ++out.outer_iterations;
            ceres::Solver::Summary summary;
            {
                ScopedTimer t(tm.matching);
                ceres::Solve(sopt, &sp.problem, &summary);
            }
            if (!summary.IsSolutionUsable())
                sp.solve_failed = true;
            out.solver_iterations += static_cast<int>(summary.iterations.size());
            out.final_cost = summary.final_cost;
            if (!sp.lidar_ok)
                return;
            const Pose d = Tj.Inverse() * sp.j.GetPose();
            if (LogQuat(d.q).norm() < params_.match.converge_rot && d.p.norm() < params_.match.converge_trans)
                break;
        }
    }
}

void LioOptimizer::EvaluateQuality(const ScanProblem& sp, FrameResult& out) const
{
    const LidarLinearization& lin = sp.lin;
    out.n_plane = lin.n_pl;
    out.n_dist = lin.n_pd;
    out.n_none = lin.n_none;
    out.alpha = lin.alpha;
    Eigen::SelfAdjointEigenSolver<Mat3> er(lin.H.topLeftCorner<3, 3>()), et(lin.H.bottomRightCorner<3, 3>());
    out.eig_min_rot = er.eigenvalues()(0);
    out.eig_min_trans = et.eigenvalues()(0);
    out.degenerate =
        !sp.lidar_ok || out.eig_min_rot < params_.match.min_eig_rot || out.eig_min_trans < params_.match.min_eig_trans;
}

// ==================================================================================== marginalization
void LioOptimizer::Marginalize(ScanProblem& sp, FrameResult& out)
{
    if (sp.solve_failed || !sp.j.Finite() || !AllFinite(sp.g, 3))
    {
        // Fall back to the IMU prediction and weaken the prior; nothing enters the map.
        sp.j.Set(sp.pred);
        sp.SetGravity(sp.gravity_i);
        prior_sqrt_info_ *= 0.3;
        sp.lidar_ok = false;
        out.degenerate = true;
        return;
    }

    // Linearize everything at the solution, Schur-complement state i out -> prior on [state j, gravity].
    ceres::Problem::EvaluateOptions eo;
    eo.parameter_blocks = {sp.i.q, sp.i.p, sp.i.sb, sp.j.q, sp.j.p, sp.j.sb};
    if (params_.est.estimate_gravity)
        eo.parameter_blocks.push_back(sp.g);
    ceres::CRSMatrix Jcrs;
    const bool eval_ok = sp.problem.Evaluate(eo, nullptr, nullptr, nullptr, &Jcrs);
    const Eigen::MatrixXd J = ToDense(Jcrs);
    const int n_expected = params_.est.estimate_gravity ? 32 : 30;
    if (!eval_ok || J.cols() != n_expected || !J.allFinite())
    {
        prior_sqrt_info_ *= 0.3;
        return;
    }
    const Eigen::MatrixXd H = J.transpose() * J;
    const int nr = static_cast<int>(H.rows()) - 15;
    Eigen::MatrixXd Hmm = H.topLeftCorner(15, 15);
    Hmm.diagonal().array() += 1e-9;
    const Eigen::MatrixXd Hmr = H.topRightCorner(15, nr);
    const Eigen::MatrixXd Hrr = H.bottomRightCorner(nr, nr);
    Eigen::MatrixXd Hm = Hrr - Hmr.transpose() * Hmm.ldlt().solve(Hmr);
    Hm = 0.5 * (Hm + Hm.transpose());
    Hm.diagonal().array() += 1e-9;
    const Eigen::MatrixXd cov = Hm.ldlt().solve(Eigen::MatrixXd::Identity(nr, nr));
    Mat17 cov17 = Mat17::Zero();
    if (nr == 17)
    {
        cov17 = cov;
        cov17.bottomRightCorner<2, 2>().diagonal().array() +=
            params_.est.gravity_rw * params_.est.gravity_rw * sp.pre.sum_dt;
    }
    else
    {
        cov17.topLeftCorner<15, 15>() = cov;
        cov17.bottomRightCorner<2, 2>().setIdentity();
    }
    cov17 = 0.5 * (cov17 + cov17.transpose());
    prior_sqrt_info_ = SqrtInfo<17>(Mat17(cov17.inverse()));
}

}  // namespace hch

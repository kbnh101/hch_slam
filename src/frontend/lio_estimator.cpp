#include "hch_slam/frontend/lio_estimator.hpp"

#include <ceres/ceres.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <stdexcept>
#include <unordered_map>

#include "hch_slam/common/factors.hpp"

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

// ==================================================================================== FrameProblem
/// Ceres parameter blocks of state i (previous scan) and j (current scan) plus gravity.
/// Layout: q = [x y z w], p, sb = [v, bg, ba].
struct LioEstimator::FrameProblem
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

    FrameProblem() : problem(ProblemOptions()) {}

    void SetGravity(const Vec3& v)
    {
        for (int k = 0; k < 3; ++k)
            g[k] = v(k);
    }
    Vec3 Gravity() const { return Vec3(g[0], g[1], g[2]); }

    ceres::Problem problem;
    StateBlocks i, j;
    double g[3];

    std::vector<ImuInterval> intervals;
    ImuPreintegration pre;
    NavState pred;                    // IMU prediction of state j
    std::vector<PropagatedPose> seq;  // strapdown poses over the scan (deskew)
    std::vector<Vec3> body;           // deskewed source points, body frame at t_end
    bool lidar_ok = false;
    bool solve_failed = false;
};

// ==================================================================================== setup / IMU
LioEstimator::LioEstimator(const SystemParams& params, LioComponents c)
    : params_(params),
      preprocessor_(std::move(c.preprocessor)),
      map_(std::move(c.submap)),
      residual_(std::move(c.residual)),
      kf_selector_(std::move(c.keyframe_selector)),
      T_il_(Quat(params.est.extrinsic_R), params.est.extrinsic_t),
      gravity_(0.0, 0.0, -params.imu.gravity)
{
    if (!preprocessor_ || !map_ || !residual_ || !kf_selector_)
        throw std::invalid_argument("LioEstimator: every LioComponents member must be set");
}

LioEstimator::~LioEstimator() = default;

void LioEstimator::AddImu(const ImuSample& s)
{
    std::lock_guard<std::mutex> lock(imu_mutex_);
    if (!imu_.empty() && s.t <= imu_.back().t)
        return;  // out of order / duplicate
    imu_.push_back(s);
    // keep ~30 s
    while (!imu_.empty() && imu_.front().t < s.t - 30.0)
        imu_.pop_front();
}

double LioEstimator::RequiredImuTime(const RawScan& raw) const
{
    return preprocessor_->EndTime(raw) + 1e-3;
}

double LioEstimator::LatestImuTime() const
{
    std::lock_guard<std::mutex> lock(imu_mutex_);
    return imu_.empty() ? -1e18 : imu_.back().t;
}

double LioEstimator::EarliestImuTime() const
{
    std::lock_guard<std::mutex> lock(imu_mutex_);
    return imu_.empty() ? 1e18 : imu_.front().t;
}

std::deque<ImuSample> LioEstimator::ImuSnapshot() const
{
    std::lock_guard<std::mutex> lock(imu_mutex_);
    return imu_;
}

void LioEstimator::RequestCorrection(int kf_id, const Pose& T_map)
{
    std::lock_guard<std::mutex> lock(correction_mutex_);
    pending_correction_ = std::make_pair(kf_id, T_map);
}

std::vector<Vec3> LioEstimator::Deskew(const Scan& scan, const std::vector<PropagatedPose>& seq) const
{
    std::vector<Vec3> out;
    out.reserve(scan.points.size());
    const Pose T_end_inv = Pose(seq.back().q, seq.back().p).Inverse();
    for (const Point& pt : scan.points)
    {
        const Pose T_t = InterpolatePose(seq, pt.t);
        out.push_back(T_end_inv * (T_t * (T_il_ * pt.p)));
    }
    return out;
}

// ==================================================================================== first scan
bool LioEstimator::Initialize(const Scan& scan, FrameResult& out)
{
    const std::deque<ImuSample> imu = ImuSnapshot();
    if (imu.empty() || imu.front().t > scan.t_begin || imu.back().t < scan.t_end)
        return false;

    NavState s0;
    s0.t = scan.t_begin;
    const auto nearest = std::min_element(imu.begin(), imu.end(), [&](const ImuSample& a, const ImuSample& b) {
        return std::abs(a.t - scan.t_begin) < std::abs(b.t - scan.t_begin);
    });
    if (params_.est.init_with_imu_orientation && nearest->has_orientation)
    {
        s0.q = nearest->orientation.normalized();
    }
    else
    {
        Vec3 acc = Vec3::Zero();
        int n = 0;
        for (const auto& s : imu)
            if (s.t <= scan.t_end)
            {
                acc += s.acc;
                ++n;
            }
        s0.q = Quat::FromTwoVectors(acc / std::max(n, 1), Vec3::UnitZ());
    }
    std::vector<ImuInterval> intervals;
    if (!BuildImuIntervals(imu, scan.t_begin, scan.t_end, intervals))
        return false;
    // Deskew with rotation only (velocity unknown yet).
    auto seq = Propagate(s0, gravity_, intervals);
    for (auto& s : seq)
    {
        s.p.setZero();
        s.v.setZero();
    }
    const Pose T_end(seq.back().q, seq.back().p);
    std::vector<Vec3> body = Deskew(scan, seq);

    state_ = NavState();
    state_.t = scan.t_end;
    state_.q = T_end.q;
    gravity_ = Vec3(0.0, 0.0, -params_.imu.gravity);

    Eigen::Matrix<double, 15, 1> sig;
    const auto& e = params_.est;
    sig << Vec3::Constant(e.init_rot_sigma), Vec3::Constant(e.init_pos_sigma), Vec3::Constant(e.init_vel_sigma),
        Vec3::Constant(e.init_bg_sigma), Vec3::Constant(e.init_ba_sigma);
    prior_sqrt_info_.setZero();
    prior_sqrt_info_.topLeftCorner<15, 15>() = sig.cwiseInverse().asDiagonal();
    prior_sqrt_info_.bottomRightCorner<2, 2>() = Eigen::Matrix2d::Identity() / e.init_gravity_sigma;

    std::vector<Vec3> world;
    world.reserve(body.size());
    for (const auto& p : body)
        world.push_back(T_end * p);
    map_->Update(world, T_end * T_il_.p);

    initialized_ = true;
    out = FrameResult();
    out.initialized_frame = true;
    out.frame = frame_count_++;
    out.state = state_;
    out.gravity = gravity_;
    out.T_orig = T_end;
    out.n_raw = scan.n_raw;
    out.n_filtered = scan.n_filtered;
    out.n_source = scan.points.size();
    out.world_points = std::move(world);
    out.labels.assign(out.world_points.size(), Correspondence::kNone);
    last_position_ = state_.p;
    MaybeKeyframe(body, out);
    return true;
}

// ==================================================================================== backend correction
void LioEstimator::ReceiveCorrection()
{
    std::optional<std::pair<int, Pose>> req;
    {
        std::lock_guard<std::mutex> lock(correction_mutex_);
        req.swap(pending_correction_);
    }
    if (!req)
        return;
    auto it = kf_local_.find(req->first);
    if (it == kf_local_.end())
        return;
    target_correction_ = req->second * it->second.Inverse();  // map <- local
    ++epoch_;
}

void LioEstimator::SmoothCorrection(double dt)
{
    // Move map_from_local toward the backend's transform about the current IMU position (not the
    // distant map origin), so the published pose changes smoothly.
    if (!target_correction_ || dt <= 0.0)
        return;
    const Pose& G = *target_correction_;
    const double tau = params_.est.correction_tau;
    const double gain = tau > 0.0 ? -std::expm1(-dt / tau) : 1.0;
    const Vec3 x = state_.p;
    const Vec3 current = map_from_local_ * x;
    const Vec3 target = G * x;
    map_from_local_.q = (map_from_local_.q * ExpQuat(gain * LogQuat(map_from_local_.q.conjugate() * G.q))).normalized();
    Vec3 step = gain * (target - current);
    const double max_speed = params_.est.correction_max_speed;
    if (max_speed > 0.0 && step.norm() > max_speed * dt)
        step *= max_speed * dt / step.norm();
    map_from_local_.p = current + step - map_from_local_.q * x;
}

// ==================================================================================== Process
bool LioEstimator::Process(const RawScan& raw, FrameResult& out)
{
    const double t_start = NowMs();
    ReceiveCorrection();
    FrontendTimings tm;

    // 1. point preprocessing
    Scan scan;
    {
        ScopedTimer t(tm.preprocess);
        scan = preprocessor_->Process(raw);
    }
    if (scan.points.size() < 100)
        return false;
    if (!initialized_)
    {
        const bool ok = Initialize(scan, out);
        if (ok)
        {
            out.time = tm;
            out.time.total = NowMs() - t_start;
        }
        return ok;
    }
    if (scan.t_end <= state_.t + 1e-4)
        return false;

    FrameProblem fp;
    if (!BuildImuIntervals(ImuSnapshot(), state_.t, scan.t_end, fp.intervals))
        return false;

    out = FrameResult();
    out.frame = frame_count_++;
    out.n_raw = scan.n_raw;
    out.n_filtered = scan.n_filtered;
    out.n_source = scan.points.size();

    // 2. IMU preintegration -> prediction (initial guess) + deskew
    PredictAndDeskew(scan, fp, tm);
    // 3. prior / IMU / gravity factors
    AddInertialFactors(fp, out);
    // 4. residuals + matching (re-association loop)
    const LidarLinearization lin = Match(scan, fp, tm, out);
    // 5. matching quality, marginalization
    {
        ScopedTimer t(tm.quality);
        EvaluateQuality(lin, fp.lidar_ok, out);
        Marginalize(fp, out);
    }
    const double dt = scan.t_end - state_.t;
    CommitState(fp, scan.t_end);
    SmoothCorrection(dt);
    HessianDiagonals(lin, out);
    // 6. submap
    {
        ScopedTimer t(tm.map);
        UpdateMap(fp.body, fp.lidar_ok, out);
    }
    out.labels = lin.labels;
    out.state = state_;
    out.state.q = (map_from_local_.q * state_.q).normalized();
    out.state.p = map_from_local_ * state_.p;
    out.state.v = map_from_local_.q * state_.v;
    out.gravity = map_from_local_.q * gravity_;
    out.T_orig = Pose(state_.q, state_.p);
    out.map_from_local = map_from_local_;
    out.epoch = epoch_;
    // 7. keyframe
    {
        ScopedTimer t(tm.keyframe);
        MaybeKeyframe(fp.body, out);
    }
    out.time = tm;
    out.time.total = NowMs() - t_start;
    return true;
}

void LioEstimator::PredictAndDeskew(const Scan& scan, FrameProblem& fp, FrontendTimings& tm) const
{
    ScopedTimer t(tm.deskew);
    fp.pre = ImuPreintegration(state_.bg, state_.ba, params_.imu);
    fp.pre.IntegrateAll(fp.intervals);
    fp.pred = fp.pre.Predict(state_, gravity_);
    fp.seq = Propagate(state_, gravity_, fp.intervals);
    fp.body = Deskew(scan, fp.seq);

    fp.i.Set(state_);
    fp.j.Set(fp.pred);  // the prediction pre-transforms the points (initial guess)
    fp.SetGravity(gravity_);
}

void LioEstimator::AddInertialFactors(FrameProblem& fp, FrameResult& out) const
{
    static SO3LeftManifold so3;
    static S2Manifold s2;
    ceres::Problem& problem = fp.problem;
    problem.AddParameterBlock(fp.i.q, 4, &so3);
    problem.AddParameterBlock(fp.j.q, 4, &so3);
    problem.AddParameterBlock(fp.g, 3, &s2);

    // joint state + gravity prior (from the previous marginalization)
    Eigen::Matrix<double, 9, 1> sb0;
    sb0 << state_.v, state_.bg, state_.ba;
    problem.AddResidualBlock(StateGravityPriorFactor::Create(state_.q, state_.p, sb0, gravity_, prior_sqrt_info_),
                             nullptr, fp.i.q, fp.i.p, fp.i.sb, fp.g);

    // IMU preintegration (+ bias random walk)
    const double dt = fp.pre.sum_dt;
    Mat15 imu_cov = Mat15::Zero();
    imu_cov.topLeftCorner<9, 9>() = fp.pre.cov;
    imu_cov.block<3, 3>(9, 9) = Mat3::Identity() * params_.imu.gyro_bias_rw * params_.imu.gyro_bias_rw * dt;
    imu_cov.block<3, 3>(12, 12) = Mat3::Identity() * params_.imu.accel_bias_rw * params_.imu.accel_bias_rw * dt;
    imu_cov.diagonal().array() += 1e-12;
    const Mat15 imu_S = SqrtInfo<15>(imu_cov.inverse());
    problem.AddResidualBlock(ImuFactor::Create(fp.pre, imu_S), nullptr, fp.i.q, fp.i.p, fp.i.sb, fp.j.q, fp.j.p,
                             fp.j.sb, fp.g);

    const auto& e = params_.est;
    if (!e.estimate_gravity)
    {
        problem.SetParameterBlockConstant(fp.g);
        return;
    }
    // Gravity factor: accelerometer as gravity sensor in low-dynamics intervals.
    if (e.gravity_factor_sigma <= 0.0 || dt <= 0.0)
        return;
    Vec3 f = Vec3::Zero(), w = Vec3::Zero();
    for (const auto& x : fp.intervals)
        f += x.acc * x.dt, w += (x.gyr - state_.bg) * x.dt;
    f /= dt;
    w /= dt;
    const double acc = (fp.pred.v - state_.v).norm() / dt;
    if (acc < e.gravity_factor_max_acc && w.norm() < e.gravity_factor_max_gyro && state_.v.norm() > 0.0)
    {
        problem.AddResidualBlock(GravityFactor::Create(f, e.gravity_factor_sigma), nullptr, fp.j.q, fp.j.sb, fp.g);
        out.gravity_factor_used = true;
    }
}

LidarLinearization LioEstimator::Match(const Scan& scan, FrameProblem& fp, FrontendTimings& tm, FrameResult& out) const
{
    ceres::Solver::Options sopt;
    sopt.linear_solver_type = ceres::DENSE_QR;
    sopt.max_num_iterations = params_.match.max_solver_iterations;
    sopt.num_threads = 1;
    sopt.minimizer_progress_to_stdout = false;
    sopt.logging_type = ceres::SILENT;

    LidarLinearization lin;
    ceres::ResidualBlockId lidar_block = nullptr;
    fp.lidar_ok = false;
    int total_outer = 0;
    const int passes = 1 + std::max(0, params_.est.redeskew_iterations);
    for (int pass = 0; pass < passes; ++pass)
    {
        if (pass > 0)
        {
            // Re-deskew with the refined start state (velocity / biases).
            ScopedTimer t(tm.deskew);
            fp.seq = Propagate(fp.i.Get(state_.t), fp.Gravity(), fp.intervals);
            fp.body = Deskew(scan, fp.seq);
        }
        for (int it = 0; it < params_.match.max_outer_iterations; ++it)
        {
            const Pose Tj = fp.j.GetPose();
            {
                ScopedTimer t(tm.residual);
                lin = residual_->Build(fp.body, Tj, *map_, true);
            }
            ++total_outer;
            if (lidar_block != nullptr)
            {
                fp.problem.RemoveResidualBlock(lidar_block);
                lidar_block = nullptr;
            }
            const bool enough = lin.n_pl + lin.n_pd >= params_.match.min_correspondences;
            ceres::CostFunction* cf = enough ? LidarAggregateFactor::Create(Tj, lin.H, lin.g) : nullptr;
            fp.lidar_ok = cf != nullptr;
            if (fp.lidar_ok)
                lidar_block = fp.problem.AddResidualBlock(cf, nullptr, fp.j.q, fp.j.p);
            ceres::Solver::Summary summary;
            {
                ScopedTimer t(tm.matching);
                ceres::Solve(sopt, &fp.problem, &summary);
            }
            if (!summary.IsSolutionUsable())
                fp.solve_failed = true;
            out.solver_iterations += static_cast<int>(summary.iterations.size());
            out.final_cost = summary.final_cost;
            if (!fp.lidar_ok)
                break;
            const Pose d = Tj.Inverse() * fp.j.GetPose();
            if (LogQuat(d.q).norm() < params_.match.converge_rot && d.p.norm() < params_.match.converge_trans)
                break;
        }
        if (!fp.lidar_ok)
            break;
    }
    out.outer_iterations = total_outer;
    return lin;
}

void LioEstimator::EvaluateQuality(const LidarLinearization& lin, bool lidar_ok, FrameResult& out) const
{
    out.n_plane = lin.n_pl;
    out.n_dist = lin.n_pd;
    out.n_none = lin.n_none;
    out.alpha = lin.alpha;
    Eigen::SelfAdjointEigenSolver<Mat3> er(lin.H.topLeftCorner<3, 3>()), et(lin.H.bottomRightCorner<3, 3>());
    out.eig_min_rot = er.eigenvalues()(0);
    out.eig_min_trans = et.eigenvalues()(0);
    out.degenerate =
        !lidar_ok || out.eig_min_rot < params_.match.min_eig_rot || out.eig_min_trans < params_.match.min_eig_trans;
}

void LioEstimator::Marginalize(FrameProblem& fp, FrameResult& out)
{
    if (fp.solve_failed || !fp.j.Finite() || !AllFinite(fp.g, 3))
    {
        // Fall back to the IMU prediction and weaken the prior; nothing enters the map.
        fp.j.Set(fp.pred);
        fp.SetGravity(gravity_);
        prior_sqrt_info_ *= 0.3;
        fp.lidar_ok = false;
        out.degenerate = true;
        return;
    }

    // Linearize everything at the solution, Schur-complement state i out -> prior on [state j, gravity].
    ceres::Problem::EvaluateOptions eo;
    eo.parameter_blocks = {fp.i.q, fp.i.p, fp.i.sb, fp.j.q, fp.j.p, fp.j.sb};
    if (params_.est.estimate_gravity)
        eo.parameter_blocks.push_back(fp.g);
    ceres::CRSMatrix Jcrs;
    const bool eval_ok = fp.problem.Evaluate(eo, nullptr, nullptr, nullptr, &Jcrs);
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
            params_.est.gravity_rw * params_.est.gravity_rw * fp.pre.sum_dt;
    }
    else
    {
        cov17.topLeftCorner<15, 15>() = cov;
        cov17.bottomRightCorner<2, 2>().setIdentity();
    }
    cov17 = 0.5 * (cov17 + cov17.transpose());
    prior_sqrt_info_ = SqrtInfo<17>(Mat17(cov17.inverse()));
}

void LioEstimator::CommitState(const FrameProblem& fp, double t_end)
{
    state_ = fp.j.Get(t_end);
    gravity_ = fp.Gravity();
    travelled_ += (state_.p - last_position_).norm();
    last_position_ = state_.p;
}

void LioEstimator::UpdateMap(const std::vector<Vec3>& body, bool lidar_ok, FrameResult& out)
{
    const Pose Tj(state_.q, state_.p);  // local frame
    out.world_points.reserve(body.size());
    for (const auto& p : body)
        out.world_points.push_back(Tj * p);
    // Do not let a LiDAR-less (IMU-only) frame pollute the map.
    if (lidar_ok)
        map_->Update(out.world_points, Tj * T_il_.p);
    for (auto& p : out.world_points)  // outputs are in the map frame
        p = map_from_local_ * p;
}

// ==================================================================================== outputs
void LioEstimator::HessianDiagonals(const LidarLinearization& lin, FrameResult& out) const
{
    const Vec3 up = (-gravity_).normalized();
    Vec3 fwd = state_.v - up * up.dot(state_.v);
    if (fwd.norm() < 0.5)
        fwd = state_.q * Vec3::UnitX(), fwd -= up * up.dot(fwd);
    fwd.normalize();
    const Vec3 lat = up.cross(fwd);
    Mat3 A;
    A << fwd, lat, up;
    Mat6 Ab = Mat6::Zero();
    Ab.block<3, 3>(0, 0) = A;
    Ab.block<3, 3>(3, 3) = A;
    out.hdiag_pl = (Ab.transpose() * lin.H_pl * Ab).diagonal();
    out.hdiag_pd = (Ab.transpose() * lin.H_pd * Ab).diagonal();
    const Mat6 Hall = lin.alpha * lin.H_pl + (1.0 - lin.alpha) * lin.H_pd;
    out.hdiag_all = (Ab.transpose() * Hall * Ab).diagonal();
}

void LioEstimator::MaybeKeyframe(const std::vector<Vec3>& body, FrameResult& out)
{
    const Pose T(state_.q, state_.p);
    if (have_kf_ && !kf_selector_->IsKeyframe(last_kf_pose_, last_kf_time_, T, state_.t, out.degenerate))
        return;
    Keyframe kf;
    kf.id = next_kf_id_++;
    kf.frame = out.frame;
    kf.stamp = state_.t;
    kf.T_odom = T;
    kf.T_orig = T;
    kf.T_rel_prev = have_kf_ ? last_kf_pose_.Inverse() * T : Pose();
    kf.epoch = epoch_;
    kf.travelled = travelled_;
    kf.degenerate = out.degenerate;
    // downsampled body cloud (loop detection, maps)
    const double inv = 1.0 / params_.kf.cloud_voxel;
    std::unordered_map<VoxelKey, Vec3, VoxelKeyHash> cells;
    for (const auto& p : body)
        cells.emplace(ToKey(p, inv), p);
    auto cloud = std::make_shared<std::vector<Vec3f>>();
    cloud->reserve(cells.size());
    for (auto& kv : cells)
        cloud->push_back(kv.second.cast<float>());
    kf.cloud = cloud;
    kf_local_[kf.id] = T;
    have_kf_ = true;
    last_kf_pose_ = T;
    last_kf_time_ = state_.t;
    out.keyframe = std::move(kf);
}

}  // namespace hch

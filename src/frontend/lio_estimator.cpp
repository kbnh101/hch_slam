#include "hch_slam/frontend/lio_estimator.hpp"

#include <Eigen/Eigenvalues>
#include <stdexcept>
#include <unordered_map>

namespace hch
{
// ==================================================================================== setup / IMU
LioEstimator::LioEstimator(const SystemParams& params, LioComponents c)
    : params_(params),
      preprocessor_(std::move(c.preprocessor)),
      map_(std::move(c.submap)),
      kf_selector_(std::move(c.keyframe_selector)),
      optimizer_(params, std::move(c.residual)),
      T_il_(Quat(params.est.extrinsic_R), params.est.extrinsic_t),
      gravity_(0.0, 0.0, -params.imu.gravity)
{
    if (!preprocessor_ || !map_ || !kf_selector_)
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
    std::vector<Vec3> body = DeskewPoints(scan.points, seq, T_il_);

    state_ = NavState();
    state_.t = scan.t_end;
    state_.q = T_end.q;
    gravity_ = Vec3(0.0, 0.0, -params_.imu.gravity);

    optimizer_.ResetPrior();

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
    MaybeKeyframe(scan, seq, body, out);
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

    std::vector<ImuInterval> intervals;
    if (!BuildImuIntervals(ImuSnapshot(), state_.t, scan.t_end, intervals))
        return false;

    out = FrameResult();
    out.frame = frame_count_++;
    out.n_raw = scan.n_raw;
    out.n_filtered = scan.n_filtered;
    out.n_source = scan.points.size();

    // 2. IMU prediction, deskew, Ceres problem, marginalization
    ScanSolution sol = optimizer_.Optimize(scan, intervals, state_, gravity_, *map_, tm, out);
    const double dt = scan.t_end - state_.t;
    CommitState(sol);
    SmoothCorrection(dt);
    HessianDiagonals(sol.lidar, out);
    // 3. submap
    {
        ScopedTimer t(tm.map);
        UpdateMap(sol.body, sol.lidar_ok, out);
    }
    out.labels = std::move(sol.lidar.labels);
    out.state = state_;
    out.state.q = (map_from_local_.q * state_.q).normalized();
    out.state.p = map_from_local_ * state_.p;
    out.state.v = map_from_local_.q * state_.v;
    out.gravity = map_from_local_.q * gravity_;
    out.T_orig = Pose(state_.q, state_.p);
    out.map_from_local = map_from_local_;
    out.epoch = epoch_;
    // 4. keyframe
    {
        ScopedTimer t(tm.keyframe);
        MaybeKeyframe(scan, sol.trajectory, sol.body, out);
    }
    out.time = tm;
    out.time.total = NowMs() - t_start;
    return true;
}

void LioEstimator::CommitState(const ScanSolution& sol)
{
    state_ = sol.state;
    gravity_ = sol.gravity;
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

void LioEstimator::MaybeKeyframe(const Scan& scan, const std::vector<PropagatedPose>& seq,
                                 const std::vector<Vec3>& body, FrameResult& out)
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
    // downsampled body cloud (loop detection, BA)
    const double inv = 1.0 / params_.kf.cloud_voxel;
    std::unordered_map<VoxelKey, Vec3, VoxelKeyHash> cells;
    for (const auto& p : body)
        cells.emplace(ToKey(p, inv), p);
    auto cloud = std::make_shared<std::vector<Vec3f>>();
    cloud->reserve(cells.size());
    for (auto& kv : cells)
        cloud->push_back(kv.second.cast<float>());
    kf.cloud = cloud;
    // full-density body cloud (global map); the consumer downsamples it
    auto dense = std::make_shared<std::vector<Vec3f>>();
    dense->reserve(scan.filtered.size());
    for (const Vec3& p : DeskewPoints(scan.filtered, seq, T_il_))
        dense->push_back(p.cast<float>());
    out.keyframe_dense = std::move(dense);
    kf_local_[kf.id] = T;
    have_kf_ = true;
    last_kf_pose_ = T;
    last_kf_time_ = state_.t;
    out.keyframe = std::move(kf);
}

}  // namespace hch

#include "hch_slam/backend/pose_graph_backend.hpp"

#include <ceres/ceres.h>

#include <array>
#include <chrono>
#include <sstream>

#include "hch_slam/factors/relative_pose_factor.hpp"

namespace hch
{
namespace
{
double WallNow()
{
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

PoseGraphBackend::PoseGraphBackend(const SystemParams& params, std::unique_ptr<IWindowRefiner> refiner)
    : params_(params), refiner_(std::move(refiner))
{
}

void PoseGraphBackend::SetCorrectionCallback(CorrectionCallback cb)
{
    std::lock_guard<std::mutex> lock(callback_mutex_);
    on_correction_ = std::move(cb);
}

PoseGraphBackend::~PoseGraphBackend()
{
    Stop();
}

void PoseGraphBackend::Start()
{
    running_ = true;
    thread_ = std::thread(&PoseGraphBackend::Run, this);
}

void PoseGraphBackend::Stop()
{
    if (!running_.exchange(false))
        return;
    cv_.notify_all();
    flush_cv_.notify_all();
    if (thread_.joinable())
        thread_.join();
}

void PoseGraphBackend::AddKeyframe(const Keyframe& kf)
{
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        kf_queue_.push_back(kf);
    }
    cv_.notify_one();
}

void PoseGraphBackend::AddLoop(const LoopConstraint& loop)
{
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        loop_queue_.push_back(loop);
    }
    cv_.notify_one();
}

void PoseGraphBackend::Flush()
{
    std::unique_lock<std::mutex> lock(queue_mutex_);
    if (!running_)
        return;
    flush_requested_ = true;
    flush_done_ = false;
    cv_.notify_all();
    flush_cv_.wait(lock, [&] { return flush_done_ || !running_; });
}

bool PoseGraphBackend::GetPoses(const std::vector<int>& ids, std::vector<Pose>& T) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    T.clear();
    for (int id : ids)
    {
        auto it = index_.find(id);
        if (it == index_.end())
            return false;
        T.push_back(NodePose(nodes_[it->second]));
    }
    return true;
}

bool PoseGraphBackend::GetPose(int id, Pose& T, double& travelled) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(id);
    if (it == index_.end())
        return false;
    T = NodePose(nodes_[it->second]);
    travelled = nodes_[it->second].kf.travelled;
    return true;
}

GraphSnapshot PoseGraphBackend::Snapshot() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    GraphSnapshot s;
    s.version = version_;
    for (const Node& n : nodes_)
    {
        s.ids.push_back(n.kf.id);
        s.poses.push_back(NodePose(n));
        s.stamps.push_back(n.kf.stamp);
    }
    for (const Edge& e : edges_)
        (e.loop ? s.loop_edges : s.lio_edges).emplace_back(e.i, e.j);
    return s;
}

std::vector<Keyframe> PoseGraphBackend::Keyframes() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Keyframe> out;
    for (const Node& n : nodes_)
        out.push_back(n.kf);
    return out;
}

std::vector<BackendEvent> PoseGraphBackend::Events() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return events_;
}

int PoseGraphBackend::NumLoops() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return num_loops_;
}

void PoseGraphBackend::Log(const std::string& ev, double ms, const std::string& info)
{
    std::lock_guard<std::mutex> lock(mutex_);
    events_.push_back({WallNow(), ev, ms, static_cast<int>(nodes_.size()), num_loops_, info});
}

void PoseGraphBackend::SetNodePose(Node& n, const Pose& T)
{
    n.q[0] = T.q.x(), n.q[1] = T.q.y(), n.q[2] = T.q.z(), n.q[3] = T.q.w();
    n.p[0] = T.p.x(), n.p[1] = T.p.y(), n.p[2] = T.p.z();
}

Mat6 PoseGraphBackend::LioSqrtInfo(const Pose& rel, bool degenerate) const
{
    const auto& b = params_.backend;
    const double d = rel.p.norm();
    double st = b.lio_sigma_trans + b.lio_sigma_trans_per_m * d;
    double sr = b.lio_sigma_rot + b.lio_sigma_rot_per_m * d;
    if (degenerate)
        st *= 5.0, sr *= 5.0;
    Vec6 s;
    s << Vec3::Constant(1.0 / sr), Vec3::Constant(1.0 / st);
    return s.asDiagonal();
}

void PoseGraphBackend::Run()
{
    while (running_)
    {
        std::deque<Keyframe> kfs;
        std::deque<LoopConstraint> loops;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            cv_.wait_for(lock, std::chrono::milliseconds(100), [&] {
                return !running_ || !kf_queue_.empty() || !loop_queue_.empty() || flush_requested_;
            });
            kfs.swap(kf_queue_);
            loops.swap(loop_queue_);
            if (kfs.empty() && loops.empty() && flush_requested_)
            {
                lock.unlock();
                if (num_loops_ > 0)
                    OptimizeGraph();
                lock.lock();
                flush_requested_ = false;
                flush_done_ = true;
                flush_cv_.notify_all();
                continue;
            }
        }
        if (kfs.empty() && loops.empty())
            continue;
        for (const Keyframe& kf : kfs)
            Integrate(kf);
        // Plane BA on the newest keyframes, then the loops; one correction to the frontend.
        bool moved = false;
        if (refiner_ && !kfs.empty() && since_refine_ >= params_.backend.ba_every && nodes_.size() >= 2)
        {
            RunWindowRefinement();
            since_refine_ = 0;
            moved = true;
        }
        // A loop can arrive before its query keyframe (separate threads): keep it until then.
        pending_loops_.insert(pending_loops_.end(), loops.begin(), loops.end());
        bool loop_added = false;
        for (auto it = pending_loops_.begin(); it != pending_loops_.end();)
        {
            if (index_.count(it->cand_id) && index_.count(it->query_id))
            {
                IntegrateLoop(*it);
                loop_added = true;
                it = pending_loops_.erase(it);
            }
            else
                ++it;
        }
        if (loop_added)
        {
            OptimizeGraph();
            moved = true;
        }
        if (moved)
            SendCorrection();
    }
}

void PoseGraphBackend::Integrate(const Keyframe& kf)
{
    Node n;
    n.kf = kf;
    Edge e{};
    bool has_edge = false;
    if (nodes_.empty())
    {
        SetNodePose(n, kf.T_odom);
    }
    else
    {
        const Node& prev = nodes_.back();
        SetNodePose(n, NodePose(prev) * kf.T_rel_prev);
        const Mat6 S = LioSqrtInfo(kf.T_rel_prev, kf.degenerate);
        e = {prev.kf.id, kf.id, kf.T_rel_prev, S, false, kf.T_rel_prev, S};
        has_edge = true;
    }
    if (refiner_)
        n.features = refiner_->Prepare(kf);
    std::lock_guard<std::mutex> lock(mutex_);
    index_[kf.id] = static_cast<int>(nodes_.size());
    nodes_.push_back(n);
    if (has_edge)
        edges_.push_back(e);
    ++since_refine_;
}

void PoseGraphBackend::IntegrateLoop(const LoopConstraint& lc)
{
    Vec6 s;
    s << Vec3::Constant(1.0 / lc.sigma_rot), Vec3::Constant(1.0 / lc.sigma_trans);
    std::lock_guard<std::mutex> lock(mutex_);
    edges_.push_back({lc.cand_id, lc.query_id, lc.T_ij, Mat6(s.asDiagonal()), true, lc.T_ij, Mat6(s.asDiagonal())});
    ++num_loops_;
}

void PoseGraphBackend::OptimizeGraph()
{
    const double t0 = NowMs();
    // Only this thread writes nodes_/edges_, so reading without the lock is safe here.
    std::vector<std::array<double, 7>> x(nodes_.size());
    for (std::size_t k = 0; k < nodes_.size(); ++k)
    {
        std::copy(nodes_[k].q, nodes_[k].q + 4, x[k].begin());
        std::copy(nodes_[k].p, nodes_[k].p + 3, x[k].begin() + 4);
    }
    ceres::Problem::Options popt;
    popt.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(popt);
    static SO3LeftManifold so3;
    for (auto& v : x)
    {
        problem.AddParameterBlock(v.data(), 4, &so3);
        problem.AddParameterBlock(v.data() + 4, 3);
    }
    problem.SetParameterBlockConstant(x[0].data());
    problem.SetParameterBlockConstant(x[0].data() + 4);
    for (const Edge& e : edges_)
    {
        auto& a = x[index_.at(e.i)];
        auto& b = x[index_.at(e.j)];
        ceres::LossFunction* loss = e.loop ? new ceres::HuberLoss(params_.backend.loop_huber) : nullptr;
        problem.AddResidualBlock(new RelativePoseFactor(e.meas, e.sqrt_info), loss, a.data(), a.data() + 4, b.data(),
                                 b.data() + 4);
    }
    ceres::Solver::Options opt;
    opt.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    opt.max_num_iterations = params_.backend.graph_iterations;
    opt.num_threads = 4;
    opt.logging_type = ceres::SILENT;
    ceres::Solver::Summary summary;
    ceres::Solve(opt, &problem, &summary);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (std::size_t k = 0; k < nodes_.size() && k < x.size(); ++k)
        {
            std::copy(x[k].begin(), x[k].begin() + 4, nodes_[k].q);
            std::copy(x[k].begin() + 4, x[k].end(), nodes_[k].p);
        }
        ++version_;
    }
    std::ostringstream info;
    info << "iters=" << summary.iterations.size() << " cost=" << summary.initial_cost << "->" << summary.final_cost;
    Log("pgo", NowMs() - t0, info.str());
}

void PoseGraphBackend::RunWindowRefinement()
{
    const double t0 = NowMs();
    const int N = static_cast<int>(nodes_.size());
    const int W = std::min(params_.backend.ba_window, N);
    const int first = N - W;

    // Only this thread writes nodes_/edges_, so reading without the lock is safe here.
    std::vector<WindowFrame> frames(W);
    for (int k = 0; k < W; ++k)
        frames[k] = {nodes_[first + k].kf.id, NodePose(nodes_[first + k]), nodes_[first + k].features};
    std::vector<WindowPrior> priors;
    for (const Edge& e : edges_)
    {
        if (e.loop)
            continue;
        const int a = index_.at(e.i) - first, b = index_.at(e.j) - first;
        if (a >= 0 && b >= 0 && a < W && b < W)
            priors.push_back({a, b, e.meas_lio, e.sqrt_info_lio});
    }

    const WindowResult res = refiner_->Refine(frames, priors);
    if (!res.accepted || static_cast<int>(res.poses.size()) != W)
    {
        if (!res.info.empty())
            Log("ba", NowMs() - t0, res.info);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int k = 0; k < W; ++k)
            SetNodePose(nodes_[first + k], res.poses[k]);
        for (Edge& e : edges_)
        {
            if (e.loop)
                continue;
            const int a = index_.at(e.i) - first, b = index_.at(e.j) - first;
            if (a < 0 || b < 0 || a >= W || b >= W)
                continue;
            e.meas = res.poses[a].Inverse() * res.poses[b];  // information stays the LIO one (no double counting)
        }
        ++version_;
    }
    Log("ba", NowMs() - t0, res.info);
}

void PoseGraphBackend::SendCorrection()
{
    int id;
    Pose T;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (nodes_.empty())
            return;
        id = nodes_.back().kf.id;
        T = NodePose(nodes_.back());
    }
    if (!params_.correct_frontend)
        return;
    std::lock_guard<std::mutex> lock(callback_mutex_);
    if (on_correction_)
        on_correction_(id, T);
}

}  // namespace hch

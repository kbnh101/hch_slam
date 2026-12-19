#include "hch_slam/backend/btc_loop_detector.hpp"

#include <chrono>

namespace hch
{
namespace
{
double WallNow()
{
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

double RotDiff(const Pose& a, const Pose& b)
{
    return LogQuat(a.q.conjugate() * b.q).norm();
}
}  // namespace

BtcLoopDetector::BtcLoopDetector(const SystemParams& params, IBackend* backend) : params_(params), backend_(backend)
{
}

BtcLoopDetector::~BtcLoopDetector()
{
    Stop();
}

void BtcLoopDetector::Start()
{
    running_ = true;
    thread_ = std::thread(&BtcLoopDetector::Run, this);
}

void BtcLoopDetector::Stop()
{
    if (!running_.exchange(false))
        return;
    cv_.notify_all();
    if (thread_.joinable())
        thread_.join();
}

void BtcLoopDetector::AddKeyframe(const Keyframe& kf)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(kf);
    }
    cv_.notify_one();
}

void BtcLoopDetector::Flush()
{
    for (;;)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!running_ || (queue_.empty() && busy_ == 0))
                return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

std::vector<LoopRecord> BtcLoopDetector::Records() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return records_;
}

void BtcLoopDetector::Run()
{
    while (running_)
    {
        Keyframe kf;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for(lock, std::chrono::milliseconds(100), [&] { return !running_ || !queue_.empty(); });
            if (queue_.empty())
                continue;
            kf = queue_.front();
            queue_.pop_front();
            ++busy_;
        }
        Process(kf);
        --busy_;
    }
}

void BtcLoopDetector::Process(const Keyframe& kf)
{
    const double t0 = NowMs();
    Entry q;
    q.id = kf.id;
    q.stamp = kf.stamp;
    q.T = kf.T_orig;
    if (kf.cloud)
        q.desc = DescribeBtc(*kf.cloud, params_.btc);
    if (params_.loop.enable)
    {
        LoopRecord rec;
        const bool found = Recognize(params_.loop, db_, q, rec);
        if (found && backend_ != nullptr)
            backend_->AddLoop({rec.cand_id, rec.query_id, rec.T, params_.loop.loop_sigma_trans, params_.loop.loop_sigma_rot});
        if (rec.cand_id >= 0)
        {
            rec.wall = WallNow();
            std::lock_guard<std::mutex> lock(mutex_);
            records_.push_back(rec);
        }
    }
    db_.push_back(std::move(q));
    last_ms_ = NowMs() - t0;
}

bool BtcLoopDetector::Recognize(const LoopParams& p, const std::vector<Entry>& db, const Entry& query, LoopRecord& rec)
{
    rec = LoopRecord();
    if (query.desc.triangles.empty())
        return false;
    // stage reached by the most promising rejected candidate (for diagnostics)
    int reject_stage = -1;
    auto note_reject = [&](const Entry& ref, int stage, int votes, const char* reason, double overlap) {
        if (stage < reject_stage || (stage == reject_stage && votes <= rec.votes))
            return;
        reject_stage = stage;
        rec.query_id = query.id;
        rec.cand_id = ref.id;
        rec.query_stamp = query.stamp;
        rec.cand_stamp = ref.stamp;
        rec.votes = votes;
        rec.tri_inliers = 0;
        rec.plane_overlap = overlap;
        rec.reason = reason;
        rec.accepted = false;
    };

    double best_score = p.min_overlap;
    bool found = false;
    LoopRecord winner;
    const int n = static_cast<int>(db.size());
    for (int i = 0; i + p.min_index_gap < n; ++i)
    {
        const Entry& ref = db[i];
        const Pose expected = ref.T.Inverse() * query.T;  // query in ref, by odometry
        if (expected.p.norm() > p.search_radius)
            continue;
        const auto votes = MatchTriangles(query.desc, ref.desc, p.side_tolerance, p.bit_similarity);
        const int n_votes = static_cast<int>(votes.size());
        if (n_votes < p.min_votes)
        {
            if (n_votes > 0)
                note_reject(ref, 0, n_votes, "votes", 0.0);
            continue;
        }
        // RANSAC: single-triangle hypotheses consistent with odometry (cheap gate on all of them),
        // at most ~80 of those scored by vertex agreement over all votes
        std::vector<Pose> hypotheses;
        for (const auto& v : votes)
        {
            const Pose T = AlignTriangles(*v.query, *v.ref);
            if (RotDiff(expected, T) <= p.prior_max_rot && (expected.p - T.p).norm() <= p.prior_max_trans &&
                T.p.norm() <= p.max_offset)
                hypotheses.push_back(T);
        }
        int support = 2;
        Pose best;
        for (std::size_t k = 0; k < hypotheses.size(); k += 1 + hypotheses.size() / 80)
        {
            const Pose& T = hypotheses[k];
            int inliers = 0;
            for (const auto& v : votes)
            {
                bool ok = true;
                for (int j = 0; j < 3 && ok; ++j)
                    ok = (T * v.query->v[j].p - v.ref->v[j].p).norm() <= p.vertex_inlier_dist;
                inliers += ok;
            }
            if (inliers > support)
            {
                support = inliers;
                best = T;
            }
        }
        if (support < p.min_votes)
        {
            note_reject(ref, 1, n_votes, "triangle_ransac", 0.0);
            continue;
        }
        // least-squares refit on all inlier vertices (one triangle is quantized to the 1 m grid)
        {
            std::vector<Vec3> src, dst;
            for (const auto& v : votes)
            {
                bool ok = true;
                for (int j = 0; j < 3 && ok; ++j)
                    ok = (best * v.query->v[j].p - v.ref->v[j].p).norm() <= p.vertex_inlier_dist;
                if (ok)
                    for (int j = 0; j < 3; ++j)
                        src.push_back(v.query->v[j].p), dst.push_back(v.ref->v[j].p);
            }
            Pose refit;
            if (FitRigid(src, dst, refit))
                best = refit;
        }
        const double overlap = RegisterPatches(query.desc, ref.desc, best);
        if (!(overlap > best_score && RotDiff(expected, best) < p.final_max_rot &&
              (expected.p - best.p).norm() < p.prior_max_trans))
        {
            note_reject(ref, 2, n_votes, "plane_registration", overlap);
            continue;
        }
        Pose reverse = best.Inverse();
        const double reverse_overlap = RegisterPatches(ref.desc, query.desc, reverse);
        const Pose cycle = best * reverse;
        if (reverse_overlap < p.min_reverse_overlap || cycle.p.norm() > p.max_cycle_trans ||
            LogQuat(cycle.q).norm() > p.max_cycle_rot)
        {
            note_reject(ref, 3, n_votes, "reverse_registration", overlap);
            continue;
        }
        // average the forward and the inverted backward estimate
        const Pose inverse = reverse.Inverse();
        Pose T;
        T.p = 0.5 * (best.p + inverse.p);
        T.q = (best.q * ExpQuat(0.5 * LogQuat(best.q.conjugate() * inverse.q))).normalized();
        best_score = overlap;
        found = true;
        winner.query_id = query.id;
        winner.cand_id = ref.id;
        winner.query_stamp = query.stamp;
        winner.cand_stamp = ref.stamp;
        winner.votes = n_votes;
        winner.tri_inliers = support;
        winner.plane_overlap = overlap;
        winner.reverse_overlap = reverse_overlap;
        winner.accepted = true;
        winner.reason = "accepted";
        winner.T = T;
    }
    if (found)
        rec = winner;
    return found;
}

}  // namespace hch

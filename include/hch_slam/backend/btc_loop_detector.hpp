#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "hch_slam/backend/btc.hpp"
#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/backend.hpp"
#include "hch_slam/interfaces/loop_detector.hpp"

namespace hch
{
/**
 * ILoopDetector based on the ground-projected BTC descriptor of each keyframe cloud.
 * Every earlier keyframe at least `min_index_gap` keyframes back and within `search_radius` of
 * the query by odometry is a candidate. False positives are suppressed by, in order:
 *   1. triangle votes (side lengths + vertex height-bit similarity),
 *   2. RANSAC over single-triangle hypotheses that agree with odometry (rotation / translation),
 *      refitted by least squares on all inlier vertices,
 *   3. point-to-plane registration of the PCA patches (overlap, observability, residual),
 *   4. the same registration in reverse, with forward * backward close to identity
 *      (a one-way registration can converge on a repeated facade).
 * The best-scoring candidate becomes one loop edge; forward and inverted backward results are averaged.
 */
class BtcLoopDetector final : public ILoopDetector
{
public:
    /// `backend` receives accepted loops; it must outlive the detector (may be null in tests).
    BtcLoopDetector(const SystemParams& params, IBackend* backend);
    ~BtcLoopDetector() override;

    void Start() override;
    void Stop() override;
    void AddKeyframe(const Keyframe& kf) override;
    void Flush() override;
    std::vector<LoopRecord> Records() const override;

    double LastDescriptorMs() const { return last_ms_; }

    struct Entry
    {
        int id = -1;
        double stamp = 0.0;
        Pose T;  // local odometry pose
        BtcDescriptor desc;
    };
    /// Best loop between `query` and the entries of `db` (synchronous; used by the thread and tests).
    /// Returns true and fills `rec` (accepted) if found; otherwise `rec` holds the most promising
    /// rejected candidate (votes > 0) or is left with cand_id = -1.
    static bool Recognize(const LoopParams& p, const std::vector<Entry>& db, const Entry& query, LoopRecord& rec);

private:
    void Run();
    void Process(const Keyframe& kf);

    SystemParams params_;
    IBackend* backend_;
    std::vector<Entry> db_;  // worker thread only

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Keyframe> queue_;
    std::vector<LoopRecord> records_;
    std::atomic<bool> running_{false};
    std::atomic<int> busy_{0};
    std::atomic<double> last_ms_{0.0};
    std::thread thread_;
};

}  // namespace hch

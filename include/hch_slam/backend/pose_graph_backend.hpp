#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/backend.hpp"
#include "hch_slam/interfaces/window_refiner.hpp"

namespace hch
{
/**
 * IBackend: pose-graph SLAM thread. Nodes = keyframes, edges = LIO edges (consecutive keyframes)
 * and loop edges (Huber) only. Every `ba_every` keyframes the IWindowRefiner (optional) refines the
 * last `ba_window` keyframes; its result replaces the window's LIO edge measurements (information
 * stays the LIO one), so the graph still has only the two edge types. The graph is optimized when
 * loops arrive. Pose changes are reported through the correction callback.
 */
class PoseGraphBackend final : public IBackend
{
public:
    /// `refiner` may be null (no local refinement).
    PoseGraphBackend(const SystemParams& params, std::unique_ptr<IWindowRefiner> refiner);
    ~PoseGraphBackend() override;

    void SetCorrectionCallback(CorrectionCallback cb) override;
    void Start() override;
    void Stop() override;
    void AddKeyframe(const Keyframe& kf) override;
    void AddLoop(const LoopConstraint& loop) override;
    void Flush() override;

    bool GetPose(int id, Pose& T, double& travelled) const override;
    bool GetPoses(const std::vector<int>& ids, std::vector<Pose>& T) const override;
    GraphSnapshot Snapshot() const override;
    std::vector<Keyframe> Keyframes() const override;
    std::vector<BackendEvent> Events() const override;
    int NumLoops() const override;

private:
    struct Node
    {
        Keyframe kf;
        double q[4];
        double p[3];
        std::shared_ptr<const KeyframeFeatures> features;  // from the window refiner
    };
    struct Edge
    {
        int i, j;
        Pose meas;  // T_i^-1 T_j (LIO edges: refined by the window refiner)
        Mat6 sqrt_info;
        bool loop;
        Pose meas_lio;  // original frontend measurement (immutable; refiner prior)
        Mat6 sqrt_info_lio;
    };

    void Run();
    void Integrate(const Keyframe& kf);
    void IntegrateLoop(const LoopConstraint& lc);
    void OptimizeGraph();
    void RunWindowRefinement();
    void SendCorrection();
    void Log(const std::string& ev, double ms, const std::string& info = "");
    static Pose NodePose(const Node& n)
    {
        return Pose(Quat(n.q[3], n.q[0], n.q[1], n.q[2]), Vec3(n.p[0], n.p[1], n.p[2]));
    }
    static void SetNodePose(Node& n, const Pose& T);
    Mat6 LioSqrtInfo(const Pose& rel, bool degenerate) const;

    SystemParams params_;
    std::unique_ptr<IWindowRefiner> refiner_;
    std::mutex callback_mutex_;
    CorrectionCallback on_correction_;

    mutable std::mutex mutex_;  // guards nodes_, edges_, events_ (written only by the worker thread)
    std::vector<Node> nodes_;
    std::map<int, int> index_;  // kf id -> node index
    std::vector<Edge> edges_;
    std::vector<BackendEvent> events_;
    int version_ = 0;
    int num_loops_ = 0;

    std::mutex queue_mutex_;
    std::condition_variable cv_;
    std::deque<Keyframe> kf_queue_;
    std::deque<LoopConstraint> loop_queue_;
    std::vector<LoopConstraint> pending_loops_;  // worker thread only: query keyframe not integrated yet
    std::atomic<bool> running_{false};
    std::thread thread_;
    int since_refine_ = 0;
    // flush barrier: executed by the worker thread
    bool flush_requested_ = false;
    bool flush_done_ = false;
    std::condition_variable flush_cv_;
};

}  // namespace hch

#pragma once

#include <functional>
#include <vector>

#include "hch_slam/common/backend_types.hpp"
#include "hch_slam/common/frontend_types.hpp"

namespace hch
{
/// Backend (global optimization). Runs its own thread between Start() and Stop().
class IBackend
{
public:
    using CorrectionCallback = std::function<void(int kf_id, const Pose& T_map)>;
    virtual ~IBackend() = default;

    /// Called (from the backend thread) whenever the latest keyframe moved.
    virtual void SetCorrectionCallback(CorrectionCallback cb) = 0;

    virtual void Start() = 0;
    virtual void Stop() = 0;
    virtual void AddKeyframe(const Keyframe& kf) = 0;
    virtual void AddLoop(const LoopConstraint& loop) = 0;
    /// Wait until all queued work is processed, then run a final optimization.
    virtual void Flush() = 0;

    virtual bool GetPose(int id, Pose& T, double& travelled) const = 0;
    /// Several poses from one consistent graph state.
    virtual bool GetPoses(const std::vector<int>& ids, std::vector<Pose>& T) const = 0;
    virtual GraphSnapshot Snapshot() const = 0;
    virtual std::vector<Keyframe> Keyframes() const = 0;
    virtual std::vector<BackendEvent> Events() const = 0;
    virtual int NumLoops() const = 0;
};

}  // namespace hch

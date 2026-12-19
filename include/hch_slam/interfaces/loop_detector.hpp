#pragma once

#include <vector>

#include "hch_slam/common/backend_types.hpp"
#include "hch_slam/common/frontend_types.hpp"

namespace hch
{
/// Loop-closure detection. Runs its own thread between Start() and Stop(); accepted loops are
/// sent to the IBackend given at construction.
class ILoopDetector
{
public:
    virtual ~ILoopDetector() = default;
    virtual void Start() = 0;
    virtual void Stop() = 0;
    virtual void AddKeyframe(const Keyframe& kf) = 0;
    virtual void Flush() = 0;
    virtual std::vector<LoopRecord> Records() const = 0;
};

}  // namespace hch

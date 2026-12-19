#pragma once

#include <memory>

#include "hch_slam/common/params.hpp"
#include "hch_slam/interfaces/backend.hpp"
#include "hch_slam/interfaces/loop_detector.hpp"
#include "hch_slam/interfaces/odometry.hpp"

namespace hch
{
/**
 * ROS-free composition root: frontend (IOdometry) -> keyframes -> backend (IBackend) and loop
 * detector (ILoopDetector); backend corrections -> frontend. Knows only the interfaces.
 */
class SlamSystem
{
public:
    /// Builds every component from `params.component` through the factory.
    explicit SlamSystem(const SystemParams& params);
    /// Uses the given components (tests / custom wiring). `loop` must have been created with `backend`.
    SlamSystem(const SystemParams& params, std::unique_ptr<IOdometry> odometry, std::unique_ptr<IBackend> backend,
               std::unique_ptr<ILoopDetector> loop);
    ~SlamSystem();

    SlamSystem(const SlamSystem&) = delete;
    SlamSystem& operator=(const SlamSystem&) = delete;

    /// Starts the backend and loop threads (if `backend_enable`).
    void Start();
    void Stop();
    /// Waits until the loop detector and the backend have processed everything queued.
    void Flush();

    /// Processes one scan and forwards a new keyframe to the backend side.
    bool ProcessScan(const RawScan& raw, FrameResult& out);

    bool BackendEnabled() const { return params_.backend_enable; }
    IOdometry& Odometry() { return *odometry_; }
    const IOdometry& Odometry() const { return *odometry_; }
    IBackend& Backend() { return *backend_; }
    const IBackend& Backend() const { return *backend_; }
    ILoopDetector& Loop() { return *loop_; }
    const ILoopDetector& Loop() const { return *loop_; }

private:
    void Wire();

    SystemParams params_;
    std::unique_ptr<IOdometry> odometry_;
    std::unique_ptr<IBackend> backend_;
    std::unique_ptr<ILoopDetector> loop_;  // declared after backend_: destroyed first
    bool started_ = false;
};

}  // namespace hch

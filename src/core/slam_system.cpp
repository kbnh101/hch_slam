#include "hch_slam/core/slam_system.hpp"

#include <stdexcept>

#include "hch_slam/core/factory.hpp"

namespace hch
{
SlamSystem::SlamSystem(const SystemParams& params) : params_(params)
{
    odometry_ = CreateOdometry(params_);
    backend_ = CreateBackend(params_);
    loop_ = CreateLoopDetector(params_, backend_.get());
    Wire();
}

SlamSystem::SlamSystem(const SystemParams& params, std::unique_ptr<IOdometry> odometry,
                       std::unique_ptr<IBackend> backend, std::unique_ptr<ILoopDetector> loop)
    : params_(params), odometry_(std::move(odometry)), backend_(std::move(backend)), loop_(std::move(loop))
{
    if (!odometry_ || !backend_ || !loop_)
        throw std::invalid_argument("SlamSystem: odometry, backend and loop detector must be set");
    Wire();
}

SlamSystem::~SlamSystem()
{
    Stop();
}

void SlamSystem::Wire()
{
    IOdometry* odom = odometry_.get();
    backend_->SetCorrectionCallback([odom](int kf_id, const Pose& T_map) { odom->RequestCorrection(kf_id, T_map); });
}

void SlamSystem::Start()
{
    if (started_ || !params_.backend_enable)
        return;
    backend_->Start();
    loop_->Start();
    started_ = true;
}

void SlamSystem::Stop()
{
    if (!started_)
        return;
    loop_->Stop();  // the loop thread talks to the backend: stop it first
    backend_->Stop();
    started_ = false;
}

void SlamSystem::Flush()
{
    if (!started_)
        return;
    loop_->Flush();
    backend_->Flush();
}

bool SlamSystem::ProcessScan(const RawScan& raw, FrameResult& out)
{
    if (!odometry_->Process(raw, out))
        return false;
    if (out.keyframe && params_.backend_enable)
    {
        backend_->AddKeyframe(*out.keyframe);
        loop_->AddKeyframe(*out.keyframe);
    }
    return true;
}

}  // namespace hch

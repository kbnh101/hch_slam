#pragma once

#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "hch_slam/common/params.hpp"
#include "hch_slam/frontend/imu_preintegration.hpp"
#include "hch_slam/interfaces/keyframe_selector.hpp"
#include "hch_slam/interfaces/odometry.hpp"
#include "hch_slam/interfaces/point_preprocessor.hpp"
#include "hch_slam/interfaces/residual_builder.hpp"
#include "hch_slam/interfaces/submap.hpp"

namespace hch
{
/// Swappable parts of the LIO pipeline (see core/factory.hpp).
struct LioComponents
{
    std::unique_ptr<IPointPreprocessor> preprocessor;
    std::unique_ptr<ISubmap> submap;
    std::unique_ptr<IResidualBuilder> residual;
    std::unique_ptr<IKeyframeSelector> keyframe_selector;
};

/**
 * IOdometry: tightly coupled LiDAR-inertial odometry.
 *
 * Per scan:  preprocess -> IMU preintegration (prediction) + deskew -> Ceres problem
 *   [joint state+gravity prior, IMU preintegration factor, gravity factor, aggregated LiDAR factor]
 *   -> re-associate / solve until converged -> matching quality -> marginalization (next prior)
 *   -> submap update -> keyframe.
 *
 * The estimate and the submap live in one continuous local frame that backend corrections never
 * touch. A correction only changes `map_from_local`, which the outputs (state, points) are moved
 * by; it approaches the backend's transform with time constant `correction_tau` (no jumps).
 */
class LioEstimator final : public IOdometry
{
public:
    LioEstimator(const SystemParams& params, LioComponents components);
    ~LioEstimator() override;

    void AddImu(const ImuSample& s) override;
    double RequiredImuTime(const RawScan& raw) const override;
    double LatestImuTime() const override;
    double EarliestImuTime() const override;

    bool Process(const RawScan& raw, FrameResult& out) override;
    void RequestCorrection(int kf_id, const Pose& T_map) override;

    const ISubmap& Map() const override { return *map_; }
    const Pose& Extrinsic() const override { return T_il_; }
    bool Initialized() const override { return initialized_; }

private:
    using Mat17 = Eigen::Matrix<double, 17, 17>;
    struct FrameProblem;  // Ceres problem + parameter blocks of one scan (defined in the .cpp)

    std::deque<ImuSample> ImuSnapshot() const;
    bool Initialize(const Scan& scan, FrameResult& out);
    void ReceiveCorrection();
    void SmoothCorrection(double dt);

    // ---- Process() stages
    void PredictAndDeskew(const Scan& scan, FrameProblem& fp, FrontendTimings& tm) const;
    void AddInertialFactors(FrameProblem& fp, FrameResult& out) const;
    LidarLinearization Match(const Scan& scan, FrameProblem& fp, FrontendTimings& tm, FrameResult& out) const;
    void EvaluateQuality(const LidarLinearization& lin, bool lidar_ok, FrameResult& out) const;
    void Marginalize(FrameProblem& fp, FrameResult& out);
    void CommitState(const FrameProblem& fp, double t_end);
    void UpdateMap(const std::vector<Vec3>& body, bool lidar_ok, FrameResult& out);

    std::vector<Vec3> Deskew(const Scan& scan, const std::vector<PropagatedPose>& seq) const;
    void HessianDiagonals(const LidarLinearization& lin, FrameResult& out) const;
    void MaybeKeyframe(const std::vector<Vec3>& body, FrameResult& out);

    SystemParams params_;
    std::unique_ptr<IPointPreprocessor> preprocessor_;
    std::unique_ptr<ISubmap> map_;
    std::unique_ptr<IResidualBuilder> residual_;
    std::unique_ptr<IKeyframeSelector> kf_selector_;
    Pose T_il_;  // LiDAR -> IMU

    mutable std::mutex imu_mutex_;
    std::deque<ImuSample> imu_;

    bool initialized_ = false;
    int frame_count_ = 0;
    NavState state_;
    Vec3 gravity_;
    Mat17 prior_sqrt_info_ = Mat17::Identity();  // joint [state(15), gravity tangent(2)]

    // backend correction bookkeeping
    Pose map_from_local_;                 // smoothed, applied to the outputs
    std::optional<Pose> target_correction_;  // latest backend map <- local
    int epoch_ = 0;                       // corrections received
    std::map<int, Pose> kf_local_;        // keyframe id -> local pose
    std::mutex correction_mutex_;
    std::optional<std::pair<int, Pose>> pending_correction_;

    // keyframe bookkeeping
    int next_kf_id_ = 0;
    bool have_kf_ = false;
    Pose last_kf_pose_;  // local frame
    double last_kf_time_ = 0.0;
    double travelled_ = 0.0;
    Vec3 last_position_ = Vec3::Zero();
};

}  // namespace hch

#include "hch_slam/core/factory.hpp"

#include <mutex>

#include "hch_slam/backend/btc_loop_detector.hpp"
#include "hch_slam/backend/btc_plane_ba.hpp"
#include "hch_slam/backend/pose_graph_backend.hpp"
#include "hch_slam/frontend/lio_estimator.hpp"
#include "hch_slam/frontend/motion_keyframe_selector.hpp"
#include "hch_slam/frontend/plane_distribution_residual.hpp"
#include "hch_slam/frontend/spinning_lidar_preprocessor.hpp"
#include "hch_slam/frontend/voxel_map.hpp"

namespace hch
{
namespace
{
/// ILoopDetector that ignores everything (loop closure disabled).
class NullLoopDetector final : public ILoopDetector
{
public:
    void Start() override {}
    void Stop() override {}
    void AddKeyframe(const Keyframe&) override {}
    void Flush() override {}
    std::vector<LoopRecord> Records() const override { return {}; }
};

bool Disabled(const std::string& name)
{
    return name.empty() || name == "none";
}
}  // namespace

void RegisterBuiltinComponents()
{
    static std::once_flag once;
    std::call_once(once, [] {
        PreprocessorRegistry::Instance().Register("spinning_lidar", [](const SystemParams& p) {
            return std::make_unique<SpinningLidarPreprocessor>(p.pre);
        });
        SubmapRegistry::Instance().Register("voxel_distribution", [](const SystemParams& p) {
            return std::make_unique<VoxelDistributionMap>(p.map, p.match);
        });
        ResidualRegistry::Instance().Register("plane_distribution", [](const SystemParams& p) {
            return std::make_unique<PlaneDistributionResidualBuilder>(p.match);
        });
        KeyframeSelectorRegistry::Instance().Register("motion", [](const SystemParams& p) {
            return std::make_unique<MotionKeyframeSelector>(p.kf);
        });
        OdometryRegistry::Instance().Register("tightly_coupled_lio", [](const SystemParams& p) {
            LioComponents c;
            c.preprocessor = CreatePreprocessor(p);
            c.submap = CreateSubmap(p);
            c.residual = CreateResidualBuilder(p);
            c.keyframe_selector = CreateKeyframeSelector(p);
            return std::make_unique<LioEstimator>(p, std::move(c));
        });
        WindowRefinerRegistry::Instance().Register("btc_plane_ba", [](const SystemParams& p) {
            return std::make_unique<BtcPlaneBundleAdjuster>(p);
        });
        BackendRegistry::Instance().Register("pose_graph", [](const SystemParams& p) {
            return std::make_unique<PoseGraphBackend>(p, CreateWindowRefiner(p));
        });
        LoopDetectorRegistry::Instance().Register("btc", [](const SystemParams& p, IBackend* backend) {
            return std::make_unique<BtcLoopDetector>(p, backend);
        });
        LoopDetectorRegistry::Instance().Register("none", [](const SystemParams&, IBackend*) {
            return std::make_unique<NullLoopDetector>();
        });
    });
}

std::unique_ptr<IPointPreprocessor> CreatePreprocessor(const SystemParams& p)
{
    RegisterBuiltinComponents();
    return PreprocessorRegistry::Instance().Create("preprocessor", p.component.preprocessor, p);
}

std::unique_ptr<ISubmap> CreateSubmap(const SystemParams& p)
{
    RegisterBuiltinComponents();
    return SubmapRegistry::Instance().Create("submap", p.component.submap, p);
}

std::unique_ptr<IResidualBuilder> CreateResidualBuilder(const SystemParams& p)
{
    RegisterBuiltinComponents();
    return ResidualRegistry::Instance().Create("residual", p.component.residual, p);
}

std::unique_ptr<IKeyframeSelector> CreateKeyframeSelector(const SystemParams& p)
{
    RegisterBuiltinComponents();
    return KeyframeSelectorRegistry::Instance().Create("keyframe_selector", p.component.keyframe_selector, p);
}

std::unique_ptr<IOdometry> CreateOdometry(const SystemParams& p)
{
    RegisterBuiltinComponents();
    return OdometryRegistry::Instance().Create("odometry", p.component.odometry, p);
}

std::unique_ptr<IWindowRefiner> CreateWindowRefiner(const SystemParams& p)
{
    RegisterBuiltinComponents();
    if (!p.backend.ba_enable || Disabled(p.component.window_refiner))
        return nullptr;
    return WindowRefinerRegistry::Instance().Create("window_refiner", p.component.window_refiner, p);
}

std::unique_ptr<IBackend> CreateBackend(const SystemParams& p)
{
    RegisterBuiltinComponents();
    return BackendRegistry::Instance().Create("backend", p.component.backend, p);
}

std::unique_ptr<ILoopDetector> CreateLoopDetector(const SystemParams& p, IBackend* backend)
{
    RegisterBuiltinComponents();
    const std::string name = (!p.loop.enable || Disabled(p.component.loop_detector)) ? "none" : p.component.loop_detector;
    return LoopDetectorRegistry::Instance().Create("loop_detector", name, p, backend);
}

}  // namespace hch

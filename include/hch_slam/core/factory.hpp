#pragma once

#include <memory>

#include "hch_slam/common/params.hpp"
#include "hch_slam/core/registry.hpp"
#include "hch_slam/interfaces/backend.hpp"
#include "hch_slam/interfaces/keyframe_selector.hpp"
#include "hch_slam/interfaces/loop_detector.hpp"
#include "hch_slam/interfaces/odometry.hpp"
#include "hch_slam/interfaces/point_preprocessor.hpp"
#include "hch_slam/interfaces/residual_builder.hpp"
#include "hch_slam/interfaces/submap.hpp"
#include "hch_slam/interfaces/window_refiner.hpp"

namespace hch
{
// One registry per interface. Built-in implementations (registered on first use):
//   preprocessor       spinning_lidar        SpinningLidarPreprocessor
//   submap             voxel_distribution    VoxelDistributionMap
//   residual           plane_distribution    PlaneDistributionResidualBuilder
//   keyframe_selector  motion                MotionKeyframeSelector
//   odometry           tightly_coupled_lio   LioEstimator (built from the four above)
//   window_refiner     btc_plane_ba | none   BtcPlaneBundleAdjuster
//   backend            pose_graph            PoseGraphBackend (+ window_refiner)
//   loop_detector      btc | none            BtcLoopDetector
using PreprocessorRegistry = Registry<IPointPreprocessor, const SystemParams&>;
using SubmapRegistry = Registry<ISubmap, const SystemParams&>;
using ResidualRegistry = Registry<IResidualBuilder, const SystemParams&>;
using KeyframeSelectorRegistry = Registry<IKeyframeSelector, const SystemParams&>;
using OdometryRegistry = Registry<IOdometry, const SystemParams&>;
using WindowRefinerRegistry = Registry<IWindowRefiner, const SystemParams&>;
using BackendRegistry = Registry<IBackend, const SystemParams&>;
using LoopDetectorRegistry = Registry<ILoopDetector, const SystemParams&, IBackend*>;

/// Registers the built-in implementations (idempotent; called by every Create* below).
void RegisterBuiltinComponents();

// Create the implementation named in `params.component`. Unknown names throw std::invalid_argument.
std::unique_ptr<IPointPreprocessor> CreatePreprocessor(const SystemParams& params);
std::unique_ptr<ISubmap> CreateSubmap(const SystemParams& params);
std::unique_ptr<IResidualBuilder> CreateResidualBuilder(const SystemParams& params);
std::unique_ptr<IKeyframeSelector> CreateKeyframeSelector(const SystemParams& params);
std::unique_ptr<IOdometry> CreateOdometry(const SystemParams& params);
/// nullptr when disabled ("none" or backend.ba_enable = false).
std::unique_ptr<IWindowRefiner> CreateWindowRefiner(const SystemParams& params);
std::unique_ptr<IBackend> CreateBackend(const SystemParams& params);
/// "none" or loop.enable = false gives a detector that ignores keyframes.
std::unique_ptr<ILoopDetector> CreateLoopDetector(const SystemParams& params, IBackend* backend);

}  // namespace hch

# HCH-SLAM

LiDAR-inertial SLAM for ROS 2 Humble (Ceres + Eigen only). Merged from trivox_slam (Claude) and prism_lio (Codex).
Third-party libraries: Ceres (≥ 2.1) and Eigen only. Point clouds are processed with Eigen, without PCL.

```
frontend (LIO, own thread)                     backend (own thread)              loop detector (own thread)
 preprocess: ring / range / time restore        pose graph: LIO edges +            ground-projected BTC per keyframe
   (+ KITTI elevation correction) / voxel         loop edges (Huber) only            (PCA patches + height-bit triangles)
 IMU preintegration -> initial guess + deskew   plane BA on the newest 6 keyframes: candidates within 25 m by odometry ->
 residuals: point-to-plane | point-to-distr.      patches around BTC vertices         votes -> triangle RANSAC + LS refit ->
   alpha = n_pl / (n_pl + n_pd)                   (shared planes + LIO priors)        plane registration both ways
 aggregated 6-D LiDAR factor (H, g -> L^T d + L^-1 g)
 Ceres: joint state+gravity prior + IMU + gravity + LiDAR
 marginalization (Schur) -> next prior          corrections -> frontend: only the published map <- local
 voxel-distribution submap (mean/cov only)        transform moves, smoothly (tau 3 s); the local estimate
 keyframes (3 m / 11.5 deg) -> backend + loops    and submap stay continuous
```

### What came from where

The package merges two implementations of the same specification: `trivox_slam` (Claude) and `prism_lio` (Codex). Each part was kept from the side with the better evidence, and the other side was removed.

| part | kept | evidence |
|---|---|---|
| preprocessing, IMU preintegration, residuals, Ceres estimator, submap | trivox_slam | same GT, first 60 s: odometry ATE 0.187 m / 0.41 deg vs 0.213 m / 0.52 deg; follows the specified factor graph (prior, preintegration, gravity, LiDAR factor) |
| loop detection (ground-projected BTC, odometry-gated, two-way plane registration) | prism_lio | full drive: 17 accepted loops vs 0 |
| plane BA (patches around BTC vertices, shared planes) | prism_lio | ran on the full drive in its 1.8 m KITTI-08 result; the trivox BA was only verified on synthetic data |
| backend correction (continuous local frame, smoothed map <- local) | prism_lio | largest per-frame jump of the published pose 3.94 m -> 0.078 m; no submap re-hash / prior rotation needed |
| keyframe spacing 3 m / 0.2 rad, graph weights | prism_lio | tuned together with its backend |
| interfaces / factory, pose-graph thread, unit tests, eval tools | trivox_slam | |
| KITTI odometry 08 reference (camera poses -> IMU frame) | prism_lio | far less noisy than the OXTS/GPS reference |

Improvements made during the merge: the triangle RANSAC gates every hypothesis by odometry before sampling (instead of sampling first), and the winner is refitted by least squares on all inlier vertices before plane registration. Loops that reach the backend before their keyframe are kept until it arrives.

## Code structure: interface -> implementation -> factory

```
include/hch_slam/
  interfaces/   abstract interfaces only (what the rest of the code depends on)
    point_preprocessor.hpp  IPointPreprocessor   submap.hpp           ISubmap
    residual_builder.hpp    IResidualBuilder     keyframe_selector.hpp IKeyframeSelector
    odometry.hpp            IOdometry            window_refiner.hpp   IWindowRefiner
    backend.hpp             IBackend             loop_detector.hpp    ILoopDetector
  frontend/     implementations: SpinningLidarPreprocessor, VoxelDistributionMap,
                PlaneDistributionResidualBuilder, MotionKeyframeSelector,
                LioEstimator (pipeline), LioOptimizer (Ceres problem), IMU preintegration
  factors/      every residual + hand-derived Jacobian, one file each (see below)
  backend/      implementations: PoseGraphBackend, BtcPlaneBundleAdjuster, BtcLoopDetector (+ BTC)
  core/         registry.hpp (name -> creator), factory.hpp (Create*), slam_system.hpp (wiring)
  common/       math, types, params, data types shared across interfaces
src/ros/        ROS 2 adapter only (hch_node.cpp, ros_params.cpp)
```

* `SlamSystem` connects the parts: odometry keyframes go to the backend and the loop detector, and backend corrections go back to the odometry. It uses only the interfaces.
* `LioEstimator` receives its four parts (preprocessor, submap, residual, keyframe selector) through the constructor (`LioComponents`). The window refiner is passed to `PoseGraphBackend` and the backend to the loop detector the same way.
* To change an implementation, edit the `component.*` parameter in the config. To add one, implement the interface and register a creator:

```cpp
ResidualRegistry::Instance().Register("my_residual",
    [](const SystemParams& p) { return std::make_unique<MyResidual>(p.match); });
// config:  component.residual: my_residual
```

## Where is which residual?

All Ceres cost functions derive from `ceres::SizedCostFunction` and compute the residual and the Jacobians by hand in `Evaluate()` (no autodiff). The formulas are in the comment on top of each file.

| residual | file in `include/hch_slam/factors/` | added to Ceres in |
|---|---|---|
| marginalization prior (state i, gravity) | `prior_factor.hpp` | `LioOptimizer::AddPriorFactor` |
| IMU preintegration (i -> j) | `imu_factor.hpp` | `LioOptimizer::AddImuFactor` |
| accelerometer gravity | `gravity_factor.hpp` | `LioOptimizer::AddGravityFactor` |
| LiDAR, one point: point-to-plane / point-to-distribution | `point_residuals.hpp` | summed to H, g in `PlaneDistributionResidualBuilder::Build` |
| LiDAR, whole scan (H, g as one 6-D residual) | `lidar_factor.hpp` | `LioOptimizer::ReplaceLidarFactor` |
| pose graph edge (LIO, loop) | `relative_pose_factor.hpp` | `PoseGraphBackend::OptimizeGraph` |
| window BA: LIO edge, plane patch | `window_ba_factors.hpp` | `BtcPlaneBundleAdjuster::Refine` |

`manifolds.hpp` holds the parameter layout, the SO(3) and gravity manifolds, and the rule that maps a tangent Jacobian to the one Ceres expects. `test/test_factors.cpp` checks every Jacobian against finite differences; add a case there when you add or change a factor.

Frontend reading order: `LioEstimator::Process` (one scan, top level) -> `LioOptimizer::Optimize` (problem of one scan) -> the factor files.

## Build / run

```bash
cd ~/slam/lidar && source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select hch_slam --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
./build/hch_slam/test_hch_core                     # unit tests (18, incl. every factor Jacobian)

# data layout: data/README.md (bags are not in git)
ros2 run hch_slam eval_online.py --bag src/hch_slam/data/kitti/2011_09_30_drive_0028/ros2 --result src/hch_slam/results/run1
ros2 run hch_slam eval_online.py --result results/run2 --rate 1.0                # bag speed (default bag)
ros2 run hch_slam eval_online.py --no-rviz --duration 60 --set ba.enable=false
ros2 run hch_slam result_viewer.py src/hch_slam/results/run1                     # analysis GUI (5 tabs)
python3 src/hch_slam/scripts/sweep.py --duration 60 --jobs 3 --variant a --variant b:key=value,key=value
```

* `eval_online.py` launches the node and RViz, waits until RViz subscribes, then replays the bag as fast as the frontend answers (`--rate R`: R x bag speed), so the mapping is drawn live. RViz has two groups. Frontend (`~/frontend/*`): plane points in blue, non-plane (point-to-distribution) points in yellow, the submap in sky blue, and the odometry path. Backend (`~/backend/*`): pose-graph nodes (magenta), LIO edges (green) and loop edges (red), the global map, and the SLAM path. After playback it calls `~/save_results`, builds the OXTS SE(3) ground truth (cached next to the bag as `<bag>_gt.tum`), and writes `metrics.json`; RViz then stays open until its window is closed or Ctrl+C (`--no-hold` to exit at once). The metrics are ATE (SE(3) Umeyama), RPE at Δ = 1 s, KITTI segment error, and alignment-free tilt error. For the full default 0028 drive it also evaluates frames 1100–5170 against KITTI odometry sequence 08 (`--kitti08`, default `data/kitti/poses/08.txt`; cached as `<bag>_kitti08.tum`).
* The global map is built from the full-density keyframe scans (after the ring / range filter, elevation correction and deskew), not from the downsampled odometry points. `global_map_voxel` [m] is its only downsample and does not affect odometry, BTC or BA.
* `result_viewer.py` (written by Codex) has 5 tabs, each split into left and right panels:
  1. xy-error top view and Hessian time series (p2d, p2pl, all; roll/pitch/yaw/fwd/lat/up)
  2. z-error top view, correspondence counts and α
  3. accel and gyro bias, and gravity (body frame) against GT with its error
  4. frontend timing per module
  5. error over time and backend events
* The file formats are described in [docs/results_format.md](docs/results_format.md).

## Status (2026-12-19)

Full KITTI 0028 drive (5177 scans, 52.6 Hz end-to-end, frontend 13.5 ms mean / 17.4 ms p95), run `results/merged_full1`.
Reference: KITTI odometry 08 (frames 1100-5170, 4070 poses).

| run | trajectory | ATE [m] | ATE rot [deg] | RPE [m/1s] | seg [%] | loops |
|---|---|---|---|---|---|---|
| hch_slam (merged) | slam | **1.951** | 0.99 | 0.330 | 0.85 | 19 |
| | odom_online | 2.531 | 1.22 | 0.341 | 1.00 | |
| | odom_raw (frontend) | 2.903 | 1.40 | 0.330 | 0.86 | |
| prism_lio (before merge) | slam | 1.817 | | | | 17 |
| | odom_online | 2.112 | | | | |
| | frontend | 2.209 | | | | |

* Loops: 123 candidates verified, 19 accepted (prism_lio: 17).
* The frontend is better than prism_lio's over the first 60 s (0.187 m vs 0.213 m against OXTS), but worse over the full drive against KITTI 08 (2.90 m vs 2.21 m). The final SLAM result is therefore 0.13 m worse than prism_lio.
* OXTS reference (full drive) has a z offset of about 6.6 m in every trajectory; use the KITTI 08 table.

### Open items
1. Find where the frontend drifts over the full drive (per-segment error against KITTI 08), and compare with prism_lio's frontend on the same segments.
2. Points with t < previous state time are extrapolated at constant rotation during deskew. This is negligible on KITTI (gap about +4 ms).

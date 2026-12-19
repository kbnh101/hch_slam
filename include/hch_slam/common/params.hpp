#pragma once

#include <string>
#include <vector>

#include "hch_slam/common/math.hpp"

namespace hch
{
struct PreprocessParams
{
    int ring_min = 0;
    int ring_max = 63;
    int ring_stride = 1;
    double min_range = 3.0;
    double max_range = 100.0;
    double voxel_size = 0.5;  // source downsample
    // Point time restoration (only when the message has no per-point time field).
    bool restore_time = true;
    bool clockwise = true;              // sensor spins clockwise seen from above
    double start_azimuth_deg = 180.0;   // azimuth (atan2(y,x)) at which a sweep starts
    double scan_period = 0.1;
    double stamp_fraction = 0.5;        // where in the sweep the header stamp lies (0 start, 0.5 mid, 1 end)
    double elevation_correction_deg = 0.0;  // KITTI HDL-64 intrinsic elevation bias (IMLS-SLAM: ~0.2 deg)
};

struct ImuParams
{
    double gyro_noise = 2e-3;       // rad/s/sqrt(Hz)
    double accel_noise = 2e-2;      // m/s^2/sqrt(Hz)
    double gyro_bias_rw = 2e-5;     // rad/s^2/sqrt(Hz)
    double accel_bias_rw = 2e-4;    // m/s^3/sqrt(Hz)
    double gravity = 9.80665;
};

struct MapParams
{
    double voxel_size = 1.0;
    int max_points_per_voxel = 50;  // stop updating a voxel's distribution after this many points
    int min_points_per_voxel = 5;   // needed before a voxel is used as a target
    double max_distance = 100.0;    // voxels farther than this from the sensor are dropped
    int search_neighbors = 7;       // 1, 7 (faces) or 27
};

struct MatchParams
{
    int max_outer_iterations = 5;
    int max_solver_iterations = 5;
    double max_correspondence_distance = 1.0;  // point to voxel-mean distance gate [m]
    double plane_eig_ratio = 0.1;              // lambda0/lambda1 below -> plane
    double plane_max_thickness = 0.1;          // sqrt(lambda0) below -> plane [m]
    double sigma_plane = 0.05;                 // point-to-plane noise [m]
    double sigma_dist_floor = 0.05;            // eigenvalue floor of the whitening covariance [m]
    double huber_delta = 3.0;                  // on the whitened residual norm (in sigmas)
    double lidar_info_scale = 0.1;             // global down-weight (correlated points)
    double converge_rot = 1e-4;                // rad
    double converge_trans = 1e-3;              // m
    int min_correspondences = 100;
    double min_eig_trans = 50.0;   // information floor below which LiDAR is degenerate
    double min_eig_rot = 50.0;
    int threads = 4;
};

struct EstimatorParams
{
    Vec3 extrinsic_t = Vec3::Zero();    // T_imu_lidar translation
    Mat3 extrinsic_R = Mat3::Identity();
    bool init_with_imu_orientation = true;
    double init_rot_sigma = 0.01;
    double init_pos_sigma = 0.001;
    double init_vel_sigma = 5.0;
    double init_bg_sigma = 0.01;
    double init_ba_sigma = 0.2;
    double init_gravity_sigma = 0.02;   // rad
    double gravity_rw = 1e-5;           // rad / sqrt(s)
    bool estimate_gravity = true;
    double gravity_factor_sigma = 0.3;      // accelerometer-as-gravity-sensor noise [m/s^2]; <= 0 disables
    double gravity_factor_max_acc = 0.3;    // only when |dv/dt| below this [m/s^2]
    double gravity_factor_max_gyro = 0.05;  // and the mean rotation rate below this [rad/s]
    int redeskew_iterations = 1;
    // Backend corrections only move the published map <- local transform; the local estimate and
    // submap stay continuous. The transform approaches the backend's with this time constant.
    double correction_tau = 3.0;        // [s], 0 = apply at once
    double correction_max_speed = 0.0;  // [m/s] at the IMU, 0 = unlimited
};

struct KeyframeParams
{
    double distance = 3.0;        // new keyframe after this translation [m]
    double angle_deg = 11.5;      // ... or this rotation [deg]
    double time = 10.0;           // ... or this long [s]
    double cloud_voxel = 0.4;     // keyframe cloud downsample (BTC, maps)
};

/// Ground-projected BTC descriptor of one keyframe cloud (body frame, z up).
struct BtcParams
{
    double patch_cell = 2.5;          // PCA patch cells [m]
    int patch_min_points = 7;
    double patch_min_mid_eig = 0.003; // lambda1 above -> not a line
    double patch_eig_ratio = 0.12;    // lambda0 / lambda1 below -> plane patch
    double ground_min_normal_z = 0.97;
    double ground_max_height = 0.2;   // ground patches below this body z [m]
    double ground_radius = 16.0;      // ... and within this horizontal range [m]
    double grid = 1.0;                // projection image cell [m]
    double height_resolution = 0.25;  // one bit per height layer [m], layers 1..63
    int min_bits = 3;                 // occupied layers for a vertex candidate
    double vertex_min_distance = 2.236;
    int max_vertices = 32;
    double side_min = 3.0;
    double side_max = 22.0;
    double side_min_gap = 0.3;        // reject near-isosceles triangles (ambiguous vertex order)
};

/// Loop detection (BTC voting + triangle RANSAC + two-way plane registration), gated by odometry.
struct LoopParams
{
    bool enable = true;
    int min_index_gap = 40;            // keyframes between query and candidate
    double search_radius = 25.0;       // candidate within this odometry distance [m]
    double side_tolerance = 0.85;      // triangle side match [m]
    double bit_similarity = 0.55;      // vertex height-bit similarity 2|a&b|/(|a|+|b|)
    int min_votes = 3;
    double vertex_inlier_dist = 1.3;   // RANSAC vertex agreement [m]
    double prior_max_rot = 0.45;       // hypothesis vs odometry [rad]
    double prior_max_trans = 18.0;     // [m]
    double max_offset = 14.0;          // |t| of the relative pose [m]
    double min_overlap = 0.36;         // forward plane registration inlier fraction
    double min_reverse_overlap = 0.3;  // backward registration
    double max_cycle_trans = 0.4;      // forward * backward consistency [m]
    double max_cycle_rot = 0.025;      // [rad]
    double final_max_rot = 0.4;        // refined result vs odometry [rad]
    double loop_sigma_trans = 0.25;
    double loop_sigma_rot = 0.0286;
};

struct BackendParams
{
    double lio_sigma_trans = 0.02;     // LIO edge, per edge
    double lio_sigma_trans_per_m = 0.0;
    double lio_sigma_rot = 0.000667;   // inertial rotation dominates weakly observed plane normals
    double lio_sigma_rot_per_m = 0.0;
    double loop_huber = 4.0;           // on the whitened loop residual
    int graph_iterations = 10;
    bool ba_enable = true;             // plane BA over the newest keyframes (IWindowRefiner)
    int ba_window = 6;
    int ba_every = 1;
    int ba_iterations = 3;
    double ba_support_radius = 3.0;    // anchor patches within this xy distance of a BTC vertex [m]
    double ba_match_distance = 1.73;   // patch association radius [m]
    double ba_normal_dot = 0.98;
    double ba_max_plane_offset = 0.18; // [m]
    int ba_min_observations = 3;
};

/// Which implementation of each interface to build (names registered in core/factory.hpp).
struct ComponentParams
{
    std::string preprocessor = "spinning_lidar";        // IPointPreprocessor
    std::string submap = "voxel_distribution";          // ISubmap
    std::string residual = "plane_distribution";        // IResidualBuilder
    std::string keyframe_selector = "motion";           // IKeyframeSelector
    std::string odometry = "tightly_coupled_lio";       // IOdometry
    std::string backend = "pose_graph";                 // IBackend
    std::string window_refiner = "btc_plane_ba";        // IWindowRefiner ("none" disables)
    std::string loop_detector = "btc";                  // ILoopDetector ("none" disables)
};

struct SystemParams
{
    ComponentParams component;
    PreprocessParams pre;
    ImuParams imu;
    MapParams map;
    MatchParams match;
    EstimatorParams est;
    KeyframeParams kf;
    BtcParams btc;
    LoopParams loop;
    BackendParams backend;
    bool backend_enable = true;
    bool correct_frontend = true;
};

}  // namespace hch

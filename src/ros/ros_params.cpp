#include "ros_params.hpp"

#include <string>
#include <type_traits>
#include <vector>

namespace hch
{
SystemParams DeclareSystemParams(rclcpp::Node& node)
{
    SystemParams p;
    auto P = [&node](const std::string& name, auto& v) {
        using T = std::decay_t<decltype(v)>;
        v = node.declare_parameter<T>(name, v);
    };
    auto P3 = [&node](const std::string& name, Vec3& v) {
        std::vector<double> d{v.x(), v.y(), v.z()};
        d = node.declare_parameter<std::vector<double>>(name, d);
        if (d.size() == 3)
            v = Vec3(d[0], d[1], d[2]);
    };

    // which implementation of each interface (see core/factory.hpp)
    auto& c = p.component;
    P("component.preprocessor", c.preprocessor);
    P("component.submap", c.submap);
    P("component.residual", c.residual);
    P("component.keyframe_selector", c.keyframe_selector);
    P("component.odometry", c.odometry);
    P("component.backend", c.backend);
    P("component.window_refiner", c.window_refiner);
    P("component.loop_detector", c.loop_detector);

    auto& pre = p.pre;
    P("preprocess.ring_min", pre.ring_min);
    P("preprocess.ring_max", pre.ring_max);
    P("preprocess.ring_stride", pre.ring_stride);
    P("preprocess.min_range", pre.min_range);
    P("preprocess.max_range", pre.max_range);
    P("preprocess.voxel_size", pre.voxel_size);
    P("preprocess.restore_time", pre.restore_time);
    P("preprocess.clockwise", pre.clockwise);
    P("preprocess.start_azimuth_deg", pre.start_azimuth_deg);
    P("preprocess.scan_period", pre.scan_period);
    P("preprocess.stamp_fraction", pre.stamp_fraction);
    P("preprocess.elevation_correction_deg", pre.elevation_correction_deg);

    auto& imu = p.imu;
    P("imu.gyro_noise", imu.gyro_noise);
    P("imu.accel_noise", imu.accel_noise);
    P("imu.gyro_bias_rw", imu.gyro_bias_rw);
    P("imu.accel_bias_rw", imu.accel_bias_rw);
    P("imu.gravity", imu.gravity);

    auto& m = p.map;
    P("map.voxel_size", m.voxel_size);
    P("map.max_points_per_voxel", m.max_points_per_voxel);
    P("map.min_points_per_voxel", m.min_points_per_voxel);
    P("map.max_distance", m.max_distance);
    P("map.search_neighbors", m.search_neighbors);

    auto& mt = p.match;
    P("match.max_outer_iterations", mt.max_outer_iterations);
    P("match.max_solver_iterations", mt.max_solver_iterations);
    P("match.max_correspondence_distance", mt.max_correspondence_distance);
    P("match.plane_eig_ratio", mt.plane_eig_ratio);
    P("match.plane_max_thickness", mt.plane_max_thickness);
    P("match.sigma_plane", mt.sigma_plane);
    P("match.sigma_dist_floor", mt.sigma_dist_floor);
    P("match.huber_delta", mt.huber_delta);
    P("match.lidar_info_scale", mt.lidar_info_scale);
    P("match.converge_rot", mt.converge_rot);
    P("match.converge_trans", mt.converge_trans);
    P("match.min_correspondences", mt.min_correspondences);
    P("match.min_eig_trans", mt.min_eig_trans);
    P("match.min_eig_rot", mt.min_eig_rot);
    P("match.threads", mt.threads);

    auto& e = p.est;
    std::vector<double> R(e.extrinsic_R.data(), e.extrinsic_R.data() + 9);
    // row-major in YAML
    {
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor> Rr = e.extrinsic_R;
        R.assign(Rr.data(), Rr.data() + 9);
    }
    R = node.declare_parameter<std::vector<double>>("extrinsic.R_imu_lidar", R);
    if (R.size() == 9)
        e.extrinsic_R = Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(R.data());
    P3("extrinsic.t_imu_lidar", e.extrinsic_t);
    P("estimator.init_with_imu_orientation", e.init_with_imu_orientation);
    P("estimator.init_rot_sigma", e.init_rot_sigma);
    P("estimator.init_pos_sigma", e.init_pos_sigma);
    P("estimator.init_vel_sigma", e.init_vel_sigma);
    P("estimator.init_bg_sigma", e.init_bg_sigma);
    P("estimator.init_ba_sigma", e.init_ba_sigma);
    P("estimator.init_gravity_sigma", e.init_gravity_sigma);
    P("estimator.gravity_rw", e.gravity_rw);
    P("estimator.estimate_gravity", e.estimate_gravity);
    P("estimator.redeskew_iterations", e.redeskew_iterations);
    P("estimator.gravity_factor_sigma", e.gravity_factor_sigma);
    P("estimator.gravity_factor_max_acc", e.gravity_factor_max_acc);
    P("estimator.gravity_factor_max_gyro", e.gravity_factor_max_gyro);
    P("estimator.correction_tau", e.correction_tau);
    P("estimator.correction_max_speed", e.correction_max_speed);

    auto& k = p.kf;
    P("keyframe.distance", k.distance);
    P("keyframe.angle_deg", k.angle_deg);
    P("keyframe.time", k.time);
    P("keyframe.cloud_voxel", k.cloud_voxel);

    auto& b = p.btc;
    P("btc.patch_cell", b.patch_cell);
    P("btc.patch_min_points", b.patch_min_points);
    P("btc.patch_min_mid_eig", b.patch_min_mid_eig);
    P("btc.patch_eig_ratio", b.patch_eig_ratio);
    P("btc.ground_min_normal_z", b.ground_min_normal_z);
    P("btc.ground_max_height", b.ground_max_height);
    P("btc.ground_radius", b.ground_radius);
    P("btc.grid", b.grid);
    P("btc.height_resolution", b.height_resolution);
    P("btc.min_bits", b.min_bits);
    P("btc.vertex_min_distance", b.vertex_min_distance);
    P("btc.max_vertices", b.max_vertices);
    P("btc.side_min", b.side_min);
    P("btc.side_max", b.side_max);
    P("btc.side_min_gap", b.side_min_gap);

    auto& l = p.loop;
    P("loop.enable", l.enable);
    P("loop.min_index_gap", l.min_index_gap);
    P("loop.search_radius", l.search_radius);
    P("loop.side_tolerance", l.side_tolerance);
    P("loop.bit_similarity", l.bit_similarity);
    P("loop.min_votes", l.min_votes);
    P("loop.vertex_inlier_dist", l.vertex_inlier_dist);
    P("loop.prior_max_rot", l.prior_max_rot);
    P("loop.prior_max_trans", l.prior_max_trans);
    P("loop.max_offset", l.max_offset);
    P("loop.min_overlap", l.min_overlap);
    P("loop.min_reverse_overlap", l.min_reverse_overlap);
    P("loop.max_cycle_trans", l.max_cycle_trans);
    P("loop.max_cycle_rot", l.max_cycle_rot);
    P("loop.final_max_rot", l.final_max_rot);
    P("loop.sigma_trans", l.loop_sigma_trans);
    P("loop.sigma_rot", l.loop_sigma_rot);

    auto& bk = p.backend;
    P("backend.enable", p.backend_enable);
    P("backend.correct_frontend", p.correct_frontend);
    P("backend.lio_sigma_trans", bk.lio_sigma_trans);
    P("backend.lio_sigma_trans_per_m", bk.lio_sigma_trans_per_m);
    P("backend.lio_sigma_rot", bk.lio_sigma_rot);
    P("backend.lio_sigma_rot_per_m", bk.lio_sigma_rot_per_m);
    P("backend.loop_huber", bk.loop_huber);
    P("backend.graph_iterations", bk.graph_iterations);
    P("ba.enable", bk.ba_enable);
    P("ba.window", bk.ba_window);
    P("ba.every", bk.ba_every);
    P("ba.iterations", bk.ba_iterations);
    P("ba.support_radius", bk.ba_support_radius);
    P("ba.match_distance", bk.ba_match_distance);
    P("ba.normal_dot", bk.ba_normal_dot);
    P("ba.max_plane_offset", bk.ba_max_plane_offset);
    P("ba.min_observations", bk.ba_min_observations);
    return p;
}

}  // namespace hch

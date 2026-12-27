// HCH-SLAM ROS 2 node.
//   threads: ROS executor (callbacks), frontend (LIO), backend (pose graph + plane BA),
//            loop detector (BTC), visualization (global map / graph markers)
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <iomanip>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sstream>
#include <stdexcept>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <thread>
#include <unordered_map>
#include <visualization_msgs/msg/marker_array.hpp>

#include "ros_params.hpp"
#include "hch_slam/core/slam_system.hpp"

namespace hch
{
namespace
{
double Stamp(const builtin_interfaces::msg::Time& t)
{
    return t.sec + t.nanosec * 1e-9;
}

builtin_interfaces::msg::Time ToStamp(double t)
{
    builtin_interfaces::msg::Time s;
    const int64_t ns = static_cast<int64_t>(std::llround(t * 1e9));
    s.sec = static_cast<int32_t>(ns / 1000000000);
    s.nanosec = static_cast<uint32_t>(ns % 1000000000);
    return s;
}

double ReadField(const uint8_t* p, uint8_t type)
{
    switch (type)
    {
        case sensor_msgs::msg::PointField::INT8: return *reinterpret_cast<const int8_t*>(p);
        case sensor_msgs::msg::PointField::UINT8: return *p;
        case sensor_msgs::msg::PointField::INT16: { int16_t v; std::memcpy(&v, p, 2); return v; }
        case sensor_msgs::msg::PointField::UINT16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
        case sensor_msgs::msg::PointField::INT32: { int32_t v; std::memcpy(&v, p, 4); return v; }
        case sensor_msgs::msg::PointField::UINT32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
        case sensor_msgs::msg::PointField::FLOAT32: { float v; std::memcpy(&v, p, 4); return v; }
        case sensor_msgs::msg::PointField::FLOAT64: { double v; std::memcpy(&v, p, 8); return v; }
        default: return 0.0;
    }
}

sensor_msgs::msg::PointCloud2 MakeCloud(const std::vector<Vec3f>& pts, const std::vector<float>& intensity,
                                        const std::string& frame, double stamp)
{
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.frame_id = frame;
    msg.header.stamp = ToStamp(stamp);
    msg.height = 1;
    msg.width = static_cast<uint32_t>(pts.size());
    const char* names[4] = {"x", "y", "z", "intensity"};
    for (int k = 0; k < 4; ++k)
    {
        sensor_msgs::msg::PointField f;
        f.name = names[k];
        f.offset = 4 * k;
        f.datatype = sensor_msgs::msg::PointField::FLOAT32;
        f.count = 1;
        msg.fields.push_back(f);
    }
    msg.point_step = 16;
    msg.row_step = msg.point_step * msg.width;
    msg.is_dense = true;
    msg.data.resize(msg.row_step);
    for (std::size_t i = 0; i < pts.size(); ++i)
    {
        float v[4] = {pts[i].x(), pts[i].y(), pts[i].z(), i < intensity.size() ? intensity[i] : 0.f};
        std::memcpy(&msg.data[16 * i], v, 16);
    }
    return msg;
}

geometry_msgs::msg::Pose ToMsg(const Pose& T)
{
    geometry_msgs::msg::Pose m;
    m.position.x = T.p.x(), m.position.y = T.p.y(), m.position.z = T.p.z();
    m.orientation.x = T.q.x(), m.orientation.y = T.q.y(), m.orientation.z = T.q.z(), m.orientation.w = T.q.w();
    return m;
}

struct FrameLog
{
    FrameResult r;  // world_points / labels cleared
    int kf_ref;     // id of the latest keyframe at or before this frame
};

void WriteTum(std::ofstream& f, double t, const Pose& T)
{
    f << std::fixed << std::setprecision(9) << t << ' ' << std::setprecision(6) << T.p.x() << ' ' << T.p.y() << ' '
      << T.p.z() << ' ' << std::setprecision(9) << T.q.x() << ' ' << T.q.y() << ' ' << T.q.z() << ' ' << T.q.w()
      << '\n';
}
}  // namespace

class HchNode : public rclcpp::Node
{
public:
    HchNode() : Node("hch_slam")
    {
        LoadParams();
        system_ = std::make_unique<SlamSystem>(params_);  // implementations chosen by component.*
        system_->Start();

        const auto sensor_qos = reliable_sensors_ ? rclcpp::QoS(rclcpp::KeepLast(2000)).reliable()
                                                  : rclcpp::QoS(rclcpp::KeepLast(2000)).best_effort();
        imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
            imu_topic_, sensor_qos, [this](sensor_msgs::msg::Imu::ConstSharedPtr m) { OnImu(m); });
        cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            lidar_topic_, rclcpp::QoS(rclcpp::KeepLast(50)).reliability(sensor_qos.reliability()),
            [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { OnCloud(m); });

        const auto latched = rclcpp::QoS(1).reliable().transient_local();
        odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("~/odometry", 100);
        // frontend (LIO): current scan split by correspondence type, local submap, odometry path
        path_pub_ = create_publisher<nav_msgs::msg::Path>("~/frontend/path_odom", latched);
        plane_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/frontend/cloud_plane", 5);
        dist_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/frontend/cloud_non_plane", 5);
        submap_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/frontend/submap", latched);
        // backend: pose graph (nodes / edges), global map, SLAM path
        slam_path_pub_ = create_publisher<nav_msgs::msg::Path>("~/backend/path_slam", latched);
        global_map_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("~/backend/global_map", latched);
        graph_nodes_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/backend/graph_nodes", latched);
        graph_edges_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/backend/graph_edges", latched);
        stats_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("~/frame_stats", 100);
        tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        static_tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
        PublishStaticTf();

        save_srv_ = create_service<std_srvs::srv::Trigger>(
            "~/save_results", [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                     std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
                res->success = SaveResults(result_dir_);
                res->message = result_dir_;
            });

        running_ = true;
        frontend_thread_ = std::thread(&HchNode::FrontendLoop, this);
        viz_thread_ = std::thread(&HchNode::VizLoop, this);
        RCLCPP_INFO(get_logger(), "HCH-SLAM started (lidar=%s imu=%s result_dir=%s)", lidar_topic_.c_str(),
                    imu_topic_.c_str(), result_dir_.c_str());
    }

    ~HchNode() override
    {
        running_ = false;
        scan_cv_.notify_all();
        if (frontend_thread_.joinable())
            frontend_thread_.join();
        if (viz_thread_.joinable())
            viz_thread_.join();
        if (!saved_ && save_on_exit_ && !result_dir_.empty())
            SaveResults(result_dir_);
        system_->Stop();
    }

private:
    // ------------------------------------------------------------------------------ parameters
    template <typename T>
    void P(const std::string& name, T& v)
    {
        v = declare_parameter<T>(name, v);
    }

    void LoadParams()
    {
        P("lidar_topic", lidar_topic_);
        P("imu_topic", imu_topic_);
        P("world_frame", world_frame_);
        P("body_frame", body_frame_);
        P("lidar_frame", lidar_frame_);
        P("result_dir", result_dir_);
        P("save_on_exit", save_on_exit_);
        P("reliable_sensors", reliable_sensors_);
        P("point_time_scale", point_time_scale_);
        P("publish_submap_every", submap_every_);
        P("global_map_period", global_map_period_);
        P("global_map_voxel", global_map_voxel_);
        if (!(global_map_voxel_ > 0.0))
            throw std::invalid_argument("global_map_voxel must be > 0");
        P("imu_wait_timeout", imu_wait_timeout_);

        params_ = DeclareSystemParams(*this);
    }

    void PublishStaticTf()
    {
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = now();
        t.header.frame_id = body_frame_;
        t.child_frame_id = lidar_frame_;
        const Pose& T = system_->Odometry().Extrinsic();
        t.transform.translation.x = T.p.x(), t.transform.translation.y = T.p.y(), t.transform.translation.z = T.p.z();
        t.transform.rotation.x = T.q.x(), t.transform.rotation.y = T.q.y(), t.transform.rotation.z = T.q.z();
        t.transform.rotation.w = T.q.w();
        static_tf_->sendTransform(t);
    }

    // ------------------------------------------------------------------------------ callbacks
    void OnImu(const sensor_msgs::msg::Imu::ConstSharedPtr& m)
    {
        ImuSample s;
        s.t = Stamp(m->header.stamp);
        s.acc = Vec3(m->linear_acceleration.x, m->linear_acceleration.y, m->linear_acceleration.z);
        s.gyr = Vec3(m->angular_velocity.x, m->angular_velocity.y, m->angular_velocity.z);
        const auto& o = m->orientation;
        const double n = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
        if (n > 0.5)
        {
            s.orientation = Quat(o.w, o.x, o.y, o.z).normalized();
            s.has_orientation = true;
        }
        system_->Odometry().AddImu(s);
        scan_cv_.notify_all();
    }

    void OnCloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& m)
    {
        {
            std::lock_guard<std::mutex> lock(scan_mutex_);
            scans_.push_back(m);
        }
        scan_cv_.notify_all();
    }

    RawScan Convert(const sensor_msgs::msg::PointCloud2& m) const
    {
        RawScan raw;
        raw.stamp = Stamp(m.header.stamp);
        const sensor_msgs::msg::PointField *fx = nullptr, *fy = nullptr, *fz = nullptr, *fi = nullptr, *fr = nullptr,
                                          *ft = nullptr;
        for (const auto& f : m.fields)
        {
            if (f.name == "x") fx = &f;
            else if (f.name == "y") fy = &f;
            else if (f.name == "z") fz = &f;
            else if (f.name == "intensity") fi = &f;
            else if (f.name == "ring") fr = &f;
            else if (f.name == "time" || f.name == "t" || f.name == "timestamp" || f.name == "time_offset") ft = &f;
        }
        if (!fx || !fy || !fz)
            return raw;
        const std::size_t n = static_cast<std::size_t>(m.width) * m.height;
        raw.points.resize(n);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t i = 0; i < n; ++i)
        {
            const uint8_t* b = &m.data[i * m.point_step];
            RawPoint& p = raw.points[i];
            p.x = static_cast<float>(ReadField(b + fx->offset, fx->datatype));
            p.y = static_cast<float>(ReadField(b + fy->offset, fy->datatype));
            p.z = static_cast<float>(ReadField(b + fz->offset, fz->datatype));
            p.intensity = fi ? static_cast<float>(ReadField(b + fi->offset, fi->datatype)) : 0.f;
            p.ring = fr ? static_cast<int>(ReadField(b + fr->offset, fr->datatype)) : -1;
            p.time = ft ? raw.stamp + ReadField(b + ft->offset, ft->datatype) * point_time_scale_ : nan;
        }
        return raw;
    }

    // ------------------------------------------------------------------------------ frontend thread
    void FrontendLoop()
    {
        while (running_)
        {
            sensor_msgs::msg::PointCloud2::ConstSharedPtr msg;
            {
                std::unique_lock<std::mutex> lock(scan_mutex_);
                scan_cv_.wait_for(lock, std::chrono::milliseconds(50), [&] { return !running_ || !scans_.empty(); });
                if (!running_ || scans_.empty())
                    continue;
                msg = scans_.front();
            }
            RawScan raw = Convert(*msg);
            if (!system_->Odometry().Initialized() && system_->Odometry().LatestImuTime() < raw.stamp - 0.5)
            {
                // IMU stream has not started yet: skip without waiting
                std::lock_guard<std::mutex> lock(scan_mutex_);
                scans_.pop_front();
                PublishSkip(raw.stamp);
                continue;
            }
            // wait for IMU covering the sweep
            const double need = system_->Odometry().RequiredImuTime(raw);
            const auto wait_start = std::chrono::steady_clock::now();
            bool imu_ok = system_->Odometry().LatestImuTime() >= need;
            while (running_ && !imu_ok)
            {
                std::unique_lock<std::mutex> lock(scan_mutex_);
                scan_cv_.wait_for(lock, std::chrono::milliseconds(20));
                imu_ok = system_->Odometry().LatestImuTime() >= need;
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_start).count() >
                    imu_wait_timeout_)
                    break;
            }
            {
                std::lock_guard<std::mutex> lock(scan_mutex_);
                scans_.pop_front();
            }
            if (!imu_ok)
            {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "no IMU for scan %.3f, skipped", raw.stamp);
                PublishSkip(raw.stamp);
                continue;
            }
            if (raw.stamp - system_->Odometry().EarliestImuTime() < 0.0 && !system_->Odometry().Initialized())
            {
                PublishSkip(raw.stamp);
                continue;  // IMU not started yet
            }
            FrameResult res;
            if (!system_->ProcessScan(raw, res))
            {
                PublishSkip(raw.stamp);
                continue;
            }
            HandleResult(res);
        }
    }

    void PublishSkip(double stamp)
    {
        // The paced player counts odometry messages; answer skipped scans with stats only.
        std_msgs::msg::Float64MultiArray s;
        s.data = {-1.0, stamp};
        stats_pub_->publish(s);
    }

    void HandleResult(FrameResult& res)
    {
        if (res.keyframe)
        {
            last_kf_id_ = res.keyframe->id;
            if (params_.backend_enable)
            {
                std::lock_guard<std::mutex> lock(dense_mutex_);
                dense_queue_.emplace_back(res.keyframe->id, std::move(res.keyframe_dense));
            }
            res.keyframe_dense.reset();
        }
        const double t = res.state.t;
        const Pose T(res.state.q, res.state.p);

        nav_msgs::msg::Odometry od;
        od.header.stamp = ToStamp(t);
        od.header.frame_id = world_frame_;
        od.child_frame_id = body_frame_;
        od.pose.pose = ToMsg(T);
        od.twist.twist.linear.x = res.state.v.x();
        od.twist.twist.linear.y = res.state.v.y();
        od.twist.twist.linear.z = res.state.v.z();
        odom_pub_->publish(od);

        geometry_msgs::msg::TransformStamped tf;
        tf.header = od.header;
        tf.child_frame_id = body_frame_;
        tf.transform.translation.x = T.p.x(), tf.transform.translation.y = T.p.y(), tf.transform.translation.z = T.p.z();
        tf.transform.rotation = od.pose.pose.orientation;
        tf_->sendTransform(tf);

        geometry_msgs::msg::PoseStamped ps;
        ps.header = od.header;
        ps.pose = od.pose.pose;
        path_.header = od.header;
        path_.poses.push_back(ps);
        if (res.frame % 10 == 0)
            path_pub_->publish(path_);

        // current scan split into plane / non-plane (point-to-distribution) correspondences
        if (plane_pub_->get_subscription_count() + dist_pub_->get_subscription_count() > 0)
        {
            std::vector<Vec3f> pl, pd;
            for (std::size_t i = 0; i < res.world_points.size(); ++i)
            {
                const auto c = i < res.labels.size() ? res.labels[i] : Correspondence::kNone;
                if (c == Correspondence::kPlane)
                    pl.push_back(res.world_points[i].cast<float>());
                else if (c == Correspondence::kDistribution)
                    pd.push_back(res.world_points[i].cast<float>());
            }
            plane_pub_->publish(MakeCloud(pl, {}, world_frame_, t));
            dist_pub_->publish(MakeCloud(pd, {}, world_frame_, t));
        }
        if (submap_every_ > 0 && res.frame % submap_every_ == 0 && submap_pub_->get_subscription_count() > 0)
        {
            std::vector<Vec3f> pts;
            std::vector<float> inten;
            system_->Odometry().Map().ForEach([&](const VoxelDistribution& v) {
                if (v.n < params_.map.min_points_per_voxel)
                    return;
                pts.push_back((res.map_from_local * v.mean).cast<float>());  // local -> map
                inten.push_back(v.is_plane ? 1.f : 0.f);
            });
            submap_pub_->publish(MakeCloud(pts, inten, world_frame_, t));
        }

        std_msgs::msg::Float64MultiArray s;
        s.data = {static_cast<double>(res.frame), t, res.time.total, static_cast<double>(res.n_plane),
                  static_cast<double>(res.n_dist), res.alpha, static_cast<double>(last_kf_id_ + 1),
                  static_cast<double>(params_.backend_enable ? system_->Backend().NumLoops() : 0),
                  static_cast<double>(res.epoch)};
        stats_pub_->publish(s);

        res.world_points.clear();
        res.world_points.shrink_to_fit();
        res.labels.clear();
        res.labels.shrink_to_fit();
        std::lock_guard<std::mutex> lock(log_mutex_);
        logs_.push_back({res, last_kf_id_});
        if (res.keyframe)
        {
            logs_.back().r.keyframe->cloud.reset();
        }
    }

    // ------------------------------------------------------------------------------ visualization thread
    using VoxelCloud = std::unordered_map<VoxelKey, Vec3f, VoxelKeyHash>;

    /// Moves the queued full-density keyframe clouds into `clouds`, downsampled by `global_map_voxel`.
    void TakeKeyframeClouds(std::unordered_map<int, std::vector<Vec3f>>& clouds)
    {
        std::vector<std::pair<int, std::shared_ptr<const std::vector<Vec3f>>>> queue;
        {
            std::lock_guard<std::mutex> lock(dense_mutex_);
            queue.swap(dense_queue_);
        }
        const double inv = 1.0 / global_map_voxel_;
        for (auto& [id, dense] : queue)
        {
            VoxelCloud cells;
            for (const Vec3f& p : *dense)
                cells.emplace(ToKey(p.cast<double>(), inv), p);
            std::vector<Vec3f>& out = clouds[id];
            out.reserve(cells.size());
            for (const auto& kv : cells)
                out.push_back(kv.second);
            dense.reset();
        }
    }

    void VizLoop()
    {
        // Global map = settled part (keyframes the window BA no longer moves, inserted once) + tail
        // (newest keyframes, redone every time). Only a loop closure rebuilds the settled part.
        std::unordered_map<int, std::vector<Vec3f>> clouds;  // keyframe id -> body frame, downsampled
        VoxelCloud settled;
        std::vector<Pose> settled_poses;  // poses used in `settled`, by node index
        const std::size_t tail_size = static_cast<std::size_t>(std::max(1, params_.backend.ba_window));
        const double inv = 1.0 / global_map_voxel_;
        auto insert = [&](const std::vector<Vec3f>& cloud, const Pose& T, VoxelCloud& into) {
            const Eigen::Matrix3f R = T.q.toRotationMatrix().cast<float>();
            const Vec3f t = T.p.cast<float>();
            for (const Vec3f& p : cloud)
            {
                const Vec3f w = R * p + t;
                into.emplace(ToKey(w.cast<double>(), inv), w);
            }
        };
        auto moved = [](const Pose& a, const Pose& b) {
            const Pose d = a.Inverse() * b;
            return d.p.norm() > 0.01 || LogQuat(d.q).norm() > 1e-3;
        };
        auto next = std::chrono::steady_clock::now();
        while (running_)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (!params_.backend_enable)
                continue;
            TakeKeyframeClouds(clouds);
            if (std::chrono::steady_clock::now() < next)
                continue;
            next = std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int>(global_map_period_ * 1000));
            const GraphSnapshot g = system_->Backend().Snapshot();
            if (g.ids.empty())
                continue;
            PublishGraph(g);
            if (global_map_pub_->get_subscription_count() == 0)
                continue;

            // a node can reach the graph just before its cloud reaches this thread
            std::size_t n = 0;
            while (n < g.ids.size() && clouds.count(g.ids[n]))
                ++n;
            for (std::size_t k = 0; k < settled_poses.size(); ++k)
                if (moved(settled_poses[k], g.poses[k]))
                {
                    settled.clear();
                    settled_poses.clear();
                    break;
                }
            const std::size_t n_settled = std::max(settled_poses.size(), n > tail_size ? n - tail_size : 0);
            for (std::size_t k = settled_poses.size(); k < n_settled; ++k)
            {
                insert(clouds.at(g.ids[k]), g.poses[k], settled);
                settled_poses.push_back(g.poses[k]);
            }
            VoxelCloud tail;
            for (std::size_t k = n_settled; k < n; ++k)
                insert(clouds.at(g.ids[k]), g.poses[k], tail);

            std::vector<Vec3f> pts;
            std::vector<float> inten;
            pts.reserve(settled.size() + tail.size());
            inten.reserve(settled.size() + tail.size());
            auto add = [&](const Vec3f& p) {
                pts.push_back(p);
                inten.push_back(p.z());
            };
            for (const auto& kv : settled)
                add(kv.second);
            for (const auto& kv : tail)
                if (!settled.count(kv.first))
                    add(kv.second);
            global_map_pub_->publish(MakeCloud(pts, inten, world_frame_, g.stamps.back()));
        }
    }

    void PublishGraph(const GraphSnapshot& g)
    {
        std::unordered_map<int, int> idx;
        for (std::size_t k = 0; k < g.ids.size(); ++k)
            idx[g.ids[k]] = static_cast<int>(k);
        auto base = [&](int id, const std::string& ns, int type) {
            visualization_msgs::msg::Marker m;
            m.header.frame_id = world_frame_;
            m.header.stamp = ToStamp(g.stamps.back());
            m.ns = ns;
            m.id = id;
            m.type = type;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.orientation.w = 1.0;
            return m;
        };
        auto pt = [](const Pose& T) {
            geometry_msgs::msg::Point p;
            p.x = T.p.x(), p.y = T.p.y(), p.z = T.p.z();
            return p;
        };
        auto nodes = base(0, "keyframes", visualization_msgs::msg::Marker::SPHERE_LIST);
        nodes.scale.x = nodes.scale.y = nodes.scale.z = 0.6;
        nodes.color.r = 1.0f, nodes.color.g = 0.2f, nodes.color.b = 0.8f, nodes.color.a = 1.0f;  // magenta
        for (const auto& T : g.poses)
            nodes.points.push_back(pt(T));
        auto lio = base(1, "lio_edges", visualization_msgs::msg::Marker::LINE_LIST);
        lio.scale.x = 0.15;
        lio.color.r = 0.2f, lio.color.g = 0.9f, lio.color.b = 0.2f, lio.color.a = 0.8f;  // green
        for (const auto& e : g.lio_edges)
        {
            lio.points.push_back(pt(g.poses[idx[e.first]]));
            lio.points.push_back(pt(g.poses[idx[e.second]]));
        }
        auto loops = base(2, "loop_edges", visualization_msgs::msg::Marker::LINE_LIST);
        loops.scale.x = 0.4;
        loops.color.r = 1.0f, loops.color.g = 0.15f, loops.color.b = 0.15f, loops.color.a = 1.0f;  // red
        for (const auto& e : g.loop_edges)
        {
            loops.points.push_back(pt(g.poses[idx[e.first]]));
            loops.points.push_back(pt(g.poses[idx[e.second]]));
        }
        if (loops.points.empty())
            loops.action = visualization_msgs::msg::Marker::DELETE;
        visualization_msgs::msg::MarkerArray node_arr, edge_arr;
        node_arr.markers = {nodes};
        edge_arr.markers = {lio, loops};
        graph_nodes_pub_->publish(node_arr);
        graph_edges_pub_->publish(edge_arr);

        nav_msgs::msg::Path path;
        path.header.frame_id = world_frame_;
        path.header.stamp = ToStamp(g.stamps.back());
        for (std::size_t k = 0; k < g.poses.size(); ++k)
        {
            geometry_msgs::msg::PoseStamped ps;
            ps.header.frame_id = world_frame_;
            ps.header.stamp = ToStamp(g.stamps[k]);
            ps.pose = ToMsg(g.poses[k]);
            path.poses.push_back(ps);
        }
        slam_path_pub_->publish(path);
    }

    // ------------------------------------------------------------------------------ results
    bool SaveResults(const std::string& dir)
    {
        if (dir.empty())
            return false;
        namespace fs = std::filesystem;
        fs::create_directories(dir);
        system_->Flush();
        std::vector<FrameLog> logs;
        {
            std::lock_guard<std::mutex> lock(log_mutex_);
            logs = logs_;
        }
        const GraphSnapshot g = system_->Backend().Snapshot();
        const auto kfs = system_->Backend().Keyframes();
        std::unordered_map<int, Pose> final_pose, orig_pose;
        for (std::size_t k = 0; k < g.ids.size(); ++k)
            final_pose[g.ids[k]] = g.poses[k];
        for (const auto& kf : kfs)
            orig_pose[kf.id] = kf.T_orig;

        std::ofstream fcsv(dir + "/frontend.csv");
        fcsv << "frame,stamp,t_preprocess_ms,t_deskew_ms,t_residual_ms,t_matching_ms,t_quality_ms,t_keyframe_ms,"
                "t_map_ms,t_total_ms,n_raw,n_filtered,n_source,n_plane,n_dist,n_unmatched,alpha,outer_iters,"
                "solver_iters,cost_final";
        for (const char* pfx : {"Hpl", "Hpd", "Hall"})
            for (const char* sfx : {"roll", "pitch", "yaw", "fwd", "lat", "up"})
                fcsv << ',' << pfx << '_' << sfx;
        fcsv << ",eig_min_rot,eig_min_trans,degenerate,px,py,pz,qx,qy,qz,qw,ox,oy,oz,oqx,oqy,oqz,oqw,vx,vy,vz,bgx,bgy,"
                "bgz,bax,bay,baz,gx,gy,gz,gbx,gby,gbz,is_keyframe,kf_id,epoch\n";
        std::ofstream fon(dir + "/odom_online.tum"), fraw(dir + "/odom_raw.tum"), fslam(dir + "/slam.tum");
        for (const auto& L : logs)
        {
            const FrameResult& r = L.r;
            const auto& tm = r.time;
            const Pose T(r.state.q, r.state.p);
            const Vec3 gb = r.state.q.conjugate() * r.gravity;
            fcsv << std::setprecision(10) << r.frame << ',' << std::fixed << std::setprecision(6) << r.state.t << ','
                 << std::setprecision(4) << tm.preprocess << ',' << tm.deskew << ',' << tm.residual << ','
                 << tm.matching << ',' << tm.quality << ',' << tm.keyframe << ',' << tm.map << ',' << tm.total << ','
                 << r.n_raw << ',' << r.n_filtered << ',' << r.n_source << ',' << r.n_plane << ',' << r.n_dist << ','
                 << r.n_none << ',' << r.alpha << ',' << r.outer_iterations << ',' << r.solver_iterations << ','
                 << std::scientific << std::setprecision(6) << r.final_cost;
            for (const Vec6* h : {&r.hdiag_pl, &r.hdiag_pd, &r.hdiag_all})
                for (int k = 0; k < 6; ++k)
                    fcsv << ',' << (*h)(k);
            fcsv << ',' << r.eig_min_rot << ',' << r.eig_min_trans << std::fixed << std::setprecision(7) << ','
                 << (r.degenerate ? 1 : 0);
            auto pose = [&](const Pose& P) {
                fcsv << ',' << P.p.x() << ',' << P.p.y() << ',' << P.p.z() << ',' << P.q.x() << ',' << P.q.y() << ','
                     << P.q.z() << ',' << P.q.w();
            };
            pose(T);
            pose(r.T_orig);
            auto vec = [&](const Vec3& v) { fcsv << ',' << v.x() << ',' << v.y() << ',' << v.z(); };
            vec(r.state.v);
            vec(r.state.bg);
            vec(r.state.ba);
            vec(r.gravity);
            vec(gb);
            fcsv << ',' << (r.keyframe ? 1 : 0) << ',' << (r.keyframe ? r.keyframe->id : -1) << ',' << r.epoch << '\n';

            WriteTum(fon, r.state.t, T);
            WriteTum(fraw, r.state.t, r.T_orig);
            auto fp = final_pose.find(L.kf_ref);
            auto op = orig_pose.find(L.kf_ref);
            if (fp != final_pose.end() && op != orig_pose.end())
                WriteTum(fslam, r.state.t, fp->second * op->second.Inverse() * r.T_orig);
            else
                WriteTum(fslam, r.state.t, T);
        }

        std::ofstream fk(dir + "/keyframes.csv"), fkt(dir + "/keyframes.tum");
        fk << "kf_id,frame,stamp,x,y,z,qx,qy,qz,qw,ox,oy,oz,oqx,oqy,oqz,oqw\n";
        for (const auto& kf : kfs)
        {
            const Pose& F = final_pose[kf.id];
            fk << kf.id << ',' << kf.frame << ',' << std::fixed << std::setprecision(6) << kf.stamp;
            for (const Pose* P : {&F, &kf.T_orig})
                fk << ',' << P->p.x() << ',' << P->p.y() << ',' << P->p.z() << ',' << P->q.x() << ',' << P->q.y()
                   << ',' << P->q.z() << ',' << P->q.w();
            fk << '\n';
            WriteTum(fkt, kf.stamp, F);
        }

        std::ofstream fl(dir + "/loops.csv");
        fl << "wall,query_id,cand_id,query_stamp,cand_stamp,votes,tri_inliers,plane_overlap,reverse_overlap,"
              "accepted,reason,tx,ty,tz,qx,qy,qz,qw\n";
        for (const auto& r : system_->Loop().Records())
        {
            std::string reason = r.reason;
            std::replace(reason.begin(), reason.end(), ',', ';');
            fl << std::fixed << std::setprecision(3) << r.wall << ',' << r.query_id << ',' << r.cand_id << ','
               << std::setprecision(6) << r.query_stamp << ',' << r.cand_stamp << ',' << r.votes << ','
               << r.tri_inliers << ',' << r.plane_overlap << ',' << r.reverse_overlap << ','
               << (r.accepted ? 1 : 0) << ',' << reason << ',' << r.T.p.x() << ',' << r.T.p.y() << ',' << r.T.p.z()
               << ',' << r.T.q.x() << ',' << r.T.q.y() << ',' << r.T.q.z() << ',' << r.T.q.w() << '\n';
        }
        std::ofstream fb(dir + "/backend.csv");
        fb << "wall,event,duration_ms,n_nodes,n_loop_edges,info\n";
        for (const auto& e : system_->Backend().Events())
        {
            std::string info = e.info;
            std::replace(info.begin(), info.end(), ',', ';');
            fb << std::fixed << std::setprecision(3) << e.wall << ',' << e.event << ',' << e.duration_ms << ','
               << e.n_nodes << ',' << e.n_loops << ',' << info << '\n';
        }
        saved_ = true;
        RCLCPP_INFO(get_logger(), "results saved to %s (%zu frames, %zu keyframes, %d loops)", dir.c_str(),
                    logs.size(), kfs.size(), system_->Backend().NumLoops());
        return true;
    }

    SystemParams params_;
    std::string lidar_topic_ = "/points_raw", imu_topic_ = "/imu_raw";
    std::string world_frame_ = "map", body_frame_ = "imu_link", lidar_frame_ = "velodyne";
    std::string result_dir_;
    bool save_on_exit_ = true;
    bool reliable_sensors_ = true;
    double point_time_scale_ = 1.0;
    int submap_every_ = 10;
    double global_map_period_ = 2.0;
    double global_map_voxel_ = 0.3;
    double imu_wait_timeout_ = 1.0;

    std::unique_ptr<SlamSystem> system_;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_, slam_path_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr plane_pub_, dist_pub_, submap_pub_, global_map_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr graph_nodes_pub_, graph_edges_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr stats_pub_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr save_srv_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
    std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_;

    std::mutex scan_mutex_;
    std::condition_variable scan_cv_;
    std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> scans_;
    std::atomic<bool> running_{false};
    std::thread frontend_thread_, viz_thread_;
    nav_msgs::msg::Path path_;
    std::mutex dense_mutex_;
    std::vector<std::pair<int, std::shared_ptr<const std::vector<Vec3f>>>> dense_queue_;  // new keyframes -> viz thread
    std::mutex log_mutex_;
    std::vector<FrameLog> logs_;
    int last_kf_id_ = -1;
    bool saved_ = false;
};

}  // namespace hch

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<hch::HchNode>();
    rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
    exec.add_node(node);
    exec.spin();
    node.reset();
    rclcpp::shutdown();
    return 0;
}

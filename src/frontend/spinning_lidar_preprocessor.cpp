#include "hch_slam/frontend/spinning_lidar_preprocessor.hpp"

#include <cmath>
#include <limits>
#include <unordered_map>

namespace hch
{
Scan SpinningLidarPreprocessor::Process(const RawScan& raw) const
{
    Scan scan;
    scan.stamp = raw.stamp;
    scan.n_raw = raw.points.size();

    const double min_r2 = params_.min_range * params_.min_range;
    const double max_r2 = params_.max_range * params_.max_range;
    const double two_pi = 2.0 * M_PI;
    const double start = params_.start_azimuth_deg * M_PI / 180.0;
    const double inv_voxel = params_.voxel_size > 0.0 ? 1.0 / params_.voxel_size : 0.0;
    const double elev_corr = params_.elevation_correction_deg * M_PI / 180.0;

    // Voxel downsample keeps, per voxel, the point closest to the voxel centre.
    struct Cell
    {
        Point point;
        double dist2;
    };
    std::unordered_map<VoxelKey, Cell, VoxelKeyHash> cells;
    cells.reserve(raw.points.size() / 4 + 16);
    std::vector<Point> kept;

    scan.filtered.reserve(raw.points.size());
    for (const RawPoint& rp : raw.points)
    {
        if (!std::isfinite(rp.x) || !std::isfinite(rp.y) || !std::isfinite(rp.z))
            continue;
        if (rp.ring >= 0)
        {
            if (rp.ring < params_.ring_min || rp.ring > params_.ring_max)
                continue;
            if (params_.ring_stride > 1 && (rp.ring - params_.ring_min) % params_.ring_stride != 0)
                continue;
        }
        Vec3 p(rp.x, rp.y, rp.z);
        if (elev_corr != 0.0)
        {
            const Vec3 axis = p.cross(Vec3::UnitZ());
            const double an = axis.norm();
            if (an > 1e-6)
                p = Eigen::AngleAxisd(elev_corr, axis / an) * p;
        }
        const double r2 = p.squaredNorm();
        if (r2 < min_r2 || r2 > max_r2)
            continue;

        double t = rp.time;
        if (!std::isfinite(t))
        {
            t = raw.stamp;
            if (params_.restore_time)
            {
                const double az = std::atan2(p.y(), p.x());
                double s = params_.clockwise ? (start - az) / two_pi : (az - start) / two_pi;
                s -= std::floor(s);
                t = raw.stamp + (s - params_.stamp_fraction) * params_.scan_period;
            }
        }
        const Point pt{p, t, rp.intensity};
        scan.filtered.push_back(pt);
        if (inv_voxel <= 0.0)
        {
            kept.push_back(pt);
            continue;
        }
        const VoxelKey key = ToKey(p, inv_voxel);
        const Vec3 center((key.x + 0.5) * params_.voxel_size, (key.y + 0.5) * params_.voxel_size,
                          (key.z + 0.5) * params_.voxel_size);
        const double d2 = (p - center).squaredNorm();
        auto it = cells.find(key);
        if (it == cells.end())
            cells.emplace(key, Cell{pt, d2});
        else if (d2 < it->second.dist2)
            it->second = Cell{pt, d2};
    }
    scan.n_filtered = scan.filtered.size();
    if (inv_voxel > 0.0)
    {
        kept.reserve(cells.size());
        for (auto& kv : cells)
            kept.push_back(kv.second.point);
    }
    scan.points = std::move(kept);
    scan.t_begin = std::numeric_limits<double>::max();
    scan.t_end = -std::numeric_limits<double>::max();
    for (const Point& pt : scan.points)
    {
        scan.t_begin = std::min(scan.t_begin, pt.t);
        scan.t_end = std::max(scan.t_end, pt.t);
    }
    if (scan.points.empty())
        scan.t_begin = scan.t_end = raw.stamp;
    return scan;
}

}  // namespace hch

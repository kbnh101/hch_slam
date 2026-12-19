# HCH-SLAM result directory format

`hch_node` writes these files into `result_dir` when `~/save_results` is called or at shutdown.
`eval_online.py` adds `gt.tum`, `metrics.json` and `config.yaml`.

All CSV files are comma separated with one header row. Times are seconds (ROS stamp) unless the
column ends in `_ms`.

## frontend.csv — one row per processed LiDAR frame

| column(s) | meaning |
|---|---|
| `frame` | frame index (0-based, processed frames only) |
| `stamp` | state time of the frame (scan end time) |
| `t_preprocess_ms, t_deskew_ms, t_residual_ms, t_matching_ms, t_quality_ms, t_keyframe_ms, t_map_ms, t_total_ms` | wall time per frontend module. `t_residual_ms` = correspondence search + H/g accumulation summed over outer iterations, `t_matching_ms` = Ceres solves summed over outer iterations, `t_map_ms` = voxel map update |
| `n_raw, n_filtered, n_source` | raw points, after ring/range filter, after voxel downsample |
| `n_plane, n_dist, n_unmatched` | source points used as point-to-plane, point-to-distribution, without a correspondence (final outer iteration) |
| `alpha` | `n_plane / (n_plane + n_dist)` |
| `outer_iters, solver_iters, cost_final` | correspondence re-association count, total Ceres iterations, final Ceres cost |
| `Hpl_roll, Hpl_pitch, Hpl_yaw, Hpl_fwd, Hpl_lat, Hpl_up` | diagonal of the point-to-plane information matrix (NOT multiplied by alpha) |
| `Hpd_*` (same six suffixes) | diagonal of the point-to-distribution information (NOT multiplied by 1-alpha) |
| `Hall_*` (same six suffixes) | diagonal of `alpha*Hpl + (1-alpha)*Hpd` (what the LiDAR factor uses) |
| | All three are expressed in the *heading frame*: `fwd` = direction of travel (horizontal), `up` = opposite gravity, `lat` = up x fwd. `roll/pitch/yaw` are rotations about fwd/lat/up. Units rad^-2 and m^-2. |
| `eig_min_rot, eig_min_trans` | smallest eigenvalue of the rotation / translation 3x3 block of the `Hall` information |
| `degenerate` | 1 if the matching-quality check rejected/down-weighted LiDAR this frame |
| `px,py,pz,qx,qy,qz,qw` | online pose (IMU/body frame in the current, possibly backend-corrected, odom frame) |
| `ox,oy,oz,oqx,oqy,oqz,oqw` | the same pose in the original, never-corrected odom frame (raw LIO) |
| `vx,vy,vz` | velocity, current odom frame |
| `bgx,bgy,bgz` | gyro bias [rad/s] |
| `bax,bay,baz` | accel bias [m/s^2] |
| `gx,gy,gz` | estimated gravity vector, current odom frame [m/s^2] (norm fixed to 9.80665) |
| `gbx,gby,gbz` | estimated gravity expressed in the body frame: `R^T g` |
| `is_keyframe, kf_id, epoch` | keyframe flag, keyframe id (-1 if none), backend-correction epoch |

## Trajectories (TUM: `stamp x y z qx qy qz qw`)

* `odom_online.tum` — frontend output per frame as published (includes backend corrections)
* `odom_raw.tum` — frontend per frame in the original odom frame (no corrections)
* `slam.tum` — per frame, re-anchored to the final optimized keyframe poses
* `keyframes.tum` — final optimized keyframe poses
* `gt.tum` — OXTS (GPS + INS) ground truth of the IMU frame, local Mercator ENU

## keyframes.csv
`kf_id, frame, stamp, x,y,z,qx,qy,qz,qw` (final) `, ox,oy,oz,oqx,oqy,oqz,oqw` (raw odom)

## loops.csv — every loop candidate that reached geometric verification
`wall, query_id, cand_id, query_stamp, cand_stamp, votes, tri_inliers, plane_overlap, reverse_overlap, accepted, reason, tx,ty,tz,qx,qy,qz,qw`
(`T` = pose of the query keyframe in the candidate keyframe frame)

## backend.csv
`wall, event, duration_ms, n_nodes, n_loop_edges, info` with `event` in `pgo | ba | btc | correction`

## metrics.json (eval_online.py)
```json
{"slam": {"ate_trans_rmse": m, "ate_trans_mean": m, "ate_trans_max": m, "ate_rot_rmse_deg": deg,
          "rpe_trans_rmse": m, "rpe_rot_rmse_deg": deg, "rpe_delta": "1.0 s",
          "kitti_trans_pct": %, "kitti_rot_deg_per_100m": deg, "length_m": m, "n": N},
 "odom_online": {...}, "odom_raw": {...}, "keyframes": {...},
 "runtime": {"frames": N, "wall_s": s, "fps": f, "frontend_mean_ms": ms}}
```

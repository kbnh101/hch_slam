# data

Large files are not tracked by git (see `.gitignore`); only this README is.

```
data/kitti/
  2011_09_30_drive_0028/            KITTI raw drive 0028 (= odometry sequence 08 for frames 1100-5170)
    ros2/                           rosbag2: /points_raw, /imu_raw, /gps/fix   <- eval_online.py default --bag
    ros2_full/                      rosbag2: + /imu_correct, /gps/vel
    ros1/2011_09_30_drive_0028.bag  original ROS 1 bag
    ros2_gt.tum                     OXTS SE(3) ground truth (cache, rebuilt from the bag if missing)
    ros2_kitti08.tum                KITTI odometry 08 reference at the LiDAR stamps (cache)
  seq07/ros2/                       rosbag2 of KITTI odometry sequence 07
  poses/                            KITTI odometry ground-truth poses (07.txt, 08.txt, poses.zip)
```

The old paths in `lidar-inertial-odometer/data/` (`kitti_0028_ros2`, `0028_ros2`, `prism_07`,
`prism_reference`, `2011_09_30_drive_0028.bag`) are symlinks to these, for `prism_lio` and
`lidar_inertial_odometer`.

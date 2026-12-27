#!/usr/bin/env python3
"""Online evaluation of HCH-SLAM.

1. launches `hch.launch.py` (node + RViz with Frontend / Backend groups) and waits for RViz,
2. replays the rosbag2 as fast as the frontend can process it (or at `--rate` x bag speed): the next
   scan is published as soon as the node has answered all but `--max-in-flight - 1` scans
   (`~/frame_stats`), so nothing is dropped,
3. calls `~/save_results`, builds the OXTS ground truth (cached next to the bag) and prints
   SE(3) ATE / RPE for slam, odom_online, odom_raw and keyframes into RESULT_DIR/metrics.json,
4. with RViz, keeps it open until the RViz window is closed or Ctrl+C (`--no-hold` to exit at once).

    ros2 run hch_slam eval_online.py --bag data/kitti/2011_09_30_drive_0028/ros2 --result results/run1
    ros2 run hch_slam eval_online.py ... --rate 1.0          # bag speed
    ros2 run hch_slam eval_online.py ... --no-rviz --set match.lidar_info_scale=0.2 --set ba.enable=false
"""
import argparse
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hch_eval as te  # noqa: E402


def _source_root():
    """hch_slam source directory, if reachable (source tree or --symlink-install), else None."""
    d = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    return d if os.path.exists(os.path.join(d, 'package.xml')) else None


def _share_dir():
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory('hch_slam')
    except Exception:  # noqa: BLE001 - not sourced: run from the source tree
        return _source_root()


SRC = _source_root()
SHARE = _share_dir()
DEFAULT_BAG = os.path.join(SRC, 'data', 'kitti', '2011_09_30_drive_0028', 'ros2') if SRC else None
DEFAULT_KITTI08 = os.path.join(SRC, 'data', 'kitti', 'poses', '08.txt') if SRC else None


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bag', default=DEFAULT_BAG, help=f'rosbag2 directory (default {DEFAULT_BAG})')
    ap.add_argument('--config', default=os.path.join(SHARE, 'config', 'kitti.yaml') if SHARE else None)
    ap.add_argument('--result', '--out', dest='out', default=None,
                    help='result directory (default <hch_slam>/results/<time>)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='parameter override (repeatable)')
    ap.add_argument('--no-rviz', action='store_true')
    ap.add_argument('--no-hold', action='store_true', help='close RViz right after the evaluation')
    ap.add_argument('--rate', type=float, default=0.0, help='playback rate x bag time (0 = as fast as possible)')
    ap.add_argument('--start', type=float, default=0.0, help='skip seconds from bag start')
    ap.add_argument('--duration', type=float, default=0.0, help='bag seconds to play (0 = all)')
    ap.add_argument('--max-in-flight', type=int, default=2)
    ap.add_argument('--timeout', type=float, default=10.0, help='seconds without an answer before skipping a scan')
    ap.add_argument('--gt', default=None, help='GT TUM file (default: built from the bag and cached)')
    ap.add_argument('--kitti08', default=None,
                    help='KITTI odometry poses/08.txt: also evaluate frames 1100-5170 against it (full drive '
                         '0028 only; default data/kitti/poses/08.txt when --bag is the default 0028 bag)')
    ap.add_argument('--view', action='store_true', help='open result_viewer.py at the end')
    ap.add_argument('--png', action='store_true', help='render result_viewer tabs to RESULT_DIR/png')
    ap.add_argument('--node-cmd', default=None, help='run this instead of ros2 launch (advanced)')
    a = ap.parse_args()
    if not a.bag:
        ap.error('--bag is required (default bag not found)')
    if not a.config:
        ap.error('--config is required (hch_slam share directory not found)')
    a.bag = os.path.abspath(a.bag.rstrip('/'))
    if not os.path.exists(os.path.join(a.bag, 'metadata.yaml')):
        ap.error(f'not a rosbag2 directory: {a.bag}')
    if a.kitti08 is None and DEFAULT_BAG and os.path.realpath(a.bag) == os.path.realpath(DEFAULT_BAG):
        a.kitti08 = DEFAULT_KITTI08
    return a


def write_config(args, out):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    params = cfg['/**']['ros__parameters']
    for kv in args.set:
        key, val = kv.split('=', 1)
        v = yaml.safe_load(val)
        if isinstance(params.get(key), float) and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)  # ROS parameters are strictly typed
        params[key] = v
    params['result_dir'] = out
    path = os.path.join(out, 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path, params


class Player:
    """Paced rosbag2 player (rclpy)."""

    def __init__(self, args, params):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
        from std_msgs.msg import Float64MultiArray
        self.rclpy = rclpy
        rclpy.init()
        self.node = Node('hch_eval_player')
        self.args = args
        self.params = params
        self.answered = 0
        self.last_stats = None
        self.last_answer_wall = time.monotonic()
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=200,
                         durability=DurabilityPolicy.VOLATILE)
        self.qos = qos
        self.node.create_subscription(Float64MultiArray, '/hch_slam/frame_stats', self.on_stats, 1000)
        self.pubs = {}
        self.proc = None
        self.log_path = None

    def on_stats(self, msg):
        self.answered += 1
        self.last_answer_wall = time.monotonic()
        if len(msg.data) >= 9 and msg.data[0] >= 0:
            self.last_stats = list(msg.data)

    def spin(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=min(0.02, max(0.0, end - time.monotonic())))

    def run(self):
        import rosbag2_py
        from rosidl_runtime_py.utilities import get_message
        a = self.args
        lidar, imu = self.params.get('lidar_topic', '/points_raw'), self.params.get('imu_topic', '/imu_raw')
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id='sqlite3'),
                    rosbag2_py.ConverterOptions('cdr', 'cdr'))
        types = {t.name: t.type for t in reader.get_all_topics_and_types()}
        for topic in (lidar, imu):
            if topic not in types:
                raise RuntimeError(f'{topic} not in bag')
            self.pubs[topic] = self.node.create_publisher(get_message(types[topic]), topic, self.qos)
        reader.set_filter(rosbag2_py.StorageFilter(topics=[lidar, imu]))

        # wait for the node's subscriptions
        t0 = time.monotonic()
        while self.pubs[lidar].get_subscription_count() == 0 or self.pubs[imu].get_subscription_count() == 0:
            self.spin(0.1)
            self.check_alive()
            if time.monotonic() - t0 > 60:
                raise RuntimeError('hch_slam did not subscribe within 60 s')
        if not a.no_rviz:
            # start playback only once RViz listens, so the map is drawn from the first scan
            print('[eval] waiting for RViz ...', flush=True)
            while self.node.count_subscribers('/hch_slam/frontend/cloud_plane') == 0:
                self.spin(0.2)
                self.check_alive()
                if time.monotonic() - t0 > 60:
                    print('[eval] RViz did not subscribe within 60 s; playing anyway')
                    break
        self.spin(0.5)

        first = None
        play0 = None
        scans = skipped = 0
        wall0 = time.monotonic()
        last_print = wall0
        while reader.has_next():
            topic, data, stamp = reader.read_next()
            first = first if first is not None else stamp
            el = (stamp - first) * 1e-9
            if el < a.start:
                continue
            if a.duration > 0 and el > a.start + a.duration:
                break
            if a.rate > 0:
                if play0 is None:
                    play0 = (time.monotonic(), el)
                wait = play0[0] + (el - play0[1]) / a.rate - time.monotonic()
                if wait > 0:
                    self.spin(wait)
            if topic == lidar:
                deadline = time.monotonic() + a.timeout
                while scans - self.answered - skipped >= a.max_in_flight:
                    self.rclpy.spin_once(self.node, timeout_sec=0.005)
                    if time.monotonic() > deadline:
                        skipped += 1
                        print(f'[eval] no answer for {a.timeout:.0f}s at scan {scans}; counting it as skipped')
                        deadline = time.monotonic() + a.timeout
                scans += 1
            self.pubs[topic].publish(data)
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
            now = time.monotonic()
            if now - last_print > 2.0 and self.last_stats:
                s = self.last_stats
                wall = now - wall0
                print(f'[eval] bag {el:6.1f}s | scans {scans:5d} | {scans / wall:5.1f} Hz | frontend {s[2]:6.1f} ms | '
                      f'pl {int(s[3]):5d} pd {int(s[4]):5d} alpha {s[5]:.2f} | KF {int(s[6]):4d} | loops {int(s[7])} | '
                      f'corrections {int(s[8])}', flush=True)
                last_print = now
        # drain
        t_end = time.monotonic() + a.timeout
        while self.answered + skipped < scans and time.monotonic() < t_end:
            self.spin(0.05)
        wall = time.monotonic() - wall0
        print(f'[eval] playback done: {scans} scans in {wall:.1f}s ({scans / max(wall, 1e-6):.1f} Hz), '
              f'{self.answered} answered, {skipped} skipped')
        return scans, wall

    def check_alive(self):
        if self.proc is not None and self.proc.poll() is not None:
            raise RuntimeError(f'launch exited with code {self.proc.returncode}; see {self.log_path}')

    def save(self):
        from std_srvs.srv import Trigger
        cli = self.node.create_client(Trigger, '/hch_slam/save_results')
        if not cli.wait_for_service(timeout_sec=30):
            raise RuntimeError('save_results service not available')
        fut = cli.call_async(Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 600:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        return fut.result()

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def main():
    args = parse_args()
    out = os.path.abspath(args.out or os.path.join(SRC or os.getcwd(), 'results',
                                                   datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    os.makedirs(out, exist_ok=True)
    cfg_path, params = write_config(args, out)
    print(f'[eval] bag:        {args.bag}')
    print(f'[eval] result dir: {out}')

    log_path = os.path.join(out, 'node.log')
    log = open(log_path, 'w')
    cmd = args.node_cmd.split() if args.node_cmd else [
        'ros2', 'launch', 'hch_slam', 'hch.launch.py', f'config:={cfg_path}', f'result_dir:={out}',
        f'rviz:={"false" if args.no_rviz else "true"}']
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    player = None
    try:
        player = Player(args, params)
        player.proc, player.log_path = proc, log_path
        scans, wall = player.run()
        res = player.save()
        print(f'[eval] save_results: {res.success} {res.message}')
        player.close()
        player = None
        evaluate(args, out, scans, wall)
        if not args.no_rviz and not args.no_hold and proc.poll() is None:
            print('[eval] done. RViz stays open: close the RViz window or press Ctrl+C to exit.', flush=True)
            while proc.poll() is None:
                time.sleep(0.2)
    except KeyboardInterrupt:
        print('[eval] interrupted')
    except RuntimeError as e:
        print(f'[eval] error: {e}')
        log.flush()
        with open(log_path) as f:
            tail = f.readlines()[-20:]
        print('[eval] node.log (last lines):\n' + ''.join(tail))
        sys.exit(1)
    finally:
        if player:
            player.close()
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        log.close()


def evaluate(args, out, scans, wall):
    if args.gt:
        gt = te.load_tum(args.gt)
    else:
        gt, cache = te.load_or_build_gt(args.bag)
        print(f'[eval] ground truth: {cache}')
    te.save_tum(os.path.join(out, 'gt.tum'), gt)
    metrics = te.evaluate_dir(out, gt)
    fe = te.load_csv(os.path.join(out, 'frontend.csv'))
    if fe and 't_total_ms' in fe:
        metrics['runtime'] = {'frames': int(len(fe['t_total_ms'])), 'wall_s': wall, 'fps': scans / max(wall, 1e-6),
                              'frontend_mean_ms': float(fe['t_total_ms'].mean()),
                              'frontend_p95_ms': float(sorted(fe['t_total_ms'])[int(0.95 * (len(fe['t_total_ms']) - 1))])}
    if args.kitti08 and os.path.exists(args.kitti08) and not args.duration and not args.start:
        try:
            gt08, cache08 = te.load_or_build_kitti08(args.bag, args.kitti08)
            te.save_tum(os.path.join(out, 'gt_kitti08.tum'), gt08)
            metrics['kitti08'] = te.evaluate_dir(out, gt08, names=('slam', 'odom_online', 'odom_raw'))
            for m in metrics['kitti08'].values():
                m.pop('tilt_rmse_deg', None)  # camera-based reference frame is not gravity aligned
            print(f'[eval] KITTI 08 reference: {cache08}')
        except Exception as e:  # noqa: BLE001 - reference is optional
            print(f'[eval] KITTI 08 evaluation skipped: {e}')
    loops = te.load_csv(os.path.join(out, 'loops.csv'))
    if loops and 'accepted' in loops:
        metrics['loops'] = {'candidates_verified': int(len(loops['accepted'])), 'accepted': int(loops['accepted'].sum())}
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=1)
    print(te.format_table(metrics))
    if 'kitti08' in metrics:
        print('[eval] KITTI odometry 08 (frames 1100-5170):')
        print(te.format_table(metrics['kitti08']))
    if 'runtime' in metrics:
        r = metrics['runtime']
        print(f"[eval] frontend {r['frontend_mean_ms']:.1f} ms mean / {r['frontend_p95_ms']:.1f} ms p95, "
              f"{r['fps']:.1f} Hz end-to-end")
    if 'loops' in metrics:
        print(f"[eval] loops: {metrics['loops']}")
    viewer = os.path.join(HERE, 'result_viewer.py')
    if args.png:
        subprocess.call([sys.executable, viewer, out, '--save-png', os.path.join(out, 'png')])
    if args.view:
        subprocess.call([sys.executable, viewer, out])


if __name__ == '__main__':
    main()

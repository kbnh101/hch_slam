#!/usr/bin/env python3
"""Run several eval_online.py variants in parallel (one ROS_DOMAIN_ID each) and tabulate metrics.

    python3 sweep.py --duration 60 --jobs 3 \
        --variant base \
        --variant nograv:estimator.estimate_gravity=false \
        --variant ccw:preprocess.clockwise=false,preprocess.start_azimuth_deg=0
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))  # hch_slam source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', action='append', required=True, help='name[:k=v,k=v]')
    ap.add_argument('--duration', type=float, default=0.0)
    ap.add_argument('--start', type=float, default=0.0)
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--root', default=os.path.join(ROOT, 'results', 'sweep'))
    ap.add_argument('--bag', default=None, help='rosbag2 directory (default: eval_online.py default)')
    ap.add_argument('--traj', default='slam')
    a = ap.parse_args()
    todo = []
    for v in a.variant:
        name, _, sets = v.partition(':')
        todo.append((name, [s for s in sets.split(',') if s]))
    running, done = [], []
    domain = 40
    while todo or running:
        while todo and len(running) < a.jobs:
            name, sets = todo.pop(0)
            out = os.path.join(a.root, name)
            cmd = [sys.executable, os.path.join(HERE, 'eval_online.py'), '--no-rviz', '--out', out,
                   '--duration', str(a.duration), '--start', str(a.start)]
            if a.bag:
                cmd += ['--bag', a.bag]
            for s in sets:
                cmd += ['--set', s]
            env = dict(os.environ, ROS_DOMAIN_ID=str(domain))
            domain += 1
            os.makedirs(out, exist_ok=True)
            log = open(os.path.join(out, 'eval.log'), 'w')
            running.append((name, out, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        for r in list(running):
            if r[2].poll() is not None:
                r[3].close()
                running.remove(r)
                done.append(r)
        time.sleep(1)
    keys = ['ate_trans_rmse', 'ate_rot_rmse_deg', 'ate_xy_rmse', 'ate_z_rmse', 'rpe_trans_rmse', 'rpe_rot_rmse_deg',
            'kitti_trans_pct', 'kitti_rot_deg_per_100m', 'tilt_rmse_deg']
    print(f'{"variant":<22}' + ''.join(f'{k[:14]:>15}' for k in keys) + f'{"fe_ms":>8}{"loops":>6}')
    for name, out, _, _ in sorted(done):
        try:
            m = json.load(open(os.path.join(out, 'metrics.json')))
        except Exception:
            print(f'{name:<22} FAILED (see {out}/eval.log)')
            continue
        t = m.get(a.traj, {})
        rt = m.get('runtime', {}).get('frontend_mean_ms', float('nan'))
        lp = m.get('loops', {}).get('accepted', 0)
        print(f'{name:<22}' + ''.join(f'{t.get(k, float("nan")):>15.4f}' for k in keys) + f'{rt:>8.1f}{lp:>6}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Inspect a HCH result directory interactively or export one PNG per tab."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hch_eval import (GRAVITY, evaluate, interpolate, load_csv, load_tum,
                         quat_to_rot, rot_angle)

TRAJECTORIES = ('slam', 'odom_online', 'odom_raw', 'keyframes')
MODULES = ('preprocess', 'deskew', 'residual', 'matching', 'quality', 'keyframe', 'map')
TIMES = tuple(f't_{module}_ms' for module in MODULES)


def read_file(path, loader, default=None):
    if not path.is_file() or not path.stat().st_size:
        return default
    try:
        return loader(path)
    except (OSError, ValueError, IndexError, csv.Error) as exc:
        print(f'{path}: {exc}', file=sys.stderr)
        return default


def numeric(data, *keys):
    return all(k in data and data[k].size and data[k].dtype.kind in 'fiu'
               and np.isfinite(data[k]).any() for k in keys)


def loop_segments(frames, loops, alignment):
    if (not alignment or not numeric(frames, 'kf_id', 'x', 'y', 'z')
            or not numeric(loops, 'accepted', 'query_id', 'cand_id')):
        return []
    xyz = np.column_stack([frames[k] for k in 'xyz'])
    aligned = xyz @ alignment['R'].T + alignment['t']
    points = dict(zip(frames['kf_id'], aligned[:, :2]))
    return [(points[q], points[c])
            for q, c, ok in zip(loops['query_id'], loops['cand_id'], loops['accepted'])
            if ok == 1 and q in points and c in points]


def metrics_text(metrics, saved):
    """Keep current evaluation and saved scores distinct for alternate GT runs."""
    fields = [('ATE m', 'ate_trans_rmse'), ('ATE deg', 'ate_rot_rmse_deg'),
              ('XY m', 'ate_xy_rmse'), ('Z m', 'ate_z_rmse'),
              ('RPE m', 'rpe_trans_rmse'), ('RPE deg', 'rpe_rot_rmse_deg'),
              ('seg %', 'kitti_trans_pct'), ('deg/100m', 'kitti_rot_deg_per_100m')]

    def value(v):
        return f'{v:.4g}' if isinstance(v, (int, float)) else '-'

    lines = []
    for title, source in [('Evaluation', metrics), ('metrics.json', saved)]:
        rows = [(k, source[k]) for k in TRAJECTORIES if isinstance(source.get(k), dict)]
        if rows:
            lines.append(f'{title:<12}{"N":>7}' + ''.join(f' {label:>9}' for label, _ in fields))
            for name, row in rows:
                lines.append(f'{name:<12}{str(row.get("n", "-")):>7}' +
                             ''.join(f' {value(row.get(key)):>9}' for _, key in fields))
            lines.append('')
    runtime = saved.get('runtime')
    if isinstance(runtime, dict) and runtime:
        lines.append('  '.join(f'{k}={value(v)}' for k, v in runtime.items()))
    return '\n'.join(lines).strip() or 'Metrics not available'


class Results:
    def __init__(self, root, gt_path, selected):
        self.front = read_file(root / 'frontend.csv', load_csv, {})
        self.backend = read_file(root / 'backend.csv', load_csv, {})
        self.gt = read_file(gt_path or root / 'gt.tum', load_tum)
        self.time = None
        if numeric(self.front, 'stamp') and np.isfinite(self.front['stamp'][0]):
            self.time = self.front['stamp'] - self.front['stamp'][0]

        self.details = {}
        metrics = {}
        for name in TRAJECTORIES:
            path = root / f'{name}.tum'
            if not path.is_file():
                continue
            self.details[name] = None
            est = read_file(path, load_tum)
            if est and self.gt and len(self.gt) >= 2:
                try:
                    metrics[name], self.details[name] = evaluate(est, self.gt)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    print(f'{path}: {exc}', file=sys.stderr)
        self.selected = selected if selected in self.details else next(iter(self.details), '')
        if selected and selected != self.selected:
            print(f'{selected}.tum not available, using {self.selected or "no trajectory"}',
                  file=sys.stderr)
        saved = read_file(root / 'metrics.json', lambda p: json.loads(p.read_text()))
        self.table = metrics_text(metrics, saved if isinstance(saved, dict) else {})
        self.loops = loop_segments(read_file(root / 'keyframes.csv', load_csv, {}),
                                   read_file(root / 'loops.csv', load_csv, {}),
                                   self.details.get('keyframes'))

    @property
    def detail(self):
        return self.details.get(self.selected)


def unavailable(ax, label=''):
    ax.text(.5, .5, (label + '\n' if label else '') + 'not available',
            transform=ax.transAxes, ha='center', va='center', color='dimgray')


def stack(fig, titles, xlabel='Time [s]'):
    axes = fig.subplots(len(titles), 1, sharex=True)
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel(xlabel)
    return axes


def series(ax, results, keys, *, scale=1, log=False, gray=None):
    data = results.front
    if results.time is None or not numeric(data, *keys):
        unavailable(ax)
        return
    if log:
        if not any(np.any(data[key] > 0) for key in keys):
            unavailable(ax)
            return
        ax.set_yscale('log')
    for i, key in enumerate(keys):
        values = data[key] * scale
        if log:
            values = np.where(values > 0, values, np.nan)
        ax.plot(results.time, values, '--' if i >= 3 else '-',
                label=key.split('_')[-1] if log else key,
                color='0.7' if key == gray else f'C{i}',
                lw=.7 if key == gray else 1.2)
    ax.legend(ncol=3, fontsize=8)


def top_view(fig, results, component):
    ax = fig.subplots()
    ax.set(title=f'{results.selected}  /  {component} error', xlabel='X [m]', ylabel='Y [m]')
    detail = results.detail
    if not detail:
        unavailable(ax, 'Aligned trajectory')
        return
    est, gt = detail['aligned'].positions, detail['gt'].positions
    delta = est - gt
    error = np.linalg.norm(delta[:, :2], axis=1) if component == 'XY' else abs(delta[:, 2])
    ax.plot(*gt[:, :2].T, color='0.55', lw=.9, label='GT')
    segments = np.stack([est[:-1, :2], est[1:, :2]], axis=1)
    path = LineCollection(segments, cmap='RdYlGn_r', linewidths=2.4)
    path.set_array((error[:-1] + error[1:]) / 2)
    path.set_clim(0, error.max() or 1e-9)
    ax.add_collection(path)
    fig.colorbar(path, ax=ax, label=f'{component} error [m]', shrink=.78)
    if results.loops:
        ax.add_collection(LineCollection(results.loops, colors='royalblue', linewidths=.9,
                                         label='Accepted loops', zorder=3))
    for i, marker, color, label in [(0, 'o', 'teal', 'Start'), (-1, 'X', 'black', 'End')]:
        ax.scatter(*est[i, :2], marker=marker, color=color, edgecolor='white',
                   s=70, label=label, zorder=4)
    ax.autoscale_view()
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)


def xy_view(fig, results):
    top_view(fig, results, 'XY')


def z_view(fig, results):
    top_view(fig, results, 'Z')


def hessians(fig, results):
    axes = stack(fig, ['Point-to-distribution', 'Point-to-plane', 'Combined Hessian'])
    for ax, prefix in zip(axes, ('Hpd', 'Hpl', 'Hall')):
        ax.set_ylabel('rad⁻² / m⁻²')
        keys = [f'{prefix}_{k}' for k in ('roll', 'pitch', 'yaw', 'fwd', 'lat', 'up')]
        series(ax, results, keys, log=True)


def correspondence(fig, results):
    counts, ratio = stack(fig, ['Correspondences', 'Plane fraction'])
    counts.set_ylabel('Points')
    series(counts, results, ['n_plane', 'n_dist', 'n_unmatched'], gray='n_unmatched')
    ratio.set(ylim=(0, 1), ylabel='α')
    series(ratio, results, ['alpha'])


def biases(fig, results):
    accel, gyro = stack(fig, ['Accelerometer bias', 'Gyro bias (converted from rad/s)'])
    accel.set_ylabel('Bias [m/s²]')
    gyro.set_ylabel('Bias [deg/s]')
    series(accel, results, ['bax', 'bay', 'baz'])
    series(gyro, results, ['bgx', 'bgy', 'bgz'], scale=180 / np.pi)


def gravity(fig, results):
    body, angle = stack(fig, ['Body gravity', 'Gravity direction and magnitude'])
    body.set_ylabel('Gravity [m/s²]')
    angle.set_ylabel('Direction error [deg]')
    data, time = results.front, results.time
    keys = ['gbx', 'gby', 'gbz']
    if time is None or not numeric(data, *keys):
        unavailable(body)
        unavailable(angle)
        return
    estimated = np.column_stack([data[k] for k in keys])
    magnitude = np.linalg.norm(estimated, axis=1)
    twin = angle.twinx()
    twin.set_ylabel('|g| [m/s²]', color='C3')
    twin.ticklabel_format(useOffset=False)
    twin.plot(time, magnitude, color='C3', lw=1, alpha=.75)

    for i, key in enumerate(keys):
        body.plot(time, estimated[:, i], color=f'C{i}', label=key)
    reference = None
    if results.gt and len(results.gt) >= 2:
        poses, valid = interpolate(results.gt, data['stamp'])
        if valid.any():
            reference = poses.rots.transpose(0, 2, 1) @ [0., 0., -GRAVITY]
            reference[~valid] = np.nan
    if reference is None:
        unavailable(body, 'GT')
        unavailable(angle, 'Direction error')
    else:
        for i, key in enumerate(keys):
            body.plot(time, reference[:, i], '--', color=f'C{i}', label=f'GT {key}')
        dot = np.sum(estimated * reference, axis=1)
        cosine = dot / (np.where(magnitude > 0, magnitude, np.nan) * GRAVITY)
        angle.plot(time, np.degrees(np.arccos(np.clip(cosine, -1, 1))), color='C0')
    body.legend(ncol=2, fontsize=8)


def timing_area(fig, results):
    ax = fig.subplots()
    ax.set(title='Frontend time per frame', xlabel='Time [s]', ylabel='Duration [ms]')
    data = results.front
    if results.time is None or not numeric(data, *TIMES, 't_total_ms'):
        unavailable(ax)
        return
    ax.stackplot(results.time, *(data[k] for k in TIMES), labels=MODULES, alpha=.8)
    ax.plot(results.time, data['t_total_ms'], color='black', lw=1, label='total')
    ax.legend(ncol=2, fontsize=8)
    ax.margins(x=0)


def timing_summary(fig, results):
    bars, hist = fig.subplots(2, 1)
    bars.set(title='Frontend modules', xlabel='Duration [ms]')
    hist.set(title='Total frame time', xlabel='Duration [ms]', ylabel='Frames')
    data = results.front
    if numeric(data, *TIMES):
        values = np.array([data[k] for k in TIMES])
        y = np.arange(len(MODULES))
        bars.barh(y - .2, np.nanmean(values, axis=1), .4, label='Mean')
        bars.barh(y + .2, np.nanpercentile(values, 95, axis=1), .4, label='p95')
        bars.set_yticks(y, MODULES)
        bars.invert_yaxis()
        bars.legend()
    else:
        unavailable(bars)
    if numeric(data, 't_total_ms'):
        total = data['t_total_ms']
        total = total[np.isfinite(total)]
        hist.hist(total, bins=40, alpha=.8)
        hist.axvline(total.mean(), color='black', label=f'Mean {total.mean():.2f} ms')
        median = np.median(total)
        hist.axvline(median, color='C3', ls='--', label=f'Median {median:.2f} ms')
        hist.legend()
    else:
        unavailable(hist)


def errors(fig, results):
    trans, rot = stack(fig, [f'{results.selected}  /  Translation error', 'Rotation error'])
    trans.set_ylabel('Distance [m]')
    rot.set_ylabel('Angle [deg]')
    if not results.detail:
        unavailable(trans)
        unavailable(rot)
        return
    est, gt = results.detail['aligned'], results.detail['gt']
    time = est.stamps - est.stamps[0]
    trans.plot(time, np.linalg.norm(est.positions - gt.positions, axis=1))
    relative = gt.rots.transpose(0, 2, 1) @ quat_to_rot(est.quats)
    rot.plot(time, np.degrees(rot_angle(relative)), color='C1')


def backend(fig, results, export=False):
    if export:
        ax, table = fig.subplots(2, 1)
        table.axis('off')
        table.text(0, .9, results.table, family='monospace', fontsize=9,
                   transform=table.transAxes, va='top', linespacing=1.5)
    else:
        ax = fig.subplots()
    ax.set(title='Backend events', xlabel='Elapsed wall time [s]', ylabel='Duration [ms]')
    data = results.backend
    if not numeric(data, 'wall', 'duration_ms') or 'event' not in data:
        unavailable(ax)
        return
    time = data['wall'] - data['wall'][0]
    for event in np.unique(data['event']):
        mask = data['event'] == event
        ax.scatter(time[mask], data['duration_ms'][mask], s=18, label=event, alpha=.8)
    ax.grid(alpha=.2)
    ax.legend()


# Each tab uses the same two drawing functions in Qt and in headless mode.
TABS = [
    ('XY error / Hessian', 'xy_hessian', xy_view, hessians),
    ('Z error / Correspondence', 'z_correspondence', z_view, correspondence),
    ('IMU / Gravity', 'imu_gravity', biases, gravity),
    ('Timing', 'timing', timing_area, timing_summary),
    ('Error vs time', 'error_vs_time', errors, backend),
]


def export_tabs(results, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    output.mkdir(parents=True, exist_ok=True)
    for title, filename, left, right in TABS:
        fig = Figure(figsize=(18, 8), constrained_layout=True)
        FigureCanvasAgg(fig)
        fig.suptitle(title, fontsize=15)
        first, second = fig.subfigures(1, 2, wspace=.03)
        left(first, results)
        if right is backend:
            backend(second, results, export=True)
        else:
            right(second, results)
        fig.savefig(output / f'{filename}.png', dpi=120)


def show_window(results):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFontDatabase
    from PyQt5.QtWidgets import (QApplication, QComboBox, QLabel, QHBoxLayout,
                                 QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget)
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT

    app = QApplication([sys.argv[0]])
    window = QWidget()
    window.setWindowTitle('HCH-SLAM results')
    layout = QVBoxLayout(window)
    controls = QHBoxLayout()
    controls.addWidget(QLabel('Trajectory'))
    selector = QComboBox()
    selector.addItems(list(results.details))
    selector.setCurrentText(results.selected)
    selector.setEnabled(bool(results.details))
    controls.addWidget(selector)
    controls.addStretch()
    layout.addLayout(controls)
    tabs = QTabWidget()
    layout.addWidget(tabs)
    dynamic = []
    for title, _, left, right in TABS:
        splitter = QSplitter(Qt.Horizontal)
        tabs.addTab(splitter, title)
        for draw in (left, right):
            panel = QWidget()
            column = QVBoxLayout(panel)
            column.setContentsMargins(0, 0, 0, 0)
            canvas = FigureCanvasQTAgg(Figure(constrained_layout=True))
            toolbar = NavigationToolbar2QT(canvas, panel)
            column.addWidget(toolbar)
            column.addWidget(canvas, 1)
            draw(canvas.figure, results)
            if draw in (xy_view, z_view, errors):
                dynamic.append((draw, canvas, toolbar))
            if draw is backend:
                text = QTextEdit()
                text.setReadOnly(True)
                text.setLineWrapMode(QTextEdit.NoWrap)
                text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
                text.setPlainText(results.table)
                column.addWidget(text, 1)
            splitter.addWidget(panel)
        splitter.setSizes([700, 700])

    def select(name):
        results.selected = name
        for draw, canvas, toolbar in dynamic:
            canvas.figure.clear()
            draw(canvas.figure, results)
            toolbar.update()
            canvas.draw_idle()

    selector.currentTextChanged.connect(select)
    window.resize(1440, 880)
    window.show()
    return app.exec_()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_dir', type=Path)
    parser.add_argument('--gt', type=Path, metavar='GT_TUM')
    parser.add_argument('--traj', choices=TRAJECTORIES)
    parser.add_argument('--save-png', type=Path, metavar='OUT_DIR')
    args = parser.parse_args()
    if args.save_png:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        matplotlib.use('Agg')
    results = Results(args.result_dir, args.gt, args.traj)
    if args.save_png:
        export_tabs(results, args.save_png)
        return 0
    return show_window(results)


if __name__ == '__main__':
    sys.exit(main())

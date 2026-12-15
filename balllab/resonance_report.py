"""Plots and portable, local-only reports for resonance measurements."""
import csv
import json
from math import ceil, tau
from pathlib import Path

import numpy as np

from .resonance import cycle_pair


VIEWS = {'overlay': '相邻周期叠加', 'errors': '闭合误差', 'score': '端点距离与评分',
         'phase': '组合相位与滑移', 'lock': '局部锁相与漂移', 'amplitude': '双轴振幅',
         'sensitivity': '观测时长对比', 'adler': 'Adler 相位模型'}
METRICS = {'锁相候选概率': 'probability', '相位集中度 R': 'R', '整周期误差': 'trajectory_error',
           '形状误差': 'shape_error', '滑移周期 / s': 'slip_period_s'}
BLUE, RED, GREEN = '#185aba', '#c34724', '#007e68'


def fmt(value):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return '候选' if value else '未达标'
    return f'{value:.5g}'


def _empty(ax, text):
    ax.set_axis_off()
    ax.text(.5, .5, text, ha='center', va='center', transform=ax.transAxes, color='#53657c')


def _legend(ax):
    if ax.lines:
        ax.legend(fontsize=8, loc='best', framealpha=.85)


def _secondary(ax, t, values, label, color=RED):
    right = ax.twinx()
    right.plot(t, values, color=color, lw=1.2, marker='.', ms=3)
    right.set_ylabel(label, color=color, fontsize=9)
    right.tick_params(colors=color, labelsize=8)
    return right


def _plot(ax, key, report, raw, cycle_index):
    summary = report['summary']
    unit = summary['unit']
    cycles = report['cycles']
    samples = report['phases']
    ax.set_title(VIEWS[key], fontsize=10, loc='left', fontweight='bold')
    ax.tick_params(labelsize=8)
    ax.grid(alpha=.17)
    if key in ('overlay', 'errors', 'score') and not cycles:
        return _empty(ax, '未覆盖一个目标共同周期')
    if key in ('phase', 'lock', 'amplitude') and not samples:
        return _empty(ax, '局部振幅、拟合质量或连续时长不足')
    if key == 'overlay':
        if len(cycles) < 2:
            return _empty(ax, '叠加需要两个完整周期')
        start = cycles[cycle_index]['start_s']
        t, xy = raw
        a, b = cycle_pair(t, xy, start, summary['period_s'])
        origin = np.nanmean(xy, axis=0)
        for i, (points, color) in enumerate(((a, BLUE), (b, RED))):
            x, y = ((points-origin) / summary['pixels_per_unit']).T
            ax.plot(x, y, color=color, lw=1.4, label=f'第 {cycle_index+i+1} 周期')
            ax.scatter(x[0], y[0], color=color, s=24)
        ax.set_aspect('equal', adjustable='datalim')
        ax.set(xlabel=f'x / {unit}', ylabel=f'y / {unit}')
        _legend(ax)
        return
    if key == 'adler':
        if not report['adler']:
            return _empty(ax, '拟合需要连续跨越 2π 的组合相位')
        points = sorted(report['adler']['points'], key=lambda r: r['psi_rad'])
        phase = [p['psi_rad'] for p in points]
        ax.scatter(phase, [p['speed_rad_s'] for p in points], s=5, alpha=.45)
        ax.plot(phase, [p['fitted_rad_s'] for p in points], color=RED, label='一阶谐波拟合')
        ax.set(xlabel='ψ mod 2π / rad', ylabel='dψ/dt / (rad/s)')
        _legend(ax)
        return
    if key == 'sensitivity':
        rows = [w for w in report['windows'] if 'R' in w and w['R'] is not None]
        if not rows:
            return _empty(ax, '需要至少 10 秒有效观测')
        for field, color in [('R', BLUE), ('R2', GREEN), ('trajectory_error', RED)]:
            ax.plot([r['seconds'] for r in rows], [r[field] for r in rows], '.-', color=color,
                    label='整周期误差' if field == 'trajectory_error' else field)
        ax.set_xlabel('从分析起点开始的时长 / s')
        _legend(ax)
        return
    ax.set_xlabel('视频时间 / s', fontsize=9)
    if key in ('errors', 'score'):
        times = [r['start_s'] for r in cycles]
        if key == 'errors':
            for field, label, color in [('end_error', '端点', '#64748b'), ('trajectory_error', '整周期', BLUE),
                                        ('shape_error', '形状', GREEN), ('harmonic_error', '简谐参考', RED)]:
                ax.plot(times, [r[field] for r in cycles], '.-', ms=4, lw=1.1, label=label, color=color)
            _legend(ax)
        else:
            ax.plot(times, [r['distance'] for r in cycles], '.-', color=BLUE)
            ax.set_ylabel(f'端点距离 / {unit}', color=BLUE)
            _secondary(ax, times, [r['score'] for r in cycles], '评分').set_ylim(-2, 102)
        return
    if key == 'lock' and not summary['assessed_s']:
        return _empty(ax, '可用相位未覆盖锁相判定窗口')
    # Break plotted lines at all phase segment changes.
    rows = []
    for r in samples:
        if rows and rows[-1]['segment'] != r['segment']:
            rows.append({})
        rows.append(r)
    times = [r.get('time_s', np.nan) for r in rows]
    if key == 'amplitude':
        for field, color in [('ax', BLUE), ('ay', RED)]:
            ax.plot(times, [r.get(field) for r in rows], color=color, label=field.upper())
        ax.set_ylabel(unit)
        _legend(ax)
        return
    for region in report['intervals']:
        ax.axvspan(region['start_s'], region['end_s'], color=GREEN, alpha=.13)
    if key == 'phase':
        ax.plot(times, [r.get('psi_rad', np.nan)/tau for r in rows], color=BLUE)
        ax.set_ylabel('ψ / 2π')
        for event in report['slips']:
            ax.axvline(event['time_s'], color=RED, lw=.9, ls='--')
    elif key == 'lock':
        ax.plot(times, [r.get('local_r') for r in rows], color=BLUE)
        ax.axhline(report['settings']['min_r'], color=BLUE, alpha=.5, ls='--')
        ax.set_ylabel('局部 R', color=BLUE)
        ax.set_ylim(-.02, 1.03)
        right = _secondary(ax, times, [r.get('local_hz') for r in rows], '漂移 / Hz')
        for sign in (-1, 1):
            right.axhline(sign * report['settings']['max_drift_hz'], color=RED, alpha=.4, ls='--')


def plot_video(fig, report, raw, views, cycle_index):
    fig.clear()
    if not views:
        return _empty(fig.add_subplot(), '勾选左侧数据项以显示曲线')
    columns = 1 if len(views) <= 2 else 2
    for i, key in enumerate(views):
        ax = fig.add_subplot(ceil(len(views)/columns), columns, i+1)
        _plot(ax, key, report, raw, cycle_index)


def plot_scan(fig, result, group, unit, metric, boundaries, counts):
    fig.clear()
    ax = fig.add_subplot()
    cells = [c for c in result['cells'] if (c['group'], c['unit']) == (group, unit)]
    if not cells:
        return _empty(ax, '请给本组视频填写独立测得的小振幅基准频率，再计算队列。\n每段还需有效的首窗振幅。')
    key = METRICS[metric]
    valid = [c for c in cells if c[key] is not None]
    for c in cells:
        if c[key] is None:
            ax.scatter(c['delta0_hz'], c['amplitude'], color='#98a5b8', marker='x', s=65)
        if counts:
            ax.annotate(f"{c['locked']}/{c['assessed']}", (c['delta0_hz'], c['amplitude']),
                        xytext=(0, 10), textcoords='offset points', ha='center', fontsize=8)
    if valid:
        limits = dict(vmin=0, vmax=1) if key in ('probability', 'R') else {}
        dots = ax.scatter([c['delta0_hz'] for c in valid], [c['amplitude'] for c in valid],
                          c=[c[key] for c in valid], s=110, cmap='viridis', **limits)
        fig.colorbar(dots, ax=ax, label=metric, shrink=.86)
    if boundaries:
        widths = [w for w in result['widths'] if (w['group'], w['unit']) == (group, unit)]
        for field, name in [('lower_hz', '下界'), ('upper_hz', '上界')]:
            ax.plot([w.get(field) for w in widths], [w['amplitude'] for w in widths], 'd--', ms=4, label=name)
        _legend(ax)
    ax.margins(.12, .18)
    ax.set(xlabel=r'独立失谐 $\delta_0 = q f_{x0} - p f_{y0}$ / Hz', ylabel=f'初始合振幅分层 / {unit}',
           title=f'{group}  ·  {metric}     灰叉表示数据不足')
    ax.grid(alpha=.17)


def export(folder, fig, videos, scan_result=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(videos=videos, scan=scan_result)
    (folder/'analysis.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tables = {'summary': []}
    for video in videos:
        report = video.get('report', {})
        meta = {k: v for k, v in video.items() if k != 'report'}
        tables['summary'].append({**meta, **report.get('settings', {}), **report.get('summary', {})})
        for name in ('cycles', 'phases', 'slips', 'intervals', 'windows', 'adler'):
            rows = report.get(name, []) if name != 'adler' else (report.get('adler') or {}).get('points', [])
            tables.setdefault(name, []).extend(dict(video=video['video'], **r) for r in rows)
    if scan_result:
        for name in ('cells', 'widths', 'fits'):
            tables[name] = scan_result[name]
    for name, rows in tables.items():
        if not rows:
            continue
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (folder/(name+'.csv')).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
    fig.savefig(folder/'plot.png', dpi=180)

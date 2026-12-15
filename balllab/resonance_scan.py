"""Independent-detuning scans. Each video contributes at most one binary observation."""
from collections import defaultdict

import numpy as np


def power_fit(x, y):
    """Log-log fit with a free exponent, requiring three distinct positive levels."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if len(np.unique(x[valid])) < 3:
        return None
    lx, ly = np.log(x[valid]), np.log(y[valid])
    exponent, intercept = np.polyfit(lx, ly, 1)
    residual = ly - (intercept + exponent * lx)
    return dict(coefficient=np.exp(intercept), exponent=exponent, levels=len(np.unique(lx)),
                log_rmse=np.sqrt(np.mean(residual**2)))


def _boundary(outside, inside, threshold):
    fraction = (threshold - outside['probability']) / (inside['probability'] - outside['probability'])
    return outside['delta0_hz'] + fraction * (inside['delta0_hz'] - outside['delta0_hz'])


def _width(cells, threshold):
    cells.sort(key=lambda c: c['delta0_hz'])
    passing = [i for i, c in enumerate(cells) if c['probability'] is not None and c['probability'] >= threshold]
    if not passing:
        return dict(reason='没有达到概率阈值的采样点')
    first, last = passing[0], passing[-1]
    if first == 0 or last == len(cells)-1:
        return dict(reason='需在锁相区两侧继续取点')
    if any(c['probability'] is None for c in cells[first-1:last+2]):
        return dict(reason='边界附近重复次数不足')
    if len(passing) != last-first+1:
        return dict(reason='存在多个分离区间')
    left = _boundary(cells[first-1], cells[first], threshold)
    right = _boundary(cells[last+1], cells[last], threshold)
    if right <= left:
        return dict(reason='宽度低于采样分辨率')
    result = dict(lower_hz=left, upper_hz=right, width_hz=right-left,
                  lower_bracket_hz=[cells[first-1]['delta0_hz'], cells[first]['delta0_hz']],
                  upper_bracket_hz=[cells[last]['delta0_hz'], cells[last+1]['delta0_hz']])
    for side, edge, sign in [('left', left, -1), ('right', right, 1)]:
        outside = [c for c in cells if sign*(c['delta0_hz']-edge) > 0 and c['slip_period_s'] is not None
                   and c['probability'] is not None]
        fit = power_fit([abs(c['delta0_hz']-edge) for c in outside], [c['slip_period_s'] for c in outside])
        if fit:
            result[side+'_nu'] = -fit['exponent']
            result[side+'_log_rmse'] = fit['log_rmse']
    return result


def scan(records, amplitude_step, min_repeats=2, threshold=.5):
    if not np.isfinite(amplitude_step) or amplitude_step <= 0 or min_repeats < 1 or not 0 < threshold <= 1:
        raise ValueError('振幅分层和重复次数须为正数，概率阈值在 (0, 1] 内。')
    groups = defaultdict(list)
    for row in records:
        if row.get('initial_amplitude') is None or row.get('delta0_hz') is None:
            continue
        amplitude = row['initial_amplitude']
        layer = int(np.floor(amplitude / amplitude_step + .5)) * amplitude_step
        key = (row['group'], row['unit'], layer, round(row['delta0_hz'], 10))
        groups[key].append(row)
    cells, widths, fits = [], [], []
    layers = defaultdict(list)
    series = defaultdict(list)
    for (group, unit, layer, detuning), rows in sorted(groups.items()):
        votes = [r['candidate'] for r in rows if r['candidate'] is not None]
        count = len(votes)
        cell = dict(group=group, unit=unit, amplitude=layer, delta0_hz=detuning,
                    total=len(rows), assessed=count, locked=sum(votes),
                    probability=sum(votes)/count if count >= min_repeats else None)
        for key in ('R', 'trajectory_error', 'shape_error', 'slip_period_s'):
            values = [r[key] for r in rows if r.get(key) is not None]
            cell[key] = np.median(values) if values else None
        cells.append(cell)
        layers[group, unit, layer].append(cell)
    for (group, unit, layer), entries in layers.items():
        width = dict(group=group, unit=unit, amplitude=layer, **_width(entries, threshold))
        widths.append(width)
        if 'width_hz' in width:
            series[group, unit].append(width)
    for (group, unit), entries in series.items():
        fit = power_fit([r['amplitude'] for r in entries], [r['width_hz'] for r in entries])
        if fit:
            fits.append(dict(group=group, unit=unit, **fit))
    return dict(cells=cells, widths=widths, fits=fits,
                parameters=dict(amplitude_step=amplitude_step, min_repeats=min_repeats, threshold=threshold))

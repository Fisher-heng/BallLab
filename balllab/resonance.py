"""Fixed-reference recurrence and local phase diagnostics for tracked pixels."""
from dataclasses import asdict, dataclass
from math import gcd, pi, tau

import numpy as np

from .analysis import dominant_frequency, fill_short_gaps_for_frequency, longest_valid_run


@dataclass(frozen=True)
class Settings:
    p: int = 1
    q: int = 1
    score_scale: float = .1
    fit_cycles: float = 2.
    lock_seconds: float = 5.
    min_r: float = .9
    max_drift_hz: float = .02
    min_fraction: float = .8
    min_fit_r2: float = .75

    def __post_init__(self):
        if not all(isinstance(v, int) and 1 <= v <= 100 for v in (self.p, self.q)):
            raise ValueError('频率比请填 1 到 100 的正整数。')
        divisor = gcd(self.p, self.q)
        object.__setattr__(self, 'p', self.p // divisor)
        object.__setattr__(self, 'q', self.q // divisor)
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError('分析参数须为有限正数。')
        if max(self.min_r, self.min_fraction, self.min_fit_r2) > 1 or self.fit_cycles < 1:
            raise ValueError('R、R² 和占比至多为 1，拟合至少需要一个慢轴周期。')


def _runs(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(int)))
    return [slice(a, b) for a, b in edges.reshape(-1, 2)]


def _align(t, xy, times):
    # Linear interpolation only between adjacent frames. Preserve exact samples next to NaNs.
    aligned = np.column_stack([np.interp(times, t, axis, left=np.nan, right=np.nan)
                               for axis in xy.T])
    nearest = np.searchsorted(t, times - 1e-9).clip(0, len(t) - 1)
    exact = np.abs(t[nearest] - times) <= 1e-9
    aligned[exact] = xy[nearest[exact]]
    return aligned


def _amplitude(points):
    low, high = np.percentile(points, [2, 98], axis=0)
    return (high - low) / 2


def _normalized(points):
    amp = _amplitude(points)
    if np.min(amp) < .5:
        return None
    return (points - points.mean(axis=0)) / amp


def cycle_pair(t, xy, start, period, dt=None):
    if dt is None:
        dt = np.median(np.diff(t))
    count = max(8, round(period / dt))
    grid = start + np.arange(count) * (period / count)
    return _align(t, xy, grid), _align(t, xy, grid + period)


def _cycles(t, xy, period, *, normalize=False, settings=None, scale=1., epsilon=0.):
    # Use one scale per axis for the entire window. Keep signal thresholds in pixels.
    weights = np.ones(2)
    if normalize:
        amplitude = _amplitude(xy[np.isfinite(xy).all(axis=1)])
        if np.min(amplitude) < .5:
            raise ValueError('两轴振幅均需达到 0.5 像素才能归一化，请调整分析时段。')
        weights = 1 / amplitude
    rows = []
    count = int((t[-1] - t[0] + 1e-9) / period)
    dt = np.median(np.diff(t))
    for i in range(count):
        start = t[0] + i * period
        a, b = cycle_pair(t, xy, start, period, dt)
        valid_a = np.isfinite(a).all(axis=1)
        paired = valid_a & np.isfinite(b).all(axis=1)
        row = dict(start_s=start, end_error=None, trajectory_error=None)
        if settings is not None:
            row.update(coverage=valid_a.mean(), pair_coverage=paired.mean(), distance=None,
                       score=None, shape_error=None, harmonic_error=None)
        rows.append(row)
        if valid_a.mean() < .8:
            continue
        ax, ay = _amplitude(a[valid_a])
        if min(ax, ay) < .5:
            continue
        amp = np.linalg.norm(weights * [ax, ay])
        if settings is not None:
            row['harmonic_error'] = 2 * ax / amp * abs(np.sin(pi * settings.q * epsilon))
        if paired[0]:
            distance = np.linalg.norm((b[0] - a[0]) * weights)
            row['end_error'] = distance / amp
            if settings is not None:
                row['distance'] = distance / scale
                row['score'] = 100 * np.exp(-min(30., row['end_error'] / settings.score_scale)**2)
        if i + 1 >= count or paired.mean() < .8:
            continue
        x1, x2 = a[paired] * weights, b[paired] * weights
        denom = np.linalg.norm(x1 - x1.mean(axis=0))
        if denom <= 0:
            continue
        row['trajectory_error'] = np.linalg.norm(x2 - x1) / denom
        if settings is not None:
            n1, n2 = _normalized(x1), _normalized(x2)
            if n1 is not None and n2 is not None:
                row['shape_error'] = np.linalg.norm(n2 - n1) / np.linalg.norm(n1)
    return rows


def _local_phases(t, xy, fx, fy, settings):
    """Fit a cosine at each centre, retaining residual phase relative to the carrier."""
    dt = np.median(np.diff(t))
    if settings.fit_cycles > (t[-1] - t[0]) * min(fx, fy):
        return [], 0., 0.
    half = int(np.ceil(settings.fit_cycles / (2 * min(fx, fy) * dt)))
    delta = settings.q * fx - settings.p * fy
    step = max(1, int(1 / (8 * max(fx, fy, abs(delta)) * dt)))
    centres = np.arange(half, len(t) - half, step)
    fields = np.full((len(centres), 6), np.nan)
    if not len(centres) or half < 4 or abs(delta) * step * dt >= .4:
        return [], 0., 0.
    good = np.isfinite(xy).all(axis=1)
    blocked = np.zeros(len(t), dtype=bool)
    for gap in _runs(~good):
        if (gap.stop - gap.start) * dt > .10 + 1e-9:
            blocked[gap] = True
    offsets = np.arange(-half, half + 1) * dt
    designs = []
    for f in (fx, fy):
        theta = tau * f * offsets
        design = np.column_stack((np.ones(len(theta)), offsets, np.cos(theta), np.sin(theta)))
        designs.append((design, np.linalg.pinv(design)))
    for i, centre in enumerate(centres):
        window = slice(centre - half, centre + half + 1)
        valid = good[window]
        if not good[centre] or blocked[window].any() or valid.mean() < .9:
            continue
        for axis, (design, inverse) in enumerate(designs):
            values = xy[window, axis]
            if valid.all():
                coeff = inverse @ values
            else:
                design = design[valid]
                values = values[valid]
                coeff = np.linalg.lstsq(design, values, rcond=None)[0]
            residual = values - design @ coeff
            r2 = 1 - np.mean(residual**2) / max(np.var(values), 1e-15)
            amp = np.hypot(*coeff[2:])
            if amp >= .5 and r2 >= settings.min_fit_r2:
                fields[i, axis::2] = np.arctan2(-coeff[3], coeff[2]), amp, r2
    segments = []
    for run in _runs(np.isfinite(fields).all(axis=1)):
        if run.stop - run.start < 3:
            continue
        time = t[centres[run]]
        values = fields[run]
        carrier = tau * (time - time[0])[:, None] * np.array([fx, fy])
        phases = np.unwrap(values[:, :2] - carrier, axis=0) + carrier
        psi = settings.q * phases[:, 0] - settings.p * phases[:, 1]
        psi -= tau * np.floor((psi[0] + pi) / tau)
        segments.append((time, psi, values[:, 2:]))
    return segments, (len(centres) - 1) * step * dt, half * dt


def _concentration(phase):
    return min(1., float(abs(np.mean(np.exp(1j * phase)))))


def _slips(time, phase):
    # Count complete turns from the previous crossing, never from a wrapped branch cut.
    level = phase[0]
    previous = None
    events = []
    for i in range(1, len(time)):
        change = phase[i] - level
        if abs(change) < tau:
            continue
        direction = int(np.sign(change))
        level += direction * tau
        fraction = (level - phase[i-1]) / (phase[i] - phase[i-1])
        crossing = time[i-1] + fraction * (time[i] - time[i-1])
        interval = crossing - previous if previous is not None else None
        events.append(dict(time_s=crossing, direction=direction, interval_s=interval))
        previous = crossing
    return events


def _phase_stats(segments, span, settings, scale):
    samples, slips, intervals = [], [], []
    duration = eligible = locked = drift = 0.
    for index, (time, psi, values) in enumerate(segments):
        length = time[-1] - time[0]
        duration += length
        drift += length * np.polyfit(time - time[0], psi / tau, 1)[0]
        slips.extend(_slips(time, psi))
        step = np.median(np.diff(time))
        width = max(3, int(np.ceil(min(settings.lock_seconds, length + step) / step - 1e-8)))
        flags = np.zeros(len(time), bool)
        local = np.full((len(time), 2), np.nan)
        # Assess consecutive fixed-duration windows. Assign each decision to its centre.
        if len(time) > width:
            weights = np.arange(width + 1) - width / 2
            weights /= tau * step * (weights @ weights)
            phasor = np.r_[0, np.cumsum(np.exp(1j * psi))]
            r = abs(phasor[width+1:] - phasor[:-width-1]) / (width + 1)
            slopes = np.correlate(psi, weights, mode='valid')
            idx = np.arange(len(slopes)) + width // 2
            local[idx, 0], local[idx, 1] = r, slopes
            flags[idx] = (r >= settings.min_r) & (abs(slopes) <= settings.max_drift_hz)
            eligible += len(idx) * step
            locked += flags.sum() * step
            for run in _runs(flags):
                start, end = time[run.start] - step / 2, time[run.stop-1] + step / 2
                intervals.append(dict(start_s=start, end_s=end, duration_s=end-start))
        for i, (ts, phase, (ax, ay, rx, ry)) in enumerate(zip(time, psi, values)):
            available = np.isfinite(local[i, 0])
            samples.append(dict(segment=index, time_s=ts, psi_rad=phase, ax=ax/scale, ay=ay/scale,
                                r2_x=rx, r2_y=ry, local_r=local[i, 0] if available else None,
                                local_hz=local[i, 1] if available else None,
                                candidate=bool(flags[i]) if available else None))
    all_psi = np.array([r['psi_rad'] for r in samples])
    coverage = min(1., duration / span) if span else 0.
    fraction = locked / eligible if eligible else None
    decision = None
    if fraction is not None and coverage >= .8 and eligible >= .5 * span:
        decision = bool(fraction >= settings.min_fraction and not slips)
    stats = dict(R=_concentration(all_psi) if samples else None,
                 R2=_concentration(2 * all_psi) if samples else None,
                 drift_hz=drift / duration if duration else None, phase_coverage=coverage,
                 slips=len(slips) if samples else None, candidate_s=locked, assessed_s=eligible,
                 fraction=fraction, candidate=decision)
    return stats, samples, slips, intervals


def _adler(segments):
    # Exploratory first harmonic regression of d(psi)/dt. A narrow arc is unidentifiable.
    rows = []
    for time, psi, _ in segments:
        if np.ptp(psi) >= tau:
            rows.extend(zip((psi[1:] + psi[:-1]) / 2, np.diff(psi) / np.diff(time)))
    if len(rows) < 20:
        return None
    phase, speed = np.array(rows).T
    design = np.column_stack((np.ones(len(rows)), np.sin(phase), np.cos(phase)))
    if np.linalg.cond(design) > 30:
        return None
    coeff = np.linalg.lstsq(design, speed, rcond=None)[0]
    predicted = design @ coeff
    return dict(offset_rad_s=coeff[0], sin_rad_s=coeff[1], cos_rad_s=coeff[2],
                coupling_rad_s=np.hypot(*coeff[1:]), rmse_rad_s=np.sqrt(np.mean((predicted-speed)**2)),
                points=[dict(psi_rad=a % tau, speed_rad_s=v, fitted_rad_s=f, residual_rad_s=v-f)
                        for (a, v), f in zip(rows, predicted)])


def _measure(t, x, y):
    t = np.asarray(t, float)
    xy = np.column_stack((x, y)).astype(float)
    if len(t) < 24 or xy.shape != (len(t), 2) or not np.isfinite(t).all():
        raise ValueError('分析段采样不足，至少需要 24 帧。')
    dt = np.median(np.diff(t))
    if dt <= 0 or np.max(abs(np.diff(t) - dt)) > .1 * dt:
        raise ValueError('时间轴须等间隔递增，缺失帧请保留空值。')
    observed = np.isfinite(xy).all(axis=1)
    xy[~observed] = np.nan
    freq_data = [fill_short_gaps_for_frequency(t, axis) for axis in xy.T]
    run = longest_valid_run(t, *freq_data)
    fx, fy = [dominant_frequency(t[run], axis[run]) for axis in freq_data]
    if not fx or not fy or np.ptp(t[run]) * min(fx, fy) < 3:
        raise ValueError('两轴均需可辨认的振荡和至少三个慢轴周期。请检查失跟、坐标方向和时长。')
    return t, xy, observed, fx, fy


def _medians(cycles, keys):
    results = {}
    for key in keys:
        values = [row[key] for row in cycles if row[key] is not None]
        results[key] = float(np.median(values)) if values else None
    return results


def analyze_offsets(t, x, y, settings=Settings(2, 1), normalize=False):
    """Return only recurrence errors for the desktop report, as fractions."""
    t, xy, _, _, fy = _measure(t, x, y)
    period = settings.q / fy
    cycles = _cycles(t, xy, period, normalize=normalize)
    if not cycles:
        raise ValueError('分析时段未覆盖一个共同周期，请延长选窗或核对频率比。')
    summary = _medians(cycles, ('trajectory_error', 'end_error'))
    return dict(settings=dict(p=settings.p, q=settings.q, normalized=normalize,
                              start_s=t[0], end_s=t[-1], period_s=period),
                summary=summary, cycles=cycles)


def analyze(t, x, y, settings=Settings(), scale=1., unit='px', sensitivity=True):
    """Full diagnostics for existing Python callers and offline simulation scripts."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('长度比例须为有限正数。')
    t, xy, observed, fx, fy = _measure(t, x, y)
    dt = np.median(np.diff(t))
    period = settings.q / fy
    epsilon = fx / fy - settings.p / settings.q
    delta = settings.q * fx - settings.p * fy
    cycles = _cycles(t, xy, period, settings=settings, scale=scale, epsilon=epsilon)
    segments, span, half = _local_phases(t, xy, fx, fy, settings)
    stats, samples, slips, intervals = _phase_stats(segments, span, settings, scale)
    initial = samples[0] if samples and samples[0]['time_s'] <= t[0] + half + dt else None
    stats.update(start_s=t[0], end_s=t[-1], unit=unit, pixels_per_unit=scale,
                 coverage=observed.mean(), fx=fx, fy=fy, ratio=fx/fy, epsilon=epsilon,
                 delta_hz=delta, delta_rad_s=tau*delta, period_s=period,
                 initial_ax=initial['ax'] if initial else None, initial_ay=initial['ay'] if initial else None,
                 initial_amplitude=np.hypot(initial['ax'], initial['ay']) if initial else None,
                 initial_psi_rad=initial['psi_rad'] if initial else None,
                 initial_time_s=initial['time_s'] if initial else None)
    stats.update(_medians(cycles, ('distance', 'end_error', 'score', 'trajectory_error',
                                   'shape_error', 'harmonic_error')))
    windows = []
    if sensitivity:
        for seconds in (10, 20, 40):
            if t[-1] - t[0] + dt < seconds - 1e-9:
                continue
            cut = t <= t[0] + seconds + 1e-9
            try:
                prefix = analyze(t[cut], *xy[cut].T, settings, scale, unit, False)['summary']
                windows.append(dict(seconds=seconds, **{k: prefix[k] for k in
                                    ('R', 'R2', 'drift_hz', 'slips', 'fraction', 'candidate', 'trajectory_error')}))
            except ValueError as exc:
                windows.append(dict(seconds=seconds, error=str(exc)))
    return dict(summary=stats, settings=asdict(settings), cycles=cycles, phases=samples, slips=slips,
                intervals=intervals, windows=windows, adler=_adler(segments))

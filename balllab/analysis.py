"""Numerical analysis; no GUI or video dependency."""
from dataclasses import dataclass
import numpy as np


@dataclass
class WindowChoice:
    start: float
    end: float
    fx: float | None
    fy: float | None
    cycles_x: float | None
    cycles_y: float | None
    note: str
    automatic: bool = True


def rotate_coordinates(x, y, angle_degrees):
    """Rotate the coordinate axes counterclockwise by angle_degrees.

    Inputs are mathematical x-right/y-up coordinates, not image-down pixels.
    Returns new arrays; if either coordinate is missing, both outputs are NaN.
    This is a 2D rotation about the existing origin, not perspective correction.
    """
    try:
        xx, yy = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        angle_array = np.asarray(angle_degrees)
        if angle_array.ndim != 0 or isinstance(angle_degrees, (bool, np.bool_)):
            raise ValueError
        angle = float(angle_array)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('坐标须为数值序列，旋转角度须为有限数值。') from exc
    if (xx.ndim != 1 or yy.ndim != 1 or xx.shape != yy.shape or
            np.isinf(xx).any() or np.isinf(yy).any() or not np.isfinite(angle)):
        raise ValueError('坐标须为等长一维序列（允许NaN，不允许无穷），旋转角度须有限。')
    radians = np.deg2rad(angle % 360.0)
    c, s = np.cos(radians), np.sin(radians)
    valid = np.isfinite(xx) & np.isfinite(yy)
    rotated_x = np.full(xx.shape, np.nan, dtype=float)
    rotated_y = np.full(yy.shape, np.nan, dtype=float)
    rotated_x[valid] = xx[valid] * c + yy[valid] * s
    rotated_y[valid] = -xx[valid] * s + yy[valid] * c
    return rotated_x, rotated_y


def window_amplitudes(result, window, angle, pixels_per_unit):
    """Half the 2–98 percentile range of unsmoothed, observed positions."""
    mask = ((result.time >= window[0]) & (result.time <= window[1])
            & np.isfinite(result.x) & np.isfinite(result.y))
    if np.count_nonzero(mask) < 2:
        return None
    x, y = rotate_coordinates(result.x[mask], -result.y[mask], angle)
    low, high = np.percentile([x, y], [2, 98], axis=1)
    ax, ay = (high - low) / (2 * pixels_per_unit)
    return {'x': float(ax), 'y': float(ay)}


def longest_valid_run(t, x, y):
    """Never bridge a missing observation for period estimation."""
    valid = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
    edges = np.diff(np.r_[False, valid, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        return slice(0, 0)
    i = int(np.argmax(ends - starts))
    return slice(int(starts[i]), int(ends[i]))


def fill_short_gaps_for_frequency(t, values, max_gap_seconds=.10):
    """Analysis-only interpolation; plotted/exported observations remain untouched."""
    t, a = np.asarray(t, float), np.asarray(values, float).copy()
    missing = ~np.isfinite(a)
    edges = np.diff(np.r_[False, missing, False].astype(int))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.
    for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if lo == 0 or hi == len(a):
            continue
        if (hi-lo)*dt <= max_gap_seconds+1e-9:
            a[lo:hi] = np.interp(t[lo:hi], [t[lo-1],t[hi]], [a[lo-1],a[hi]])
    return a


def dominant_frequency(t, values):
    t, values = np.asarray(t, float), np.asarray(values, float)
    good = np.isfinite(t) & np.isfinite(values)
    t, values = t[good], values[good]
    if len(t) < 24 or t[-1] <= t[0]:
        return None
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return None
    # Uniform sampling is expected from frame indices. Reject irregular/gapped data.
    if np.max(np.abs(np.diff(t) - dt)) > dt * .1:
        return None
    centered = values - np.polyval(np.polyfit(t - t[0], values, 1), t - t[0])
    if np.std(centered) < .35:  # pixel-scale floor, not fictitious oscillations
        return None
    nfft = 2 ** int(np.ceil(np.log2(len(t) * 8)))
    power = np.abs(np.fft.rfft(centered * np.hanning(len(t)), nfft)) ** 2
    freq = np.fft.rfftfreq(nfft, dt)
    eligible = (freq >= 1.5 / (t[-1] - t[0])) & (freq < .45 / dt)
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return None
    peak = int(ids[np.argmax(power[ids])])
    # A peak at the low-frequency cutoff is often the tail of an unresolved
    # oscillation or drift, not evidence for an oscillation at the cutoff.
    if peak == ids[0]:
        return None
    if power[peak] < 12 * max(float(np.median(power[ids])), 1e-20):
        return None
    # Quadratic peak interpolation on log spectrum.
    delta = 0.
    if 0 < peak < len(power) - 1:
        a, b, c = np.log(np.maximum(power[peak-1:peak+2], 1e-30))
        denom = a - 2*b + c
        if abs(denom) > 1e-12:
            delta = float(np.clip(.5 * (a-c) / denom, -.5, .5))
    return float((peak + delta) / (nfft * dt))


def choose_window(t, x, y):
    """Find near-integer cycles on both axes, not equal cycle counts.

    2:3 motion needs two and three cycles, NOT an artificial 1:1 period.
    Prefer the shortest joint recurrence within 4% phase error; otherwise
    return the best available approximation and explicitly label it.
    """
    t, x, y = (np.asarray(v, float) for v in (t, x, y))
    if len(t) < 2:
        raise ValueError('有效帧不足，无法生成时间窗口。')
    if len(x) != len(t) or len(y) != len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('时间和坐标长度必须一致，时间须有限且严格递增。')
    frequency_x = fill_short_gaps_for_frequency(t,x)
    frequency_y = fill_short_gaps_for_frequency(t,y)
    short_gaps_used = bool(np.any(np.isfinite(frequency_x) & ~np.isfinite(x)) or
                           np.any(np.isfinite(frequency_y) & ~np.isfinite(y)))
    run = longest_valid_run(t, frequency_x, frequency_y)
    tt = t[run]
    observed_x, observed_y = np.isfinite(x[run]), np.isfinite(y[run])
    paired = observed_x & observed_y
    if (len(tt) < 24 or paired.sum() < 24 or paired.mean() < .60 or
            observed_x.mean() < .75 or observed_y.mean() < .75):
        return WindowChoice(float(t[0]), float(t[-1]), None, None, None, None,
                            '连续实测数据不足或缺失过多：显示全段，请手动选窗。', False)
    xx, yy = frequency_x[run], frequency_y[run]
    fx, fy = dominant_frequency(tt, xx), dominant_frequency(tt, yy)
    duration = float(tt[-1] - tt[0])
    if fx is None or fy is None:
        return WindowChoice(float(t[0]), float(t[-1]), fx, fy, None, None,
                            '某方向周期不明显或记录过短：显示全段，请手动选窗。', False)
    choices = []
    for nx in range(1, min(100, int(duration * fx)) + 1):
        ny = max(1, int(round(nx * fy / fx)))
        # least-squares compromise between the two integer-cycle targets
        d = (nx * fx + ny * fy) / (fx*fx + fy*fy)
        if d > duration or d < 4 * np.median(np.diff(tt)):
            continue
        # The plotted window must consist of actual sampled frame times.
        dt = float(np.median(np.diff(tt)))
        lag = max(1, int(round(d / dt)))
        if lag >= len(tt):
            continue
        d = float(tt[lag] - tt[0])
        error = max(abs(d * fx - nx), abs(d * fy - ny))
        choices.append((error, d, nx, ny))
    if not choices:
        return WindowChoice(float(t[0]), float(t[-1]), fx, fy,
                            None, None, '不足一个共同周期：显示全段，请手动选窗。', False)
    close = [v for v in choices if v[0] <= .04]
    error, d, nx, ny = min(close, key=lambda v: v[1]) if close else min(choices)
    # Anchor in the middle of the usable run, avoiding startup transients.
    lag = max(1, int(round(d / float(np.median(np.diff(tt))))))
    first = max(0, (len(tt) - 1 - lag) // 2)
    start, end = float(tt[first]), float(tt[first + lag])
    d = end - start
    note = (f'自动共同周期窗口：约 {nx}:{ny} 个周期；边界误差 {error:.3f} 周期。'
            if close else f'未找到充分闭合窗口；当前近似 {nx}:{ny}，误差 {error:.3f} 周期，可手动调整。')
    if short_gaps_used:
        note += ' 主频估计中仅补≤0.10s短缺口；图和CSV仍保留原缺失。'
    return WindowChoice(start, end, fx, fy, d*fx, d*fy, note)


@dataclass(frozen=True)
class PhaseEstimate:
    """Cosine-fit phases at reference_time; phase_difference_pi is y minus x.

    The two input arrays must already use the axes/directions the caller wishes
    to analyse (e.g. negate image-down y for mathematical y-up). This is a
    single-frequency fit over [fit_start, fit_end], not an instantaneous phase.
    r2 values are descriptive fit quality, not statistical confidence levels.
    """
    fit_start: float
    fit_end: float
    reference_time: float
    fx: float
    fy: float
    phase_x_pi: float
    phase_y_pi: float
    phase_difference_pi: float
    r2_x: float
    r2_y: float
    observed_fraction: float


@dataclass(frozen=True)
class PhaseWindow:
    start: float
    end: float
    target_pi: float
    achieved_pi: float
    error_pi: float
    estimate: PhaseEstimate


def _wrap_pi(value):
    """Wrap angle in radians to [-pi, pi)."""
    return (value + np.pi) % (2 * np.pi) - np.pi


def estimate_phase(t, x, y, start, end, reference_time):
    """Fit each axis at its own estimated frequency over an explicit interval.

    Model: offset + linear drift + A*cos(2*pi*f*(t-reference_time)+phi).
    Return wrapped phi_y - phi_x, in units of pi, at reference_time. Frequency
    estimation may fill short gaps on a copy only; the least-squares fits use
    original observed values only. Both the requested interval and reference
    must be within recorded time; invalid/insufficient/poor fits raise ValueError.
    Unequal frequencies make this phase difference time-dependent; it is not a
    frequency-ratio-independent phase or proof of 1:2 resonance.
    """
    t, x, y = (np.asarray(v, dtype=float) for v in (t, x, y))
    if (t.ndim != 1 or x.ndim != 1 or y.ndim != 1 or len(t) < 2 or
            len(x) != len(t) or len(y) != len(t) or
            not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError('时间和坐标长度必须一致，时间须有限且严格递增。')
    if not np.isfinite([start, end, reference_time]).all() or not (t[0] <= start < end <= t[-1]) or not start <= reference_time <= end:
        raise ValueError('拟合区间和参考时刻须位于已记录数据内。')
    mask = (t >= start) & (t <= end)
    tt, xx, yy = t[mask], x[mask], y[mask]
    if len(tt) < 24 or np.max(np.abs(np.diff(tt) - np.median(np.diff(tt)))) > .1*np.median(np.diff(tt)):
        raise ValueError('拟合区间采样不足或时间间隔不均匀。')
    observed = np.isfinite(xx) & np.isfinite(yy)
    fraction = float(observed.mean())
    if observed.sum() < 24 or fraction < .8:
        raise ValueError('拟合区间实测点不足或缺失超过20%。')
    # Frequency estimation uses only one contiguous run after short-gap fill;
    # fitting below never uses filled values.
    fx_data, fy_data = fill_short_gaps_for_frequency(tt, xx), fill_short_gaps_for_frequency(tt, yy)
    run = longest_valid_run(tt, fx_data, fy_data)
    tr = tt[run]
    fx = dominant_frequency(tr, fx_data[run])
    fy = dominant_frequency(tr, fy_data[run])
    if fx is None or fy is None or min(fx, fy) * (tr[-1] - tr[0] if len(tr) else 0) < 2:
        raise ValueError('主频不明确或连续分析段不足两个周期。')

    def fit(values, freq):
        good = np.isfinite(values)
        delta = tt[good] - reference_time
        design = np.column_stack((np.ones(len(delta)), delta,
                                  np.cos(2*np.pi*freq*delta), np.sin(2*np.pi*freq*delta)))
        if np.linalg.matrix_rank(design) < 4:
            raise ValueError('相位拟合矩阵退化。')
        coeff, _, _, _ = np.linalg.lstsq(design, values[good], rcond=None)
        amplitude = float(np.hypot(coeff[2], coeff[3]))
        baseline = np.column_stack((np.ones(len(delta)), delta))
        baseline_fit = baseline @ np.linalg.lstsq(baseline, values[good], rcond=None)[0]
        variance = float(np.sum((values[good] - baseline_fit)**2))
        residual = float(np.sum((values[good] - design @ coeff)**2))
        if variance <= 1e-12 or amplitude < .35:
            raise ValueError('振幅过小，无法可靠估计相位。')
        quality = 1.0 - residual / variance
        if not np.isfinite(quality) or quality < .5:
            raise ValueError('单频拟合质量不足，不能可靠估计相位。')
        return float(np.arctan2(-coeff[3], coeff[2])), float(quality)

    px, qx = fit(xx, fx)
    py, qy = fit(yy, fy)
    return PhaseEstimate(float(start), float(end), float(reference_time), float(fx), float(fy),
                         float(_wrap_pi(px)/np.pi), float(_wrap_pi(py)/np.pi),
                         float(_wrap_pi(py-px)/np.pi), qx, qy, fraction)


def choose_phase_window(t, x, y, fit_start, fit_end, duration, target_pi, tolerance_pi=.1):
    """Select a sampled start matching y-minus-x phase predicted by one fit.

    The fit is performed once over [fit_start, fit_end]; no fit/extrapolation is
    performed outside that interval. Return the best sampled start satisfying
    tolerance and full requested duration. End snaps to the nearest sample;
    phase is evaluated at start, and error is circular modulo 2*pi. It is not a
    guarantee of physical resonance, trajectory closure, or constant phase.
    """
    if not np.isfinite([duration, target_pi, tolerance_pi]).all() or duration <= 0 or not 0 < tolerance_pi <= 1:
        raise ValueError('窗口长度须为正，相位须有限，容差须在 (0,1]π。')
    estimate = estimate_phase(t, x, y, fit_start, fit_end, fit_start)
    t = np.asarray(t, dtype=float)
    eligible = np.flatnonzero((t >= fit_start) & (t <= fit_end-duration))
    if not len(eligible):
        raise ValueError('拟合区间内放不下指定长度的窗口。')
    starts = t[eligible]
    phase = estimate.phase_difference_pi*np.pi + 2*np.pi*(estimate.fy-estimate.fx)*(starts-fit_start)
    errors = np.abs(_wrap_pi(phase-target_pi*np.pi))/np.pi
    best = int(np.argmin(errors))
    if errors[best] > tolerance_pi:
        raise ValueError('拟合区间内未找到满足相位容差的采样起点。')
    start = float(starts[best])
    end_index = int(np.searchsorted(t, start + duration))
    if end_index >= len(t) or t[end_index] > fit_end:
        end_index -= 1
    elif end_index > 0 and abs(t[end_index-1] - start-duration) < abs(t[end_index] - start-duration):
        end_index -= 1
    end = float(t[end_index])
    if end <= start:
        raise ValueError('窗口至少需要两个采样点。')
    actual = estimate_phase(t, x, y, fit_start, fit_end, start)
    return PhaseWindow(start, end, float(target_pi), actual.phase_difference_pi,
                       float(abs(_wrap_pi((actual.phase_difference_pi-target_pi)*np.pi))/np.pi), actual)


def moving_average_gaps(values, width=5):
    """Smooth within finite runs only; preserve all lost-track gaps."""
    a = np.asarray(values, float).copy()
    good = np.isfinite(a)
    edges = np.diff(np.r_[False, good, False].astype(int))
    for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        w = min(int(width) | 1, ((hi-lo-1)//2)*2+1)
        if w < 3:
            continue
        pad = w // 2
        a[lo:hi] = np.convolve(np.pad(a[lo:hi], pad, mode='edge'), np.ones(w)/w, mode='valid')
    return a


def transform(t, x, y, start, end, normalize=False, center=True, smooth=False, pixels_per_unit=1.):
    if not np.isfinite(pixels_per_unit) or pixels_per_unit <= 0:
        raise ValueError('标定比例必须是正数。')
    mask = (t >= start) & (t <= end)
    tt = np.asarray(t)[mask]
    xx = np.asarray(x, float)[mask].copy()
    yy = -np.asarray(y, float)[mask].copy()  # mathematical y points upwards
    if smooth:
        xx, yy = moving_average_gaps(xx), moving_average_gaps(yy)
    for a in (xx, yy):
        finite = np.isfinite(a)
        if not finite.any():
            continue
        low, high = np.percentile(a[finite], [2, 98])
        if center or normalize:
            a -= (low + high) / 2
        if normalize:
            amp = (high - low) / 2
            if amp > 1e-9:
                a /= amp
            else:
                a[finite] = 0.
        else:
            a /= pixels_per_unit
    return tt, xx, yy

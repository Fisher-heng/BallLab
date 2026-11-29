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

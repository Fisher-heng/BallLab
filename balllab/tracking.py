"""Conservative, dependency-light tracking for a fixed-camera ball experiment.

Coordinates and ROI/seed arguments always use the original image (y points down).
The camera should be fixed: camera motion and a ball that occupies the same pixels
for most of a recording cannot reliably be separated from the background. Missing
observations are NaN with zero confidence, never interpolated here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal
import math
import os

import cv2
import numpy as np


@dataclass
class TrackingConfig:
    mode: Literal["auto", "dark", "bright", "color"] = "auto"
    roi: tuple[int, int, int, int] | None = None  # x, y, width, height
    seed: tuple[float, float] | None = None
    sample_step: int = 1
    max_width: int = 960
    min_area: float = 8
    max_area_ratio: float = 0.03
    start_seconds: float = 0.0  # original-video time; first sampled frame is at/after this


@dataclass
class TrackResult:
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    confidence: np.ndarray
    fps: float
    width: int
    height: int
    source: str
    fps_inferred: bool = False  # True means 30 Hz fallback, not measured metadata
    tracking_strategy: str = 'generic'  # generic, seeded_template, seeded_hue, auto_hue
    color_gate_enabled: bool = False
    auto_acquired: bool = False
    ambiguous_samples: int = 0  # observations withheld after a discontinuous target switch


def _check_cancel(cancel: Callable[[], bool] | None) -> None:
    if cancel is not None and cancel():
        raise InterruptedError("视频追踪已取消")


def _capture(path: str | os.PathLike[str]) -> cv2.VideoCapture:
    # Keep Python's Unicode filename intact (not an ANSI-encoded byte string).
    source = os.fspath(path)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开视频：{source}")
    return cap


def read_first_frame(path: str | os.PathLike[str]) -> np.ndarray:
    """Read a BGR frame, including from Unicode filenames; release on all exits."""
    cap = _capture(path)
    try:
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise ValueError(f"视频没有可读取的画面：{os.fspath(path)}")
        return frame
    finally:
        cap.release()


def _start_frame(seconds: float, fps: float) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float, np.number)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('起始时间必须是非负有限秒数')
    # Small tolerance avoids floating-point rounding of exact frame timestamps.
    frame = seconds * fps
    if not math.isfinite(frame) or frame > 2**53:
        raise ValueError('起始时间超出可处理范围')
    return max(0, math.ceil(frame - 1e-9))


def _skip_frames(cap: cv2.VideoCapture, count: int, cancel=None) -> None:
    # Sequential decoding works with long-GOP HEVC and does not assume precise seek.
    for _ in range(count):
        _check_cancel(cancel)
        if not cap.grab():
            raise ValueError('起始时间超过可读取的视频范围')


def read_frame_at_seconds(path: str | os.PathLike[str], start_seconds: float = 0.0):
    """Return (BGR frame, original-video time) for the first frame at/after time.

    Uses the same FPS fallback and frame rounding as process_video. For variable
    frame-rate inputs, frame index / reported FPS is only an approximation.
    """
    cap = _capture(path)
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
        index = _start_frame(start_seconds, fps)
        _skip_frames(cap, index)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise ValueError('起始时间超过可读取的视频范围')
        return frame, index / fps
    finally:
        cap.release()


def _validate(config: TrackingConfig) -> None:
    _start_frame(config.start_seconds, 30.0)
    if config.mode not in ("auto", "dark", "bright", "color"):
        raise ValueError("mode 必须是 auto、dark、bright 或 color")
    for name in ("sample_step", "max_width"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} 必须为正整数")
    if not math.isfinite(config.min_area) or config.min_area <= 0:
        raise ValueError("min_area 必须为正数")
    if not math.isfinite(config.max_area_ratio) or not 0 < config.max_area_ratio <= 1:
        raise ValueError("max_area_ratio 必须在 (0, 1] 内")
    if config.roi is not None:
        if len(config.roi) != 4 or not all(math.isfinite(v) for v in config.roi):
            raise ValueError("roi 必须为 (x, y, width, height)")
        if config.roi[2] <= 0 or config.roi[3] <= 0:
            raise ValueError("ROI 的宽和高必须为正数")
    if config.seed is not None:
        if len(config.seed) != 2 or not all(math.isfinite(v) for v in config.seed):
            raise ValueError("seed 必须是有限的 (x, y) 坐标")


def _resize(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (frame.shape[1], frame.shape[0]) == size:
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _background(cap: cv2.VideoCapture, first: np.ndarray, count: int,
                size: tuple[int, int], cancel, progress, fps=30.) -> np.ndarray:
    """Median of 25 samples from the first 2 seconds, decoded sequentially.

    Random seeking across high-FPS long-GOP phone videos can repeatedly decode
    thousands of frames. Sequential grab/retrieve bounds initialization cost.
    The ball must move during this opening interval to separate from background.
    """
    samples = [_resize(first, size)]
    limit = min(600, max(25, int(round(fps*2))))
    if count > 0:
        limit = min(limit, count)
    selected = set(np.linspace(0, max(0,limit-1), min(limit,25)).astype(int))
    for index in range(1, limit):
        _check_cancel(cancel)
        if not cap.grab():
            break
        if index in selected:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                samples.append(_resize(frame, size))
        if progress and (index in selected or index % 12 == 0):
            progress(0.15*index/max(1,limit-1), '顺序采样静态背景')
    _check_cancel(cancel)
    return np.median(np.stack(samples), axis=0).astype(np.uint8)


def _bounded_prediction(last: np.ndarray, velocity: np.ndarray, elapsed: int,
                        diagonal: float) -> np.ndarray:
    """Limit extrapolation from the last observation, especially across gaps."""
    displacement = velocity * elapsed
    length = float(np.linalg.norm(displacement))
    limit = diagonal * 0.09
    if length > limit:
        displacement = displacement * (limit / length)
    return last + displacement


@dataclass
class _Candidate:
    center: np.ndarray
    area: float
    color: np.ndarray
    score: float


class _IdentityGuard:
    """Keep a discontinuous lookalike separate from the last measured target."""

    def __init__(self, step, fps, diagonal):
        self.step = step
        self.rival_timeout = max(3 * step, .4 * fps)
        self.diagonal = diagonal
        self.streak = 0
        self.residual = 0.
        self.rival = None
        self.rival_index = 0
        self.rival_velocity = np.zeros(2)
        self.ambiguous_samples = 0

    def select(self, candidates, prediction, velocity, index, elapsed, typical_area):
        # A competing track is evidence only while recently observed.
        if self.rival is not None and index - self.rival_index > self.rival_timeout:
            self.rival = None
            self.streak = 0
        if not candidates:
            if elapsed > 2 * self.step:
                self.streak = 0
            return None
        best = max(candidates, key=lambda c: c.score)
        if prediction is not None:
            # Recent prediction error allows for acceleration and sparse sampling.
            # The size floor allows ordinary centroid jitter on a small sticker.
            tolerance = max(1.25 * math.sqrt(typical_area), 3 * self.residual + 2.)
            if self.rival is not None:
                rival_elapsed = index - self.rival_index
                rival_prediction = _bounded_prediction(self.rival, self.rival_velocity, rival_elapsed, self.diagonal)
                compatible = []
                rival_match = None
                nearest = tolerance
                for candidate in candidates:
                    d_target = float(np.linalg.norm(candidate.center - prediction))
                    d_rival = float(np.linalg.norm(candidate.center - rival_prediction))
                    if d_target <= tolerance and d_target + tolerance / 2 < d_rival:
                        compatible.append(candidate)
                    elif d_rival <= nearest:
                        nearest, rival_match = d_rival, candidate
                if rival_match is not None:
                    self.rival_velocity = (rival_match.center - self.rival) / rival_elapsed
                    self.rival, self.rival_index = rival_match.center, index
                if not compatible:
                    self.streak = 0
                    self.ambiguous_samples += 1
                    return None
                best = max(compatible, key=lambda c: c.score)
                self.rival = None
            elif self.streak >= 4 and np.linalg.norm(best.center - prediction) > tolerance:
                compatible = [c for c in candidates if np.linalg.norm(c.center - prediction) <= tolerance]
                if not compatible:
                    self.rival, self.rival_index = best.center, index
                    self.rival_velocity = velocity.copy()
                    self.streak = 0
                    self.ambiguous_samples += 1
                    return None
                best = max(compatible, key=lambda c: c.score)
            error = float(np.linalg.norm(best.center - prediction))
            self.residual = .75 * self.residual + .25 * error if self.streak else 0.
        self.streak += 1
        return best


def _auto_color_seed(frame: np.ndarray, region: np.ndarray):
    """Find a compact, saturated sticker without assuming its position.

    Large saturated regions (hands/clothes) are deliberately rejected. This is
    only an acquisition hint; foreground and continuity gates still decide each
    later frame. Returns (center, median BGR template, hue) or None.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 60) & (region != 0)).astype(np.uint8)
    number, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    roi_area = max(1, int(np.count_nonzero(region)))
    candidates = []
    max_component_area = min(2000, max(200, roi_area // 80))
    for label in range(1, number):
        bx, by, bw, bh, area = stats[label]
        # A sticker is compact and small; reject clothing, hands, rails and
        # one-pixel noise. The upper bound is relative to ROI but capped.
        if area < 60 or area > max_component_area:
            continue
        aspect = min(bw, bh) / max(bw, bh)
        fill = area / max(1, bw * bh)
        if aspect < 0.45 or fill < 0.35:
            continue
        # Real stickers often have pale surroundings. Penalize isolated red
        # cloth patches while retaining candidates with a bright nearby rim.
        pad = max(4, round(max(bw, bh) * .7))
        h, w = hsv.shape[:2]
        around = hsv[max(0, by-pad):min(h, by+bh+pad), max(0, bx-pad):min(w, bx+bw+pad)]
        bright_fraction = float(np.mean((around[:, :, 2] > 170) & (around[:, :, 1] < 100)))
        compact = (aspect * fill) * min(1.0, math.sqrt(area) / 10.0) * min(1.0, bright_fraction / .10)
        component = labels[by:by + bh, bx:bx + bw] == label
        pixels = frame[by:by + bh, bx:bx + bw][component]
        hsv_pixels = hsv[by:by + bh, bx:bx + bw][component]
        candidates.append((compact, centroids[label].astype(float), np.median(pixels, axis=0), int(np.median(hsv_pixels[:, 0]))))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    if candidates[0][0] < 0.15:
        return None
    # If two compact saturated objects are similarly plausible, do not silently
    # choose one (e.g. sticker versus red clothing/accessory). Require a clear
    # margin; the user can disambiguate with a seed.
    if len(candidates) > 1 and candidates[1][0] >= candidates[0][0] * 0.88:
        return None
    _, center, template, hue = candidates[0]
    return center, template, hue


def process_video(path: str | os.PathLike[str], config: TrackingConfig,
                  progress: Callable[[float, str], None] | None = None,
                  cancel: Callable[[], bool] | None = None) -> TrackResult:
    """Track one moving ball with foreground, appearance and continuity evidence.

    ROI means ``(x, y, width, height)`` and remains fixed for the whole video.
    ``seed`` samples the first-frame ball appearance and anchors initial selection.
    Auto uses foreground contrast; dark/bright add luminance constraints; color
    uses seed/learned BGR appearance (or saturated foreground before acquisition).
    Work is downscaled, but returned centroids are in original pixel coordinates.
    Invalid/missing FPS falls back to 30 Hz; timestamps are frame_index / fps,
    including gaps due to sample_step or tracking loss. Confidence is a heuristic
    [0, 1] quality score, not a calibrated probability. Cancellation raises
    InterruptedError and never returns a partial result.
    """
    _validate(config)
    _check_cancel(cancel)
    if progress:
        progress(0.0, "打开视频")
    cap = _capture(path)
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else 0
        start_index = _start_frame(config.start_seconds, fps)
        if count and start_index >= count:
            raise ValueError('起始时间超过视频末帧')
        _skip_frames(cap, start_index, cancel)
        ok, first = cap.read()
        if not ok or first is None or first.size == 0:
            raise ValueError('起始时间超过可读取的视频范围')
        height, width = first.shape[:2]
        # Legacy API name max_width now caps the longest edge, including
        # portrait phone videos, rather than doing 3x unnecessary pixel work.
        scale = min(1.0, config.max_width / max(width, height))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        sx, sy = size[0] / width, size[1] / height
        region = np.zeros((size[1], size[0]), np.uint8)
        if config.roi is None:
            region[:] = 255
        else:
            rx, ry, rw, rh = config.roi
            x0, y0 = max(0, math.floor(rx * sx)), max(0, math.floor(ry * sy))
            x1, y1 = min(size[0], math.ceil((rx + rw) * sx)), min(size[1], math.ceil((ry + rh) * sy))
            if x1 <= x0 or y1 <= y0:
                raise ValueError("ROI 与视频画面没有交集")
            region[y0:y1, x0:x1] = 255
        seed = None
        template = None
        seed_hue = None
        auto_acquired = False
        tracking_strategy = 'generic'
        if config.seed is not None:
            seed = np.array((config.seed[0] * sx, config.seed[1] * sy), dtype=float)
            ix, iy = int(round(seed[0])), int(round(seed[1]))
            if not (0 <= ix < size[0] and 0 <= iy < size[1] and region[iy, ix]):
                raise ValueError("seed 必须位于画面及 ROI 内")
            small_first = _resize(first, size)
            # Tiny patch avoids diluting a small ball with its background.
            patch = small_first[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]
            template = np.median(patch.reshape(-1, 3), axis=0)
            # Only opt into hue gating when the user explicitly seeds a highly
            # saturated target. This leaves unseeded and neutral balls unchanged.
            hsv_seed = cv2.cvtColor(np.uint8([[template]]), cv2.COLOR_BGR2HSV)[0, 0]
            if config.mode in ('auto', 'color') and hsv_seed[1] >= 115 and hsv_seed[2] >= 65:
                seed_hue = int(hsv_seed[0])
                tracking_strategy = 'seeded_hue'
            else:
                tracking_strategy = 'seeded_template'
        elif config.mode in ('auto', 'color'):
            # Explicit seed remains preferred. Otherwise acquire a compact
            # saturated sticker from the first frame; do not use large red
            # clothing/hand regions as a target.
            acquired = _auto_color_seed(_resize(first, size), region)
            if acquired is not None:
                seed, template, seed_hue = acquired
                auto_acquired = True
                tracking_strategy = 'auto_hue'
            # In color mode the GUI normally requires an explicit seed. If a
            # caller bypasses it and acquisition is ambiguous, remain missing/
            # generic rather than selecting an arbitrary background component.
        background = _background(cap, first, max(0, count - start_index), size, cancel, progress, fps)
    finally:
        cap.release()

    # Reopen rather than assuming that every backend can seek back to frame zero.
    _check_cancel(cancel)
    cap = _capture(path)
    times, xs, ys, confidences = [], [], [], []
    last = None
    velocity = np.zeros(2, dtype=float)
    last_index = None
    typical_area = None
    misses = 0
    min_area = max(2.0, config.min_area * sx * sy)
    max_area = config.max_area_ratio * size[0] * size[1]
    diagonal = math.hypot(*size)
    guard = _IdentityGuard(config.sample_step, fps, diagonal)
    try:
        _skip_frames(cap, start_index, cancel)
        index = start_index
        while True:
            _check_cancel(cancel)
            if not cap.grab():
                break
            if (index - start_index) % config.sample_step:
                index += 1
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            small = _resize(frame, size)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            # Equivalent per-pixel channel maximum, using fast OpenCV kernels
            # instead of a slow strided NumPy reduction on every HD frame.
            db, dg, dr = cv2.split(cv2.absdiff(small, background))
            difference = cv2.max(cv2.max(db, dg), dr)
            # A real foreground change is mandatory in every mode. Dark static
            # screws, grid lines and highlights are not confident observations.
            noise = float(np.median(difference[region != 0]))
            foreground = (difference > max(18.0, noise * 3.0 + 6.0)) & (region != 0)
            if config.mode in ("dark", "bright"):
                values = gray[region != 0].reshape(-1, 1)
                threshold, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                if config.mode == "dark":
                    foreground &= gray <= min(180, threshold + 12)
                else:
                    foreground &= gray >= max(75, threshold - 12)
            if seed_hue is not None:
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hue_delta = np.abs(hsv[:, :, 0].astype(np.int16) - seed_hue)
                hue_delta = np.minimum(hue_delta, 180 - hue_delta)
                foreground &= (hue_delta <= 12) & (hsv[:, :, 1] >= 95) & (hsv[:, :, 2] >= 60)
            elif config.mode == "color":
                if template is not None:
                    foreground &= np.linalg.norm(small.astype(float) - template, axis=2) < 105
                else:
                    foreground &= cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1] >= 65
            mask = foreground.astype(np.uint8)
            number, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            candidates = []
            elapsed = index - last_index if last is not None else 0
            prediction = None if last is None else _bounded_prediction(last, velocity, elapsed, diagonal)
            # Velocity and timestamps use source frames, not processed samples.
            # An identical occlusion must allow the same reacquisition distance
            # when sample_step changes (otherwise subsampling traps a stale track).
            missed_frames = misses * config.sample_step
            for label in range(1, number):
                bx, by, bw, bh, area = stats[label]
                if not min_area <= area <= max_area:
                    continue
                aspect = min(bw, bh) / max(bw, bh)
                fill = area / (bw * bh)
                if aspect < 0.25 or fill < 0.25:
                    continue
                center = centroids[label]
                # Reject impossible motion before computing per-component
                # pixel medians. Textured real footage has hundreds of blobs;
                # most are nowhere near the tracked ball.
                area_penalty = 1.0
                motion = 0.75
                if last is not None:
                    # A widening gate helps short occlusions, but must not grow
                    # without bound: after a long loss that would silently adopt
                    # any similarly coloured moving object anywhere in the frame.
                    radius = max(18 * scale, math.sqrt(typical_area) * 4,
                                 diagonal * 0.045 * min(8.0, 1 + missed_frames * 0.6))
                    distance = float(np.linalg.norm(center - prediction))
                    if distance > radius:
                        continue
                    motion = math.exp(-0.8 * distance / radius)
                    ratio = area / typical_area
                    if ratio < 0.2 or ratio > 5:
                        continue
                    area_penalty = math.exp(-0.3 * abs(math.log(ratio)))
                elif seed is not None:
                    distance = float(np.linalg.norm(center - seed))
                    radius = max(24 * scale, diagonal * 0.12 * min(2.0, 1 + missed_frames * 0.5))
                    if distance > radius:
                        continue
                    motion = math.exp(-distance / radius)
                appearance = 1.0
                component = labels[by:by + bh, bx:bx + bw] == label
                pixels = small[by:by + bh, bx:bx + bw][component]
                color = np.median(pixels, axis=0)
                if template is not None:
                    color_distance = float(np.linalg.norm(color - template))
                    if color_distance > 140:
                        continue
                    appearance = math.exp(-color_distance / 85)
                appearance *= area_penalty
                shape = 0.5 * aspect + 0.5 * min(1.0, fill / 0.78)
                contrast = min(1.0, float(np.median(
                    difference[by:by + bh, bx:bx + bw][component])) / 80)
                score = 0.35 * appearance + 0.30 * motion + 0.20 * shape + 0.15 * contrast
                candidates.append(_Candidate(center, float(area), color, score))
            best = guard.select(candidates, prediction, velocity, index, elapsed, typical_area)
            times.append(index / fps)
            if best is None:
                xs.append(float("nan"))
                ys.append(float("nan"))
                confidences.append(0.0)
                misses += 1
                # Predictions eventually become untrustworthy after a long gap.
                if guard.rival is None:
                    velocity *= 0.8 ** config.sample_step
            else:
                center, area, color = best.center, best.area, best.color
                if last is not None:
                    measured_velocity = (center - last) / (index - last_index)
                    velocity = 0.4 * velocity + 0.6 * measured_velocity
                last, last_index = center, index
                typical_area = area if typical_area is None else 0.85 * typical_area + 0.15 * area
                template = color if template is None else 0.95 * template + 0.05 * color
                xs.append(float(center[0] / sx))
                ys.append(float(center[1] / sy))
                confidences.append(float(np.clip(best.score, 0, 1)))
                misses = 0
            if progress:
                fraction = 0.15 + 0.84 * min(1.0, (index + 1 - start_index) / max(1, count - start_index)) if count else 0.15
                progress(fraction, f"正在追踪第 {index + 1} 帧")
            index += 1
        _check_cancel(cancel)
        if not times:
            raise ValueError("视频没有可读取的画面")
        if progress:
            progress(1.0, "追踪完成")
        return TrackResult(np.asarray(times, dtype=float), np.asarray(xs, dtype=float),
                           np.asarray(ys, dtype=float), np.asarray(confidences, dtype=float),
                           fps, width, height, str(Path(path)),
                           not (math.isfinite(raw_fps) and raw_fps > 0),
                           tracking_strategy, seed_hue is not None, auto_acquired, guard.ambiguous_samples)
    finally:
        cap.release()

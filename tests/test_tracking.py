"""Synthetic AVI regression tests; run: python -m unittest discover -s tests -v."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from balllab import tracking
from balllab.tracking import TrackingConfig, process_video, read_first_frame


class PredictionTests(unittest.TestCase):
    def test_prediction_cannot_drift_without_bound(self):
        last = np.array([100., 50.])
        velocity = np.array([10., 0.])
        np.testing.assert_allclose(tracking._bounded_prediction(last, velocity, 1, 200), [110, 50])
        np.testing.assert_allclose(tracking._bounded_prediction(last, velocity, 1000, 200), [118, 50])
        np.testing.assert_allclose(tracking._bounded_prediction(last, np.zeros(2), 1000, 200), last)


class AmbiguousTargetStressTests(unittest.TestCase):
    """Lossless deterministic frames; known positions are generator ground truth.

    Background is explicitly fixed to isolate candidate identity/reacquisition from
    background estimation and codecs. These tests do not validate real footage.
    """
    class Capture:
        def __init__(self, frames):
            self.frames = frames
            self.current = -1
        def read(self):
            if not self.grab():
                return False, None
            return self.retrieve()
        def grab(self):
            self.current += 1
            return self.current < len(self.frames)
        def retrieve(self):
            return True, self.frames[self.current].copy()
        def get(self, key):
            if key == cv2.CAP_PROP_FPS: return 25.0
            if key == cv2.CAP_PROP_FRAME_COUNT: return len(self.frames)
            return 0
        def release(self): pass

    def scenario(self, distractor, step=1, offset=-16, rival_start=35, rival_end=90, hide_ball=True):
        frames, truth = [], []
        for index in range(90):
            frame = np.full((160, 320, 3), 215, dtype=np.uint8)
            # Ball moves 1 px/frame, disappears for 15 frames, then resumes.
            ball = (40 + index, 80)
            truth.append(ball)
            if not hide_ball or not 35 <= index < 50:
                cv2.circle(frame, ball, 5, (20, 20, 20), -1)
            # Similar appearance; starts during occlusion 16 px above the true
            # motion path, then continues in the same direction after reappearance.
            if distractor and rival_start <= index < rival_end:
                cv2.circle(frame, (40 + index, 80 + offset), 5, (20, 20, 20), -1)
            frames.append(frame)
        bg = np.full((160, 320, 3), 215, dtype=np.uint8)
        with patch.object(tracking, '_capture', side_effect=lambda _: self.Capture(frames)), \
             patch.object(tracking, '_background', return_value=bg):
            result = process_video('synthetic', TrackingConfig(seed=(40, 80), sample_step=step))
        return result, np.asarray(truth)[::step]

    def test_clean_short_occlusion_reacquires_without_filling_gap(self):
        result, truth = self.scenario(False)
        self.assertTrue(np.all(np.isnan(result.x[35:50])))
        self.assertTrue(np.all(result.confidence[35:50] == 0))
        error = np.hypot(result.x[50:] - truth[50:, 0], result.y[50:] - truth[50:, 1])
        self.assertTrue(np.all(np.isfinite(error)))
        self.assertLess(float(np.max(error)), 1.0)

    def test_auto_acquires_compact_saturated_sticker_not_large_clothing(self):
        frames = []
        truth = (120, 80)
        for index in range(24):
            frame = np.full((160, 240, 3), 215, dtype=np.uint8)
            # Large saturated red clothing-like region.
            cv2.rectangle(frame, (0, 100), (100, 159), (20, 20, 180), -1)
            # The actual compact red sticker moves slowly.
            cv2.circle(frame, (truth[0] + index // 8, truth[1]), 6, (30, 30, 220), -1)
            frames.append(frame)
        bg = np.full((160, 240, 3), 215, dtype=np.uint8)
        class Capture:
            def __init__(self, fs): self.fs, self.i = fs, -1
            def grab(self): self.i += 1; return self.i < len(self.fs)
            def retrieve(self): return True, self.fs[self.i].copy()
            def read(self): return (self.grab(), self.fs[self.i].copy() if self.i < len(self.fs) else None)
            def get(self, key): return 24. if key == cv2.CAP_PROP_FPS else len(self.fs) if key == cv2.CAP_PROP_FRAME_COUNT else 0.
            def release(self): pass
        with patch.object(tracking, '_capture', side_effect=lambda _: Capture(frames)), \
             patch.object(tracking, '_background', return_value=bg):
            result = process_video('auto-color', TrackingConfig(mode='auto'))
        self.assertEqual(result.tracking_strategy, 'auto_hue')
        self.assertTrue(result.auto_acquired and result.color_gate_enabled)
        valid = np.isfinite(result.x) & np.isfinite(result.y)
        self.assertGreater(valid.mean(), .8)
        self.assertLess(float(np.median(np.hypot(result.x[valid] - np.arange(24)[valid] // 8 - truth[0], result.y[valid] - truth[1]))), 3.)

    def test_auto_color_rejects_isolated_saturated_noise(self):
        frame = np.full((160, 240, 3), 215, dtype=np.uint8)
        cv2.circle(frame, (120, 80), 4, (20, 20, 220), -1)
        region = np.full((160, 240), 255, dtype=np.uint8)
        self.assertIsNone(tracking._auto_color_seed(frame, region))

    def test_seeded_saturated_ball_rejects_grey_distractor(self):
        frames = []
        for index in range(50):
            frame = np.full((160, 320, 3), 30, dtype=np.uint8)
            if index < 25:
                cv2.circle(frame, (60 + index, 80), 6, (30, 30, 220), -1)
            if index >= 25:
                cv2.circle(frame, (60 + index, 80), 6, (160, 160, 160), -1)
            frames.append(frame)
        bg = np.full((160, 320, 3), 30, dtype=np.uint8)
        with patch.object(tracking, '_capture', side_effect=lambda _: self.Capture(frames)), \
             patch.object(tracking, '_background', return_value=bg):
            result = process_video('synthetic', TrackingConfig(seed=(60, 80)))
        self.assertTrue(np.all(np.isfinite(result.x[:25])))
        self.assertTrue(np.all(np.isnan(result.x[25:])))
        self.assertTrue(np.all(result.confidence[25:] == 0))

    def test_close_indistinguishable_distractor_is_not_silently_tracked(self):
        result, truth = self.scenario(True)
        error = np.hypot(result.x[50:] - truth[50:, 0], result.y[50:] - truth[50:, 1])
        self.assertFalse(np.any(np.isfinite(error) & (error > 5)))
        self.assertTrue(np.all(np.isnan(result.x[35:50])))
        self.assertTrue(np.all(np.isnan(result.y[35:50])))
        self.assertTrue(np.all(result.confidence[35:50] == 0))
        self.assertTrue(np.all(error < 1))
        self.assertEqual(result.ambiguous_samples, 15)

    def test_identity_guard_handles_delayed_and_subsampled_distractors(self):
        for step, start, end in [(1, 37, 90), (2, 35, 90), (3, 35, 50), (1, 35, 38)]:
            with self.subTest(step=step, start=start, end=end):
                result, truth = self.scenario(True, step, 18, start, end)
                frames = np.arange(0, 90, step)
                hidden = (frames >= 35) & (frames < 50)
                self.assertTrue(np.isnan(result.x[hidden]).all())
                self.assertTrue((result.confidence[hidden] == 0).all())
                errors = np.hypot(result.x - truth[:, 0], result.y - truth[:, 1])
                self.assertTrue((errors[~hidden] < 1).all())

    def test_identical_replacement_on_same_path_produces_identical_observations(self):
        # If replacement leaves exactly the same image evidence, high scores
        # cannot establish identity. Keep this negative control explicit.
        replaced, _ = self.scenario(True, offset=0, rival_end=50)
        clean, _ = self.scenario(False, hide_ball=False)
        for key in ('x', 'y', 'confidence'):
            np.testing.assert_array_equal(getattr(replaced, key), getattr(clean, key))
        self.assertEqual(replaced.ambiguous_samples, clean.ambiguous_samples)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="ball_tracking_")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def video(self, name="摆球实验.avi", *, mode="dark", loss=True,
              stationary=False, distractor=False, frames=90):
        path = self.root / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 120))
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG AVI encoder is unavailable")
        positions = []
        missing = []
        try:
            for index in range(frames):
                x = 80 + 42 * np.sin(2 * np.pi * index / 67)
                y = 60 + 30 * np.sin(2 * np.pi * index / 41 + 0.5)
                if stationary:
                    x, y = 80.0, 60.0
                center = (int(round(x)), int(round(y)))
                absent = loss and 30 <= index < 42
                base = 30 if mode == "bright" else 215
                frame = np.full((120, 160, 3), base, np.uint8)
                # Static, round background objects must never become observations.
                cv2.circle(frame, (13, 13), 9, (5, 5, 5), -1)
                cv2.circle(frame, (146, 105), 8, (250, 250, 250), -1)
                if distractor:
                    cv2.circle(frame, (10, 48 + index % 30), 7, (20, 20, 20), -1)
                color = {"dark": (20, 20, 20), "bright": (240, 240, 240),
                         "color": (35, 40, 225)}[mode]
                if not absent:
                    cv2.circle(frame, center, 6, color, -1, lineType=cv2.LINE_AA)
                writer.write(frame)
                positions.append(center)
                missing.append(absent)
        finally:
            writer.release()
        return path, np.asarray(positions, dtype=float), np.asarray(missing)

    def assert_tracks(self, result, expected, missing, tolerance=2.5):
        visible = ~missing
        found = np.isfinite(result.x) & np.isfinite(result.y)
        self.assertGreater(np.mean(found[visible]), 0.85)
        valid = found & visible
        errors = np.hypot(result.x[valid] - expected[valid, 0], result.y[valid] - expected[valid, 1])
        self.assertLess(float(np.quantile(errors, 0.95)), tolerance)
        self.assertTrue(np.all((result.confidence >= 0) & (result.confidence <= 1)))
        self.assertTrue(np.all(result.confidence[~found] == 0))
        if np.any(missing):
            self.assertGreater(np.mean(~found[missing]), 0.9)

    def test_auto_tracks_and_marks_loss_in_original_coordinates(self):
        path, expected, missing = self.video()
        progress = []
        result = process_video(path, TrackingConfig(), lambda f, m: progress.append((f, m)))
        self.assert_tracks(result, expected, missing)
        np.testing.assert_allclose(result.time, np.arange(90) / 25)
        self.assertEqual((result.width, result.height, result.fps), (160, 120, 25.0))
        self.assertEqual(result.source, str(path))
        self.assertFalse(result.fps_inferred)
        self.assertEqual(progress[0][0], 0)
        self.assertEqual(progress[-1][0], 1)
        self.assertTrue(all(a[0] <= b[0] for a, b in zip(progress, progress[1:])))
        self.assertTrue(all(isinstance(message, str) for _, message in progress))

    def test_dark_bright_and_seeded_color(self):
        for mode in ("dark", "bright", "color"):
            with self.subTest(mode=mode):
                path, expected, missing = self.video(f"{mode}.avi", mode=mode)
                result = process_video(path, TrackingConfig(mode=mode, seed=tuple(expected[0])))
                self.assert_tracks(result, expected, missing)

    def test_roi_seed_downscale_and_sample_step(self):
        path, expected, missing = self.video(distractor=True)
        config = TrackingConfig(mode="dark", roi=(25, 20, 110, 82),
                                seed=tuple(expected[0]), max_width=80, sample_step=2)
        result = process_video(path, config)
        self.assert_tracks(result, expected[::2], missing[::2], tolerance=3.0)
        np.testing.assert_allclose(result.time, np.arange(0, 90, 2) / 25)
        self.assertTrue(np.all(result.x[np.isfinite(result.x)] >= 25))
        self.assertTrue(np.all(result.x[np.isfinite(result.x)] < 135))
        self.assertEqual((result.width, result.height), (160, 120))

    def test_sampled_track_reacquires_after_occlusion_in_source_frame_time(self):
        path, expected, missing = self.video(distractor=True)
        for step in (1, 2, 3):
            with self.subTest(sample_step=step):
                result = process_video(path, TrackingConfig(
                    mode="dark", roi=(25, 20, 110, 82), seed=tuple(expected[0]),
                    max_width=80, sample_step=step))
                self.assert_tracks(result, expected[::step], missing[::step], tolerance=3.0)
                # The same 12-source-frame gap must not delay reacquisition just
                # because fewer missing observations were processed. Do not fill
                # the occlusion: the first genuine visible sample is frame 42.
                self.assertTrue(np.isfinite(result.x[42 // step]))
                self.assertTrue(np.all(np.isnan(result.x[missing[::step]])))

    def test_long_loss_does_not_adopt_distant_distractor(self):
        path = self.root / 'long_loss.avi'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25., (320, 160))
        if not writer.isOpened():
            self.skipTest('OpenCV MJPG AVI encoder is unavailable')
        try:
            for index in range(130):
                frame = np.full((160, 320, 3), 215, np.uint8)
                if index < 45:
                    cv2.circle(frame, (45 + index % 20, 80), 6, (20, 20, 20), -1)
                if index >= 90:
                    cv2.circle(frame, (260, 75 + index % 10), 6, (20, 20, 20), -1)
                writer.write(frame)
        finally:
            writer.release()
        for step in (1, 2):
            with self.subTest(step=step):
                result = process_video(path, TrackingConfig(seed=(45, 80), sample_step=step))
                self.assertGreater(np.isfinite(result.x[:20 // step]).mean(), .8)
                self.assertTrue(np.all(np.isnan(result.x[90 // step:])))
                self.assertTrue(np.all(result.confidence[90 // step:] == 0))

    def test_static_objects_are_not_confident_tracks(self):
        path, _, _ = self.video(stationary=True, loss=False, frames=35)
        for mode in ("auto", "dark", "bright", "color"):
            with self.subTest(mode=mode):
                result = process_video(path, TrackingConfig(mode=mode))
                self.assertTrue(np.all(np.isnan(result.x)))
                self.assertTrue(np.all(np.isnan(result.y)))
                self.assertTrue(np.all(result.confidence == 0))

    def test_read_first_frame_unicode_path_is_bgr(self):
        path, expected, _ = self.video(mode="color")
        frame = read_first_frame(path)
        self.assertEqual(frame.shape, (120, 160, 3))
        x, y = expected[0].astype(int)
        self.assertGreater(int(frame[y, x, 2]), int(frame[y, x, 0]) + 100)

    def test_portrait_long_edge_limit_preserves_original_coordinates(self):
        source, expected, missing = self.video(loss=False)
        path = self.root / 'portrait.avi'
        cap = cv2.VideoCapture(str(source))
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25., (120,160))
        try:
            self.assertTrue(writer.isOpened())
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE))
        finally:
            cap.release()
            writer.release()
        target = np.column_stack((119-expected[:,1], expected[:,0]))
        with patch.object(tracking, '_resize', wraps=tracking._resize) as resized:
            result = process_video(path, TrackingConfig(max_width=80, seed=tuple(target[0])))
        self.assertEqual(resized.call_args_list[0].args[1],(60,80))
        self.assertEqual((result.width,result.height),(120,160))
        self.assert_tracks(result,target,missing,tolerance=3.)

    def test_start_seconds_preview_and_sample_alignment(self):
        path, expected, _ = self.video(mode='color', loss=False)
        # 0.201 s at 25 fps starts on frame 6, not frame 5. N=4 is
        # relative to that selected frame rather than frame zero.
        frame, actual = tracking.read_frame_at_seconds(path, .201)
        self.assertEqual(actual, 6 / 25)
        x, y = expected[6].astype(int)
        self.assertGreater(int(frame[y, x, 2]), int(frame[y, x, 0]) + 100)
        result = process_video(path, TrackingConfig(mode='color', seed=tuple(expected[6]),
                                                   start_seconds=.201, sample_step=4))
        np.testing.assert_allclose(result.time, np.arange(6, 90, 4) / 25)
        self.assertTrue(np.isfinite(result.x[0]))
        self.assertLess(np.hypot(result.x[0]-expected[6, 0], result.y[0]-expected[6, 1]), 3)

    def test_start_seconds_invalid_or_beyond_end(self):
        path, _, _ = self.video(frames=12, loss=False)
        for value in (-1, float('nan'), float('inf'), 1e308, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                process_video(path, TrackingConfig(start_seconds=value))
        for operation in (lambda: process_video(path, TrackingConfig(start_seconds=12/25)),
                          lambda: tracking.read_frame_at_seconds(path, 12/25)):
            with self.assertRaisesRegex(ValueError, '起始时间'):
                operation()

    def test_cancel_during_initial_skip_releases_capture(self):
        path, _, _ = self.video()
        original = cv2.VideoCapture
        captures = []
        checks = 0
        def opened(*args, **kwargs):
            cap = original(*args, **kwargs); captures.append(cap); return cap
        def cancel():
            nonlocal checks
            checks += 1
            return checks > 4
        with patch.object(tracking.cv2, 'VideoCapture', side_effect=opened):
            with self.assertRaises(InterruptedError):
                process_video(path, TrackingConfig(start_seconds=1), cancel=cancel)
        self.assertTrue(captures)
        self.assertTrue(all(not cap.isOpened() for cap in captures))

    def test_immediate_cancellation(self):
        with self.assertRaises(InterruptedError):
            process_video(self.root / "nonexistent.avi", TrackingConfig(), cancel=lambda: True)

    def test_cancellation_during_background_and_tracking_releases_capture(self):
        path, _, _ = self.video()
        original = cv2.VideoCapture
        for stage in ("background", "tracking"):
            with self.subTest(stage=stage):
                captures = []
                stopped = False

                def opened(*args, **kwargs):
                    cap = original(*args, **kwargs)
                    captures.append(cap)
                    return cap

                def progress(fraction, message):
                    nonlocal stopped
                    if (stage == "background" and 0 < fraction < 0.15 or
                            stage == "tracking" and fraction > 0.15):
                        stopped = True

                with patch.object(tracking.cv2, "VideoCapture", side_effect=opened):
                    with self.assertRaises(InterruptedError):
                        process_video(path, TrackingConfig(), progress, lambda: stopped)
                self.assertTrue(captures)
                self.assertTrue(all(not cap.isOpened() for cap in captures))

    def test_invalid_config_and_nonintersecting_roi(self):
        path, _, _ = self.video()
        for config in (TrackingConfig(mode="wrong"), TrackingConfig(sample_step=0),
                       TrackingConfig(max_width=0), TrackingConfig(min_area=-1),
                       TrackingConfig(max_area_ratio=0), TrackingConfig(roi=(0, 0, 0, 10)),
                       TrackingConfig(roi=(200, 200, 10, 10)), TrackingConfig(seed=(-10, 0))):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    process_video(path, config)

    def test_empty_video_releases_capture(self):
        class EmptyCapture:
            released = False
            def isOpened(self):
                return True
            def read(self):
                return False, None
            def get(self, key):
                return 0
            def release(self):
                self.released = True
        for operation in (read_first_frame, lambda p: process_video(p, TrackingConfig())):
            cap = EmptyCapture()
            with patch.object(tracking.cv2, "VideoCapture", return_value=cap):
                with self.assertRaises(ValueError):
                    operation("empty.avi")
            self.assertTrue(cap.released)

    def test_invalid_fps_falls_back_to_30(self):
        path, _, _ = self.video(frames=12, loss=False)
        original = cv2.VideoCapture
        class FPSCapture:
            def __init__(self, *args, **kwargs):
                self.cap = original(*args, **kwargs)
            def __getattr__(self, name):
                return getattr(self.cap, name)
            def get(self, key):
                return float("nan") if key == cv2.CAP_PROP_FPS else self.cap.get(key)
        with patch.object(tracking.cv2, "VideoCapture", FPSCapture):
            result = process_video(path, TrackingConfig())
        self.assertEqual(result.fps, 30.0)
        self.assertTrue(result.fps_inferred)
        np.testing.assert_allclose(result.time, np.arange(12) / 30)

    def test_callback_exception_releases_capture(self):
        path, _, _ = self.video()
        original = cv2.VideoCapture
        captures = []
        def opened(*args, **kwargs):
            cap = original(*args, **kwargs)
            captures.append(cap)
            return cap
        def bad_progress(fraction, message):
            if fraction > 0:
                raise RuntimeError("UI callback failed")
        with patch.object(tracking.cv2, "VideoCapture", side_effect=opened):
            with self.assertRaisesRegex(RuntimeError, "UI callback failed"):
                process_video(path, TrackingConfig(), bad_progress)
        self.assertTrue(all(not cap.isOpened() for cap in captures))


if __name__ == "__main__":
    unittest.main()

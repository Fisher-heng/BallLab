import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from balllab.analysis import rotate_coordinates, window_amplitudes
from balllab.app import BallLab
from balllab.calibration import Reference, clamp_hints


class CalibrationTests(unittest.TestCase):
    def test_reverse_clicks_image_y_and_physical_span(self):
        for points in [((10, 30), (50, 0)), ((50, 0), (10, 30))]:
            ref = Reference(points, 0., 'test', 10., 'cm')
            self.assertEqual(ref.scale, 5.)
            x, y = rotate_coordinates([10, 50], [-30, 0], ref.angle)
            self.assertAlmostEqual(float(np.diff(x)[0]) / ref.scale, 10.)
            self.assertAlmostEqual(float(np.diff(y)[0]), 0.)
        for distance in (0., -1., math.nan, math.inf):
            with self.assertRaises(ValueError):
                Reference(points, 0., 'test', distance, 'cm')
        with self.assertRaises(ValueError):
            Reference(((3, 3), (3, 3)), 0., 'test')

    def test_green_suggestions_are_optional_and_ambiguity_rejected(self):
        frame = np.zeros((300, 450, 3), np.uint8)
        self.assertFalse(clamp_hints(frame))
        for y in (100, 185):
            cv2.line(frame, (70, y), (335, y-12), (70, 140, 40), 5)
            if y == 100:
                hints = clamp_hints(frame)
                np.testing.assert_allclose(hints, ((70, 100), (335, 88)), atol=8)
            else:
                self.assertFalse(clamp_hints(frame))
        frame[:] = 0
        cv2.line(frame, (90, 100), (240, 100), (70, 140, 40), 5)
        cv2.line(frame, (258, 100), (301, 100), (70, 140, 40), 5)
        self.assertFalse(clamp_hints(frame))

    def test_batch_uses_each_videos_scale_and_manual_fallback(self):
        ref = Reference(((0, 0), (100, 0)), 0., 'test', 20., 'cm')
        app = SimpleNamespace(length_references={'a': ref}, current='a', flags={},
                              scale=Mock(), unit=Mock())
        app.scale.get.return_value = '2'
        app.unit.get.return_value = 'mm'
        self.assertEqual(BallLab.plot_settings(app, 'a')[1:], (5., 'cm'))
        self.assertEqual(BallLab.plot_settings(app, 'b')[1:], (2., 'mm'))

    def test_amplitudes_use_only_window_and_observed_pairs(self):
        r = SimpleNamespace(time=np.arange(6), x=np.array([500, 0, 5, 10, 999, 500]),
                            y=np.array([500, 0, 0, 0, np.nan, 500]))
        a = window_amplitudes(r, (1, 4), 90., 2.)
        self.assertAlmostEqual(a['x'], 0.)
        self.assertAlmostEqual(a['y'], 2.4)
        self.assertIsNone(window_amplitudes(r, (4, 5), 0., 2.))

    def test_time_color_keeps_plot_bounds_and_limits(self):
        t = np.arange(7.)
        r = SimpleNamespace(time=t, x=t, y=t**2)
        app = SimpleNamespace(results={'v': r}, windows={'v': (0., 6.)})
        for components in (False, True):
            for equal in (False, True):
                fig = Figure(figsize=(7, 4))
                canvas = FigureCanvasAgg(fig)
                boxes = []
                for color in (False, True, False):
                    flags = dict(components=components, equal=equal, center=True, smooth=False,
                                 normalize=False, color=color)
                    BallLab.draw_result(app, fig, 'v', (flags, 1., 'px'))
                    canvas.draw()
                    ax = fig.axes[0]
                    boxes.append([*ax.get_position().bounds, *ax.get_xlim(), *ax.get_ylim()])
                np.testing.assert_allclose(boxes, [boxes[0]]*3, atol=1e-9)

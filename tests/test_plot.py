import unittest
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure

from balllab.app import BallLab


class PlotTests(unittest.TestCase):
    def test_trajectory_keeps_gaps_and_marks_endpoints(self):
        t = np.arange(5, dtype=float)
        result = SimpleNamespace(time=t, x=np.array([0., 1., np.nan, 3., 4.]),
                                 y=np.array([0., 1., np.nan, 3., 4.]))
        app = SimpleNamespace(results={'video.mp4': result}, windows={'video.mp4': (0., 4.)})
        settings = ({'components': True, 'normalize': False, 'smooth': False,
                     'color': False, 'center': False, 'equal': True}, 1., 'px')
        fig = Figure()
        _, x, y = BallLab.draw_result(app, fig, 'video.mp4', settings)
        self.assertTrue(np.isnan(x[2]) and np.isnan(y[2]))
        ax = fig.axes[0]
        self.assertTrue(np.isnan(ax.lines[0].get_xdata()[2]))
        self.assertEqual([line.get_label() for line in ax.lines[1:3]],
                         ['首个有效点', '末个有效点'])
        self.assertEqual(ax.lines[0].get_color(), '#16803c')
        self.assertEqual(ax.lines[1].get_color(), 'black')
        self.assertEqual(ax.get_aspect(), 1.0)
        self.assertEqual(ax.get_adjustable(), 'box')
        trajectory, xaxis, yaxis = fig.axes
        self.assertGreater(xaxis.get_position().y0, trajectory.get_position().y0)
        self.assertGreater(yaxis.get_position().x0, xaxis.get_position().x0)
        self.assertEqual(xaxis.lines[0].get_color(), '#2563eb')
        self.assertEqual(yaxis.lines[0].get_color(), '#dc2626')

    def test_absolute_coordinates_do_not_expand_to_origin(self):
        t = np.arange(5, dtype=float)
        result = SimpleNamespace(time=t, x=np.array([590., 600., 610., np.nan, 605.]),
                                 y=np.array([990., 1000., 1010., np.nan, 1005.]))
        app = SimpleNamespace(results={'video.mp4': result}, windows={'video.mp4': (0., 4.)})
        for color in (False, True):
            flags = {'components': True, 'normalize': False, 'smooth': False,
                     'color': color, 'center': False, 'equal': True}
            fig = Figure()
            BallLab.draw_result(app, fig, 'video.mp4', (flags, 1., 'px'))
            ax = fig.axes[0]
            self.assertGreater(ax.get_xlim()[0], 500)
            self.assertLess(ax.get_ylim()[1], -900)
            self.assertTrue(np.isnan(ax.lines[0].get_xdata()[3]))

    def test_isolated_observation_survives_in_both_color_modes(self):
        t = np.arange(7, dtype=float)
        result = SimpleNamespace(time=t, x=np.array([0., 1., np.nan, 3., np.nan, 5., 6.]),
                                 y=np.array([0., 1., np.nan, 3., np.nan, 5., 6.]))
        app = SimpleNamespace(results={'video.mp4': result}, windows={'video.mp4': (0., 6.)})
        for color in (False, True):
            with self.subTest(color=color):
                flags = {'components': False, 'normalize': False, 'smooth': False,
                         'color': color, 'center': False, 'equal': False}
                fig = Figure()
                BallLab.draw_result(app, fig, 'video.mp4', (flags, 1., 'px'))
                ax = fig.axes[0]
                self.assertTrue(np.isnan(ax.lines[0].get_xdata()[2]))
                self.assertTrue(np.isnan(ax.lines[0].get_xdata()[4]))
                points = np.asarray(ax.collections[0].get_offsets())
                self.assertTrue(np.any(np.all(np.isclose(points, [3., -3.]), axis=1)))
                self.assertEqual([line.get_label() for line in ax.lines[1:3]],
                                 ['首个有效点', '末个有效点'])


if __name__ == '__main__':
    unittest.main()

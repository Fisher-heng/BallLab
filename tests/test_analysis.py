import unittest
import numpy as np
from balllab.analysis import (choose_window, dominant_frequency, transform, moving_average_gaps,
                              estimate_phase, choose_phase_window, rotate_coordinates)


class AnalysisTests(unittest.TestCase):
    def test_coordinate_axis_rotation_zero_and_quarter_turn(self):
        x, y = np.array([1., 0., -2.]), np.array([0., 1., 3.])
        original_x, original_y = x.copy(), y.copy()
        x0, y0 = rotate_coordinates(x, y, 0)
        np.testing.assert_allclose(x0, x)
        np.testing.assert_allclose(y0, y)
        xr, yr = rotate_coordinates(x, y, 90)
        np.testing.assert_allclose(xr, y, atol=1e-14)
        np.testing.assert_allclose(yr, -x, atol=1e-14)
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(y, original_y)
        self.assertFalse(np.shares_memory(x0, x))
        self.assertFalse(np.shares_memory(y0, y))

    def test_coordinate_rotation_inverse_and_missing_pairs(self):
        x = np.array([3., np.nan, 4., 5.])
        y = np.array([-2., 7., np.nan, -1.])
        original_x, original_y = x.copy(), y.copy()
        xr, yr = rotate_coordinates(x, y, 37.25)
        np.testing.assert_array_equal(np.isnan(xr), [False, True, True, False])
        np.testing.assert_array_equal(np.isnan(yr), [False, True, True, False])
        xb, yb = rotate_coordinates(xr, yr, -37.25)
        np.testing.assert_allclose(xb[[0, 3]], x[[0, 3]], atol=1e-12)
        np.testing.assert_allclose(yb[[0, 3]], y[[0, 3]], atol=1e-12)
        np.testing.assert_equal(x, original_x)
        np.testing.assert_equal(y, original_y)
        # Large finite degree values must not overflow during radians conversion.
        self.assertTrue(np.isfinite(rotate_coordinates([1], [2], 1e308)[0]).all())

    def test_coordinate_rotation_rejects_invalid_parameters(self):
        for angle in (np.nan, np.inf, -np.inf, None, [1, 2], True):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                rotate_coordinates([1], [2], angle)
        for x, y in (([1, 2], [1]), ([[1]], [[1]]), ([np.inf], [0]), ([0], [-np.inf])):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                rotate_coordinates(x, y, 30)

    def test_rational_periods(self):
        t = np.arange(0, 20, 1/60)
        x, y = 90*np.sin(2*np.pi*1.2*t), 55*np.cos(2*np.pi*1.8*t)
        c = choose_window(t,x,y)
        self.assertAlmostEqual(c.fx,1.2,places=2)
        self.assertAlmostEqual(c.fy,1.8,places=2)
        self.assertAlmostEqual(c.end-c.start, 1/0.6,places=2)
        self.assertAlmostEqual(c.cycles_x,2,places=2)
        self.assertAlmostEqual(c.cycles_y,3,places=2)

    def test_default_window_aligns_with_samples(self):
        t = np.arange(301)/30
        x, y = 20*np.sin(2*np.pi*t), 30*np.sin(3*np.pi*t)
        c = choose_window(t,x,y)
        tt, _, _ = transform(t,x,y,c.start,c.end)
        self.assertEqual(tt[0],c.start)
        self.assertEqual(tt[-1],c.end)
        self.assertAlmostEqual(tt[-1]-tt[0],2.,places=2)

    def test_short_gaps_do_not_destroy_period_estimation_or_change_output(self):
        t = np.arange(0,20,1/60)
        x,y = 90*np.sin(2*np.pi*1.2*t), 55*np.cos(2*np.pi*1.8*t)
        x[::5] = np.nan
        y[2::7] = np.nan
        original_x,original_y = x.copy(),y.copy()
        c = choose_window(t,x,y)
        self.assertAlmostEqual(c.fx,1.2,places=2)
        self.assertAlmostEqual(c.fy,1.8,places=2)
        self.assertAlmostEqual(c.end-c.start,1/.6,places=2)
        np.testing.assert_equal(x,original_x)
        np.testing.assert_equal(y,original_y)
        mask = (t>=c.start)&(t<=c.end)
        _,xx,yy = transform(t,x,y,c.start,c.end)
        np.testing.assert_equal(np.isnan(xx),np.isnan(x[mask]))
        np.testing.assert_equal(np.isnan(yy),np.isnan(y[mask]))

    def test_sparse_observations_do_not_force_window(self):
        t = np.arange(600)/60
        x, y = 40*np.sin(2*np.pi*t), 30*np.sin(3*np.pi*t)
        x[1::2] = np.nan
        y[1::2] = np.nan
        c = choose_window(t, x, y)
        self.assertFalse(c.automatic)
        self.assertEqual((c.start, c.end), (t[0], t[-1]))
        self.assertIsNone(c.fx)

    def test_unresolved_period_defaults_to_full_window(self):
        t = np.arange(180)/30
        x, y = np.sin(t)*20, np.ones_like(t)
        x[:30] = np.nan
        c = choose_window(t, x, y)
        self.assertFalse(c.automatic)
        self.assertEqual((c.start, c.end), (t[0], t[-1]))

    def test_invalid_time_rejected(self):
        t = np.array([0., 1., 1.])
        with self.assertRaises(ValueError):
            choose_window(t, t, t)

    def test_no_oscillation(self):
        t = np.arange(120)/30
        self.assertIsNone(dominant_frequency(t, np.ones_like(t)))
        c = choose_window(t,np.ones_like(t),np.ones_like(t))
        self.assertIsNone(c.fx)

    def test_missing_data(self):
        t = np.arange(600)/30
        x = np.sin(2*np.pi*t)*30
        y = np.cos(4*np.pi*t)*40
        x[100:300] = np.nan
        c = choose_window(t,x,y)
        self.assertGreaterEqual(c.start, 10)
        self.assertLessEqual(c.end,t[-1])

    def test_normalization_and_axis(self):
        t = np.arange(100)/10
        x, y = 40*np.sin(t)+600, 90*np.cos(t)+300
        _, xx, yy = transform(t,x,y,0,10,normalize=True)
        for a in (xx, yy):
            lo, hi = np.percentile(a,[2,98])
            self.assertAlmostEqual(lo,-1)
            self.assertAlmostEqual(hi,1)
        _, xx, yy = transform(t,x,y,0,10,center=False,pixels_per_unit=10)
        np.testing.assert_allclose(xx,x/10)
        np.testing.assert_allclose(yy,-y/10)

    def test_smooth_preserves_gaps(self):
        a = np.arange(30,dtype=float)
        a[10:15] = np.nan
        b = moving_average_gaps(a)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        self.assertTrue(np.isfinite(b[:10]).all())

    def test_too_short(self):
        with self.assertRaises(ValueError):
            choose_window(np.array([0]),np.array([2]),np.array([3]))

    def test_phase_equal_frequency_and_reference(self):
        t = np.arange(1201)/60
        x = 40*np.cos(2*np.pi*t + .3) + 4 + .05*t
        y = 30*np.cos(2*np.pi*t + .3 + np.pi/2) - 3
        p = estimate_phase(t, x, y, 0, 20, 7.0)
        self.assertAlmostEqual(p.fx, 1, places=2)
        self.assertAlmostEqual(p.fy, 1, places=2)
        self.assertAlmostEqual(p.phase_difference_pi, .5, places=2)
        self.assertGreater(p.r2_x, .99)
        self.assertGreater(p.r2_y, .99)
        w = choose_phase_window(t, x, y, 0, 20, 2, 2.5, tolerance_pi=.02)
        self.assertAlmostEqual(w.error_pi, 0, places=2)
        self.assertIn(w.start, t)
        self.assertIn(w.end, t)
        with self.assertRaisesRegex(ValueError, '未找到'):
            choose_phase_window(t, x, y, 0, 20, 2, 0, tolerance_pi=.05)

    def test_phase_unequal_frequencies_changes_with_time(self):
        t = np.arange(1201)/60
        x = 40*np.cos(2*np.pi*t + .2)
        y = 30*np.cos(4*np.pi*t + .2 + np.pi/4)
        p0 = estimate_phase(t,x,y,0,20,0)
        p1 = estimate_phase(t,x,y,0,20,.25)
        self.assertAlmostEqual(p0.fx, 1, places=2)
        self.assertAlmostEqual(p0.fy, 2, places=2)
        self.assertAlmostEqual(p0.phase_difference_pi, .25, places=2)
        self.assertAlmostEqual(p1.phase_difference_pi, .75, places=2)
        w = choose_phase_window(t,x,y,0,20,2,.75,.03)
        self.assertLess(w.error_pi, .03)
        self.assertAlmostEqual(w.estimate.reference_time,w.start)
        self.assertGreater(w.end,w.start)

    def test_phase_refuses_unreliable_data_and_preserves_input(self):
        t = np.arange(601)/60
        x = 40*np.cos(2*np.pi*t)
        y = 30*np.sin(2*np.pi*t)
        x[20:23] = np.nan
        original = x.copy()
        p = estimate_phase(t,x,y,0,10,5)
        self.assertLess(p.observed_fraction,1)
        np.testing.assert_equal(x,original)
        with self.assertRaises(ValueError): estimate_phase(t,x,y,0,10,11)
        with self.assertRaises(ValueError): estimate_phase(t,x,np.ones_like(y),0,10,5)
        with self.assertRaises(ValueError): estimate_phase(t,x,y,0,1,0)
        with self.assertRaises(ValueError): choose_phase_window(t,x,y,0,10,11,0)
        x[::2] = np.nan
        with self.assertRaises(ValueError): estimate_phase(t,x,y,0,10,5)

    def test_invalid_scale(self):
        for scale in [0,-1,np.nan]:
            with self.assertRaises(ValueError):
                transform(np.arange(10),np.arange(10),np.arange(10),0,9,pixels_per_unit=scale)

if __name__ == '__main__':
    unittest.main()

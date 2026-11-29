import unittest
import numpy as np
from balllab.analysis import choose_window, dominant_frequency, transform, moving_average_gaps


class AnalysisTests(unittest.TestCase):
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

    def test_invalid_scale(self):
        for scale in [0,-1,np.nan]:
            with self.assertRaises(ValueError):
                transform(np.arange(10),np.arange(10),np.arange(10),0,9,pixels_per_unit=scale)

if __name__ == '__main__':
    unittest.main()

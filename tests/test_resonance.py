"""Synthetic signals only. No captured video or local experiment files are required."""
import json
from math import tau
import unittest

import numpy as np

from balllab.resonance import Settings, analyze, analyze_offsets, cycle_pair
from balllab.resonance_scan import scan


class ResonanceTests(unittest.TestCase):
    def signal(self, fx=1.5, fy=1., duration=45., fps=30):
        t = np.arange(0, duration, 1/fps)
        return t, 40*np.cos(tau*fx*t+.35), 30*np.cos(tau*fy*t-.2)

    def test_offset_errors_use_shared_window_scales(self):
        t, x, y = self.signal(2.017, 1., fps=60)
        x *= np.exp(-.015*t)
        raw = analyze_offsets(t, x, y)
        normalized = analyze_offsets(t, x, y, normalize=True)
        stretched = analyze_offsets(t, 7*x+100, y-20, normalize=True)
        self.assertEqual(set(normalized['summary']), {'trajectory_error', 'end_error'})
        self.assertEqual(set(normalized['cycles'][0]), {'start_s', 'trajectory_error', 'end_error'})
        self.assertTrue(normalized['settings']['normalized'])
        self.assertEqual(normalized['settings']['period_s'], raw['settings']['period_s'])
        for key in normalized['summary']:
            self.assertNotAlmostEqual(raw['summary'][key], normalized['summary'][key], places=5)
            self.assertAlmostEqual(normalized['summary'][key], stretched['summary'][key], places=10)
        # Compare directly to scaling the axes once across the full window.
        ax, ay = np.diff(np.percentile([x, y], [2, 98], axis=1), axis=0)[0] / 2
        expected = analyze(t, x*40/ax, y*40/ay, Settings(2, 1), sensitivity=False)
        for key, value in normalized['summary'].items():
            self.assertAlmostEqual(value, expected['summary'][key], places=10)
        json.dumps(normalized, allow_nan=False)

    def test_offsets_preserve_raw_results_and_missing_cycles(self):
        t, x, y = self.signal(2.02, 1., fps=60)
        x[(t > 8) & (t < 12)] = np.nan
        original = x.copy()
        previous = analyze(t, x, y, Settings(2, 1), sensitivity=False)
        for mode in (True, False):
            report = analyze_offsets(t, x, y, normalize=mode)
            self.assertIsNone(report['cycles'][10]['trajectory_error'])
            self.assertIsNone(report['cycles'][10]['end_error'])
            self.assertIsNone(report['cycles'][-1]['trajectory_error'])
            self.assertIsNotNone(report['cycles'][-1]['end_error'])
            np.testing.assert_equal(x, original)
            if not mode:
                for key, value in report['summary'].items():
                    self.assertAlmostEqual(value, previous['summary'][key])

    def test_target_ratio_and_combination_phase(self):
        t, x, y = self.signal()
        report = analyze(t+11, x, y, Settings(6, 4), 10., 'cm')
        s = report['summary']
        self.assertEqual(report['settings']['p'], 3)
        self.assertAlmostEqual(s['initial_amplitude'], 5., places=3)
        self.assertAlmostEqual(s['initial_psi_rad'], 1.3, places=3)
        self.assertAlmostEqual(s['period_s'], 2., places=4)
        self.assertAlmostEqual(s['R'], 1.)
        self.assertAlmostEqual(s['R2'], 1.)
        self.assertTrue(s['candidate'])
        self.assertLess(s['trajectory_error'], .001)
        self.assertGreater(s['score'], 99.)
        self.assertEqual([w['seconds'] for w in report['windows']], [10, 20, 40])
        self.assertGreaterEqual(report['intervals'][0]['start_s'], 11.)
        json.dumps(report, allow_nan=False)

    def test_detuned_across_noninteger_frames(self):
        r = analyze(*self.signal(1.13, 1.03, fps=47))
        s = r['summary']
        self.assertAlmostEqual(s['delta_hz'], .10, places=4)
        self.assertAlmostEqual(s['drift_hz'], .10, places=4)
        self.assertAlmostEqual(s['period_s'], 1/1.03, places=4)
        self.assertAlmostEqual(s['trajectory_error'], s['harmonic_error'], delta=.04)
        self.assertEqual(s['slips'], 4)
        self.assertFalse(s['candidate'])
        self.assertAlmostEqual(r['slips'][1]['interval_s'], 10., places=2)
        self.assertAlmostEqual(r['adler']['offset_rad_s'], tau*.1, places=3)

    def test_damping_and_score_scale(self):
        t, x, y = self.signal(1, 1)
        x *= np.exp(-.03*t)
        y *= np.exp(-.05*t)
        a = analyze(t, x, y)['summary']
        b = analyze(t, x, y, Settings(score_scale=.01), scale=5.)['summary']
        self.assertLess(a['shape_error'], .05*a['trajectory_error'])
        self.assertAlmostEqual(a['distance'], b['distance']*5.)
        self.assertGreater(a['score'], b['score'])
        self.assertEqual(a['end_error'], b['end_error'])

    def test_missing_samples_break_phase_and_pairing(self):
        t, x, y = self.signal(1.1, 1, duration=24.)
        x[(t>8) & (t<16)] = np.nan
        original = x.copy()
        r = analyze(t, x, y)
        np.testing.assert_equal(x, original)
        self.assertEqual(r['summary']['slips'], 0)
        self.assertIsNone(r['summary']['candidate'])
        self.assertIsNone(r['cycles'][9]['trajectory_error'])
        self.assertIsNone(r['cycles'][9]['score'])
        self.assertEqual({p['segment'] for p in r['phases']}, {0, 1})
        self.assertTrue(all(p['time_s']<8 or p['time_s']>16 for p in r['phases']))
        a, _ = cycle_pair(t, np.column_stack((x, y)), 8.+.5/30, 1.)
        self.assertTrue(np.isnan(a[0, 0]))

    def test_short_and_weak_signals(self):
        t, x, y = self.signal(1., 1., duration=6.)
        self.assertIsNone(analyze(t,x,y)['summary']['candidate'])
        with self.assertRaises(ValueError):
            analyze(t, x*.001, y)
        for params in [dict(p=0), dict(min_r=2.), dict(max_drift_hz=float('nan'))]:
            with self.assertRaises(ValueError):
                Settings(**params)


class ScanTests(unittest.TestCase):
    def row(self, delta, amplitude, vote, unit='cm'):
        return dict(group='g', unit=unit, initial_amplitude=amplitude, candidate=vote, delta0_hz=delta)

    def test_independent_detuning_only_and_incomplete_boundaries(self):
        rows = [self.row(None, 4, True), self.row(0, 4, True), self.row(.1, 4, False),
                self.row(.1, 4, None), self.row(-.1, 4, False, 'px')]
        result = scan(rows, 1, min_repeats=1)
        self.assertEqual(len(result['cells']), 3)
        self.assertTrue(all('width_hz' not in w for w in result['widths']))
        self.assertEqual(result['cells'][1]['assessed'], 1)
        self.assertEqual(result['cells'][1]['total'], 2)
        self.assertTrue(all(c['probability'] is None for c in scan(rows, 1)['cells']))

    def test_edges_repeats_width_scaling_and_slip_fit(self):
        rows = []
        for a in (1, 2, 3):
            for i in range(-3, 4):
                delta = .01*i*a*a
                row = self.row(delta, a, i == 0)
                if i:
                    row['slip_period_s'] = (abs(delta)-.005*a*a)**(-.7)
                rows.extend([row, row])
        result = scan(rows, 1)
        self.assertAlmostEqual(result['fits'][0]['exponent'], 2.)
        self.assertAlmostEqual(result['widths'][1]['width_hz'], .04)
        self.assertAlmostEqual(result['widths'][1]['left_nu'], .7)
        self.assertAlmostEqual(result['widths'][1]['right_nu'], .7)
        json.dumps(result, allow_nan=False)

    def test_disconnected_islands_are_not_merged(self):
        rows = [self.row(i, 10, i in (-1,1)) for i in range(-2,3)]
        self.assertNotIn('width_hz', scan(rows, 1, 1)['widths'][0])

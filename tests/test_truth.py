import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.annotate_truth import App, uniform_frame_plan, display_size, display_to_original, evaluate, format_report, read_truth, save_truth


class TruthTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def raw(self, rows):
        path = self.root / 'raw.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['time_s', 'x_pixel_right', 'y_pixel_down', 'confidence'])
            w.writerows(rows)
        return path

    def test_roundtrip_and_explicit_metrics(self):
        truth = {
            0: dict(status='visible', x=10, y=20),
            1: dict(status='visible', x=10, y=20),
            2: dict(status='visible', x=10, y=20),
            3: dict(status='visible', x=10, y=20),
            4: dict(status='missing', x=None, y=None),
            5: dict(status='uncertain', x=None, y=None),
            6: dict(status='visible', x=10, y=20),
        }
        path = self.root/'truth.csv'
        save_truth(path, 'video.mp4', 10, truth)
        loaded = read_truth(path)
        self.assertEqual(loaded[0]['video'], 'video.mp4')
        self.assertEqual(loaded[1]['time_s'], .1)
        raw = self.raw([(0, 13, 24, .8), (.1, 16, 28, .8), (.2, 'nan', 'nan', 0),
                        (.3, 10, 20, 1), (.4, 10, 20, 1), (.5, 100, 100, 1)])
        result = evaluate(loaded, raw, 10, 5)
        self.assertEqual((result['visible_matched'], result['detected'], result['misses'], result['wrong']), (4, 3, 1, 1))
        self.assertEqual((result['unmatched'], result['uncertain'], result['missing_matched'], result['false_positive']), (1, 1, 1, 1))
        self.assertEqual(result['median'], 5)
        self.assertEqual(result['p90'], 9)
        self.assertIn('1/4 (25.0%)', format_report(result))

    def test_mapping_tolerance_and_duplicates(self):
        truth = {1: dict(time_s=.1, status='visible', x=0, y=0)}
        r = evaluate(truth, self.raw([(.126, 0, 0, 1)]), 10, 10)
        self.assertEqual((r['unmatched'], r['rejected_raw_rows']), (1, 1))
        r = evaluate(truth, self.raw([(.124, 0, 0, 1)]), 10, 10)
        self.assertEqual(r['visible_matched'], 1)
        with self.assertRaisesRegex(ValueError, '多行'):
            evaluate(truth, self.raw([(.1, 0, 0, 1), (.101, 0, 0, 1)]), 10, 10)
        with self.assertRaisesRegex(ValueError, '时间与 FPS'):
            evaluate({1: dict(time_s=.2, status='missing')}, self.raw([]), 10, 10)

    def test_bad_truth_and_invalid_parameters(self):
        path = self.root/'truth.csv'
        save_truth(path, 'v.mp4', 10, {1: dict(status='visible', x=1, y=2)})
        with path.open('a', encoding='utf-8') as f: f.write('v.mp4,1,0.1,3,4,visible\n')
        with self.assertRaisesRegex(ValueError, '重复'):
            read_truth(path)
        with self.assertRaises(ValueError): evaluate({}, self.raw([]), 0, 10)
        with self.assertRaises(ValueError): evaluate({}, self.raw([]), 10, 0)
        with self.assertRaises(ValueError): evaluate({}, self.raw([]), 10, 1, .5)

    def test_scaled_coordinates_use_actual_width_and_height(self):
        w, h = 1081, 1920
        for zoom in (1, 2, 4, 8):
            dw, dh = display_size(w, h, zoom)
            x, y = display_to_original(dw*.75, dh*.4, w, h, dw, dh)
            self.assertAlmostEqual(x, w*.75)
            self.assertAlmostEqual(y, h*.4)
            self.assertGreater(dw, 0)
        dw, dh = display_size(w, h, 1)
        self.assertNotEqual(dw/w, dh/h)  # rounding differs across axes

    def test_gui_smoke_entrypoint(self):
        marker = self.root/'smoke.txt'
        script = Path(__file__).resolve().parents[1]/'tools'/'annotate_truth.py'
        subprocess.run([sys.executable, str(script), '--smoke-test', str(marker)],
                       cwd=self.root, timeout=30, check=True)
        self.assertTrue(marker.read_text(encoding='utf-8').startswith('OK:'))

    def test_uniform_plan_boundaries_and_reproducibility(self):
        self.assertEqual(uniform_frame_plan(1, 100), [0])
        self.assertEqual(uniform_frame_plan(3, 100), [0, 1, 2])
        self.assertEqual(uniform_frame_plan(10, 2), [0, 9])
        self.assertEqual(uniform_frame_plan(10, 4), [0, 3, 6, 9])
        self.assertEqual(uniform_frame_plan(6, 3), [0, 3, 5])  # exact half rounds up
        for frames in range(1, 30):
            for requested in range(1 if frames == 1 else 2, frames + 4):
                plan = uniform_frame_plan(frames, requested)
                self.assertEqual(plan, uniform_frame_plan(frames, requested))
                self.assertEqual(len(plan), min(frames, requested))
                self.assertEqual(plan[0], 0)
                self.assertEqual(plan[-1], frames-1)
                self.assertEqual(plan, sorted(set(plan)))
        for args in [(0, 1), (10, 0), (10, 1), (-1, 2), (2, -1), (True, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                uniform_frame_plan(*args)

    def test_uniform_plan_respects_analysis_step(self):
        self.assertEqual(uniform_frame_plan(10, 3, 4), [0, 4, 8])
        self.assertEqual(uniform_frame_plan(10, 100, 4), [0, 4, 8])
        self.assertEqual(uniform_frame_plan(10, 100, 20), [0])
        self.assertEqual(uniform_frame_plan(9, 2, 4), [0, 8])
        for count in range(1, 20):
            for step in range(1, 8):
                total = (count - 1) // step + 1
                for request in range(1 if total == 1 else 2, total + 3):
                    plan = uniform_frame_plan(count, request, step)
                    self.assertEqual(len(plan), min(total, request))
                    self.assertEqual(plan[0], 0)
                    self.assertEqual(plan[-1], ((count-1)//step)*step)
                    self.assertEqual(plan, sorted(set(plan)))
                    self.assertTrue(all(frame % step == 0 for frame in plan))
        for step in (0, -1, True, 1.5):
            with self.subTest(step=step), self.assertRaises(ValueError):
                uniform_frame_plan(10, 3, step)
        with self.assertRaises(ValueError):
            uniform_frame_plan(10, 1, 4)

    def test_uniform_plan_aligns_with_trimmed_start_frame(self):
        self.assertEqual(uniform_frame_plan(12, 5, 4, 3), [3, 7, 11])
        self.assertEqual(uniform_frame_plan(12, 3, 4, 1), [1, 5, 9])
        self.assertEqual(uniform_frame_plan(12, 2, 5, 11), [11])
        for first in (-1, 12, True, 1.5):
            with self.subTest(first=first), self.assertRaises(ValueError):
                uniform_frame_plan(12, 3, 4, first)

    def test_plan_navigation_and_progress_do_not_fill_annotations(self):
        app = SimpleNamespace(cap=True, count=11, frame=0, annotations={}, sample_plan=[],
                              plan_label=Mock(), show=Mock())
        app.update_plan_label = lambda: App.update_plan_label(app)
        with patch('tools.annotate_truth.simpledialog.askinteger', side_effect=[1, 0, 3]):
            App.make_plan(app)
        self.assertEqual(app.sample_plan, [0, 5, 10])
        self.assertEqual(app.annotations, {})
        app.show.assert_called_with(0)
        self.assertIn('0/3', app.plan_label.config.call_args.kwargs['text'])
        for frame, direction, expected in [(0, 1, 5), (5, 1, 10), (10, 1, 10),
                                            (4, 1, 5), (4, -1, 0), (0, -1, 0), (10, -1, 5)]:
            app.frame = frame
            App.step_plan(app, direction)
            app.show.assert_called_with(expected)
        app.annotations = {5: {'status': 'uncertain'}, 7: {'status': 'visible'}}
        App.update_plan_label(app)
        self.assertIn('1/3', app.plan_label.config.call_args.kwargs['text'])
        self.assertEqual(set(app.annotations), {5, 7})

    def test_plan_gui_step_and_cancel_preserve_annotations(self):
        app = SimpleNamespace(cap=True, count=10, frame=0, annotations={2: {'status': 'missing'}},
                              sample_plan=[0, 9], plan_label=Mock(), show=Mock())
        app.update_plan_label = lambda: App.update_plan_label(app)
        with patch('tools.annotate_truth.simpledialog.askinteger', side_effect=[4, 0, 3]):
            App.make_plan(app)
        self.assertEqual(app.sample_plan, [0, 4, 8])
        self.assertEqual(app.annotations, {2: {'status': 'missing'}})
        for answers in ([None], [2, None], [2, 0, None]):
            with patch('tools.annotate_truth.simpledialog.askinteger', side_effect=answers):
                App.make_plan(app)
            self.assertEqual(app.sample_plan, [0, 4, 8])
            self.assertEqual(app.annotations, {2: {'status': 'missing'}})

    def test_empty_detection_and_missing_absence(self):
        truth = {0: dict(time_s=0, status='visible', x=1, y=1),
                 1: dict(time_s=.1, status='missing')}
        result = evaluate(truth, self.raw([(0, 'nan', 'nan', 0), (.1, 'nan', 'nan', 0)]), 10, 3)
        self.assertIsNone(result['median'])
        self.assertEqual((result['misses'], result['false_positive']), (1, 0))
        self.assertIn('无可用检出', format_report(result))


if __name__ == '__main__':
    unittest.main()

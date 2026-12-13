import unittest
import json
import tempfile
import numpy as np
from matplotlib.figure import Figure
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from balllab.app import BallLab, tracking_strategy_text
from balllab.tracking import TrackingConfig


class UiStatusTests(unittest.TestCase):
    def test_strategy_labels_never_guarantee_correctness(self):
        cfg = TrackingConfig()
        automatic = tracking_strategy_text(SimpleNamespace(tracking_strategy='auto_hue'), cfg)
        self.assertIn('自动定位彩贴', automatic)
        self.assertIn('并非准确率', automatic)
        generic = tracking_strategy_text(SimpleNamespace(tracking_strategy='generic'), cfg)
        self.assertIn('未能自动建立', generic)
        self.assertIn('手动点选', generic)
        dark = tracking_strategy_text(SimpleNamespace(tracking_strategy='generic'), TrackingConfig(mode='dark'))
        self.assertNotIn('未能自动建立', dark)
        manual = tracking_strategy_text(SimpleNamespace(tracking_strategy='seeded_template'), TrackingConfig(seed=(1, 2)))
        self.assertIn('未启用色相约束', manual)
        self.assertIn('贴纸中心', manual)
        uncertain = tracking_strategy_text(SimpleNamespace(tracking_strategy='auto_hue', ambiguous_samples=3), cfg)
        self.assertIn('3 个采样点因目标身份存疑而留空', uncertain)

    def test_selection_status_shows_pending_edits(self):
        path = str(Path('v.mp4'))
        app = SimpleNamespace(selected_path=lambda: path,
                              configs={path: TrackingConfig(seed=(20, 30))},
                              result_configs={path: TrackingConfig(seed=(10, 10))},
                              target_status=Mock())
        BallLab.update_target_status(app)
        self.assertIn('已指定起始帧点 (20, 30)', app.target_status.set.call_args.args[0])
        self.assertIn('当前结果仍为旧设置', app.target_status.set.call_args.args[0])
        app.configs[path] = TrackingConfig()
        BallLab.update_target_status(app)
        self.assertIn('未手选起始帧点', app.target_status.set.call_args.args[0])

    def test_export_records_actual_strategy_not_current_controls(self):
        from balllab.analysis import WindowChoice
        from balllab.tracking import TrackResult
        path = 'video.mp4'
        t = np.arange(3, dtype=float)
        result = TrackResult(t, t + 100, t + 200, np.ones(3), 30, 640, 480, path,
                             tracking_strategy='auto_hue', color_gate_enabled=True, auto_acquired=True,
                             ambiguous_samples=1)
        cfg = TrackingConfig(mode='auto', sample_step=2)
        flags = {'components': False, 'normalize': False, 'smooth': False,
                 'color': False, 'center': False, 'equal': True}
        app = SimpleNamespace(results={path: result}, windows={path: (0., 2.)},
                              result_configs={path: cfg}, choices={path: WindowChoice(0,2,None,None,None,None,'test')})
        app.draw_result = lambda fig, p, settings: BallLab.draw_result(app, fig, p, settings)
        with tempfile.TemporaryDirectory() as folder:
            output = BallLab.export_one(app, path, folder, 1, (flags, 1., 'px'))
            data = json.loads((output/'parameters.json').read_text(encoding='utf-8'))
        self.assertEqual(data['tracking_strategy'], 'auto_hue')
        self.assertTrue(data['color_gate_enabled'])
        self.assertTrue(data['auto_acquired'])
        self.assertEqual(data['ambiguous_samples'], 1)
        self.assertEqual(data['tracking']['sample_step'], 2)

    def test_unseeded_auto_does_not_require_confirmation(self):
        path = str(Path('v.mp4'))
        app = SimpleNamespace(running=False, ai_busy=False, paths=[path], configs={path: TrackingConfig()}, seed_sources={},
                              step=Mock(get=lambda: '1'), size=Mock(get=lambda: '960'),
                              mode=Mock(get=lambda: '自动运动'), stop=Mock(), progress={}, status=Mock(), tree=Mock(), worker=Mock())
        with patch('balllab.app.threading.Thread') as thread, patch('balllab.app.messagebox.askyesno') as confirm:
            BallLab.start(app)
            confirm.assert_not_called()
            thread.return_value.start.assert_called_once()
            self.assertTrue(app.running)


if __name__ == '__main__':
    unittest.main()

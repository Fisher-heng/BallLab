"""Integration regression tests for trim, rotation, phase and export provenance."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from matplotlib.figure import Figure

from balllab.analysis import WindowChoice
from balllab.app import BallLab
from balllab.tracking import TrackResult, TrackingConfig


def value(initial):
    obj = Mock()
    obj.get.return_value = initial
    return obj


class FeatureIntegrationTests(unittest.TestCase):
    def test_apply_trim_clears_prior_seed_only_when_changed(self):
        path = 'clip.mp4'
        original = TrackingConfig(roi=(0, 0, 50, 50), seed=(12, 20), start_seconds=0)
        app = SimpleNamespace(running=False, ai_busy=False, selected_path=lambda: path,
                              configs={path: original}, trim_text=value('3.2'), seed_sources={path: 'AI'},
                              set_ai_state=Mock(), update_target_status=Mock(),
                              update_ai_status=Mock(), status=Mock())
        with patch('balllab.app.read_frame_at_seconds', return_value=(None, 3.2)) as read:
            BallLab.apply_trim(app)
        read.assert_called_once_with(path, 3.2)
        self.assertEqual(app.configs[path].start_seconds, 3.2)
        self.assertIsNone(app.configs[path].seed)
        self.assertEqual(app.configs[path].roi, original.roi)
        self.assertEqual(app.seed_sources[path], '自动')
        app.configs[path].seed = (10, 10)
        with patch('balllab.app.read_frame_at_seconds', return_value=(None, 3.2)):
            BallLab.apply_trim(app)
        self.assertEqual(app.configs[path].seed, (10, 10))

    def test_invalid_trim_does_not_change_existing_configuration(self):
        path = 'clip.mp4'
        cfg = TrackingConfig(seed=(10, 20), start_seconds=1)
        app = SimpleNamespace(running=False, ai_busy=False, selected_path=lambda: path,
                              configs={path: cfg}, trim_text=value('-2'))
        with patch('balllab.app.messagebox.showerror') as error, patch('balllab.app.read_frame_at_seconds') as read:
            BallLab.apply_trim(app)
        error.assert_called_once()
        read.assert_not_called()
        self.assertIs(app.configs[path], cfg)

    def test_rotation_affects_display_not_raw_export(self):
        path = 'clip.mp4'
        t = np.array([0., 1., 2.])
        r = TrackResult(t, np.array([1., 2., 3.]), np.array([4., 5., 6.]), np.ones(3), 1., 100, 100, path)
        cfg = TrackingConfig(start_seconds=0)
        app = SimpleNamespace(results={path:r}, windows={path:(0., 2.)}, rotations={path:90.},
                              result_configs={path:cfg}, result_seed_sources={path:'手动选点'},
                              choices={path:WindowChoice(0,2,None,None,None,None,'test')})
        app.draw_result = lambda fig, p, settings: BallLab.draw_result(app, fig, p, settings)
        flags = {'components':False, 'normalize':False, 'smooth':False, 'color':False, 'center':False, 'equal':True}
        with tempfile.TemporaryDirectory() as tmp:
            out = BallLab.export_one(app,path,tmp,1,(flags,1.,'px'))
            with (out/'raw_coordinates.csv').open(encoding='utf-8-sig',newline='') as f:
                raw=list(csv.DictReader(f))
            with (out/'selected_window.csv').open(encoding='utf-8-sig',newline='') as f:
                rotated=list(csv.DictReader(f))
            meta=json.loads((out/'parameters.json').read_text(encoding='utf-8'))
        np.testing.assert_allclose([float(v['x_pixel_right']) for v in raw], [1,2,3])
        np.testing.assert_allclose([float(v['y_pixel_down']) for v in raw], [4,5,6])
        np.testing.assert_allclose([float(v['x_px']) for v in rotated], [-4,-5,-6], atol=1e-10)
        np.testing.assert_allclose([float(v['y_px_up']) for v in rotated], [-1,-2,-3], atol=1e-10)
        self.assertEqual(meta['axes_rotation_degrees'],90)
        self.assertEqual(meta['seed_source'],'手动选点')

    def test_phase_selection_uses_rotated_y_up_and_existing_window_changes(self):
        path='clip.mp4'; t=np.arange(0,20.001,1/60)
        x=40*np.cos(2*np.pi*t+.2); y_up=30*np.cos(4*np.pi*t+.2+np.pi/4)
        r=SimpleNamespace(time=t,x=x,y=-y_up)
        app=SimpleNamespace(current=path, results={path:r}, rotations={path:0},
                            windows={path:(0.,20.)}, phase_target_text=value('.75'),
                            phase_duration_text=value('2'), phase_info=Mock(), slider=Mock())
        BallLab.select_phase_window(app)
        a,b=app.slider.set_val.call_args.args[0]
        self.assertGreater(b,a)
        self.assertLessEqual(abs((b-a)-2),1/60)
        self.assertIn('目标 0.75π',app.phase_info.set.call_args.args[0])
        app.phase_target_text.get.return_value='bad'
        app.slider.reset_mock()
        with patch('balllab.app.messagebox.showwarning') as warn:
            BallLab.select_phase_window(app)
        warn.assert_called_once()
        app.slider.set_val.assert_not_called()

    def test_ai_upload_reads_trimmed_frame_after_explicit_consent(self):
        path='v.mp4'; frame=np.zeros((4,4,3),np.uint8); point=object()
        events=Mock(); states=[]
        app=SimpleNamespace(running=False, ai_busy=False, selected_path=lambda:path,
            configs={path:TrackingConfig(start_seconds=3.25)}, vision_settings=SimpleNamespace(model='mock'),
            set_ai_state=lambda p,s:states.append((p,s)), status=Mock(), events=events)
        class ImmediateThread:
            def __init__(self, target, daemon): self.target=target
            def start(self): self.target()
        with patch('balllab.app.endpoint',return_value='https://example.test/v1/chat/completions'), \
             patch('balllab.app.messagebox.askyesno',return_value=True) as consent, \
             patch('balllab.app.read_frame_at_seconds',return_value=(frame,3.25)) as read, \
             patch('balllab.app.locate_ball',return_value=point) as locate, \
             patch('balllab.app.threading.Thread',ImmediateThread):
            BallLab.ai_locate(app)
        self.assertIn('3.25 秒',consent.call_args.args[1])
        read.assert_called_once_with(path,3.25)
        locate.assert_called_once_with(frame,app.vision_settings)
        events.put.assert_called_once_with(('ai_result',path,point))
        self.assertTrue(app.ai_busy)
        self.assertEqual(states[-1][1],'上传分析起始帧中')

    def test_slider_clears_outdated_phase_when_window_changes(self):
        path='v'; t=np.arange(5.)
        app=SimpleNamespace(current=path, results={path:SimpleNamespace(time=t)},
            windows={path:(0.,4.)}, slider=Mock(), phase_info=Mock(),
            start_text=Mock(), end_text=Mock(), redraw_id=None, after=Mock(return_value='new'), redraw=Mock())
        BallLab.slider_changed(app,(1.1,3.1))
        self.assertEqual(app.windows[path],(1.,3.))
        self.assertIn('需重新计算', app.phase_info.set.call_args.args[0])

if __name__ == '__main__':
    unittest.main()

"""Per-video AI status regression tests, no network or credentials."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from balllab.app import BallLab


class AIStatusTests(unittest.TestCase):
    def test_each_video_status_and_source_are_independent(self):
        app = SimpleNamespace(configs={'a': object(), 'b': object()},
                              ai_states={}, seed_sources={'a': '手动选点'},
                              ai_status=Mock(), selected_path=lambda: 'a')
        app.update_ai_status = lambda: BallLab.update_ai_status(app)
        BallLab.set_ai_state(app, 'b', '上传首帧中')
        app.ai_status.set.assert_not_called()
        BallLab.set_ai_state(app, 'a', '请求失败（原选点保留）')
        self.assertEqual(app.ai_states['b'], '上传首帧中')
        text = app.ai_status.set.call_args.args[0]
        self.assertIn('请求失败', text)
        self.assertIn('手动选点', text)
        self.assertIn('本地', text)

    def test_removed_video_does_not_reappear(self):
        app = SimpleNamespace(configs={}, ai_states={}, selected_path=lambda: None)
        BallLab.set_ai_state(app, 'removed', '请求失败')
        self.assertEqual(app.ai_states, {})


if __name__ == '__main__':
    unittest.main()

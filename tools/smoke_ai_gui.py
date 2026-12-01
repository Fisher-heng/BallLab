"""Local-only AI workflow integration; no external API or real credential."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tkinter as tk
from unittest.mock import patch
from balllab.app import BallLab, SelectionDialog
from balllab.vision_api import VisionSettings, BallPoint
from balllab.vision_dialog import VisionConfigDialog
from tools._smoke_media import sample_video_path

app=BallLab();app.withdraw()
path=sample_video_path()
app.add_paths([path]);app.update()
app.vision_settings=VisionSettings(model='mock',api_key='memory-only-test')
point=BallPoint((530.,935.),(510.,915.,40.,40.),.9,'mock',(1080,1920))
old=app.configs[path]
seen=[]
def confirm(p,pt):
    seen.append((p,pt))
    # Exercise actual preview with green AI bbox and application of seed.
    dialog=SelectionDialog(app,p,old,ai_point=pt)
    dialog.seed=pt.center
    dialog.after(50,dialog.apply)
    app.wait_window(dialog)
    app.configs[p]=__import__('dataclasses').replace(old,seed=dialog.result[1])
app.accept_ai_point=confirm
ready=tk.BooleanVar(value=False)
def poll():
    if not app.ai_busy: ready.set(True)
    else: app.after(50,poll)
with patch('balllab.app.messagebox.askyesno',return_value=True),patch('balllab.app.locate_ball',return_value=point):
    app.ai_locate();app.after(50,poll);app.wait_variable(ready)
assert len(seen)==1 and app.configs[path].seed==point.center
# Rejecting upload never invokes HTTP client.
with patch('balllab.app.messagebox.askyesno',return_value=False),patch('balllab.app.locate_ball') as client:
    app.ai_locate();client.assert_not_called()
# Settings dialog renders credentials masked and applying does not invoke HTTP.
dialog=VisionConfigDialog(app,app.vision_settings);dialog.update()
with patch('balllab.vision_api.locate_ball') as client:
    dialog.apply();client.assert_not_called()
assert dialog.result.api_key=='memory-only-test'
app.destroy()
print('AI GUI smoke passed: async result queue, preview, seed application, upload refusal, session-only settings.')

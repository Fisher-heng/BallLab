"""Exercise real Tk widgets, slider, ROI events and exports without dialogs."""
from pathlib import Path
import json
import sys
import tkinter as tk
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from matplotlib.backend_bases import MouseEvent
from balllab.app import BallLab, SelectionDialog, TrackPreview
from balllab.tracking import TrackResult, TrackingConfig
from balllab.analysis import choose_window
from tools._smoke_media import sample_video_path

app = BallLab()
app.update()
path = sample_video_path()
app.add_paths([path])
t = np.arange(0,12,1/120)
x = 500 + 160*np.sin(2*np.pi*1.2*t)
y = 950 + 120*np.sin(2*np.pi*1.8*t+.4)
r = TrackResult(t,x,y,np.ones_like(t),120,1080,1920,path)
app.results[path] = r
app.result_configs[path] = TrackingConfig()
app.choices[path] = choose_window(t,x,y)
c = app.choices[path]
app.windows[path] = (c.start,c.end)
app.current = path
app.tree.selection_set('0')
app.install_slider()
app.redraw()
app.update()
# Coincident handles must result in a valid two-frame window.
app.slider.set_val((1.001,1.001))
a,b = app.windows[path]
assert b > a and np.count_nonzero((t>=a)&(t<=b)) >= 2
app.auto_window()
for key in app.flags:
    app.flags[key].set(True)
app.redraw()
app.update()
folder = app.export_one(path,'validation/gui_exports',1,app.plot_settings())
meta = json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
assert meta['tracking']['sample_step'] == 1
# Editing next-run settings must not falsify export provenance.
app.configs[path] = TrackingConfig(sample_step=9)
app.export_one(path,'validation/gui_exports',1,app.plot_settings())
meta = json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
assert meta['tracking']['sample_step'] == 1
# Exercise the same press/release events as a user selecting a seed.
dialog = SelectionDialog(app,path,TrackingConfig(roi=(100,100,800,1600)))
dialog.update()
px,py = dialog.ax.transData.transform((500,950))
for name in ('button_press_event','button_release_event'):
    event = MouseEvent(name,dialog.canvas,px,py,button=1)
    dialog.canvas.callbacks.process(name,event)
dialog.update()
assert dialog.roi == (100,100,800,1600)
assert dialog.seed is not None
assert dialog.selector.get_visible()
np.testing.assert_allclose(dialog.selector.extents,[100,900,100,1700])
dialog.destroy()
app.update()
preview = TrackPreview(app,r)
preview.update()
ready = tk.BooleanVar(value=False)
preview.after(300, lambda: ready.set(True))
preview.wait_variable(ready)
assert preview.photo is not None
preview.close()
app.update()
# Save a screenshot of this application's window only, no surrounding desktop.
try:
    from PIL import ImageGrab
    x0,y0 = app.winfo_rootx(),app.winfo_rooty()
    ImageGrab.grab(bbox=(x0,y0,x0+app.winfo_width(),y0+app.winfo_height())).save('validation/gui_smoke.png')
except Exception as exc:
    print('Screenshot unavailable:',exc)
app.destroy()
print('GUI smoke passed: real Tk startup, all toggles, sample-aligned slider, ROI click/rectangle sync, PNG/CSV/JSON export, config provenance.')

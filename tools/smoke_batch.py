"""Exercise actual background worker and Tk event queue on two videos + one failure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tkinter as tk
from unittest.mock import patch
import cv2
import numpy as np
from balllab.app import BallLab

folder = Path('validation/synthetic')
folder.mkdir(parents=True,exist_ok=True)
paths = []
for number in [1,2]:
    path = folder/f'batch_{number}.avi'
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30.,(240,180))
    assert writer.isOpened()
    for index in range(300):
        t = index/30
        image = np.full((180,240,3),220,np.uint8)
        x = round(120+70*np.sin(2*np.pi*t))
        y = round(90+45*np.sin(3*np.pi*t+.3*number))
        cv2.circle(image,(x,y),8,(15,15,15),-1)
        writer.write(image)
    writer.release()
    paths.append(path)
invalid = folder/'invalid.mp4'
invalid.write_bytes(b'not a valid movie')
paths.append(invalid)
app = BallLab()
app.withdraw()
app.add_paths(paths)
finished = tk.BooleanVar(value=False)
timeout = [False]
warnings = []

def check():
    if not app.running:
        finished.set(True)
    else:
        app.after(100,check)

def expired():
    timeout[0] = True
    app.stop.set()
    finished.set(True)

with patch('balllab.app.messagebox.showwarning',side_effect=lambda *a,**k:warnings.append(a)):
    app.start()
    timer = app.after(45000,expired)
    app.after(100,check)
    app.wait_variable(finished)
    app.after_cancel(timer)
assert not timeout[0], 'Batch worker timed out'
assert len(app.results)==2, f'Expected two results, got {len(app.results)}'
assert len(warnings)==1
assert app.tree.set('2','state')=='失败'
for i,path in enumerate(app.paths[:2]):
    assert np.mean(np.isfinite(app.results[path].x))>.95
    app.export_one(path,'validation/batch_exports',i+1,app.plot_settings())
app.destroy()
print('Batch GUI smoke passed: two real synthetic video files processed through worker/queue; one corrupt video isolated; both successful results exported.')

"""Recompute final auto-window recommendations from stored raw sample tracks."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from balllab.analysis import choose_window, transform

root = Path('validation')
report = json.loads((root/'report.json').read_text(encoding='utf-8'))
for item in report:
    z = np.load(root/(Path(item['name']).stem+'_track.npz'))
    c = choose_window(z['time'],z['x'],z['y'])
    item['choice'] = asdict(c)
    item['tracking_timing_note'] = 'Measured with sequential background / longest-edge scaling before equivalent channel-max and skipped-frame conversion optimizations; not a final-version speed benchmark.'
    t,x,y = transform(z['time'],z['x'],z['y'],c.start,c.end,normalize=True)
    fig = Figure(figsize=(12,6),dpi=130)
    ax = fig.add_subplot(121)
    ax.plot(x,y,lw=.8)
    ax.set_aspect('equal',adjustable='datalim')
    ax.grid(alpha=.3)
    ax.set_xlabel('normalized x');ax.set_ylabel('normalized y (up)')
    ax.set_title(f"{item['name']}\n{c.start:.3f} - {c.end:.3f} s; valid {item['valid_fraction']:.1%}")
    bx = fig.add_subplot(222)
    by = fig.add_subplot(224,sharex=bx)
    bx.plot(t,x,lw=.7);bx.set_ylabel('x (normalized)');bx.grid(alpha=.3)
    by.plot(t,y,lw=.7,color='#dc6b30');by.set_ylabel('y (normalized)');by.set_xlabel('time / s');by.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(root/(Path(item['name']).stem+'_final.png'))
(root/'report_final.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Final sample report refreshed:',len(report),'videos')

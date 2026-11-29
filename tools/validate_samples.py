"""Reproducible offline sample validation; run from project root.

python tools/validate_samples.py --preview
python tools/validate_samples.py --step 1
"""
from pathlib import Path
import argparse
import json
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from balllab.tracking import TrackingConfig, read_first_frame, process_video
from balllab.analysis import choose_window, transform
from dataclasses import asdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--config', help='JSON mapping video name to {roi, seed, mode}')
    parser.add_argument('--only', default='', help='filename substring')
    parser.add_argument('--output', default='validation', help='separate output directory for comparative runs')
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(exist_ok=True)
    videos = [p for p in sorted(Path('sample_videos').glob('*.mp4')) if args.only in p.name]
    configs = json.loads(Path(args.config).read_text(encoding='utf-8')) if args.config else {}
    report = []
    for path in videos:
        print(path.name, flush=True)
        frame = read_first_frame(path)
        cap = cv2.VideoCapture(str(path))
        info = dict(name=path.name, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps=cap.get(cv2.CAP_PROP_FPS), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        preview = cv2.resize(frame, (round(frame.shape[1]*min(1,1100/frame.shape[0])),round(frame.shape[0]*min(1,1100/frame.shape[0]))))
        cv2.imencode('.jpg', preview)[1].tofile(str(root/(path.stem+'_first.jpg')))
        if args.preview:
            report.append(info)
            continue
        cfg = TrackingConfig(sample_step=args.step, **configs.get(path.name, {}))
        begin = time.perf_counter()
        last_progress = [-1]
        def progress(fraction, message):
            bucket = int(fraction*10)
            if bucket > last_progress[0]:
                print(f'  {fraction:.0%}: {message}', flush=True)
                last_progress[0] = bucket
        result = process_video(path, cfg, progress=progress)
        elapsed = time.perf_counter()-begin
        choice = choose_window(result.time, result.x, result.y)
        valid = np.isfinite(result.x)&np.isfinite(result.y)
        info.update(seconds=elapsed, valid_fraction=float(valid.mean()), config=asdict(cfg), choice=asdict(choice))
        np.savez_compressed(root/(path.stem+'_track.npz'), time=result.time,x=result.x,y=result.y,confidence=result.confidence)
        tt,x,y = transform(result.time,result.x,result.y,choice.start,choice.end)
        fig = Figure(figsize=(12,6),dpi=130)
        ax = fig.add_subplot(121)
        ax.imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        ax.plot(result.x,result.y,linewidth=.7,color='red')
        ax.set_title('Tracked points on first frame')
        bx = fig.add_subplot(122)
        bx.plot(x,y,linewidth=.8)
        bx.set_aspect('equal',adjustable='datalim')
        bx.set_xlabel('x / px'); bx.set_ylabel('y / px (up)'); bx.grid(alpha=.3)
        bx.set_title(f'{choice.start:.2f} - {choice.end:.2f}s; valid {valid.mean():.1%}')
        fig.tight_layout()
        fig.savefig(root/(path.stem+'_validation.png'))
        report.append(info)
        print(json.dumps(info,ensure_ascii=False),flush=True)
        (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/('previews.json' if args.preview else 'report.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()

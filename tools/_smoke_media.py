"""Locate a real sample video, or generate a small deterministic one for smoke tests.

The user's 1.9 GB experiment videos intentionally stay outside this project. GUI
smoke tests still need a decodable video, so a synthetic MJPG AVI is generated
in validation/ (git-ignored) when sample_videos/ is unavailable.
"""
from pathlib import Path
import cv2
import numpy as np


def sample_video_path() -> str:
    root = Path(__file__).resolve().parents[1]
    candidates = sorted((root / 'sample_videos').glob('*.mp4'))
    if candidates:
        return str(candidates[0].resolve())
    target = root / 'validation' / 'synthetic_smoke.avi'
    if not target.is_file() or target.stat().st_size == 0:
        target.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'MJPG'), 120.0, (1080, 1920))
        if not writer.isOpened():
            raise RuntimeError('OpenCV MJPG encoder unavailable for synthetic smoke video')
        try:
            for index in range(48):
                frame = np.full((1920, 1080, 3), 185, np.uint8)
                x = int(540 + 300 * np.sin(2 * np.pi * index / 32))
                y = int(940 + 240 * np.sin(2 * np.pi * index / 48 + .3))
                cv2.circle(frame, (x, y), 20, (25, 25, 215), -1, lineType=cv2.LINE_AA)
                cv2.circle(frame, (x, y), 8, (245, 245, 245), -1, lineType=cv2.LINE_AA)
                writer.write(frame)
        finally:
            writer.release()
    return str(target.resolve())

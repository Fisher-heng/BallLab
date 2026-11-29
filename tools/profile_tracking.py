"""Bounded profile of initialization + first 200 tracked source frames."""
import cProfile
from pathlib import Path
import pstats
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from balllab.tracking import process_video, TrackingConfig
stop = [False]
def progress(fraction, message):
    if fraction > .195:
        stop[0] = True
profile = cProfile.Profile()
profile.enable()
try:
    process_video(sys.argv[1] if len(sys.argv)>1 else 'sample_videos/VID20261124144709.mp4', TrackingConfig(sample_step=2), progress=progress, cancel=lambda:stop[0])
except InterruptedError:
    pass
finally:
    profile.disable()
profile.dump_stats('validation/profile.pstats')
pstats.Stats(profile).strip_dirs().sort_stats('cumtime').print_stats(25)

"""Bounded independent-process smoke test of source and frozen entrypoints."""
from pathlib import Path
import subprocess
import sys
import time
import os
import uuid
root = Path(__file__).resolve().parents[1]
for name, executable, arguments in [
    ('source',sys.executable,['main.py']),
    ('frozen',str(root/'dist'/'BallLab'/'BallLab.exe'),[]),
]:
    output = root/'validation'/f'{name}_smoke_{uuid.uuid4().hex}.txt'
    output.parent.mkdir(parents=True,exist_ok=True)
    work = root if name=='source' else root/'validation'/'frozen_clean'
    work.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ)
    env.pop('PYTHONPATH',None)
    env.pop('PYTHONHOME',None)
    env['PYTHONNOUSERSITE'] = '1'
    print(f'{name}: launching in {work}',flush=True)
    begin = time.perf_counter()
    subprocess.run([executable,*arguments,'--smoke-test',str(output)],cwd=work,env=env,timeout=180,check=True)
    if not output.is_file() or not output.read_text(encoding='utf-8').startswith('OK:'):
        raise RuntimeError(f'{name}: self-test marker absent')
    (root/'validation'/f'{name}_smoke.txt').write_text(output.read_text(encoding='utf-8'),encoding='utf-8')
    print(f'{name}: PASS in {time.perf_counter()-begin:.2f}s; {output.read_text(encoding="utf-8")}',flush=True)
    truth_output = root/'validation'/f'{name}_truth_smoke_{uuid.uuid4().hex}.txt'
    subprocess.run([executable,*arguments,'--truth-smoke-test',str(truth_output)],cwd=work,env=env,timeout=180,check=True)
    if not truth_output.is_file() or not truth_output.read_text(encoding='utf-8').startswith('OK:'):
        raise RuntimeError(f'{name}: truth self-test marker absent')
    print(f'{name}: truth GUI PASS',flush=True)

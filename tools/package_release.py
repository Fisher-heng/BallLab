"""Assemble portable distribution and source zip; never includes user videos."""
from pathlib import Path
import importlib.metadata
import json
import shutil
import sys
import zipfile

# Fail closed on common user-data and credential files accidentally left in a
# reused build tree. This cannot detect secrets embedded in source or binaries;
# review those separately before release.
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv', '.webm', '.m4v', '.mpeg', '.mpg', '.mts', '.m2ts'}
SECRET_EXTENSIONS = {'.pem', '.key', '.p12', '.pfx', '.jks', '.keystore'}
SECRET_NAMES = {'.env', 'credentials', 'credentials.json', 'credentials.yaml', 'credentials.yml', 'secrets.json', 'secrets.yaml', 'secrets.yml', 'id_rsa', 'id_ed25519'}

def check_release_file(path):
    name = path.name.lower()
    if path.is_symlink() or path.suffix.lower() in VIDEO_EXTENSIONS | SECRET_EXTENSIONS or name in SECRET_NAMES or name.startswith('.env.'):
        raise RuntimeError(f'Refusing potentially private release file: {path}')

ROOT = Path(__file__).resolve().parents[1]
dist = ROOT/'dist'/'BallLab'
if not (dist/'BallLab.exe').is_file():
    raise SystemExit('Build BallLab.exe before packaging.')
out = ROOT/'deliverables'
out.mkdir(exist_ok=True)
for name in ['README.md','使用说明.md','验证说明.md','PROJECT_STATE.md','HANDOFF_PROMPT_CHATGPT.md','数据与资料路径.md','人工标注与评估.bat','功能结构图.png']:
    shutil.copy2(ROOT/name,dist/name)
notices = dist/'ThirdPartyLicenses'
notices.mkdir(exist_ok=True)
for name in ['numpy','opencv-python','matplotlib','pillow','contourpy','cycler','fonttools','kiwisolver','packaging','pyparsing','python-dateutil','tzdata','pyinstaller']:
    distribution = importlib.metadata.distribution(name)
    for item in distribution.files or []:
        rel = Path(str(item))
        if not any(word in rel.name.lower() for word in ('license','copying','notice')):
            continue
        source = Path(distribution.locate_file(item))
        if source.is_file() and source.suffix.lower() in {'.txt','.md','.rst','','.html'}:
            target = notices/name/('__'.join(part for part in rel.parts if part not in ('.','..')))
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
for source in [Path(sys.base_prefix)/'LICENSE.txt', Path(sys.base_prefix)/'LICENSE']:
    if source.is_file():
        shutil.copy2(source,notices/'Python-LICENSE.txt')

# Validate before opening the output ZIP, so a rejection cannot replace it with
# a partial archive. Check directories too, to reject traversable symlinks.
dist_entries = sorted(dist.rglob('*'))
for p in dist_entries:
    check_release_file(p)

sources = ['main.py','README.md','PROJECT_STATE.md','HANDOFF_PROMPT_CHATGPT.md','数据与资料路径.md','requirements.txt','requirements-lock.txt','使用说明.md','验证说明.md','启动程序.bat','人工标注与评估.bat','安装依赖.bat','打包分发.bat','.gitignore']
for directory in ['balllab','tests','tools']:
    sources.extend(str(p.relative_to(ROOT)) for p in (ROOT/directory).rglob('*.py') if '__pycache__' not in p.parts)
sources.append('功能结构图.png')
for rel in sources:
    check_release_file(ROOT/rel)

with zipfile.ZipFile(out/'BallLab-Windows.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for p in dist_entries:
        if p.is_file():
            archive.write(p,Path('BallLab')/p.relative_to(dist))

with zipfile.ZipFile(out/'BallLab-Source.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for rel in sorted(set(sources)):
        archive.write(ROOT/rel,Path('BallLab-Source')/rel)

for path in sorted(out.glob('*.zip')):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f'ZIP CRC failure: {bad}')
    print(f'{path.name}: {path.stat().st_size/1024/1024:.1f} MiB; CRC verified',flush=True)

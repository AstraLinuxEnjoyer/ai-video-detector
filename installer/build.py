"""Build a single offline Windows installer from the verified demo environment.

Run with .demo-venv/Scripts/python.exe. Downloads are explicit build inputs;
no datasets, uploads, reports, git metadata or virtualenv launcher are copied.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'installer'
PYTHON_SHA256 = '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
RUNTIME_ROOTS = ('fastapi', 'uvicorn', 'python-multipart', 'numpy', 'pillow',
                 'opencv-python-headless', 'av', 'tqdm', 'filelock', 'torch', 'torchvision')
VC_DLLS = ('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
           'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll',
           'vcruntime140.dll', 'vcruntime140_1.dll', 'vcruntime140_threads.dll', 'concrt140.dll')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def runtime_distributions():
    found, pending = {}, list(RUNTIME_ROOTS)
    while pending:
        name = canonicalize_name(pending.pop())
        if name in found:
            continue
        distribution = metadata.distribution(name)
        found[name] = distribution
        for value in distribution.requires or []:
            requirement = Requirement(value)
            if requirement.marker and not requirement.marker.evaluate({'extra': ''}):
                continue
            installed = metadata.version(requirement.name)
            if installed not in requirement.specifier:
                raise RuntimeError(f'Invalid dependency: {name} requires {value}; installed {installed}')
            pending.append(requirement.name)
    return found


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_packages(destination):
    site = (Path(sys.prefix) / 'Lib/site-packages').resolve()
    distributions = runtime_distributions()
    copied = set()
    for name, distribution in sorted(distributions.items()):
        print(f'  {name}=={distribution.version}', flush=True)
        for record in distribution.files or []:
            source = Path(distribution.locate_file(record)).resolve()
            if not source.is_relative_to(site) or not source.is_file():
                continue  # Console entry points in Scripts are not part of the private runtime.
            relative = source.relative_to(site)
            if '__pycache__' in relative.parts or source.suffix in {'.pyc', '.pyo'}:
                continue
            if relative not in copied:
                copy(source, destination / relative)
                copied.add(relative)
    return {name: distribution.version for name, distribution in sorted(distributions.items())}


def make_icon(path):
    from PIL import Image, ImageDraw
    image = Image.new('RGBA', (256, 256), '#101916')
    draw = ImageDraw.Draw(image)
    mint, light = '#a8f0cb', '#edf9f2'
    draw.rounded_rectangle((12, 12, 244, 244), radius=52, fill='#101916')
    for x, y, sx, sy in ((48, 48, 1, 1), (208, 48, -1, 1),
                         (48, 208, 1, -1), (208, 208, -1, -1)):
        draw.line([(x, y + sy * 28), (x, y), (x + sx * 28, y)], fill=mint, width=10)
    draw.rounded_rectangle((79, 83, 177, 103), radius=4, fill=light)
    draw.rounded_rectangle((118, 99, 138, 176), radius=4, fill=light)
    draw.ellipse((167, 163, 181, 177), fill=mint)
    image.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def prepare(payload, archive):
    if payload.exists():
        raise FileExistsError(f'Payload already exists; use a fresh directory: {payload}')
    if sha256(archive) != PYTHON_SHA256:
        raise ValueError('Unexpected embedded Python checksum')
    payload.mkdir(parents=True)
    runtime = payload / 'runtime'
    runtime.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(runtime)
    (runtime / 'python312._pth').write_text(
        'python312.zip\n.\nLib\\site-packages\n..\nimport site\n', encoding='utf-8')
    packages = copy_packages(runtime / 'Lib/site-packages')
    system = Path(os.environ['WINDIR']) / 'System32'
    for name in VC_DLLS:
        source = system / name
        if not source.is_file():
            if name == 'vcruntime140_threads.dll':
                continue  # Only recent VC14 runtimes have this additional component.
            raise FileNotFoundError(source)
        copy(source, runtime / name)
    # Project code only, never contents of training datasets/cache.
    for name in ('demo', 'training'):
        for path in (ROOT / name).rglob('*.py'):
            if '__pycache__' not in path.parts and 'datasets' not in path.parts:
                copy(path, payload / path.relative_to(ROOT))
    for path in (ROOT / 'demo/web').rglob('*'):
        if path.is_file() and path.suffix in {'.html', '.css', '.js', '.svg', '.woff2', '.png', '.webp'}:
            copy(path, payload / path.relative_to(ROOT))
    for name in ('manifest.json', 'spatial.pt', 'temporal.pt', 'spectral.json',
                 'face_detection_yunet_2026may.onnx', 'YUNET_LICENSE.txt', 'README.md'):
        source = ROOT / 'demo_weights' / name
        if not source.is_file() or (name.endswith('.pt') and source.stat().st_size < 1024):
            raise FileNotFoundError(f'Missing full model asset: {source}')
        copy(source, payload / 'demo_weights' / name)
    for name in ('ffmpeg.exe', 'ffprobe.exe', 'FFMPEG_BUILD_LICENSE.txt',
                 'FFMPEG_LICENSE', 'FFMPEG_SOURCE.txt', 'README.md'):
        copy(ROOT / 'tools' / name, payload / 'tools' / name)
    for name in ('start-demo.ps1', 'demo-requirements.txt'):
        copy(ROOT / name, payload / name)
    for name in ('INSTALL-NOTES.txt', 'THIRD-PARTY.txt'):
        copy(SOURCE / name, payload / name)
    copy(SOURCE / 'desktop.py', payload / 'trace_desktop.py')
    (payload / 'runtime-packages.txt').write_text(
        '\n'.join(f'{name}=={version}' for name, version in packages.items()) + '\n', encoding='utf-8')
    make_icon(payload / 'TRACE.ico')
    compiler = Path(os.environ['WINDIR']) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(compiler), '/nologo', '/target:winexe', '/platform:x64', '/optimize+',
                    '/reference:System.Windows.Forms.dll', '/reference:System.Drawing.dll',
                    '/reference:System.Web.Extensions.dll', '/win32icon:' + str(payload / 'TRACE.ico'),
                    '/out:' + str(payload / 'TRACE.exe'), str(SOURCE / 'Launcher.cs')], check=True)
    files = {p.relative_to(payload).as_posix(): {'size': p.stat().st_size, 'sha256': sha256(p)}
             for p in sorted(payload.rglob('*')) if p.is_file()}
    manifest = dict(version='1.0.2026.1120', source_commit=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_has_packaging_changes=True, python='3.12.10-embed-amd64',
        python_archive_sha256=PYTHON_SHA256, packages=packages, files=files,
        payload_bytes=sum(f['size'] for f in files.values()),
        build_time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (payload / 'build-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Payload ready: {payload} ({manifest["payload_bytes"] / 1024**2:.1f} MiB)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python-zip', type=Path, required=True)
    parser.add_argument('--compiler', type=Path, required=True)
    parser.add_argument('--payload', type=Path, default=ROOT / 'releases/installer-payload')
    parser.add_argument('--output', type=Path, default=ROOT / 'releases')
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    args.payload = args.payload.resolve()
    if not args.compile_only:
        prepare(args.payload, args.python_zip.resolve())
        # No service/HTTP listener/browser is started by these checks.
        subprocess.run([str(args.payload / 'TRACE.exe'), '--self-test'], check=True)
        subprocess.run([str(args.payload / 'runtime/python.exe'), '-B',
                        str(args.payload / 'trace_desktop.py'), '--check-models'],
                       check=True, cwd=args.payload)
    if not args.prepare_only:
        args.output.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(args.compiler.resolve()), '--quiet-progress',
                        '--define=Payload=' + str(args.payload),
                        '--define=Output=' + str(args.output.resolve()), str(SOURCE / 'TRACE.iss')], check=True)
        setup = args.output / 'TRACE-Setup.exe'
        (args.output / 'TRACE-Setup.sha256').write_text(sha256(setup) + '  ' + setup.name + '\n', encoding='ascii')
        print(f'Installer ready: {setup} ({setup.stat().st_size / 1024**2:.1f} MiB)', flush=True)


if __name__ == '__main__':
    main()

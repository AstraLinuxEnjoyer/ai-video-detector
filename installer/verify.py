"""Verify a relocated install without starting a service or browser."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

PROBE = r'''
import ctypes, json, os, sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
assert Path(sys.executable).parent == root/'runtime'
assert sys.flags.isolated
import torch, torchvision, fastapi, numpy, cv2, av
for module in (torch, torchvision, fastapi, numpy, cv2, av):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
from demo.runtime import runtime_directory, application_revision
assert runtime_directory() == Path(os.environ['TRACE_DATA_DIR']).resolve()
assert not runtime_directory().is_relative_to(root)
from demo.app import RUNTIME, health
assert RUNTIME == runtime_directory()
state=health()
assert state['status']=='ready' and state['all_models_ready'], state
assert Path(state['project_root'])==root
assert state['application_revision']==application_revision()
assert Path(state['diagnostics']['spectral']['paths']['ffmpeg']).is_relative_to(root)
torchvision.ops.nms(torch.tensor([[0.,0.,2.,2.]]),torch.tensor([.8]),.5)
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.GetModuleHandleW.argtypes=[ctypes.c_wchar_p]
kernel.GetModuleHandleW.restype=ctypes.c_void_p
kernel.GetModuleFileNameW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint]
loaded={}
for name in ('msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll'):
    handle=kernel.GetModuleHandleW(name)
    assert handle, name+' not loaded'
    path=ctypes.create_unicode_buffer(32768)
    assert kernel.GetModuleFileNameW(handle,path,len(path))
    assert Path(path.value).is_relative_to(root), path.value
    loaded[name]=path.value
assert not (root/'demo_runtime').exists()
assert not runtime_directory().exists(), 'check unexpectedly created user files'
print(json.dumps(dict(status='ready',isolated=True,root=str(root),
                     revision=application_revision(),data=str(RUNTIME),native_dlls=loaded)))
'''


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('installation',type=Path)
    parser.add_argument('--result',type=Path,required=True)
    args=parser.parse_args()
    root=args.installation.resolve()
    manifest=json.loads((root/'build-manifest.json').read_text(encoding='utf-8'))
    for relative,record in manifest['files'].items():
        path=root/relative
        assert path.is_file() and path.stat().st_size==record['size'], relative
        assert digest(path)==record['sha256'], relative
    # Deliberately invalid global Python locations; the private _pth must win.
    env=dict(os.environ, PYTHONPATH='Z:/no-global-packages',PYTHONHOME='Z:/no-global-python',
             PATH=str(root/'tools')+os.pathsep+str(Path(os.environ['WINDIR'])/'System32'),
             TRACE_DATA_DIR=str(root.parent/'trace-qa-user-data'),PYTHONIOENCODING='utf-8')
    result=subprocess.run([str(root/'runtime/python.exe'),'-B','-c',PROBE,str(root)],
                          cwd=root,env=env,text=True,encoding='utf-8',capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stdout+'\n'+result.stderr)
    report=json.loads(result.stdout)
    subprocess.run([str(root/'TRACE.exe'),'--self-test'],cwd=root,check=True)
    report['verified_files']=len(manifest['files'])
    report['payload_bytes']=manifest['payload_bytes']
    report['service_started']=False
    args.result.parent.mkdir(parents=True,exist_ok=True)
    args.result.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

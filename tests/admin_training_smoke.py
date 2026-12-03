"""Real, isolated training/activation smoke test; synthetic labels are test fixtures."""
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from demo.access import Store
from demo.administration import AdminManager
from demo.app import Service
from demo.inference import sha256
from demo.runtime import configure_tools


def main():
    configure_tools()
    root = Path(__file__).resolve().parents[1]
    qa = root/'demo_runtime'/f'admin_qa_{int(time.time())}'
    qa.mkdir()
    original = {name:sha256(root/'demo_weights'/name) for name in ('manifest.json','spectral.json','spatial.pt','temporal.pt')}
    archive = qa/'fixture.zip'
    with zipfile.ZipFile(archive,'w') as zipped:
        for index in range(4):
            target = qa/f'fixture_{index}.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=128x128:rate=8',
                '-vf',f'hue=h={index*55}','-t','3','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(target)],check=True)
            zipped.write(target,f'{"real" if index < 2 else "fake"}/{index}.mp4')
    service = Service()
    manager = AdminManager(root,qa/'runtime',service,Store(qa/'runtime/control'))
    manager.datasets = qa/'datasets';manager.datasets.mkdir()
    dataset = manager.import_dataset(archive,'Synthetic smoke fixtures — not an accuracy benchmark')
    outcomes = []
    for kind in ('spectral','spatial','temporal'):
        state = manager.start_training(dict(kind=kind,dataset_ids=[dataset['id']],case_ids=[],
            accept_pseudo_labels=False,epochs=2,batch_size=2,learning_rate=.0001,device='cpu'))
        last, started = '', time.monotonic()
        while time.monotonic()-started < 360:
            rows = {r['id']:r for r in manager.training_status()}
            current = rows[state['id']]
            if current['message'] != last:
                print(kind,current['status'],current['message'],flush=True);last=current['message']
            if current['status'] not in ('queued','running','cancelling'):
                break
            time.sleep(.5)
        if current['status'] != 'complete':
            print((manager.runs/state['id']/'process.log').read_text(encoding='utf-8',errors='replace'),flush=True)
            raise AssertionError(f'{kind}: {current}')
        split=json.loads((manager.runs/state['id']/'split.json').read_text())
        assert not set(split['train']) & set(split['validation'])
        outcomes.append(dict(id=state['id'],kind=kind,metrics=current['metrics']))
    # Activation is exercised against a separate deployment directory.
    deployment=qa/'deployment';shutil.copytree(root/'demo_weights',deployment/'demo_weights')
    manager.root=deployment
    for outcome in outcomes:
        version=manager.apply_training(outcome['id'])
        assert version['kind']==outcome['kind']
    for name,digest in original.items():
        assert sha256(root/'demo_weights'/name)==digest, name
    service.executor.shutdown()
    report=dict(status='passed',dataset_count=dataset['count'],outcomes=outcomes,
                production_weights_unchanged=True,qa=str(qa))
    (qa/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()

"""Isolated training worker: frozen encoders + trained heads, or spectral LBFGS."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

from training.spatial.common import atomic_json
from .runtime import configure_tools


class Cancelled(Exception):
    pass


def split_records(records):
    train, val = [], []
    for label in (0, 1):
        rows = sorted([r for r in records if r['label'] == label], key=lambda r: r['sha256'])
        random.Random(42+label).shuffle(rows)
        count = max(1, round(len(rows)*.2))
        val.extend(rows[:count])
        train.extend(rows[count:])
    return train, val


def run_training(run):
    configure_tools()
    payload = json.loads((run/'input.json').read_text(encoding='utf-8'))
    options, records = payload['options'], payload['records']
    state = json.loads((run/'status.json').read_text(encoding='utf-8'))

    def check():
        if (run/'cancel').exists():
            raise Cancelled()

    def update(**values):
        check()
        state.update(values)
        atomic_json(run/'status.json', state)

    try:
        import numpy as np
        import torch
        from .inference import sha256
        torch.set_num_threads(2)
        torch.manual_seed(42)
        update(status='running', message='Проверка целостности исходных видео')
        for row in records:
            check()
            if sha256(row['path']) != row['sha256']:
                raise ValueError('Source changed')
        train, val = split_records(records)
        # Hash grouping guarantees no identical video crosses train/validation.
        atomic_json(run/'split.json', dict(train=[r['sha256'] for r in train],
                                          validation=[r['sha256'] for r in val]))
        from training.spatial.metrics import metrics, select_threshold
        kind = options['kind']
        if kind == 'spectral':
            from training.spectral.features import extract, FACE_RECIPE
            from training.spectral.faces import NAME
            from training.spectral.model import fit, scores_for, VIEWS
            saved = json.loads((run/'spectral.json').read_text(encoding='utf-8'))
            extracted = {}
            for index, row in enumerate(records):
                check()
                extracted[row['sha256']] = dict(extract(row['path'], 3, recipe=FACE_RECIPE, face_weights=run/NAME),
                                                label=row['label'])
                update(progress=10+60*(index+1)/len(records), message=f'Спектральные признаки: {index+1}/{len(records)}')
            train_rows = [extracted[r['sha256']] for r in train]
            val_rows = [extracted[r['sha256']] for r in val]
            models = {mode: fit([r['vectors']['clean'] for r in train_rows],
                                [r['label'] for r in train_rows], mode) for mode in VIEWS}
            faces = [r for r in train_rows if 'clean' in r.get('face_vectors', {})]
            face_val = [r for r in val_rows if 'clean' in r.get('face_vectors', {})]
            use_face = all({r['label'] for r in rows} == {0, 1} for rows in (faces, face_val))
            if use_face:
                models['face'] = fit([r['face_vectors']['clean'] for r in faces], [r['label'] for r in faces], 'combined')
            models['full_face'] = dict(face_weight=.5 if use_face else 0.)
            for mode, model in models.items():
                scores = scores_for(models, mode, val_rows)
                mask = np.isfinite(scores)
                model['threshold'] = min(1., select_threshold(np.array([r['label'] for r in val_rows])[mask], scores[mask]))
            saved['models'] = models
            saved['training'] = dict(run=state['id'], train=len(train), validation=len(val),
                                     pseudo_labels=state['pseudo_count'], method='standardized LBFGS, L2=0.01')
            atomic_json(run/'best.json', saved)
            values = scores_for(models, 'full_face', val_rows)
            validation = metrics([r['label'] for r in val_rows], values, models['full_face']['threshold'])
            history = [dict(epoch=1, val_loss=validation['log_loss'], accuracy=validation['accuracy'])]
            output = dict(kind=kind, file='best.json', epoch=1)
        else:
            from .inference import Detector
            from .analysis import probe, filters
            from PIL import Image
            from training.artifact_spatial.patches import view_tensor
            from training.spectral.features import decode_luma
            from training.temporal_v2.media import decode_clip
            from training.temporal_v2.flow import estimate_flow, tensor_from_flow
            manifest = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
            info = {k: dict(v, path=run/v['file']) for k, v in manifest.items()}
            detector = Detector(info=info)
            device = torch.device(options['device'])
            if device.type == 'cuda' and not torch.cuda.is_available():
                raise ValueError('CUDA unavailable')
            network = getattr(detector, kind).to(device).eval()
            head = network.classifier[1] if kind == 'spatial' else network.fc
            if kind == 'temporal':
                network.fc = torch.nn.Identity()
            features = {}
            for index, row in enumerate(records):
                check()
                meta = probe(row['path'])
                if kind == 'spatial':
                    # Match inference: RGB native frame -> thumbnail -> six hybrid views.
                    import subprocess
                    import io
                    result = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(meta['duration']/2),
                        '-i', row['path'], '-frames:v', '1', '-vf', ','.join(filters(meta)+['scale=960:960:force_original_aspect_ratio=decrease']),
                        '-filter_threads', '1', '-q:v', '2', '-f', 'image2pipe', '-vcodec', 'mjpeg', 'pipe:1'],
                        capture_output=True, timeout=60, check=True)
                    image = Image.open(io.BytesIO(result.stdout)).convert('RGB')
                    tensor = view_tensor(image, detector.spatial_size, hybrid=True).to(device)
                    with torch.inference_mode():
                        value = network.avgpool(network.features(tensor)).flatten(1)
                else:
                    seconds = detector.args.clip_length/detector.args.fps
                    if meta['duration'] < seconds or meta['fps'] < detector.args.fps:
                        raise ValueError('Motion requires sufficient duration and FPS')
                    pixels = decode_clip(row['path'], (meta['duration']-seconds)/2, meta, detector.args)
                    flow = estimate_flow(pixels, detector.args.fps)
                    tensor = tensor_from_flow(flow, detector.args.image_size, detector.args.flow_scale,
                                              full_frame=getattr(detector.args, 'frame_view', 'crop') == 'full')
                    with torch.inference_mode():
                        value = network(tensor[None].to(device))
                features[row['sha256']] = value.cpu().clone()
                update(progress=10+50*(index+1)/len(records), message=f'Признаки для дообучения: {index+1}/{len(records)}')
            if kind == 'temporal':
                network.fc = head
            head.requires_grad_(True).train()
            optimizer = torch.optim.Adam(head.parameters(), lr=options['learning_rate'])
            ratio = sum(r['label'] == 0 for r in train)/sum(r['label'] == 1 for r in train)
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
            best, history = float('inf'), []
            for epoch in range(1, options['epochs']+1):
                check()
                ordered = list(train)
                random.Random(42+epoch).shuffle(ordered)
                losses = []
                for offset in range(0, len(ordered), options['batch_size']):
                    check()
                    batch = ordered[offset:offset+options['batch_size']]
                    x = torch.stack([features[r['sha256']] for r in batch]).to(device).clone()
                    y = torch.tensor([r['label'] for r in batch], dtype=torch.float32, device=device)
                    logits = head(x).squeeze(-1)
                    loss = criterion(logits, y[:, None].expand_as(logits))
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                    losses.append(float(loss.detach()))
                values = []
                with torch.no_grad():
                    for row in val:
                        scores = head(features[row['sha256']].to(device).clone()).sigmoid().flatten()
                        values.append(float(.5*scores[0]+.5*scores[1:].mean()) if kind == 'spatial' else float(scores[0]))
                validation = metrics([r['label'] for r in val], values, .65)
                history.append(dict(epoch=epoch, train_loss=sum(losses)/len(losses),
                                    val_loss=validation['log_loss'], accuracy=validation['accuracy']))
                if validation['log_loss'] < best:
                    best = validation['log_loss']
                    torch.save({k: v.detach().cpu() for k, v in network.state_dict().items()}, run/'best.pt')
                    atomic_json(run/'best_metrics.json', validation)
                    best_epoch = epoch
                update(progress=60+38*epoch/options['epochs'], history=history,
                       message=f'Дообучение классификатора: эпоха {epoch}/{options["epochs"]}')
            validation = json.loads((run/'best_metrics.json').read_text(encoding='utf-8'))
            output = dict(kind=kind, file='best.pt', config=manifest[kind]['config'], epoch=best_epoch)
        check()
        atomic_json(run/'output.json', output)
        update(status='complete', progress=100, history=history, metrics=validation,
               message='Обучение завершено. Результат сохранён отдельно и ещё не применён.',
               caveat='Validation — отдельные видео из выбранного набора; псевдометки не подтверждают подлинность. '
                      'Для нейросетей дообучается классификатор, базовый извлекатель признаков заморожен.')
    except Cancelled:
        state.update(status='cancelled', message='Обучение остановлено. Рабочие модели не изменены.')
        atomic_json(run/'status.json', state)
    except Exception:
        import traceback
        traceback.print_exc()
        state.update(status='error', message='Не удалось обучить модель. Проверьте читаемость видео, классы, '
                     'длительность (движение: от 2,25 с, 4 FPS), SDR для спектра и доступную память.')
        atomic_json(run/'status.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    run_training(parser.parse_args().run)

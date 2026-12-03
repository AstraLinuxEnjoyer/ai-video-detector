"""Administrator operations. User media paths never leave this module."""
import copy
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from fastapi import HTTPException
from training.spatial.common import atomic_json

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
UPLOAD_LIMIT = 2 * 1024**3
UNPACK_LIMIT = 4 * 1024**3


def identifier(value):
    return isinstance(value, str) and len(value) == 32 and all(c in '0123456789abcdef' for c in value)


def numeric(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def pseudo_label(data):
    """Conservative agreement rule; scores are not calibrated probabilities."""
    summary = data.get('summary') or {}
    values = [numeric(summary.get(k)) for k in ('spatial', 'temporal', 'spectral')]
    if data.get('status') != 'complete' or any(v is None or not 0 <= v <= 1 for v in values):
        return None
    if (summary.get('coverage') or {}).get('motion') != 'complete' or summary.get('disagreement'):
        return None
    if max(values) <= .10 and summary.get('verdict') == 'no_signals':
        return 0
    if min(values) >= .90 and summary.get('verdict') == 'suspected':
        return 1
    return None


def public_case(record, data):
    summary, meta = data.get('summary') or {}, data.get('metadata') or {}
    label = pseudo_label(data)
    # Explicit allowlist: no filenames, owner IDs, paths, media URLs or model error text.
    return dict(case_id=record['case_id'], created=record['created'], status=data.get('status'),
                metadata={k: numeric(meta.get(k)) for k in ('duration', 'fps', 'width', 'height')},
                scores={k: numeric(summary.get(k)) for k in ('spatial', 'temporal', 'spectral', 'combined')},
                verdict=summary.get('verdict'), frame_count=len(data.get('frames', [])),
                clip_count=len(data.get('clips', [])), training_consent=bool(record['consent']),
                pseudo_label=label, eligible=label is not None and bool(record['consent']),
                frame_scores=[dict(time=numeric(f.get('time')), score=numeric(f.get('spatial')))
                              for f in data.get('frames', [])],
                clip_scores=[dict(start=numeric(c.get('start')), end=numeric(c.get('end')),
                                  score=numeric(c.get('temporal'))) for c in data.get('clips', [])])


class AdminManager:
    def __init__(self, root, runtime, service, store):
        self.root, self.runtime, self.service, self.store = Path(root), Path(runtime), service, store
        self.control = self.runtime/'control'
        self.datasets = self.root/'datasets'/'managed'
        self.runs = self.control/'training'
        self.versions = self.control/'model_versions'
        self.processes = {}
        for path in (self.control/'staging', self.datasets, self.runs, self.versions):
            path.mkdir(parents=True, exist_ok=True)

    def import_legacy(self):
        for path in self.runtime.glob('*/status.json'):
            if identifier(path.parent.name):
                self.store.register_case(path.parent.name, created=path.stat().st_mtime)
        for path in self.runs.glob('*/status.json'):
            data = json.loads(path.read_text(encoding='utf-8'))
            if data['status'] in ('queued', 'running', 'cancelling'):
                (path.parent/'cancel').touch()
                atomic_json(path, dict(data, status='interrupted', message='Сервис перезапущен; создайте новый запуск.'))

    def read_case(self, record):
        path = self.runtime/record['job_id']/'status.json'
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding='utf-8'))

    def audit(self, offset=0, limit=50):
        rows = self.store.cases()
        return dict(total=len(rows), cases=[public_case(r, self.read_case(r)) for r in rows[offset:offset+limit]])

    def training_status(self):
        rows = []
        for path in self.runs.glob('*/status.json'):
            data = json.loads(path.read_text(encoding='utf-8'))
            process = self.processes.get(path.parent.name)
            if process and process.poll() is not None and data['status'] in ('queued', 'running', 'cancelling'):
                data.update(status='error', message='Обучающий процесс завершился без результата. Рабочие модели сохранены.')
                atomic_json(path, data)
            rows.append(data)
        return sorted(rows, key=lambda r: r.get('created', 0), reverse=True)

    def busy(self):
        return any(r['status'] in ('queued', 'running', 'cancelling') for r in self.training_status())

    def assert_idle(self):
        if self.busy() or any(j.snapshot()['status'] in ('queued', 'running') for j in self.service.jobs.values()):
            raise HTTPException(409, 'Дождитесь завершения анализа или обучения.')

    def dataset_list(self):
        result = []
        for path in self.datasets.glob('*/dataset.json'):
            data = json.loads(path.read_text(encoding='utf-8'))
            result.append({k: data[k] for k in ('id', 'name', 'created', 'real', 'fake', 'count')})
        return sorted(result, key=lambda r: r['created'], reverse=True)

    def import_dataset(self, archive, name):
        dataset_id = uuid.uuid4().hex
        directory = self.datasets/dataset_id
        directory.mkdir()
        records, total, seen = [], 0, set()
        try:
            from .analysis import probe
            from .inference import sha256
            with zipfile.ZipFile(archive) as zipped:
                members = zipped.infolist()
                if len(members) > 10000:
                    raise ValueError('В архиве слишком много файлов (максимум 10000).')
                for member in members:
                    path = PurePosixPath(member.filename.replace('\\', '/'))
                    if (path.is_absolute() or '..' in path.parts or any(':' in p for p in path.parts)
                            or stat.S_ISLNK(member.external_attr >> 16) or member.flag_bits & 1):
                        raise ValueError('Недопустимый путь, ссылка или зашифрованный файл в ZIP.')
                    total += member.file_size
                    if total > UNPACK_LIMIT or member.file_size > 400*1024**2:
                        raise ValueError('ZIP превышает лимит распаковки 4 ГБ или видео превышает 400 МБ.')
                    if member.is_dir() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                        continue
                    labels = [part.lower() for part in path.parts[:-1] if part.lower() in ('real', 'fake')]
                    if len(labels) != 1:
                        raise ValueError('Каждое видео должно находиться внутри real/ или fake/.')
                    destination = directory/(uuid.uuid4().hex+path.suffix.lower())
                    with zipped.open(member) as source, destination.open('wb') as target:
                        count = 0
                        while chunk := source.read(1024*1024):
                            count += len(chunk)
                            if count > member.file_size or count > 400*1024**2:
                                raise ValueError('Некорректный размер файла в ZIP.')
                            target.write(chunk)
                    digest = sha256(destination)
                    label = int(labels[0] == 'fake')
                    if digest in seen:
                        raise ValueError('В датасете повторяется одно и то же видео. Удалите дубликаты.')
                    seen.add(digest)
                    meta = probe(destination)
                    records.append(dict(path=str(destination), sha256=digest, label=label,
                                        label_source='manual', metadata=meta))
            if not records:
                raise ValueError('В ZIP не найдены видео в папках real/ и fake/.')
            data = dict(id=dataset_id, name=name[:100], created=time.time(), records=records,
                        count=len(records), real=sum(r['label'] == 0 for r in records),
                        fake=sum(r['label'] == 1 for r in records))
            atomic_json(directory/'dataset.json', data)
            return {k: data[k] for k in ('id', 'name', 'created', 'count', 'real', 'fake')}
        except BaseException:
            shutil.rmtree(directory)
            raise

    def start_training(self, options):
        from .inference import sha256
        kind = options['kind']
        if kind not in ('spatial', 'temporal', 'spectral'):
            raise HTTPException(400, 'Неизвестная модель')
        if not options.get('accept_pseudo_labels') and options.get('case_ids'):
            raise HTTPException(400, 'Подтвердите использование автоматической разметки.')
        with self.service.lock:
            self.assert_idle()
            records = []
            for dataset_id in options.get('dataset_ids', []):
                if not identifier(dataset_id) or not (self.datasets/dataset_id/'dataset.json').is_file():
                    raise HTTPException(404, 'Датасет не найден')
                records.extend(json.loads((self.datasets/dataset_id/'dataset.json').read_text(encoding='utf-8'))['records'])
            for case_id in options.get('case_ids', []):
                record = self.store.case(case_id=case_id)
                data = self.read_case(record) if record else {}
                label = pseudo_label(data)
                if not record or not record['consent'] or label is None:
                    raise HTTPException(400, 'Проверка не подходит для автоматической разметки или отсутствует согласие.')
                source = self.runtime/record['job_id']/'input.video'
                if not source.is_file():
                    raise HTTPException(400, 'Исходное видео недоступно для обучения.')
                records.append(dict(path=str(source), sha256=sha256(source), label=label,
                                    label_source='pseudo', metadata=data['metadata']))
            unique = {}
            for row in records:
                key = row['sha256']
                if key in unique and unique[key]['label'] != row['label']:
                    raise HTTPException(400, 'Одинаковые видео имеют противоречивую разметку.')
                if key not in unique or row['label_source'] == 'manual':
                    unique[key] = row
            records = list(unique.values())
            if any(sum(r['label'] == label for r in records) < 2 for label in (0, 1)):
                raise HTTPException(400, 'Нужно минимум два разных видео каждого класса (train и validation).')
            if len(records) > 2000:
                raise HTTPException(400, 'Один запуск поддерживает до 2000 видео.')
            if shutil.disk_usage(self.control).free < 2*1024**3:
                raise HTTPException(507, 'Для обучения требуется минимум 2 ГБ свободного места.')
            run_id = uuid.uuid4().hex
            run = self.runs/run_id
            run.mkdir()
            # Snapshot the active assets: later uploads cannot change an experiment.
            from .inference import model_sources
            from .spectral import assets
            sources = model_sources()
            manifest = {}
            for branch, entry in sources.items():
                target = run/f'{branch}.pt'
                shutil.copy2(entry['path'], target)
                manifest[branch] = dict(file=target.name, sha256=entry['sha256'], config=entry['config'], epoch=entry['epoch'])
            model, face = assets()
            shutil.copy2(model, run/'spectral.json')
            shutil.copy2(face, run/face.name)
            atomic_json(run/'manifest.json', manifest)
            atomic_json(run/'input.json', dict(options=options, records=records))
            state = dict(id=run_id, kind=kind, status='queued', created=time.time(), progress=0,
                         count=len(records), pseudo_count=sum(r['label_source'] == 'pseudo' for r in records),
                         message='Подготовка отдельного эксперимента', history=[])
            atomic_json(run/'status.json', state)
            try:
                with (run/'process.log').open('wb') as log:
                    process = subprocess.Popen([sys.executable, '-B', '-m', 'demo.admin_training', '--run', str(run)],
                                               cwd=self.root, stdout=log, stderr=log,
                                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            except OSError as exc:
                atomic_json(run/'status.json', dict(state, status='error', message='Не удалось запустить обучающий процесс.'))
                raise HTTPException(500, 'Не удалось запустить обучающий процесс.') from exc
            self.processes[run_id] = process
            return state

    def cancel_training(self, run_id):
        if not identifier(run_id) or not (self.runs/run_id/'status.json').is_file():
            raise HTTPException(404, 'Запуск не найден')
        state = json.loads((self.runs/run_id/'status.json').read_text(encoding='utf-8'))
        if state['status'] in ('queued', 'running', 'cancelling'):
            (self.runs/run_id/'cancel').touch()
            atomic_json(self.runs/run_id/'status.json', dict(state, status='cancelling', message='Ожидаем безопасной остановки обучения.'))
        return dict(ok=True)

    def activate(self, kind, source, config=None, epoch=0):
        from .inference import Detector, model_sources, sha256
        from .spectral import assets, spectral_status
        with self.service.lock:
            self.assert_idle()
            if kind not in ('spatial', 'temporal', 'spectral'):
                raise HTTPException(400, 'Неизвестная модель')
            version_id = uuid.uuid4().hex
            version = self.versions/version_id
            version.mkdir()
            bundle = self.root/'demo_weights'
            if kind == 'spectral':
                model, faces = assets()
                state = spectral_status(model=Path(source), faces=faces)
                if state['status'] != 'ready':
                    raise ValueError(state['message'])
                saved = json.loads(Path(source).read_text(encoding='utf-8'))
                if not 0 <= saved['models']['full_face']['face_weight'] <= 1:
                    raise ValueError('Недопустимая доля лицевых признаков.')
                from training.spectral.model import scores_for
                dummy = dict(vectors=dict(clean=[0.]*30), face_vectors=dict(clean=[0.]*30))
                for mode in saved['models']:
                    score = float(scores_for(saved['models'], mode, [dummy])[0])
                    if not math.isfinite(score) or not 0 <= saved['models'][mode]['threshold'] <= 1:
                        raise ValueError('Некорректные параметры спектрального классификатора.')
                shutil.copy2(model, version/'previous.json')
                shutil.copy2(source, version/'model.json')
                atomic_json(bundle/'spectral.json', saved)
            else:
                import torch
                info = copy.deepcopy(model_sources())
                entry = info[kind]
                if config:
                    for key in ('image_size', 'decode_size', 'clip_length', 'fps', 'input_mode', 'flow_scale',
                                'frame_view', 'opencv_version', 'flow_version', 'flow_parameters'):
                        if config.get(key) != entry['config'].get(key):
                            raise ValueError('Новая конфигурация меняет контракт обработки: '+key)
                entry.update(path=Path(source), sha256=sha256(source), config=config or entry['config'], epoch=epoch)
                candidate = Detector(info=info)
                network = getattr(candidate, kind)
                if not all(torch.isfinite(tensor).all().item() for tensor in network.state_dict().values()):
                    raise ValueError('Веса содержат нечисловые значения.')
                del candidate
                manifest_path = bundle/'manifest.json'
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                atomic_json(version/'previous_manifest.json', manifest)
                filename = f'{kind}_{version_id}.pt'
                shutil.copy2(source, bundle/filename)
                manifest[kind] = dict(file=filename, config=entry['config'], epoch=epoch, sha256=entry['sha256'])
                atomic_json(manifest_path, manifest)
            result = dict(id=version_id, kind=kind, created=time.time(), sha256=sha256(source))
            atomic_json(version/'version.json', result)
            self.service.detector = None
            return result

    def version_list(self):
        return sorted([json.loads(p.read_text(encoding='utf-8')) for p in self.versions.glob('*/version.json')],
                      key=lambda r: r['created'], reverse=True)

    def apply_training(self, run_id):
        if not identifier(run_id):
            raise HTTPException(404, 'Запуск не найден')
        result = self.runs/run_id/'output.json'
        state_path = self.runs/run_id/'status.json'
        if (not state_path.is_file() or json.loads(state_path.read_text(encoding='utf-8'))['status'] != 'complete'
                or not result.is_file()):
            raise HTTPException(400, 'Нет готовой обученной модели')
        data = json.loads(result.read_text(encoding='utf-8'))
        return self.activate(data['kind'], self.runs/run_id/data['file'], data.get('config'), data.get('epoch', 0))

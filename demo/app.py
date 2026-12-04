"""Loopback-only demo server with serialized inference and durable results."""
import asyncio
import copy
import json
import logging
import os
import shutil
import threading
import uuid
import hmac
import secrets
import tempfile
import time
import subprocess
import zipfile
import pickle
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from filelock import FileLock
from pydantic import BaseModel, Field

from training.spatial.common import atomic_json
from .analysis import Cancelled, MAX_SECONDS, analyze
from .runtime import configure_tools, application_revision, runtime_directory
from .network import NetworkAccess

configure_tools()

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = runtime_directory()
NETWORK = NetworkAccess.from_environment()
APPLICATION_REVISION = application_revision()
MAX_BYTES = 400*1024*1024
ALLOWED = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}


class Job:
    def __init__(self, directory, name):
        self.directory, self.id = directory, directory.name
        self.lock, self.cancel = threading.RLock(), threading.Event()
        self.data = dict(id=self.id, filename=name, status='queued', phase='queued', progress=0,
                         frames=[], clips=[], warnings=[], message='Ожидает обработки')

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.data)

    def update(self, **values):
        with self.lock:
            self.data.update(copy.deepcopy(values))
            atomic_json(self.directory/'status.json', self.data)

    def check(self):
        if self.cancel.is_set():
            raise Cancelled()


class Service:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='trace-inference')
        self.jobs, self.detector = {}, None
        self.lock = threading.Lock()

    def process(self, job):
        try:
            job.check()
            job.update(status='running', phase='models', progress=2, message='Подключаем обученные веса')
            if self.detector is None:
                from .inference import Detector
                self.detector = Detector()
            job.update(models=self.detector.describe())
            analyze(job, self.detector)
        except Cancelled:
            job.update(status='cancelled', message='Анализ остановлен')
        except Exception as exc:
            logging.getLogger('trace').exception('Analysis failed: %s', job.id)
            job.update(status='error', message=str(exc), error=type(exc).__name__)


service = Service()
_access = None
_administration = None


def access_store():
    global _access
    from .access import Store
    if _access is None or _access.root != RUNTIME/'control':
        _access = Store(RUNTIME/'control')
    return _access


def administration():
    global _administration
    from .administration import AdminManager
    if _administration is None or _administration.runtime != RUNTIME:
        _administration = AdminManager(ROOT, RUNTIME, service, access_store())
    return _administration


@asynccontextmanager
async def lifespan(_app):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    administration().import_legacy()
    lock = FileLock(RUNTIME/'server.lock', timeout=0)
    lock.acquire()
    log = logging.getLogger('trace')
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = logging.FileHandler(RUNTIME/'demo.log', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
        log.addHandler(handler)
        log.addHandler(logging.StreamHandler())
    for path in RUNTIME.glob('*/status.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('status') in ('queued', 'running'):
            data.update(status='error', message='Сервер был перезапущен; загрузите видео повторно')
            atomic_json(path, data)
    try:
        yield
    finally:
        for run_id, process in administration().processes.items():
            if process.poll() is None:
                (administration().runs/run_id/'cancel').touch()
                try:
                    await run_in_threadpool(process.wait, 5)
                except Exception:
                    process.terminate()
                    await run_in_threadpool(process.wait)
        for job in service.jobs.values():
            job.cancel.set()
        service.executor.shutdown(wait=True, cancel_futures=True)
        lock.release()


app = FastAPI(title='Цифровой след / Анализ видео', lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
app.mount('/assets', StaticFiles(directory=ROOT/'demo/web'), name='assets')


@app.middleware('http')
async def local_security(request: Request, call_next):
    if not NETWORK.allows(request):
        return JSONResponse({'detail': 'Доступ разрешён только с этого компьютера или из настроенной локальной сети.'}, status_code=403)
    origin = request.headers.get('origin')
    if origin and origin != f'{request.url.scheme}://{request.headers.get("host")}':
        return JSONResponse({'detail': 'Cross-origin requests are not allowed'}, status_code=403)
    from .access import COOKIE
    path = request.url.path
    if path.startswith('/assets/') and Path(path).suffix == '.html':
        return JSONResponse({'detail': 'Not found'}, status_code=404)
    if path == '/api/auth/setup' and not NETWORK.is_local(request):
        if request.method != 'GET' or access_store().setup_required():
            return JSONResponse({'detail': 'Первичная настройка администратора доступна только на компьютере сервера через 127.0.0.1.'}, status_code=403)
    account = access_store().session(request.cookies.get(COOKIE))
    request.state.account = account
    if path.startswith('/api/') and path not in ('/api/health', '/api/auth/login', '/api/auth/setup'):
        if account is None:
            return JSONResponse({'detail': 'Необходим вход в систему'}, status_code=401)
        if ((path.startswith('/api/admin/') and account['role'] != 'admin') or
                (path.startswith('/api/jobs') or path == '/api/history') and account['role'] != 'user'):
            return JSONResponse({'detail': 'Недостаточно прав'}, status_code=403)
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            if not hmac.compare_digest(request.headers.get('x-csrf-token', ''), account['csrf']):
                return JSONResponse({'detail': 'Недействительный токен запроса. Войдите повторно.'}, status_code=403)
    if request.method == 'POST':
        try:
            from .administration import UPLOAD_LIMIT
            limit = UPLOAD_LIMIT if path == '/api/admin/datasets' else MAX_BYTES
            if path in ('/api/auth/login', '/api/auth/setup'):
                limit = 8192
            allowance = 0 if path in ('/api/auth/login', '/api/auth/setup') else 1024*1024
            if int(request.headers.get('content-length', 0)) > limit+allowance:
                return JSONResponse({'detail': 'Превышен допустимый размер загрузки'}, status_code=413)
        except ValueError:
            return JSONResponse({'detail': 'Invalid content length'}, status_code=400)
    response = await call_next(request)
    if path in ('/', '/login', '/admin') or path.startswith('/api/') or (path.startswith('/assets/') and Path(path).suffix in {'.js', '.css'}):
        response.headers['Cache-Control'] = 'no-store, max-age=0'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'"
    return response


@app.get('/')
def index(request: Request):
    if not request.state.account:
        return RedirectResponse('/login', status_code=303)
    if request.state.account['role'] == 'admin':
        return RedirectResponse('/admin', status_code=303)
    return FileResponse(ROOT/'demo/web/index.html')


@app.get('/login')
def login_page(request: Request):
    if request.state.account:
        return RedirectResponse('/admin' if request.state.account['role'] == 'admin' else '/', status_code=303)
    return FileResponse(ROOT/'demo/web/login.html')


@app.get('/admin')
def admin_page(request: Request):
    if not request.state.account:
        return RedirectResponse('/login', status_code=303)
    if request.state.account['role'] != 'admin':
        raise HTTPException(403, 'Недостаточно прав')
    return FileResponse(ROOT/'demo/web/admin.html')


class LoginInput(BaseModel):
    login: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


@app.get('/api/auth/setup')
def setup_status(request: Request, response: Response):
    from .access import SETUP_COOKIE
    required = access_store().setup_required()
    result = dict(required=required)
    if required:
        token = request.cookies.get(SETUP_COOKIE, '')
        if len(token) != 43 or not token.isascii() or not all(c.isalnum() or c in '-_' for c in token):
            token = secrets.token_urlsafe(32)
        response.set_cookie(SETUP_COOKIE, token, max_age=900, httponly=True,
                            secure=request.url.scheme == 'https', samesite='strict', path='/')
        result.update(login='admin', csrf=token)
    else:
        response.delete_cookie(SETUP_COOKIE, path='/')
    return result


@app.post('/api/auth/setup')
async def setup_admin(request: Request, response: Response):
    from .access import SETUP_COOKIE
    token = request.cookies.get(SETUP_COOKIE, '')
    supplied = request.headers.get('x-setup-token', '')
    if len(token) != 43 or not hmac.compare_digest(token.encode(), supplied.encode()):
        raise HTTPException(403, 'Обновите страницу настройки и повторите попытку.')
    if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415, 'Ожидается запрос JSON.')
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 8192:
            raise HTTPException(413, 'Превышен допустимый размер запроса.')
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        raise HTTPException(400, 'Не удалось прочитать запрос. Повторите попытку.') from None
    if not isinstance(payload, dict) or not all(isinstance(payload.get(key), str) for key in ('password', 'confirmation')):
        raise HTTPException(400, 'Введите пароль и его подтверждение.')
    # Validate without echoing passwords through Pydantic error responses.
    await run_in_threadpool(access_store().setup_admin, payload['password'], payload['confirmation'])
    response.delete_cookie(SETUP_COOKIE, path='/')
    return dict(ok=True, login='admin')


@app.post('/api/auth/login')
def login(payload: LoginInput, response: Response, request: Request):
    from .access import COOKIE, SESSION_SECONDS
    token, account = access_store().login(payload.login.strip().casefold(), payload.password)
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                        secure=request.url.scheme == 'https', samesite='strict', path='/')
    return {key: account[key] for key in ('login', 'role', 'csrf')}


@app.get('/api/auth/me')
def me(request: Request):
    return {key: request.state.account[key] for key in ('login', 'role', 'csrf')}


@app.post('/api/auth/logout')
def logout(request: Request, response: Response):
    from .access import COOKIE
    access_store().logout(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path='/')
    return dict(ok=True)


@app.get('/api/health')
def health():
    from .inference import model_sources, sha256
    from .spectral import spectral_status
    try:
        info = model_sources()
        models = {k: dict(epoch=v['epoch'], sha256=v['sha256'], recipe=v['config']['recipe']) for k, v in info.items()}
        spectral = spectral_status()
        models['spectral'] = dict(sha256=spectral['sha256'], recipe=spectral['recipe'],
                                  status=spectral['status'], message=spectral['message'])
        warnings = [] if spectral['status'] == 'ready' else [spectral['message']]
        busy = any(job.snapshot()['status'] in ('queued', 'running') for job in service.jobs.values())
        return dict(status='ready', application_revision=APPLICATION_REVISION, project_root=str(ROOT), busy=busy, network=NETWORK.describe(),
                    device=os.environ.get('TRACE_DEVICE', 'cpu'), max_seconds=MAX_SECONDS,
                    max_mb=400, models=models, warnings=warnings,
                    all_models_ready=spectral['status'] == 'ready', diagnostics=dict(spectral=spectral),
                    ffmpeg=bool(shutil.which('ffmpeg') and shutil.which('ffprobe')))
    except (OSError, ValueError, KeyError) as exc:
        return dict(status='unavailable', message=str(exc), max_seconds=MAX_SECONDS, max_mb=400)


@app.post('/api/jobs', status_code=202)
async def upload(request: Request, file: UploadFile = File(...), training_consent: bool = Form(False)):
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, 'Поддерживаются MP4, MOV, MKV, AVI, WebM и M4V')
    with service.lock:
        if administration().busy():
            raise HTTPException(409, 'Сейчас выполняется обучение. Повторите проверку после его завершения.')
        if any(j.snapshot()['status'] in ('queued', 'running') for j in service.jobs.values()):
            raise HTTPException(409, 'Уже идет анализ. Дождитесь его окончания или остановите его.')
        if shutil.disk_usage(RUNTIME).free < MAX_BYTES+512*1024*1024:
            raise HTTPException(507, 'Для обработки требуется не менее 1 ГБ свободного места')
        directory = RUNTIME/uuid.uuid4().hex
        directory.mkdir()
        job = Job(directory, Path(file.filename).name)
        service.jobs[job.id] = job
        access_store().register_case(job.id, request.state.account['id'], training_consent)
    size = 0
    try:
        with (directory/'input.video').open('wb') as stream:
            while chunk := await file.read(1024*1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, 'Максимальный размер файла: 400 МБ')
                stream.write(chunk)
        if not size:
            raise HTTPException(400, 'Пустой файл')
        job.update(bytes=size)
        service.executor.submit(service.process, job)
        return dict(id=job.id)
    except BaseException:
        service.jobs.pop(job.id, None)
        access_store().remove_case(job.id)
        shutil.rmtree(directory)
        raise
    finally:
        await file.close()


def job_dir(job_id):
    if not re_id(job_id):
        raise HTTPException(404, 'Задача не найдена')
    path = RUNTIME/job_id
    if not path.is_dir():
        raise HTTPException(404, 'Задача не найдена')
    return path


def re_id(value):
    return len(value) == 32 and all(char in '0123456789abcdef' for char in value)


@app.get('/api/jobs/{job_id}')
def status(job_id: str, request: Request):
    require_owner(job_id, request)
    directory = job_dir(job_id)
    if job_id in service.jobs:
        return service.jobs[job_id].snapshot()
    path = directory/'status.json'
    if not path.exists():
        raise HTTPException(404, 'Задача не найдена')
    return json.loads(path.read_text(encoding='utf-8'))


@app.post('/api/jobs/{job_id}/cancel')
def cancel(job_id: str, request: Request):
    require_owner(job_id, request)
    job_dir(job_id)
    job = service.jobs.get(job_id)
    if job and job.snapshot()['status'] in ('queued', 'running'):
        job.cancel.set()
    return dict(ok=True)


@app.get('/api/jobs/{job_id}/files/{filename}')
def artifact(job_id: str, filename: str, request: Request):
    require_owner(job_id, request)
    directory = job_dir(job_id)
    allowed = filename in {'preview.mp4', 'report.json', 'report.html', 'frames.csv'} or (
        filename.startswith(('frame_', 'heat_', 'patch_', 'flow_', 'spectral_')) and Path(filename).suffix in {'.jpg', '.gif'})
    path = directory/filename
    if not allowed or path.parent.resolve() != directory.resolve() or not path.is_file():
        raise HTTPException(404, 'Файл не найден')
    if filename == 'report.html' and (directory/'report.json').is_file():
        from .human_report import render_report
        report = json.loads((directory/'report.json').read_text(encoding='utf-8'))
        return HTMLResponse(render_report(report, directory), headers={
            'Content-Disposition': 'attachment; filename="report.html"',
            'Cache-Control': 'no-store',
        })
    download = filename in {'report.json', 'report.html', 'frames.csv'}
    return FileResponse(path, filename=filename if download else None,
                        content_disposition_type='attachment' if download else 'inline')


def require_owner(job_id, request):
    record = access_store().case(job_id=job_id)
    if not record or record['user_id'] != request.state.account['id']:
        raise HTTPException(404, 'Задача не найдена')


@app.get('/api/history')
def history(request: Request):
    result = []
    for record in access_store().cases():
        if record['user_id'] == request.state.account['id']:
            data = administration().read_case(record)
            result.append(dict(id=record['job_id'], filename=data.get('filename'),
                               status=data.get('status'), created=record['created']))
    return dict(jobs=result[:100])


@app.get('/api/admin/checks')
def admin_checks(offset: int = 0, limit: int = 50):
    if not 0 <= offset or not 1 <= limit <= 200:
        raise HTTPException(400, 'Недопустимая страница')
    return administration().audit(offset, limit)


@app.get('/api/admin/overview')
def admin_overview():
    return dict(datasets=administration().dataset_list(), training=administration().training_status(),
                versions=administration().version_list())


async def store_upload(file, limit):
    target = administration().control/'staging'/uuid.uuid4().hex
    count = 0
    try:
        with target.open('wb') as stream:
            while chunk := await file.read(1024*1024):
                count += len(chunk)
                if count > limit:
                    raise HTTPException(413, 'Превышен размер загрузки')
                if shutil.disk_usage(target.parent).free < len(chunk)+512*1024**2:
                    raise HTTPException(507, 'Недостаточно места')
                stream.write(chunk)
        if not count:
            raise HTTPException(400, 'Пустой файл')
        return target
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


@app.post('/api/admin/datasets', status_code=201)
async def admin_dataset(file: UploadFile = File(...), name: str = Form('Датасет')):
    from .administration import UPLOAD_LIMIT
    target = await store_upload(file, UPLOAD_LIMIT)
    try:
        return await run_in_threadpool(administration().import_dataset, target, name)
    except (ValueError, OSError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        raise HTTPException(400, 'Датасет отклонён: проверьте ZIP, пути real/fake и читаемость видео.') from exc
    finally:
        target.unlink(missing_ok=True)


@app.post('/api/admin/models', status_code=201)
async def admin_model(kind: str = Form(...), file: UploadFile = File(...), metadata: str = Form('')):
    target = await store_upload(file, MAX_BYTES)
    try:
        config = json.loads(metadata) if metadata.strip() else None
        if config is not None and not isinstance(config, dict):
            raise ValueError('Конфигурация должна быть JSON-объектом')
        epoch = int(config.pop('epoch', 0)) if config else 0
        if config and 'config' in config:
            config = config['config']
        return await run_in_threadpool(administration().activate, kind, target, config, epoch)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, pickle.UnpicklingError, EOFError, OverflowError) as exc:
        raise HTTPException(400, 'Модель отклонена: веса или конфигурация несовместимы. Рабочая версия сохранена.') from exc
    finally:
        target.unlink(missing_ok=True)


class TrainingInput(BaseModel):
    kind: str
    dataset_ids: list[str] = Field(default_factory=list, max_length=200)
    case_ids: list[str] = Field(default_factory=list, max_length=2000)
    accept_pseudo_labels: bool = False
    epochs: int = Field(default=3, ge=1, le=30)
    batch_size: int = Field(default=4, ge=1, le=16)
    learning_rate: float = Field(default=.0001, ge=.000001, le=.01)
    device: str = 'cpu'


@app.post('/api/admin/training', status_code=202)
def admin_train(payload: TrainingInput):
    if payload.device not in ('cpu', 'cuda'):
        raise HTTPException(400, 'Устройство должно быть cpu или cuda')
    return administration().start_training(payload.model_dump())


@app.post('/api/admin/training/{run_id}/cancel')
def admin_cancel_training(run_id: str):
    return administration().cancel_training(run_id)


@app.post('/api/admin/training/{run_id}/apply')
def admin_apply_training(run_id: str):
    return administration().apply_training(run_id)


class NewUserInput(BaseModel):
    login: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=10, max_length=128)


class PasswordInput(BaseModel):
    password: str = Field(min_length=10, max_length=128)


class BlockInput(BaseModel):
    disabled: bool


@app.get('/api/admin/users')
def admin_users():
    return dict(users=access_store().users())


@app.post('/api/admin/users', status_code=201)
def admin_create_user(payload: NewUserInput):
    return access_store().create_user(payload.login, payload.password)


@app.post('/api/admin/users/{user_id}/block')
def admin_block_user(user_id: str, payload: BlockInput, request: Request):
    return access_store().set_disabled(user_id, payload.disabled, request.state.account['id'])


@app.post('/api/admin/users/{user_id}/password')
def admin_user_password(user_id: str, payload: PasswordInput):
    return access_store().set_password(user_id, payload.password)

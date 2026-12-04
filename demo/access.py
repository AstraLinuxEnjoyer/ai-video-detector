"""Local accounts, expiring sessions and private ownership records."""
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
import re
from pathlib import Path
from contextlib import contextmanager

from fastapi import HTTPException

COOKIE = 'digital_trace_session'
SETUP_COOKIE = 'digital_trace_setup'
SESSION_SECONDS = 8 * 3600
_INIT_LOCK = threading.RLock()


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 310_000).hex()


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / 'access.sqlite3'
        with _INIT_LOCK:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.connect() as db:
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS accounts (
                      id TEXT PRIMARY KEY, login TEXT UNIQUE NOT NULL, role TEXT NOT NULL,
                      salt TEXT NOT NULL, password TEXT NOT NULL, failures INTEGER DEFAULT 0,
                      blocked_until REAL DEFAULT 0);
                    CREATE TABLE IF NOT EXISTS sessions (
                      token TEXT PRIMARY KEY, user_id TEXT NOT NULL, csrf TEXT NOT NULL, expires REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS cases (
                      job_id TEXT PRIMARY KEY, case_id TEXT UNIQUE NOT NULL, user_id TEXT,
                      consent INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
                ''')
                # Serialize first-run creation/migration across processes as well as threads.
                db.execute('BEGIN IMMEDIATE')
                columns = {row['name'] for row in db.execute('PRAGMA table_info(accounts)')}
                if 'disabled' not in columns:
                    db.execute('ALTER TABLE accounts ADD COLUMN disabled INTEGER NOT NULL DEFAULT 0')
                if 'setup_required' not in columns:
                    db.execute('ALTER TABLE accounts ADD COLUMN setup_required INTEGER NOT NULL DEFAULT 0')
                if not db.execute('SELECT 1 FROM accounts LIMIT 1').fetchone():
                    db.execute('''INSERT INTO accounts(id,login,role,salt,password,setup_required)
                                  VALUES(?,?,?,?,?,1)''',
                               (secrets.token_hex(16), 'admin', 'admin', secrets.token_hex(16), ''))
                self._migrate_initial_accounts(db)
            # Commit before removal: a failed commit must not lose the migration evidence.
            # Never keep a backup containing the legacy plaintext credentials.
            (self.root/'initial_accounts.json').unlink(missing_ok=True)

    def _migrate_initial_accounts(self, db):
        legacy = self.root/'initial_accounts.json'
        try:
            with legacy.open(encoding='utf-8-sig') as source:
                credentials = json.loads(source.read(16384))
        except FileNotFoundError:
            return
        except (ValueError, UnicodeError):
            return  # Without reliable evidence, never reset an existing password.
        if not isinstance(credentials, list):
            return
        for item in credentials:
            if not isinstance(item, dict) or item.get('login') not in ('admin', 'user'):
                continue
            password = item.get('password')
            if not isinstance(password, str) or not 1 <= len(password) <= 256:
                continue
            row = db.execute('SELECT * FROM accounts WHERE login=?', (item['login'],)).fetchone()
            if not row or not hmac.compare_digest(password_hash(password, row['salt']), row['password']):
                continue  # Password already changed by an operator; preserve it.
            if row['login'] == 'admin' and row['role'] == 'admin':
                db.execute("UPDATE accounts SET password='',setup_required=1,failures=0,blocked_until=0 WHERE id=?",
                           (row['id'],))
                db.execute('DELETE FROM sessions')
            elif row['login'] == 'user' and row['role'] == 'user':
                # Keep ownership/history, but retire the automatic default login.
                db.execute("UPDATE accounts SET password='',disabled=1 WHERE id=?", (row['id'],))
                db.execute('DELETE FROM sessions WHERE user_id=?', (row['id'],))

    def setup_required(self):
        with self.connect() as db:
            return bool(db.execute("SELECT 1 FROM accounts WHERE role='admin' AND setup_required=1").fetchone())

    def setup_admin(self, password, confirmation):
        self.check_password(password)
        if password != confirmation:
            raise HTTPException(400, 'Пароли не совпадают. Повторите пароль.')
        salt = secrets.token_hex(16)
        hashed = password_hash(password, salt)
        with _INIT_LOCK, self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT id FROM accounts WHERE login='admin' AND role='admin' AND setup_required=1").fetchone()
            if not row:
                raise HTTPException(409, 'Пароль администратора уже установлен. Войдите в систему.')
            db.execute('''UPDATE accounts SET salt=?,password=?,setup_required=0,disabled=0,
                          failures=0,blocked_until=0 WHERE id=?''', (salt, hashed, row['id']))
            db.execute('DELETE FROM sessions')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def login(self, login, password):
        if self.setup_required():
            raise HTTPException(409, 'Сначала установите пароль администратора.')
        with _INIT_LOCK, self.connect() as db:
            account = db.execute('SELECT * FROM accounts WHERE login=?', (login,)).fetchone()
            now = time.time()
            if account and account['blocked_until'] > now:
                raise HTTPException(429, 'Слишком много попыток. Подождите одну минуту.')
            salt = account['salt'] if account else '0' * 32
            actual = password_hash(password, salt)
            if not account or not hmac.compare_digest(actual, account['password']):
                if account:
                    failures = account['failures'] + 1
                    db.execute('UPDATE accounts SET failures=?,blocked_until=? WHERE id=?',
                               (failures, now+60 if failures >= 5 else 0, account['id']))
                    db.commit()
                raise HTTPException(401, 'Неверный логин или пароль')
            db.execute('UPDATE accounts SET failures=0,blocked_until=0 WHERE id=?', (account['id'],))
            if account['disabled']:
                raise HTTPException(403, 'Учётная запись заблокирована администратором')
            token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            db.execute('DELETE FROM sessions WHERE expires < ?', (now,))
            db.execute('INSERT INTO sessions VALUES(?,?,?,?)',
                       (hashlib.sha256(token.encode()).hexdigest(), account['id'], csrf, now+SESSION_SECONDS))
            return token, dict(id=account['id'], login=account['login'], role=account['role'], csrf=csrf)

    def session(self, token):
        if not token or len(token) > 128:
            return None
        if self.setup_required():
            return None
        with self.connect() as db:
            row = db.execute('''SELECT a.id,a.login,a.role,s.csrf FROM sessions s
                                JOIN accounts a ON a.id=s.user_id WHERE s.token=? AND s.expires>? AND a.disabled=0''',
                             (hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
        return dict(row) if row else None

    def logout(self, token):
        with self.connect() as db:
            db.execute('DELETE FROM sessions WHERE token=?', (hashlib.sha256((token or '').encode()).hexdigest(),))

    def register_case(self, job_id, user_id=None, consent=False, created=None):
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO cases VALUES(?,?,?,?,?)',
                       (job_id, secrets.token_hex(16), user_id, int(consent), created or time.time()))

    def case(self, *, job_id=None, case_id=None):
        column, value = ('job_id', job_id) if job_id is not None else ('case_id', case_id)
        with self.connect() as db:
            row = db.execute(f'SELECT * FROM cases WHERE {column}=?', (value,)).fetchone()
        return dict(row) if row else None

    def cases(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT * FROM cases ORDER BY created DESC')]

    def remove_case(self, job_id):
        with self.connect() as db:
            db.execute('DELETE FROM cases WHERE job_id=?', (job_id,))

    def users(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT id,login,role,disabled FROM accounts ORDER BY role,login')]

    def create_user(self, login, password):
        if self.setup_required():
            raise HTTPException(409, 'Сначала установите пароль администратора.')
        login = login.strip().casefold()
        if not re.fullmatch(r'[\w.\-]{3,64}', login, flags=re.UNICODE):
            raise HTTPException(400, 'Логин: от 3 до 64 букв, цифр, точек, дефисов или символов подчёркивания.')
        self.check_password(password)
        salt, user_id = secrets.token_hex(16), secrets.token_hex(16)
        try:
            with self.connect() as db:
                db.execute('INSERT INTO accounts(id,login,role,salt,password) VALUES(?,?,?,?,?)',
                           (user_id, login, 'user', salt, password_hash(password, salt)))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, 'Такой логин уже существует') from exc
        return dict(id=user_id, login=login, role='user', disabled=0)

    @staticmethod
    def check_password(password):
        if not 10 <= len(password) <= 128:
            raise HTTPException(400, 'Пароль должен содержать от 10 до 128 символов.')

    def set_disabled(self, user_id, disabled, actor_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM accounts WHERE id=?', (user_id,)).fetchone()
            if not row:
                raise HTTPException(404, 'Пользователь не найден')
            if row['role'] == 'admin' or user_id == actor_id:
                raise HTTPException(400, 'Учётную запись администратора блокировать нельзя.')
            db.execute('UPDATE accounts SET disabled=?,failures=0,blocked_until=0 WHERE id=?', (int(disabled), user_id))
            db.execute('DELETE FROM sessions WHERE user_id=?', (user_id,))
        return dict(ok=True)

    def set_password(self, user_id, password):
        self.check_password(password)
        salt = secrets.token_hex(16)
        with self.connect() as db:
            if not db.execute('SELECT 1 FROM accounts WHERE id=?', (user_id,)).fetchone():
                raise HTTPException(404, 'Пользователь не найден')
            db.execute('UPDATE accounts SET salt=?,password=?,setup_required=0,failures=0,blocked_until=0 WHERE id=?',
                       (salt, password_hash(password, salt), user_id))
            db.execute('DELETE FROM sessions WHERE user_id=?', (user_id,))
        return dict(ok=True)

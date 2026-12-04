import concurrent.futures
from contextlib import closing
import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from demo import app
from demo.access import COOKIE, SETUP_COOKIE, Store, password_hash

PASSWORD = 'Test-only initial admin password!'


class FirstRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for change in (patch.object(app, 'RUNTIME', self.root), patch.object(app, '_access', None)):
            change.start()
            self.addCleanup(change.stop)
        self.client = TestClient(app.app)
        self.store = app.access_store()

    def prepare(self):
        response = self.client.get('/api/auth/setup')
        self.assertEqual(response.status_code, 200)
        return {'X-Setup-Token': response.json()['csrf']}

    def test_only_pending_admin_exists_and_anonymous_access_is_denied(self):
        self.assertEqual([(u['login'], u['role']) for u in self.store.users()], [('admin', 'admin')])
        self.assertFalse((self.store.root/'initial_accounts.json').exists())
        self.assertTrue(Store(self.store.root).setup_required())
        for login in ('admin', 'user'):
            self.assertEqual(self.client.post('/api/auth/login', json=dict(login=login, password=PASSWORD)).status_code, 409)
        for path in ('/api/auth/me', '/api/admin/users', '/api/history'):
            self.assertEqual(self.client.get(path).status_code, 401)
        with self.assertRaises(HTTPException):
            self.store.create_user('someone', PASSWORD)

    def test_setup_cookie_and_state_are_private_and_not_cached(self):
        response = self.client.get('/api/auth/setup')
        self.assertEqual(response.json()['login'], 'admin')
        self.assertEqual(len(response.json()['csrf']), 43)
        self.assertIn('no-store', response.headers['cache-control'])
        cookie = response.headers['set-cookie'].lower()
        self.assertIn('httponly', cookie)
        self.assertIn('samesite=strict', cookie)
        # A second tab with the same cookie must not invalidate the first tab.
        self.assertEqual(self.client.get('/api/auth/setup').json()['csrf'], response.json()['csrf'])

    def test_selected_password_survives_restart_without_plaintext_files(self):
        password = 'Администратор выбирает пароль 2026!'
        response = self.client.post('/api/auth/setup', headers=self.prepare(),
                                    json=dict(password=password, confirmation=password, login='evil', role='user'))
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(password, response.text)
        self.assertNotIn(COOKIE, self.client.cookies)
        restarted = Store(self.store.root)
        self.assertFalse(restarted.setup_required())
        token, account = restarted.login('admin', password)
        self.assertEqual(account['role'], 'admin')
        self.assertIsNotNone(restarted.session(token))
        for path in self.root.rglob('*'):
            if path.is_file():
                self.assertNotIn(password.encode('utf-8'), path.read_bytes())
        with restarted.connect() as db:
            row = db.execute("SELECT salt,password FROM accounts WHERE login='admin'").fetchone()
            self.assertEqual(row['password'], password_hash(password, row['salt']))
        self.assertEqual(self.client.get('/api/auth/setup').json(), {'required': False})

    def test_setup_cannot_reset_an_existing_password_even_with_old_cookie(self):
        headers = self.prepare()
        cookie = self.client.cookies[SETUP_COOKIE]
        payload = dict(password=PASSWORD, confirmation=PASSWORD)
        self.assertEqual(self.client.post('/api/auth/setup', headers=headers, json=payload).status_code, 200)
        self.client.cookies.set(SETUP_COOKIE, cookie)
        self.assertEqual(self.client.post('/api/auth/setup', headers=headers,
                         json=dict(password='Another test password!', confirmation='Another test password!')).status_code, 409)
        self.assertEqual(self.store.login('admin', PASSWORD)[1]['role'], 'admin')

    def test_setup_requires_cookie_token_json_and_same_origin(self):
        payload = dict(password=PASSWORD, confirmation=PASSWORD)
        self.assertEqual(self.client.post('/api/auth/setup', json=payload).status_code, 403)
        headers = self.prepare()
        self.assertEqual(self.client.post('/api/auth/setup', json=payload).status_code, 403)
        self.assertEqual(self.client.post('/api/auth/setup', headers=headers, data=payload).status_code, 415)
        self.assertEqual(self.client.post('/api/auth/setup', headers={**headers, 'Origin':'https://evil.example'}, json=payload).status_code, 403)
        self.assertEqual(self.client.get('/api/auth/setup', headers={'Host':'evil.example'}).status_code, 403)
        other = TestClient(app.app)
        self.assertEqual(other.post('/api/auth/setup', headers=headers, json=payload).status_code, 403)
        self.assertTrue(self.store.setup_required())

    def test_invalid_input_never_echoes_password_and_does_not_finish_setup(self):
        headers = self.prepare()
        payloads = [dict(password='short', confirmation='short'),
                    dict(password=PASSWORD, confirmation='does not match'),
                    dict(password='x'*129, confirmation='x'*129),
                    dict(password=PASSWORD), dict(password={'secret':PASSWORD}, confirmation=PASSWORD), []]
        for payload in payloads:
            with self.subTest(payload_type=type(payload).__name__):
                response = self.client.post('/api/auth/setup', headers=headers, json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertNotIn(PASSWORD, response.text)
        response = self.client.post('/api/auth/setup', headers={**headers, 'Content-Type':'application/json'}, content='{broken')
        self.assertEqual(response.status_code, 400)
        response = self.client.post('/api/auth/setup', headers={**headers, 'Content-Type':'application/json'}, content=b'x'*8193)
        self.assertEqual(response.status_code, 413)
        self.assertTrue(self.store.setup_required())

    def test_competing_first_setup_has_exactly_one_winner(self):
        barrier = threading.Barrier(2)

        def finish(password):
            barrier.wait()
            try:
                self.store.setup_admin(password, password)
                return password
            except HTTPException as error:
                self.assertEqual(error.status_code, 409)
                return None

        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            results = list(executor.map(finish, (PASSWORD, 'Different test password!')))
        winners = [result for result in results if result]
        self.assertEqual(len(winners), 1)
        self.assertEqual(Store(self.store.root).login('admin', winners[0])[1]['role'], 'admin')


class LegacyMigrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        db = sqlite3.connect(self.root/'access.sqlite3')
        db.execute('''CREATE TABLE accounts (id TEXT PRIMARY KEY, login TEXT UNIQUE NOT NULL, role TEXT NOT NULL,
                      salt TEXT NOT NULL,password TEXT NOT NULL,failures INTEGER DEFAULT 0,blocked_until REAL DEFAULT 0)''')
        self.credentials = []
        for login in ('admin', 'user'):
            salt = 'ab'*16
            password = 'Legacy-test-password-' + login
            db.execute('INSERT INTO accounts(id,login,role,salt,password) VALUES(?,?,?,?,?)',
                       (login+'-id', login, login, salt, password_hash(password, salt)))
            self.credentials.append(dict(login=login, password=password, role=login))
        db.commit()
        db.close()
        (self.root/'initial_accounts.json').write_text(json.dumps(self.credentials), encoding='utf-8')

    def change_password(self, login):
        with closing(sqlite3.connect(self.root/'access.sqlite3')) as db:
            with db:
                db.execute('UPDATE accounts SET password=? WHERE login=?', (password_hash(PASSWORD, 'ab'*16), login))

    def test_generated_admin_requires_setup_default_user_is_retired_and_history_kept(self):
        store = Store(self.root)
        self.assertTrue(store.setup_required())
        self.assertFalse((self.root/'initial_accounts.json').exists())
        self.assertEqual(next(u for u in store.users() if u['login']=='user')['disabled'], 1)
        store.register_case('test-job', 'user-id')
        store.setup_admin(PASSWORD, PASSWORD)
        restarted = Store(self.root)
        self.assertEqual(restarted.case(job_id='test-job')['user_id'], 'user-id')
        self.assertFalse(restarted.setup_required())
        self.assertEqual(len(restarted.users()), 2)
        with self.assertRaises(HTTPException):
            restarted.login('user', self.credentials[1]['password'])
        # Even unblocking the old user cannot restore its retired password.
        restarted.set_disabled('user-id', False, 'admin-id')
        with self.assertRaises(HTTPException):
            restarted.login('user', self.credentials[1]['password'])

    def test_operator_passwords_are_preserved_while_legacy_file_is_deleted(self):
        for login in ('admin', 'user'):
            self.change_password(login)
        store = Store(self.root)
        self.assertFalse(store.setup_required())
        self.assertFalse((self.root/'initial_accounts.json').exists())
        for login in ('admin', 'user'):
            self.assertEqual(store.login(login, PASSWORD)[1]['login'], login)

    def test_missing_legacy_file_never_enables_unauthenticated_reset(self):
        (self.root/'initial_accounts.json').unlink()
        store = Store(self.root)
        self.assertFalse(store.setup_required())
        with self.assertRaises(HTTPException):
            store.setup_admin(PASSWORD, PASSWORD)
        self.assertEqual(store.login('admin', self.credentials[0]['password'])[1]['role'], 'admin')

    def test_corrupt_legacy_file_is_removed_without_resetting_known_credentials(self):
        self.change_password('admin')
        (self.root/'initial_accounts.json').write_text('{broken', encoding='utf-8')
        store = Store(self.root)
        self.assertFalse(store.setup_required())
        self.assertFalse((self.root/'initial_accounts.json').exists())
        self.assertEqual(store.login('admin', PASSWORD)[1]['role'], 'admin')


if __name__ == '__main__':
    unittest.main()

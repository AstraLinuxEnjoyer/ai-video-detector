import copy
import io
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from demo import app
from demo.administration import public_case, pseudo_label
from training.spatial.common import atomic_json


def result(score=.95):
    return dict(status='complete', filename='private-person-name.mp4', video='preview.mp4',
                metadata=dict(width=320, height=240, fps=25., duration=3.),
                frames=[dict(time=0., spatial=score, image='frame_private.jpg')], clips=[],
                summary=dict(spatial=score, temporal=score, spectral=score, combined=score,
                             verdict='suspected' if score >= .9 else 'no_signals',
                             disagreement=False, coverage=dict(motion='complete')))


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for change in (patch.object(app, 'RUNTIME', self.root/'runtime'),
                       patch.object(app, '_access', None), patch.object(app, '_administration', None)):
            change.start(); self.addCleanup(change.stop)
        self.store = app.access_store()
        self.credentials = {role: dict(login=role, password='TestOnlyPassword-' + role + '-2026!')
                            for role in ('admin', 'user')}
        self.store.setup_admin(self.credentials['admin']['password'], self.credentials['admin']['password'])
        self.store.create_user(**self.credentials['user'])
        self.manager = app.administration()
        self.manager.datasets = self.root/'datasets'
        self.manager.datasets.mkdir()

    def client(self, role='user'):
        client = TestClient(app.app)
        response = client.post('/api/auth/login', json={k:self.credentials[role][k] for k in ('login','password')})
        self.assertEqual(response.status_code, 200)
        client.headers['X-CSRF-Token'] = response.json()['csrf']
        return client

    def case(self, owner=None, consent=True):
        job_id = 'a'*32
        self.store.register_case(job_id, owner, consent)
        directory = app.RUNTIME/job_id
        directory.mkdir()
        atomic_json(directory/'status.json', result())
        (directory/'preview.mp4').write_bytes(b'private video')
        return job_id

    def test_anonymous_is_gated(self):
        client = TestClient(app.app)
        self.assertEqual(client.get('/', follow_redirects=False).headers['location'], '/login')
        self.assertEqual(client.get('/admin', follow_redirects=False).status_code, 303)
        self.assertEqual(client.get('/api/admin/checks').status_code, 401)
        self.assertEqual(client.get('/api/jobs/'+'a'*32).status_code, 401)
        self.assertIn('Вход в систему', client.get('/login').text)
        self.assertEqual(client.get('/assets/index.html').status_code,404)
        self.assertEqual(client.get('/assets/admin.html').status_code,404)

    def test_roles_are_server_enforced(self):
        user, admin = self.client(), self.client('admin')
        self.assertEqual(user.get('/api/admin/overview').status_code, 403)
        self.assertEqual(user.get('/admin').status_code, 403)
        self.assertIn('Проверка видео', user.get('/').text)
        self.assertEqual(admin.get('/', follow_redirects=False).headers['location'], '/admin')
        self.assertIn('Панель администратора', admin.get('/admin').text)

    def test_passwords_are_hashed_and_cookie_is_private(self):
        password = self.credentials['user']['password']
        with self.store.connect() as db:
            saved = dict(db.execute("SELECT * FROM accounts WHERE login='user'").fetchone())
        self.assertNotEqual(password, saved['password'])
        self.assertEqual(len(saved['salt']),32)
        response = TestClient(app.app).post('/api/auth/login', json=dict(login='user',password=password))
        cookie = response.headers['set-cookie'].lower()
        self.assertIn('httponly',cookie); self.assertIn('samesite=strict',cookie)

    def test_session_and_csrf_invalidation(self):
        client = self.client()
        csrf = client.headers.pop('X-CSRF-Token')
        self.assertEqual(client.post('/api/auth/logout').status_code,403)
        self.assertEqual(client.post('/api/auth/logout',headers={'X-CSRF-Token':csrf}).status_code,200)
        self.assertEqual(client.get('/api/auth/me').status_code,401)

    def test_ownership_and_admin_no_media(self):
        user, admin = self.client(), self.client('admin')
        user_id = self.store.session(user.cookies.get('digital_trace_session'))['id']
        job_id = self.case(user_id)
        self.assertEqual(user.get('/api/jobs/'+job_id).status_code,200)
        self.assertEqual(user.get('/api/jobs/'+job_id+'/files/preview.mp4').content,b'private video')
        self.assertEqual(admin.get('/api/jobs/'+job_id).status_code,403)
        self.assertEqual(admin.get('/api/jobs/'+job_id+'/files/preview.mp4').status_code,403)
        with self.store.connect() as db:
            db.execute('UPDATE cases SET user_id=? WHERE job_id=?',('another-user',job_id))
        self.assertEqual(user.get('/api/jobs/'+job_id).status_code,404)
        self.assertEqual(user.post('/api/jobs/'+job_id+'/cancel').status_code,404)

    def test_audit_is_allowlisted_and_has_no_identity_or_media(self):
        job_id = self.case('secret-owner')
        payload = self.client('admin').get('/api/admin/checks').json()
        text = json.dumps(payload)
        for secret in ('private-person-name','secret-owner',job_id,'preview.mp4','frame_private','input.video','user_id','filename'):
            self.assertNotIn(secret,text)
        self.assertEqual(payload['total'],1)
        self.assertTrue(payload['cases'][0]['eligible'])
        self.assertEqual(payload['cases'][0]['scores']['spectral'],.95)

    def test_login_throttled(self):
        client = TestClient(app.app)
        for _ in range(5):
            self.assertEqual(client.post('/api/auth/login',json=dict(login='user',password='incorrect')).status_code,401)
        self.assertEqual(client.post('/api/auth/login',json=dict(login='user',password=self.credentials['user']['password'])).status_code,429)

    def test_upload_registers_owner_and_consent(self):
        client = self.client()
        with patch.object(app.service.executor,'submit'):
            response = client.post('/api/jobs',data={'training_consent':'true'},files={'file':('private.mp4',b'video bytes')})
        self.assertEqual(response.status_code,202)
        record = self.store.case(job_id=response.json()['id'])
        self.assertTrue(record['consent'])
        self.assertEqual(record['user_id'],self.store.session(client.cookies.get('digital_trace_session'))['id'])
        app.service.jobs.pop(record['job_id'],None)

    def test_training_requires_both_classes_and_consent(self):
        admin = self.client('admin')
        self.assertEqual(admin.post('/api/admin/training',json={'kind':'spectral'}).status_code,400)
        job_id = self.case(consent=False)
        case_id = self.store.case(job_id=job_id)['case_id']
        self.assertEqual(admin.post('/api/admin/training',json=dict(kind='spectral',case_ids=[case_id],accept_pseudo_labels=True)).status_code,400)
        self.assertEqual(admin.post('/api/admin/training',json=dict(kind='spectral',case_ids=[case_id])).status_code,400)

    def test_user_creation_and_role_boundary(self):
        admin, user = self.client('admin'), self.client()
        self.assertEqual(user.get('/api/admin/users').status_code,403)
        self.assertEqual(user.post('/api/admin/users',json=dict(login='other',password='LongPassword123!')).status_code,403)
        response=admin.post('/api/admin/users',json=dict(login='New_Person',password='LongPassword123!'))
        self.assertEqual(response.status_code,201,response.text)
        self.assertEqual(response.json()['login'],'new_person')
        self.assertEqual(response.json()['role'],'user')
        self.assertNotIn('password',response.json())
        self.assertEqual(admin.post('/api/admin/users',json=dict(login='NEW_PERSON',password='LongPassword123!')).status_code,409)
        self.assertEqual(TestClient(app.app).post('/api/auth/login',json=dict(login='NEW_PERSON',password='LongPassword123!')).status_code,200)
        listing=admin.get('/api/admin/users').json()
        self.assertNotIn('salt',json.dumps(listing));self.assertNotIn('password',json.dumps(listing))

    def test_block_immediately_revokes_sessions_and_unblock_restores_login(self):
        admin,user=self.client('admin'),self.client()
        user_id=self.store.session(user.cookies.get('digital_trace_session'))['id']
        response=admin.post(f'/api/admin/users/{user_id}/block',json=dict(disabled=True))
        self.assertEqual(response.status_code,200)
        self.assertEqual(user.get('/api/auth/me').status_code,401)
        credentials={key:self.credentials['user'][key] for key in ('login','password')}
        self.assertEqual(TestClient(app.app).post('/api/auth/login',json=credentials).status_code,403)
        self.assertEqual(admin.post(f'/api/admin/users/{user_id}/block',json=dict(disabled=False)).status_code,200)
        self.assertEqual(TestClient(app.app).post('/api/auth/login',json=credentials).status_code,200)

    def test_password_reset_revokes_sessions_and_rejects_old_password(self):
        admin,user=self.client('admin'),self.client()
        user_id=self.store.session(user.cookies.get('digital_trace_session'))['id']
        response=admin.post(f'/api/admin/users/{user_id}/password',json=dict(password='ReplacementPassword123!'))
        self.assertEqual(response.status_code,200)
        self.assertEqual(user.get('/api/auth/me').status_code,401)
        login=TestClient(app.app)
        self.assertEqual(login.post('/api/auth/login',json={key:self.credentials['user'][key] for key in ('login','password')}).status_code,401)
        self.assertEqual(login.post('/api/auth/login',json=dict(login='user',password='ReplacementPassword123!')).status_code,200)

    def test_admin_cannot_lock_out_administrator(self):
        admin=self.client('admin')
        user_id=self.store.session(admin.cookies.get('digital_trace_session'))['id']
        self.assertEqual(admin.post(f'/api/admin/users/{user_id}/block',json=dict(disabled=True)).status_code,400)
        self.assertEqual(admin.get('/api/auth/me').status_code,200)

    def test_separate_user_accounts_cannot_read_each_others_media(self):
        admin,user=self.client('admin'),self.client()
        owner=self.store.session(user.cookies.get('digital_trace_session'))['id']
        job_id=self.case(owner)
        admin.post('/api/admin/users',json=dict(login='second_user',password='SecondPassword123!'))
        second=TestClient(app.app)
        response=second.post('/api/auth/login',json=dict(login='second_user',password='SecondPassword123!'))
        self.assertEqual(response.status_code,200)
        self.assertEqual(second.get('/api/jobs/'+job_id).status_code,404)
        self.assertEqual(second.get('/api/jobs/'+job_id+'/files/preview.mp4').status_code,404)
        self.assertEqual(second.get('/api/history').json()['jobs'],[])

    def archive(self, entries):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive:
            for name,content in entries:
                archive.writestr(name,content)
        return stream.getvalue()

    def test_zip_traversal_rejected(self):
        admin = self.client('admin')
        response = admin.post('/api/admin/datasets',files={'file':('test.zip',self.archive([('../escape.mp4',b'private')]))})
        self.assertEqual(response.status_code,400)
        self.assertFalse((self.root/'escape.mp4').exists())
        self.assertEqual(self.manager.dataset_list(),[])

    def test_zip_valid_labels_and_dedup(self):
        admin = self.client('admin')
        payload = self.archive([('real/a.mp4',b'real'),('fake/b.mp4',b'fake')])
        with patch('demo.analysis.probe',return_value=dict(duration=3.,fps=25.,width=64,height=64)):
            response=admin.post('/api/admin/datasets',data={'name':'Dataset'},files={'file':('test.zip',payload)})
        self.assertEqual(response.status_code,201,response.text)
        self.assertEqual(response.json()['real'],1);self.assertEqual(response.json()['fake'],1)
        self.assertNotIn('records',response.json())
        with patch('demo.analysis.probe',return_value={}):
            response=admin.post('/api/admin/datasets',files={'file':('test.zip',self.archive([('real/a.mp4',b'x'),('fake/b.mp4',b'x')]))})
        self.assertEqual(response.status_code,400)

    def test_invalid_model_does_not_replace_active_weights(self):
        before = (app.ROOT/'demo_weights/spectral.json').read_bytes()
        response = self.client('admin').post('/api/admin/models',data={'kind':'spectral'},files={'file':('bad.json',b'{}')})
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(before,(app.ROOT/'demo_weights/spectral.json').read_bytes())

    def test_invalid_neural_weights_leave_manifest_unchanged(self):
        before = (app.ROOT/'demo_weights/manifest.json').read_bytes()
        response = self.client('admin').post('/api/admin/models',data={'kind':'spatial'},files={'file':('bad.pt',b'not a torch model')})
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(before,(app.ROOT/'demo_weights/manifest.json').read_bytes())

    def test_expired_session_is_rejected(self):
        client=self.client()
        with self.store.connect() as db:
            db.execute('UPDATE sessions SET expires=0')
        self.assertEqual(client.get('/api/auth/me').status_code,401)


class SelectionTests(unittest.TestCase):
    def test_only_complete_extreme_agreement_is_eligible(self):
        self.assertEqual(pseudo_label(result(.95)),1)
        self.assertEqual(pseudo_label(result(.05)),0)
        self.assertIsNone(pseudo_label(result(.5)))
        for value in (None,float('nan'),.5):
            data=result();data['summary']['spectral']=value
            self.assertIsNone(pseudo_label(data))
        data=result();data['summary']['coverage']['motion']='partial'
        self.assertIsNone(pseudo_label(data))
        self.assertFalse(public_case(dict(case_id='id',created=1,consent=False),result())['eligible'])

    def test_zero_face_blend_supports_no_face_training(self):
        from training.spectral.model import scores_for
        model=dict(mode='combined',mean=[0.]*30,scale=[1.]*30,weights=[0.]*30,bias=0.)
        score=scores_for(dict(combined=model,full_face=dict(face_weight=0)), 'full_face',
                         [dict(vectors=dict(clean=[0.]*30),face_vectors=dict(clean=[0.]*30))])
        self.assertEqual(float(score[0]),.5)


if __name__ == '__main__':
    unittest.main()

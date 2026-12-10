import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

BACKEND = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

import config
from db.jobs import SqliteJobQueue
from db.projects import ProjectRepository
from db.store import SqliteStore
from services.auth import verify_access_token
from services.object_storage import SupabaseObjectStorage
import jwt


class DurableQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "jobs.db")
        self.queue = SqliteJobQueue(self.path)
        self.owner, self.project = str(uuid4()), str(uuid4())

    def tearDown(self):
        self.tmp.cleanup()

    def enqueue(self, **extra):
        row = {"id": str(uuid4()), "project_id": self.project, "owner_id": self.owner,
               "job_type": "video_ingest", "max_attempts": 3, "params": {},
               "input_bucket": None, "input_path": "input.mp4"}
        row.update(extra)
        self.queue.enqueue(row)
        return row

    def test_concurrent_claims_are_atomic(self):
        rows = [self.enqueue() for _ in range(8)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            claims = list(pool.map(lambda n: self.queue.claim(f"worker-{n}"), range(8)))
        claimed_ids = [job["id"] for job in claims if job]
        self.assertEqual(len(claimed_ids), 8)
        self.assertEqual(len(set(claimed_ids)), 8)
        self.assertEqual(set(claimed_ids), {row["id"] for row in rows})

    def test_retry_and_worker_lease_recovery(self):
        row = self.enqueue()
        job = self.queue.claim("worker-1")
        self.assertEqual(job["attempts"], 1)
        self.assertEqual(self.queue.finish_or_retry(job, "worker-1", "transient"), "QUEUED")
        with self.queue._connect() as db:
            db.execute("update aero3d_jobs set available_at=? where id=?",
                       ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), row["id"]))
        reclaimed = self.queue.claim("worker-2")
        self.assertEqual(reclaimed["id"], row["id"])
        with self.queue._connect() as db:
            db.execute("update aero3d_jobs set lease_expires_at=? where id=?",
                       ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), row["id"]))
        recovered = self.queue.claim("worker-3")
        self.assertEqual(recovered["id"], row["id"])
        self.assertEqual(recovered["attempts"], 3)

    def test_project_repository_is_owner_scoped(self):
        old_root = config.settings.AERO3D_STORAGE_ROOT
        config.settings.AERO3D_STORAGE_ROOT = self.tmp.name
        import db.store as store_module
        old_store = store_module._store
        store_module._store = SqliteStore(os.path.join(self.tmp.name, "docs.db"))
        try:
            repo = ProjectRepository()
            repo.upsert({"id": self.project, "owner_id": self.owner, "filename": "clip.mp4", "status": "QUEUED", "data": {}, "artifacts": []})
            self.assertEqual(repo.get(self.project, self.owner)["filename"], "clip.mp4")
            self.assertIsNone(repo.get(self.project, str(uuid4())))
        finally:
            store_module._store = old_store
            config.settings.AERO3D_STORAGE_ROOT = old_root


class SupabaseJwtTests(unittest.TestCase):
    def test_verifies_claims_and_rejects_wrong_audience(self):
        secret, url = "test-only-signing-secret-with-32-bytes-minimum", "https://sample.supabase.co"
        now = datetime.now(timezone.utc)
        claims = {"sub": str(uuid4()), "aud": "authenticated", "iss": url + "/auth/v1",
                  "iat": now, "exp": now + timedelta(minutes=3)}
        with patch.object(config.settings, "SUPABASE_JWT_SECRET", secret), patch.object(config.settings, "SUPABASE_URL", url):
            token = jwt.encode(claims, secret, algorithm="HS256")
            self.assertEqual(verify_access_token(token), claims["sub"])
            bad = jwt.encode({**claims, "aud": "anon"}, secret, algorithm="HS256")
            with self.assertRaises(ValueError):
                verify_access_token(bad)

    def test_api_requires_bearer_token_when_auth_enabled(self):
        from fastapi.testclient import TestClient
        from main import app
        with patch.object(config.settings, "AUTH_REQUIRED", True):
            client = TestClient(app)
            self.assertEqual(client.get("/api/health").status_code, 200)
            self.assertEqual(client.get("/api/projects").status_code, 401)


class PrivateStorageAdapterTests(unittest.TestCase):
    def test_private_upload_download_and_signed_url(self):
        class Bucket:
            def __init__(self):
                self.uploaded = None

            def upload(self, **kwargs):
                self.uploaded = kwargs

            def create_signed_url(self, path, ttl):
                return {"signedURL": f"https://storage.test/{path}?ttl={ttl}"}

        class Storage:
            def __init__(self):
                self.bucket = Bucket()

            def from_(self, _name):
                return self.bucket

        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "video.mp4")
            with open(source, "wb") as stream:
                stream.write(b"private-video")
            adapter = object.__new__(SupabaseObjectStorage)
            adapter.client = type("Client", (), {"storage": Storage()})()
            adapter.upload_file("private-videos", "p/video.mp4", source)
            self.assertEqual(adapter.client.storage.bucket.uploaded["path"], "p/video.mp4")
            self.assertEqual(adapter.signed_url("private-results", "p/result.ply", 60),
                             "https://storage.test/p/result.ply?ttl=60")

            import httpx
            class Response:
                def raise_for_status(self):
                    pass

                def iter_bytes(self, chunk_size):
                    yield b"restored-video"

            restored = os.path.join(tmp, "restored.mp4")
            with patch.object(config.settings, "SUPABASE_SERVICE_ROLE_KEY", "server-only"):
                with patch("httpx.stream", return_value=nullcontext(Response())):
                    adapter.download_file("private-videos", "p/video.mp4", restored)
            with open(restored, "rb") as stream:
                self.assertEqual(stream.read(), b"restored-video")

    def test_project_restore_downloads_referenced_artifacts_and_rejects_traversal(self):
        from fastapi import HTTPException
        import main
        with tempfile.TemporaryDirectory() as tmp:
            class FakeStorage:
                def download_file(self, _bucket, _path, local_path):
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    with open(local_path, "wb") as stream:
                        stream.write(b"restored")

            with patch.object(main, "STORAGE_DIR", tmp), patch.object(main, "get_object_storage", return_value=FakeStorage()):
                project = {"artifacts": [{"local_path": "videos/project/source.mp4", "bucket": "aero3d-videos", "path": "project/source.mp4"}]}
                main.restore_project_artifacts(project)
                self.assertTrue(os.path.isfile(os.path.join(tmp, "videos", "project", "source.mp4")))
                unsafe = {"artifacts": [{"local_path": "../../outside.mp4", "bucket": "aero3d-videos", "path": "project/source.mp4"}]}
                with self.assertRaises(HTTPException):
                    main.restore_project_artifacts(unsafe)

    def test_generated_artifact_references_are_saved_to_owner_project(self):
        import main
        with tempfile.TemporaryDirectory() as tmp:
            project_id, owner_id = str(uuid4()), str(uuid4())
            roots = {name: os.path.join(tmp, name) for name in ("videos", "frames", "keyframes", "stage04", "trajectories")}
            output_dir = os.path.join(roots["stage04"], project_id)
            os.makedirs(output_dir)
            with open(os.path.join(output_dir, "dense.ply"), "wb") as stream:
                stream.write(b"ply-data")

            class Repo:
                def __init__(self):
                    self.project = {"id": project_id, "owner_id": owner_id, "filename": "flight.mp4",
                                    "status": "COMPLETED", "data": {}, "artifacts": []}

                def get(self, wanted_id, wanted_owner):
                    return self.project if (wanted_id, wanted_owner) == (project_id, owner_id) else None

                def upsert(self, project):
                    self.project = project

            repo = Repo()
            class Storage:
                def upload_file(self, _bucket, _path, _file):
                    return _path

            class Store:
                def insert(self, _collection, _row):
                    return "saved"

            patches = [patch.object(config.settings, "USE_SUPABASE", True),
                       patch.object(config.settings, "SUPABASE_RESULTS_BUCKET", "private-results"),
                       patch.object(main, "STORAGE_DIR", tmp),
                       patch.object(main, "VIDEOS_DIR", roots["videos"]),
                       patch.object(main, "FRAMES_DIR", roots["frames"]),
                       patch.object(main, "KEYFRAMES_DIR", roots["keyframes"]),
                       patch.object(main, "STAGE04_STORAGE", roots["stage04"]),
                       patch.object(main, "TRAJECTORIES_DIR", roots["trajectories"]),
                       patch.object(main, "get_object_storage", return_value=Storage()),
                       patch.object(main, "get_store", return_value=Store()),
                       patch.object(main, "get_project_repository", return_value=repo)]
            for item in patches:
                item.start()
            try:
                artifacts = main._persist_project_artifacts(project_id, owner_id)
                self.assertEqual(len(artifacts), 1)
                self.assertEqual(artifacts[0]["path"], f"{project_id}/dense.ply")
                self.assertEqual(repo.project["artifacts"][0]["id"], artifacts[0]["id"])
            finally:
                for item in reversed(patches):
                    item.stop()


if __name__ == "__main__":
    unittest.main()

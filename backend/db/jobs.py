"""Durable Supabase job queue with atomic PostgreSQL claims; SQLite queue for local development."""
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from config import settings
from services.supabase_client import create_supabase_client


def _iso(value: Optional[datetime] = None) -> str:
    return (value or datetime.now(timezone.utc)).isoformat()


class SqliteJobQueue:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.lock = threading.RLock()
        with self._connect() as db:
            db.execute("""create table if not exists aero3d_jobs (
                id text primary key, project_id text not null, owner_id text not null,
                job_type text not null, status text not null, stage text not null,
                progress text not null, attempts integer not null, max_attempts integer not null,
                available_at text not null, lease_expires_at text, worker_id text,
                input_bucket text, input_path text, params text not null,
                result text, error text, created_at text not null, updated_at text not null)""")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _decode(row):
        if not row:
            return None
        item = dict(row)
        for key in ("progress", "params", "result"):
            item[key] = json.loads(item[key]) if item[key] else None
        return item

    def enqueue(self, job: Dict[str, Any]):
        job = {**job, "created_at": _iso(), "updated_at": _iso(), "available_at": _iso()}
        with self.lock, self._connect() as db:
            db.execute("""insert into aero3d_jobs values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (job["id"], job["project_id"], job["owner_id"], job["job_type"], "QUEUED",
                        "queued", "{}", 0, job["max_attempts"], job["available_at"], None, None,
                        job["input_bucket"], job["input_path"], json.dumps(job.get("params") or {}),
                        None, None, job["created_at"], job["updated_at"]))
        return job["id"]

    def claim(self, worker_id: str):
        now = datetime.now(timezone.utc)
        with self.lock, self._connect() as db:
            db.execute("begin immediate")
            db.execute("""update aero3d_jobs set status='FAILED', worker_id=null, lease_expires_at=null,
                       stage='worker_lease_expired_max_attempts', error=coalesce(error, 'Worker lease expired after maximum attempts.'), updated_at=?
                       where status='PROCESSING' and lease_expires_at < ? and attempts>=max_attempts""", (_iso(now), _iso(now)))
            db.execute("""update aero3d_jobs set status='QUEUED', worker_id=null, lease_expires_at=null,
                       available_at=?, stage='recovered_after_worker_lease_expired', updated_at=?
                       where status='PROCESSING' and lease_expires_at < ?""", (_iso(now), _iso(now), _iso(now)))
            row = db.execute("select * from aero3d_jobs where status='QUEUED' and available_at<=? and attempts<max_attempts order by created_at limit 1", (_iso(now),)).fetchone()
            if not row:
                db.commit()
                return None
            job_id = row["id"]
            lease = _iso(now + timedelta(seconds=settings.JOB_LEASE_SECONDS))
            db.execute("update aero3d_jobs set status='PROCESSING', worker_id=?, attempts=attempts+1, lease_expires_at=?, stage='starting', updated_at=? where id=?",
                       (worker_id, lease, _iso(now), job_id))
            claimed = db.execute("select * from aero3d_jobs where id=?", (job_id,)).fetchone()
            db.commit()
            return self._decode(claimed)

    def update(self, job_id: str, worker_id: str, **fields):
        allowed = {"status", "stage", "progress", "result", "error", "input_bucket", "input_path"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        now = datetime.now(timezone.utc)
        fields.update({"lease_expires_at": _iso(now + timedelta(seconds=settings.JOB_LEASE_SECONDS)), "updated_at": _iso(now)})
        values, params = [], []
        for key, value in fields.items():
            if key in {"progress", "result"}:
                value = json.dumps(value) if value is not None else None
            values.append(f"{key}=?")
            params.append(value)
        params.extend([job_id, worker_id])
        with self.lock, self._connect() as db:
            cursor = db.execute(f"update aero3d_jobs set {','.join(values)} where id=? and worker_id=?", params)
            return cursor.rowcount == 1

    def finish_or_retry(self, job: Dict[str, Any], worker_id: str, error: str):
        now = datetime.now(timezone.utc)
        retry = job["attempts"] < job["max_attempts"]
        status = "QUEUED" if retry else "FAILED"
        delay = min(300, 2 ** job["attempts"]) if retry else 0
        available = _iso(now + timedelta(seconds=delay))
        with self.lock, self._connect() as db:
            db.execute("""update aero3d_jobs set status=?, stage=?,
                       error=?, worker_id=null, lease_expires_at=null, available_at=?, updated_at=?
                       where id=? and worker_id=?""", (status, "retry_wait" if retry else "failed", error[:2000], available, _iso(now), job["id"], worker_id))
        return status

    def get(self, job_id: str, owner_id: Optional[str] = None):
        query = "select * from aero3d_jobs where id=?"
        params = [job_id]
        if owner_id:
            query += " and owner_id=?"
            params.append(owner_id)
        with self.lock, self._connect() as db:
            return self._decode(db.execute(query, params).fetchone())

    def cancel(self, job_id: str, owner_id: str):
        with self.lock, self._connect() as db:
            cursor = db.execute("update aero3d_jobs set status='CANCELLED', stage='cancelled', updated_at=? where id=? and owner_id=? and status='QUEUED'",
                                (_iso(), job_id, owner_id))
            return cursor.rowcount == 1


class SupabaseJobQueue:
    def __init__(self):
        if not (settings.SUPABASE_URL and settings.SUPABASE_SERVICE_ROLE_KEY):
            raise RuntimeError("Supabase job queue requires backend service credentials")
        self.client = create_supabase_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
        self.table = "aero3d_jobs"

    def enqueue(self, job: Dict[str, Any]):
        row = {**job, "status": "QUEUED", "stage": "queued", "progress": {}, "attempts": 0,
               "max_attempts": job.get("max_attempts", settings.JOB_MAX_ATTEMPTS), "params": job.get("params") or {}}
        self.client.table(self.table).insert(row).execute()
        return job["id"]

    def claim(self, worker_id: str):
        result = self.client.rpc("aero3d_claim_job", {"p_worker_id": worker_id,
                                    "p_lease_seconds": settings.JOB_LEASE_SECONDS}).execute()
        rows = result.data or []
        return rows[0] if rows else None

    def update(self, job_id: str, worker_id: str, **fields):
        fields.update({"lease_expires_at": _iso(datetime.now(timezone.utc) + timedelta(seconds=settings.JOB_LEASE_SECONDS)),
                       "updated_at": _iso()})
        result = (self.client.table(self.table).update(fields).eq("id", job_id)
                  .eq("worker_id", worker_id).execute())
        return bool(result.data)

    def finish_or_retry(self, job: Dict[str, Any], worker_id: str, error: str):
        now = datetime.now(timezone.utc)
        retry = int(job["attempts"]) < int(job["max_attempts"])
        delay = min(300, 2 ** int(job["attempts"])) if retry else 0
        fields = {"status": "QUEUED" if retry else "FAILED", "stage": "retry_wait" if retry else "failed",
                  "error": error[:2000], "worker_id": None, "lease_expires_at": None,
                  "available_at": _iso(now + timedelta(seconds=delay)), "updated_at": _iso(now)}
        self.client.table(self.table).update(fields).eq("id", job["id"]).eq("worker_id", worker_id).execute()
        return fields["status"]

    def get(self, job_id: str, owner_id: Optional[str] = None):
        query = self.client.table(self.table).select("*").eq("id", job_id)
        if owner_id:
            query = query.eq("owner_id", owner_id)
        rows = query.limit(1).execute().data or []
        return rows[0] if rows else None

    def cancel(self, job_id: str, owner_id: str):
        result = (self.client.table(self.table).update({"status": "CANCELLED", "stage": "cancelled", "updated_at": _iso()})
                  .eq("id", job_id).eq("owner_id", owner_id).eq("status", "QUEUED").execute())
        return bool(result.data)


_queue = None


def get_job_queue():
    global _queue
    if _queue is None:
        if settings.USE_SUPABASE:
            _queue = SupabaseJobQueue()
        elif not settings.production:
            _queue = SqliteJobQueue(os.path.join(settings.STORAGE_ROOT, "aero3d.db"))
        else:
            raise RuntimeError("Production jobs require Supabase")
    return _queue

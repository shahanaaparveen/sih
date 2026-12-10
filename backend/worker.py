"""Render background worker for durable Supabase jobs (SQLite is local-development only)."""
import os
import threading
import time
import uuid

from db.jobs import get_job_queue
from db.projects import get_project_repository
from main import (STORAGE_DIR, execute_queued_stage04_job, execute_queued_video_job,
                  get_object_storage, logger)
from services.video_processor import get_current_progress, pipeline_progress
from config import settings


def _set_project_status(job, status, error=None):
    repo = get_project_repository()
    project = repo.get(job["project_id"], job["owner_id"])
    if not project:
        return
    project["status"] = project.get("status") if job.get("job_type") == "stage04" else status
    project["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data = project.setdefault("data", {})
    if job.get("job_type") == "stage04":
        data["stage04_status"] = status
        data["stage04_error"] = error
    else:
        data.update({"status": status, "error": error})
    repo.upsert(project)


def process_one(queue, worker_id):
    job = queue.claim(worker_id)
    if not job:
        return False
    job_id, project_id = job["id"], job["project_id"]
    params = job.get("params") or {}
    local_path = os.path.join(STORAGE_DIR, params["local_path"]) if job.get("job_type") == "video_ingest" else ""
    if local_path:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
    monitor_stop = threading.Event()
    monitor = None
    progress_lock = threading.Lock()
    heartbeat_state = {"stage": "starting", "progress": {"status": "PROCESSING", "stage": "starting"}}

    def set_heartbeat(stage, progress):
        with progress_lock:
            heartbeat_state["stage"] = stage
            heartbeat_state["progress"] = progress

    def monitor_progress():
        interval = max(1.0, min(30.0, settings.JOB_LEASE_SECONDS / 3))
        while not monitor_stop.wait(interval):
            if job.get("job_type") == "video_ingest":
                snapshot = get_current_progress()
                set_heartbeat(snapshot.get("stage") or "processing", {
                    "status": snapshot.get("status"), "percent": snapshot.get("percent"),
                    "current_frame": snapshot.get("current_frame"),
                    "total_frames": snapshot.get("total_frames"),
                    "stage": snapshot.get("stage"), "message": snapshot.get("message")})
            with progress_lock:
                current = dict(heartbeat_state)
            queue.update(job_id, worker_id, stage=current["stage"], progress=current["progress"])

    def stop_monitor():
        monitor_stop.set()
        if monitor and monitor.is_alive():
            monitor.join(timeout=3)

    try:
        _set_project_status(job, "PROCESSING")
        monitor = threading.Thread(target=monitor_progress, daemon=True)
        monitor.start()
        if job.get("job_type") == "video_ingest":
            if job.get("input_bucket"):
                queue.update(job_id, worker_id, stage="downloading_input", progress={"status": "PROCESSING", "stage": "Downloading source video"})
                get_object_storage().download_file(job["input_bucket"], job["input_path"], local_path)
            elif not os.path.isfile(local_path):
                local_path = job.get("input_path") or ""
                if not local_path or not os.path.isfile(local_path):
                    raise FileNotFoundError("Queued input video is unavailable")
            pipeline_progress.update({"status": "IDLE", "percent": 0, "current_frame": 0, "total_frames": 0,
                                      "stage": "Waiting for worker", "message": ""})
            results = execute_queued_video_job(job, local_path)
            final_progress = get_current_progress()
            result_data = {"project_id": project_id, "filename": results["filename"]}
            progress = {"status": "COMPLETED", "percent": final_progress.get("percent"),
                        "current_frame": final_progress.get("current_frame"),
                        "total_frames": final_progress.get("total_frames"),
                        "stage": final_progress.get("stage")}
        elif job.get("job_type") == "stage04":
            def stage_progress(stage, message):
                progress = {"status": "PROCESSING", "stage": stage, "message": message}
                set_heartbeat(stage, progress)
                queue.update(job_id, worker_id, stage=stage, progress=progress)
            summary = execute_queued_stage04_job(job, stage_progress)
            result_data = {"project_id": project_id, "summary": summary}
            progress = {"status": "COMPLETED", "stage": "Stage 04 completed"}
        else:
            raise RuntimeError(f"Unsupported background job type: {job.get('job_type')}")
        stop_monitor()
        queue.update(job_id, worker_id, status="COMPLETED", stage="completed", error=None,
                     progress=progress, result=result_data)
        _set_project_status(job, "COMPLETED")
    except Exception as exc:
        stop_monitor()
        logger.exception("Durable video job failed", extra={"project_id": project_id, "job_id": job_id})
        status = queue.finish_or_retry(job, worker_id, f"{type(exc).__name__}: {exc}")
        _set_project_status(job, status, "Processing failed; check the worker logs.")
        if status == "FAILED":
            try:
                os.remove(local_path)
            except OSError:
                pass
    finally:
        stop_monitor()
    return True


def main():
    if settings.production and not settings.USE_SUPABASE:
        raise RuntimeError("The production worker requires Supabase PostgreSQL and Storage")
    queue = get_job_queue()
    worker_id = f"{os.getenv('RENDER_INSTANCE_ID', 'local')}-{uuid.uuid4()}"
    logger.info("Aero3D worker started", extra={"worker_id": worker_id})
    once = os.getenv("AERO3D_WORKER_ONCE", "false").lower() == "true"
    while True:
        did_work = process_one(queue, worker_id)
        if once:
            return
        if not did_work:
            time.sleep(max(0.5, settings.JOB_POLL_SECONDS))


if __name__ == "__main__":
    main()

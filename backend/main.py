import os
import sys
import json
import shutil
import threading
import logging
import uuid
from datetime import datetime
from typing import Optional, Dict, Any, List

# Windows console UTF-8 fix
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Query, HTTPException, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Path Configuration
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from config import settings
from db.store import get_store
from db.jobs import get_job_queue
from db.projects import get_project_repository
from services.auth import verify_access_token
from services.video_processor import (process_video_pipeline, get_video_metadata, get_current_progress, project_slug,
                                      KEYFRAME_MODES, DEFAULT_KEYFRAME_MODE)
from services import stage04 as stage04_service
from services import sfm_local
from services import fusion
from services import georef
from services import exporter
from services import confidence
from services import meshing
from services.object_storage import get_object_storage

STORAGE_DIR = settings.STORAGE_ROOT
VIDEOS_DIR = os.path.join(STORAGE_DIR, "videos")
FRAMES_DIR = os.path.join(STORAGE_DIR, "frames")
KEYFRAMES_DIR = os.path.join(STORAGE_DIR, "keyframes")
TRAJECTORIES_DIR = os.path.join(STORAGE_DIR, "trajectories")
STAGE04_STORAGE = os.path.join(STORAGE_DIR, "stage04")

for d in [VIDEOS_DIR, FRAMES_DIR, KEYFRAMES_DIR, TRAJECTORIES_DIR, STAGE04_STORAGE]:
    os.makedirs(d, exist_ok=True)

logger = logging.getLogger("aero3d.api")


def _persist_project_artifacts(slug: str, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Upload durable project inputs and outputs before declaring the operation complete."""
    if not settings.USE_SUPABASE:
        if settings.production:
            raise RuntimeError("Persistent Supabase storage is required in production")
        return []
    storage = get_object_storage()
    uploaded = []
    # Project-scoped working outputs. The shared flat compatibility folders are excluded.
    roots = [os.path.join(VIDEOS_DIR, slug), os.path.join(FRAMES_DIR, slug), os.path.join(KEYFRAMES_DIR, slug),
             os.path.join(STAGE04_STORAGE, slug), os.path.join(TRAJECTORIES_DIR, f"{slug}.json")]
    if latest_results and latest_results.get("project_slug", project_slug(latest_results.get("filename", ""))) == slug:
        results_cache = get_project_cache_path(latest_results.get("filename", ""), slug)
        if os.path.isfile(results_cache):
            roots.append(results_cache)
    for root in roots:
        if os.path.isfile(root):
            files = [root]
            relbase = os.path.dirname(root)
        elif os.path.isdir(root):
            relbase = root
            files = [os.path.join(parent, name) for parent, _, names in os.walk(root) for name in names]
        else:
            continue
        for local_path in files:
            rel = os.path.relpath(local_path, relbase).replace(os.sep, "/")
            object_path = f"{slug}/{rel}"
            storage.upload_file(settings.SUPABASE_RESULTS_BUCKET, object_path, local_path)
            uploaded.append({"bucket": settings.SUPABASE_RESULTS_BUCKET, "path": object_path,
                             "kind": "artifact", "size": os.path.getsize(local_path),
                             "local_path": os.path.relpath(local_path, STORAGE_DIR).replace(os.sep, "/")})

    store = get_store()
    for artifact in uploaded:
        artifact_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{artifact['bucket']}/{artifact['path']}"))
        artifact["id"] = artifact_id
        store.insert("artifacts", {"id": artifact_id, "project_id": slug, **artifact})
    owner_id = owner_id or (latest_results or {}).get("owner_id")
    if owner_id:
        project_repo = get_project_repository()
        project = project_repo.get(slug, owner_id)
        if project:
            project["artifacts"] = uploaded
            project_repo.upsert(project)
    return uploaded


def _persist_video_input(slug: str, video_path: str) -> None:
    if not settings.USE_SUPABASE:
        if settings.production:
            raise RuntimeError("Persistent Supabase storage is required in production")
        return
    object_path = f"{slug}/{os.path.basename(video_path)}"
    get_object_storage().upload_file(settings.SUPABASE_VIDEO_BUCKET, object_path, video_path)
    artifact_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{settings.SUPABASE_VIDEO_BUCKET}/{object_path}"))
    get_store().insert("artifacts", {"id": artifact_id, "project_id": slug,
                                      "bucket": settings.SUPABASE_VIDEO_BUCKET, "path": object_path,
                                      "kind": "video", "size": os.path.getsize(video_path),
                                      "local_path": os.path.relpath(video_path, STORAGE_DIR).replace(os.sep, "/")})


def restore_project_artifacts(project: Dict[str, Any]) -> None:
    """Restore an owner's private project files from Supabase into the configured working root."""
    for artifact in project.get("artifacts") or []:
        local_rel = artifact.get("local_path")
        bucket, object_path = artifact.get("bucket"), artifact.get("path")
        if not (local_rel and bucket and object_path):
            continue
        local_path = os.path.abspath(os.path.join(STORAGE_DIR, local_rel))
        if os.path.commonpath([os.path.abspath(STORAGE_DIR), local_path]) != os.path.abspath(STORAGE_DIR):
            raise HTTPException(status_code=400, detail="Invalid artifact reference.")
        if not os.path.isfile(local_path):
            get_object_storage().download_file(bucket, object_path, local_path)


def _processing_dependencies():
    import importlib.util
    return {"ffmpeg": shutil.which("ffmpeg") is not None,
            "colmap_binary": shutil.which("colmap") is not None,
            "pycolmap": importlib.util.find_spec("pycolmap") is not None,
            "torch": importlib.util.find_spec("torch") is not None,
            "open3d": importlib.util.find_spec("open3d") is not None}

STORAGE_CONFIG = {
    "videos": VIDEOS_DIR,
    "frames": FRAMES_DIR,
    "keyframes": KEYFRAMES_DIR,
    "trajectories": TRAJECTORIES_DIR
}

# FastAPI App
app = FastAPI(
    title="Aero3D Video Processing API",
    description="FastAPI Backend for single-pass drone video processing, frame extraction, keyframe selection, and camera trajectory",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def authenticate_api_requests(request: Request, call_next):
    path = request.url.path
    if not path.startswith("/api/") or path in {"/api/health", "/api/ready"} or request.method == "OPTIONS":
        return await call_next(request)
    if not settings.AUTH_REQUIRED and not settings.production:
        request.state.user_id = "local-user"
    else:
        authorization = request.headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            return JSONResponse(status_code=401, content={"detail": "Sign in to access Aero3D."})
        try:
            request.state.user_id = verify_access_token(token)
        except ValueError:
            return JSONResponse(status_code=401, content={"detail": "Invalid or expired access token."})

    project_id = request.query_params.get("project_id")
    if not project_id and path.startswith("/api/projects/"):
        parts = path.split("/")
        if len(parts) > 3 and parts[3] not in {"select", ""}:
            project_id = parts[3]
    if project_id:
        project = get_project_repository().get(project_id, request.state.user_id)
        if not project:
            return JSONResponse(status_code=404, content={"detail": "Project not found."})
        request.state.project = project
        if (latest_results and latest_results.get("project_id") != project_id and
                path != "/api/projects/select" and not path.startswith("/api/jobs/") and
                path != "/api/projects" and not path.endswith("/url")):
            return JSONResponse(status_code=409, content={"detail": "This API process has another project active. Select this project again and retry."})
    elif path in {"/api/projects", "/api/telemetry", "/api/pipeline/job", "/api/pipeline/jobs", "/api/process-video", "/api/video/upload"} or path.startswith("/api/jobs/"):
        pass
    elif latest_results and latest_results.get("project_id"):
        if latest_results.get("owner_id") != request.state.user_id:
            return JSONResponse(status_code=404, content={"detail": "Project not found."})
    elif path not in {"/api/projects", "/api/telemetry", "/api/pipeline/job", "/api/pipeline/jobs", "/api/process-video", "/api/video/upload"} and not path.startswith("/api/jobs/"):
        return JSONResponse(status_code=404, content={"detail": "Select a project first."})
    return await call_next(request)


@app.middleware("http")
async def revalidate_frontend(request: Request, call_next):
    """Always revalidate the frontend so edits to index.html / assets are never served stale from cache."""
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/assets") or path.endswith((".html", ".js", ".css")):
        resp.headers["Cache-Control"] = "no-cache"
    return resp

# Document store (SQLite by default, Supabase when configured). See db/store.py.
DB_NAME = "aero3d_db"

# In-memory and disk cache for current video pipeline state
CACHE_FILE = os.path.join(STORAGE_DIR, "latest_pipeline_results.json")
latest_results: Optional[Dict[str, Any]] = None

def get_project_cache_path(filename: str, project_id: Optional[str] = None) -> str:
    safe_name = "".join(c for c in filename if c.isalnum() or c in "._- ")
    return os.path.join(STORAGE_DIR, f"results_{project_id or safe_name}.json")

def load_cached_results():
    global latest_results
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                latest_results = json.load(f)
                fname = latest_results.get("filename")
                print(f"[CACHE] Loaded latest results for {fname}")
                if fname:
                    p_path = get_project_cache_path(fname, latest_results.get("project_id"))
                    if not os.path.exists(p_path):
                        with open(p_path, "w", encoding="utf-8") as pf:
                            json.dump(latest_results, pf, indent=2)
        except Exception as e:
            print(f"[CACHE ERROR] {e}")

load_cached_results()

def save_cached_results(data: Dict[str, Any]):
    global latest_results
    latest_results = data
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        fname = data.get("filename")
        if fname:
            p_path = get_project_cache_path(fname, data.get("project_id"))
            with open(p_path, "w", encoding="utf-8") as pf:
                json.dump(data, pf, indent=2)
    except Exception as e:
        print(f"[CACHE ERROR] {e}")


# ==========================================
# ACTIVE PROJECT HELPERS (frames/keyframes are stored per project)
# ==========================================

# Only one video may be processed at a time (pipeline progress is a single global tracker)
PIPELINE_LOCK = threading.Lock()

# Stage 04 (local pose + depth) also runs one at a time; its progress is a single global tracker.
STAGE04_LOCK = threading.Lock()
stage04_progress: Dict[str, Any] = {"status": "IDLE", "stage": "", "message": "", "project": None}

def _active_slug() -> Optional[str]:
    if latest_results:
        if latest_results.get("project_slug"):
            return latest_results["project_slug"]
        if latest_results.get("filename"):
            return project_slug(latest_results["filename"])
    return None

def active_frames_dir() -> str:
    slug = _active_slug()
    per_project = os.path.join(FRAMES_DIR, slug) if slug else None
    # Results cached before per-project storage keep their frames directly in FRAMES_DIR
    return per_project if per_project and os.path.isdir(per_project) else FRAMES_DIR

def active_keyframes_dir() -> str:
    slug = _active_slug()
    per_project = os.path.join(KEYFRAMES_DIR, slug) if slug else None
    return per_project if per_project and os.path.isdir(per_project) else KEYFRAMES_DIR

def active_video_path() -> Optional[str]:
    if not (latest_results and latest_results.get("filename")):
        return None
    safe_name = "".join(c for c in latest_results["filename"] if c.isalnum() or c in "._- ")
    project_id = latest_results.get("project_id")
    if project_id:
        scoped = os.path.join(VIDEOS_DIR, project_id, safe_name)
        if os.path.isfile(scoped):
            return scoped
    for base in (VIDEOS_DIR, os.path.join(PROJECT_ROOT, "uploads")):
        candidate = os.path.join(base, safe_name)
        if os.path.isfile(candidate):
            return candidate
    return None

def load_frame(frame_index: int) -> Optional[np.ndarray]:
    """
    Loads a frame of the active project: from its stored JPEG, else straight from the source video.
    """
    stored = os.path.join(active_frames_dir(), f"frame_{frame_index:04d}.jpg")
    if os.path.exists(stored):
        img = cv2.imread(stored)
        if img is not None:
            return img
    video = active_video_path()
    if video:
        cap = cv2.VideoCapture(video)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, img = cap.read()
            return img if ok else None
        finally:
            cap.release()
    return None

# ==========================================
# 1. VIDEO PROCESSING API
# ==========================================

@app.post("/api/process-video")
def process_video_endpoint(
    request: Request,
    video: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
    sharpness_threshold: float = 100.0,
    similarity_threshold: float = 0.95,
    keyframe_mode: str = DEFAULT_KEYFRAME_MODE
):
    """
    Accepts video upload (multipart/form-data) and runs the complete Colab pipeline:
    - Extracts EVERY frame
    - Calculates metadata
    - Calculates Laplacian sharpness score for every frame
    - Filters sharp frames
    - Performs visual redundancy filtering & saves keyframes
    - Calculates camera trajectory using ALL extracted frames
    - Returns structured results
    """
    upload_file = video or file
    if not upload_file or not upload_file.filename:
        raise HTTPException(status_code=400, detail="No video file provided in multipart/form-data.")
    ext = os.path.splitext(upload_file.filename)[1].lower()
    if ext not in settings.ALLOWED_VIDEO_EXT:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported file type '{ext}'. Allowed: {settings.ALLOWED_VIDEO_EXT}.")
    if keyframe_mode not in KEYFRAME_MODES:
        raise HTTPException(status_code=400, detail=f"keyframe_mode must be one of {list(KEYFRAME_MODES)}.")

    return _enqueue_uploaded_video(upload_file, request.state.user_id, sharpness_threshold,
                                   similarity_threshold, keyframe_mode)


def _silent_remove(path: str):
    try:
        os.remove(path)
    except OSError:
        pass


def _clean_upload_name(filename: str) -> str:
    """Single sanitizer for every uploaded filename: drop any directory parts (basename), then keep
    only safe characters. Prevents path traversal from a crafted filename."""
    base = os.path.basename(filename or "")
    cleaned = "".join(c for c in base if c.isalnum() or c in "._- ").strip()
    return cleaned or "upload"


def _save_upload_limited(upload_file: UploadFile, target_path: str, max_bytes: int) -> int:
    """Stream an upload to disk, aborting once it passes max_bytes so a huge POST cannot fill the disk."""
    written = 0
    try:
        with open(target_path, "wb") as buffer:
            while True:
                chunk = upload_file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(status_code=413,
                                        detail=f"Upload exceeds the {settings.MAX_UPLOAD_MB} MB limit.")
                buffer.write(chunk)
    except HTTPException:
        _silent_remove(target_path)
        raise
    except Exception:
        _silent_remove(target_path)
        raise HTTPException(status_code=500, detail="Failed to save upload.")
    return written


def _enqueue_uploaded_video(upload_file: UploadFile, owner_id: str, sharpness_threshold: float,
                            similarity_threshold: float, keyframe_mode: str):
    filename = _clean_upload_name(upload_file.filename)
    project_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    local_path = os.path.join(VIDEOS_DIR, project_id, filename)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    size = _save_upload_limited(upload_file, local_path, settings.MAX_UPLOAD_BYTES)
    bucket = settings.SUPABASE_VIDEO_BUCKET if settings.USE_SUPABASE else None
    input_path = f"{project_id}/{filename}" if bucket else local_path
    try:
        if bucket:
            get_object_storage().upload_file(bucket, input_path, local_path)
        elif settings.production:
            raise RuntimeError("Production video uploads require private Supabase Storage")

        artifact = {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{bucket or 'local'}/{input_path}")),
                    "bucket": bucket, "path": input_path if bucket else None,
                    "local_path": os.path.relpath(local_path, STORAGE_DIR).replace(os.sep, "/"),
                    "kind": "video", "size": size}
        project = {"id": project_id, "owner_id": owner_id, "filename": filename,
                   "status": "QUEUED", "data": {"project_id": project_id, "project_slug": project_id,
                   "owner_id": owner_id, "filename": filename, "success": False},
                   "artifacts": [artifact]}
        get_project_repository().upsert(project)
        get_job_queue().enqueue({"id": job_id, "project_id": project_id, "owner_id": owner_id,
                                 "job_type": "video_ingest", "input_bucket": bucket,
                                 "input_path": input_path, "max_attempts": settings.JOB_MAX_ATTEMPTS,
                                 "params": {"filename": filename, "local_path": artifact["local_path"],
                                            "sharpness_threshold": sharpness_threshold,
                                            "similarity_threshold": similarity_threshold,
                                            "keyframe_mode": keyframe_mode}})
    except Exception:
        _silent_remove(local_path)
        shutil.rmtree(os.path.dirname(local_path), ignore_errors=True)
        logger.exception("Unable to queue video processing", extra={"project_id": project_id, "job_id": job_id})
        raise HTTPException(status_code=503, detail="Video could not be queued. Check storage and database readiness.")
    return JSONResponse(status_code=202, content={"success": True, "job_id": job_id,
                          "project_id": project_id, "filename": filename, "status": "QUEUED"})


def _process_uploaded_video(upload_file: UploadFile, sharpness_threshold: float, similarity_threshold: float,
                            keyframe_mode: str):
    clean_filename = _clean_upload_name(upload_file.filename)
    target_path = os.path.join(VIDEOS_DIR, clean_filename)
    size = _save_upload_limited(upload_file, target_path, settings.MAX_UPLOAD_BYTES)
    slug = project_slug(clean_filename)
    print(f"[API] Uploaded video saved: {target_path} ({size} bytes)")

    # Execute full pipeline
    try:
        _persist_video_input(slug, target_path)
        results = process_video_pipeline(
            video_path=target_path,
            filename=clean_filename,
            storage_dirs=STORAGE_CONFIG,
            sharpness_threshold=sharpness_threshold,
            similarity_threshold=similarity_threshold,
            keyframe_mode=keyframe_mode
        )
        slug = results.get("project_slug") or project_slug(clean_filename)
        save_cached_results(results)
        _persist_project_artifacts(slug)

        # Record the run to the document store
        try:
            get_store().insert("pipeline_jobs", {
                "job_id": f"JOB-{int(datetime.utcnow().timestamp())}",
                "filename": clean_filename,
                "total_frames": results["total_frames"],
                "sharp_frames": results["number_of_sharp_frames"],
                "keyframes": results["number_of_final_keyframes"],
                "trajectory_points": results["trajectory_points"],
                "resolution": results["resolution"],
                "fps": results["fps"]
            })
        except Exception as e:
            print(f"[DB LOG ERROR] {e}")

        return JSONResponse(status_code=200, content=results)

    except Exception as e:
        logger.exception("Video processing failed", extra={"project_id": project_slug(clean_filename)})
        # A failed run must not leave an unprocessable file behind as a phantom "READY" project
        try:
            os.remove(target_path)
        except OSError:
            pass
        for base in (FRAMES_DIR, KEYFRAMES_DIR):
            shutil.rmtree(os.path.join(base, project_slug(clean_filename)), ignore_errors=True)
        raise HTTPException(status_code=500, detail="Video processing failed. Check backend logs.")


def execute_queued_video_job(job: Dict[str, Any], video_path: str) -> Dict[str, Any]:
    """Run the existing single-pass video pipeline for a claimed durable job."""
    params = job.get("params") or {}
    project_id = job["project_id"]
    results = process_video_pipeline(
        video_path=video_path, filename=params["filename"], storage_dirs=STORAGE_CONFIG,
        sharpness_threshold=float(params.get("sharpness_threshold", 100.0)),
        similarity_threshold=float(params.get("similarity_threshold", 0.95)),
        keyframe_mode=params.get("keyframe_mode", DEFAULT_KEYFRAME_MODE), project_id=project_id)
    results["project_id"] = project_id
    results["owner_id"] = job["owner_id"]
    save_cached_results(results)
    artifacts = _persist_project_artifacts(project_id, job["owner_id"])
    get_project_repository().upsert({"id": project_id, "owner_id": job["owner_id"],
        "filename": results["filename"], "status": "COMPLETED", "data": results,
        "artifacts": artifacts})
    return results


def execute_queued_stage04_job(job: Dict[str, Any], progress_callback) -> Dict[str, Any]:
    project = get_project_repository().get(job["project_id"], job["owner_id"])
    if not project:
        raise FileNotFoundError("Project metadata is unavailable")
    restore_project_artifacts(project)
    results = project.get("data") or {}
    if not results.get("keyframes"):
        raise RuntimeError("Project has no processed keyframes")
    slug = job["project_id"]
    params = job.get("params") or {}
    summary = sfm_local.run_local_stage04(
        results, _project_keyframes_dir(slug), _project_frames_dir(slug), _stage04_dir(slug), slug,
        device=params.get("device", "cpu"), matcher=params.get("matcher", "auto"),
        run_depth=bool(params.get("run_depth", True)), num_threads=params.get("num_threads") or None,
        max_features=int(params.get("max_features", 3072)), progress=progress_callback)
    results["stage04_summary"] = summary
    results["stage04_status"] = "COMPLETED"
    save_cached_results(results)
    artifacts = _persist_project_artifacts(slug, job["owner_id"])
    get_project_repository().upsert({"id": slug, "owner_id": job["owner_id"],
        "filename": results["filename"], "status": "COMPLETED", "data": results,
        "artifacts": artifacts})
    return summary

@app.get("/api/progress")
async def get_pipeline_progress():
    """
    Returns live progress of video processing pipeline.
    """
    return get_current_progress()

# Backward-compatible upload endpoint
@app.post("/api/video/upload")
def legacy_upload_video(
    request: Request,
    video: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None)
):
    return process_video_endpoint(request=request, video=video, file=file)

# ==========================================
# 2. FRAME & KEYFRAME ACCESS ENDPOINTS
# ==========================================

@app.get("/api/frames/{frame_index}")
async def get_frame_image_by_index(frame_index: int):
    """
    Returns the exact image for extracted frame at frame_index (0-indexed).
    """
    filename = f"frame_{frame_index:04d}.jpg"
    filepath = os.path.join(active_frames_dir(), filename)
    if os.path.exists(filepath):
        return FileResponse(filepath, media_type="image/jpeg")

    # Frame not stored (frame budget may have sampled it out) -> decode it from the source video.
    img = load_frame(frame_index)
    if img is None:
        raise HTTPException(status_code=404, detail=f"Frame {frame_index} not found.")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")

@app.get("/api/keyframes/{keyframe_index}")
async def get_keyframe_image_by_index(keyframe_index: int):
    """
    Returns the exact image for keyframe at keyframe_index (0-indexed).
    Matches show_selected_keyframe:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    """
    if latest_results and "keyframes" in latest_results:
        kfs = latest_results["keyframes"]
        if 0 <= keyframe_index < len(kfs):
            filepath = kfs[keyframe_index].get("path")
            if filepath and os.path.exists(filepath):
                return FileResponse(filepath, media_type="image/jpeg")

            orig_frame = kfs[keyframe_index].get("frame_index")
            if orig_frame is not None:
                source_path = os.path.join(active_frames_dir(), f"frame_{orig_frame:04d}.jpg")
                if os.path.exists(source_path):
                    return FileResponse(source_path, media_type="image/jpeg")

    # Check keyframes directory by prefix
    prefix = f"keyframe_{keyframe_index:04d}_"
    kf_dir = active_keyframes_dir()
    if os.path.exists(kf_dir):
        for fname in sorted(os.listdir(kf_dir)):
            if fname.startswith(prefix):
                return FileResponse(os.path.join(kf_dir, fname), media_type="image/jpeg")

    # Fallback to selected_frames
    if latest_results and "selected_frames" in latest_results and keyframe_index < len(latest_results["selected_frames"]):
        orig_frame = latest_results["selected_frames"][keyframe_index].get("frame_index", keyframe_index)
        frame_path = os.path.join(active_frames_dir(), f"frame_{orig_frame:04d}.jpg")
        if os.path.exists(frame_path):
            return FileResponse(frame_path, media_type="image/jpeg")

    raise HTTPException(status_code=404, detail=f"Keyframe {keyframe_index} not found.")

@app.get("/api/video/selected_keyframe")
async def get_selected_keyframe_endpoint(
    index: int = Query(0, alias="keyframe_index"),
    mode: str = Query("visual")
):
    """
    Returns the exact metadata matching show_selected_keyframe(keyframe_index).
    Matches Colab notebook:
    frame_number, sharpness = selected_frames[keyframe_index]
    timestamp = frame_number / fps
    title = KEYFRAME {keyframe_index + 1} / {len(selected_frames)} ...
    """
    if not latest_results:
        raise HTTPException(status_code=404, detail="No video pipeline results loaded yet.")

    kfs_list = latest_results.get("selected_frames") if mode == "selected" and "selected_frames" in latest_results else latest_results.get("keyframes", [])
    if not kfs_list and "keyframes" in latest_results:
        kfs_list = latest_results["keyframes"]

    if not kfs_list:
        raise HTTPException(status_code=404, detail="No keyframes available.")

    idx = max(0, min(index, len(kfs_list) - 1))
    kf = kfs_list[idx]
    total_frames = latest_results.get("total_frames", len(kfs_list))
    fps = latest_results.get("fps", 30.0)

    frame_number = kf.get("frame_number", kf.get("frame_index", 0) + 1)
    sharpness = kf.get("sharpness", 0.0)
    timestamp = kf.get("timestamp", round((frame_number - 1) / fps, 2) if fps > 0 else 0.0)

    title = (
        f"KEYFRAME {idx + 1} / {len(kfs_list)}\n"
        f"Original Frame: {frame_number} / {total_frames}   |   "
        f"Time: {timestamp:.2f} sec   |   "
        f"Sharpness: {sharpness:.2f}"
    )

    return {
        "success": True,
        "keyframe_index": idx,
        "keyframe_number": idx + 1,
        "total_keyframes": len(kfs_list),
        "frame_number": frame_number,
        "original_frame_number": frame_number,
        "total_frames": total_frames,
        "timestamp": timestamp,
        "timestamp_sec": timestamp,
        "sharpness": sharpness,
        "title": title,
        "url": kf.get("url", f"/api/keyframes/{idx}"),
        "image_url": kf.get("url", f"/api/keyframes/{idx}")
    }

@app.get("/api/video/frame_image")
async def get_video_frame_image(frame: int = 0, width: int = 0):
    """
    Returns frame image by query param, downscaled to `width` px when it is larger
    (stored frames are full resolution). Falls back to the source video if the JPEG is gone.
    """
    if frame < 0:
        raise HTTPException(status_code=404, detail=f"Frame {frame} not found.")

    filepath = os.path.join(active_frames_dir(), f"frame_{frame:04d}.jpg")
    if width <= 0 and os.path.exists(filepath):
        return FileResponse(filepath, media_type="image/jpeg")

    img = load_frame(frame)
    if img is None:
        raise HTTPException(status_code=404, detail=f"Frame {frame} not found.")

    if width > 0 and img.shape[1] > width:
        new_h = max(1, int(img.shape[0] * (width / img.shape[1])))
        img = cv2.resize(img, (width, new_h), interpolation=cv2.INTER_AREA)
    elif os.path.exists(filepath):
        return FileResponse(filepath, media_type="image/jpeg")

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")

@app.get("/api/video/frame_info")
async def get_video_frame_info(frame: int = 0):
    """
    Returns detailed frame info: frame number, timestamp, and sharpness score.
    """
    if latest_results and "frames" in latest_results:
        # frames may be sampled (frame budget), so match on frame_index rather than list position
        match = next((f for f in latest_results["frames"] if f.get("frame_index") == frame), None)
        if match:
            return match

    sharpness = 0.0
    img = load_frame(frame)
    if img is not None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    fps = latest_results.get("fps", 30.0) if latest_results else 30.0
    t_sec = round(frame / fps, 2) if fps > 0 else 0.0

    return {
        "frame_index": frame,
        "frame_number": frame + 1,
        "timestamp": t_sec,
        "sharpness": round(sharpness, 2),
        "url": f"/api/frames/{frame}"
    }

# ==========================================
# 3. METADATA, KEYFRAMES & TRAJECTORY APIs
# ==========================================

@app.get("/api/video/metadata")
async def get_video_metadata_endpoint():
    """
    Returns the metadata of the currently processed video.
    """
    if latest_results:
        return {
            "success": True,
            "filename": latest_results.get("filename"),
            "resolution": latest_results.get("resolution"),
            "width": latest_results.get("width"),
            "height": latest_results.get("height"),
            "fps": latest_results.get("fps"),
            "duration": latest_results.get("duration"),
            "duration_seconds": latest_results.get("duration"),
            "total_frames": latest_results.get("total_frames"),
            "number_of_extracted_frames": latest_results.get("number_of_extracted_frames"),
            "number_of_sharp_frames": latest_results.get("number_of_sharp_frames"),
            "number_of_final_keyframes": latest_results.get("number_of_final_keyframes"),
            "trajectory_points": latest_results.get("trajectory_points"),
            "successful_trajectory_matches": latest_results.get("successful_trajectory_matches"),
            "failed_trajectory_frames": latest_results.get("failed_trajectory_frames"),
            "sharpness_summary": latest_results.get("sharpness_summary", {})
        }

    return {
        "success": False,
        "filename": "No video processed yet",
        "resolution": "0 x 0",
        "width": 0,
        "height": 0,
        "fps": 0,
        "duration": 0,
        "total_frames": 0,
        "number_of_extracted_frames": 0,
        "number_of_sharp_frames": 0,
        "number_of_final_keyframes": 0,
        "trajectory_points": 0
    }

@app.get("/api/video/keyframes")
async def get_video_keyframes_endpoint(
    count: Optional[int] = None,
    mode: str = Query("visual")
):
    """
    Returns all final keyframes (or top N if count specified).
    mode='selected': returns all sharp frames (Snippet 2)
    mode='visual': returns visual redundancy keyframes (Snippet 3 & 4)
    """
    if latest_results:
        kfs = latest_results.get("selected_frames") if mode == "selected" and "selected_frames" in latest_results else latest_results.get("keyframes", [])
        if not kfs and "keyframes" in latest_results:
            kfs = latest_results["keyframes"]

        total_kfs = len(kfs)
        if count and count < len(kfs):
            kfs = kfs[:count]

        return {
            "success": True,
            "count": len(kfs),
            "total": total_kfs,
            "total_keyframes": total_kfs,
            "total_frames": latest_results.get("total_frames", total_kfs),
            "keyframes": kfs,
            "sharpness_summary": latest_results.get("sharpness_summary", {})
        }

    # If no cached results, look in keyframes dir
    kf_dir = active_keyframes_dir()
    files = sorted([f for f in os.listdir(kf_dir) if f.endswith(".jpg")]) if os.path.exists(kf_dir) else []
    kfs = []
    for idx, fname in enumerate(files):
        kfs.append({
            "keyframe_index": idx,
            "keyframe_number": idx + 1,
            "frame_number": idx + 1,
            "original_frame_number": idx + 1,
            "timestamp": round(idx * 0.5, 2),
            "sharpness": 120.0,
            "filename": fname,
            "url": f"/api/keyframes/{idx}",
            "image_url": f"/api/keyframes/{idx}"
        })
    return {
        "success": True,
        "count": len(kfs),
        "total": len(kfs),
        "total_keyframes": len(kfs),
        "keyframes": kfs
    }

@app.get("/api/trajectory")
async def get_trajectory_endpoint():
    """
    Returns camera trajectory calculated on ALL extracted frames.
    """
    if latest_results and "trajectory" in latest_results:
        return {
            "success": True,
            "total_frames": latest_results.get("total_frames"),
            "trajectory_points": latest_results.get("trajectory_points"),
            "successful_matches": latest_results.get("successful_trajectory_matches"),
            "failed_frames": latest_results.get("failed_trajectory_frames"),
            "trajectory": latest_results.get("trajectory", [])
        }

    slug = _active_slug()
    traj_path = os.path.join(TRAJECTORIES_DIR, f"{slug}.json") if slug else os.path.join(TRAJECTORIES_DIR, "trajectory.json")
    if os.path.exists(traj_path):
        with open(traj_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {"success": True, **data}

    return {
        "success": False,
        "message": "No trajectory computed yet.",
        "trajectory": []
    }

# ==========================================
# 4. TELEMETRY & PIPELINE DATABASE (document store)
# ==========================================

@app.get("/api/health")
async def health_check():
    db_ok = False
    db_backend = "unavailable"
    try:
        store = get_store()
        db_ok = store.healthy()
        db_backend = store.backend
    except Exception:
        logger.exception("Database health check failed")
    counts = {"telemetry_logs": 0, "pipeline_jobs": 0}
    if db_ok:
        try:
            counts["telemetry_logs"] = store.count("telemetry_logs")
            counts["pipeline_jobs"] = store.count("pipeline_jobs")
        except Exception:
            db_ok = False

    total_extracted = len([f for f in os.listdir(active_frames_dir()) if f.endswith(".jpg")])
    total_kf = len([f for f in os.listdir(active_keyframes_dir()) if f.endswith(".jpg")])

    return {
        "status": "ONLINE",
        "backend": "FastAPI",
        "keyframe_modes": list(KEYFRAME_MODES),
        "default_keyframe_mode": DEFAULT_KEYFRAME_MODE,
        "db_backend": db_backend,
        "db_connected": db_ok,
        "database": DB_NAME,
        "collections": counts,
        "storage": {
            "extracted_frames_stored": total_extracted,
            "keyframes_stored": total_kf,
            "backend": "supabase" if settings.USE_SUPABASE else "local",
            "durable": bool(settings.USE_SUPABASE and settings.SUPABASE_SERVICE_ROLE_KEY)
        },
        "dependencies": _processing_dependencies(),
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }


@app.get("/api/ready")
async def readiness_check():
    report = await health_check()
    storage_ok = False
    if settings.USE_SUPABASE:
        try:
            storage_ok = get_object_storage().healthy()
        except Exception:
            logger.exception("Object storage health check failed")
    elif not settings.production:
        storage_ok = True
    dependencies = report["dependencies"]
    ready = (report["db_connected"] and storage_ok and all(dependencies.values()))
    body = {"status": "READY" if ready else "NOT_READY", "database": report["db_connected"],
            "database_backend": report["db_backend"], "object_storage": storage_ok,
            "processing_dependencies": dependencies}
    return JSONResponse(status_code=200 if ready else 503, content=body)

@app.post("/api/telemetry")
async def log_telemetry(request: Request):
    try:
        data = await request.json()
        data["owner_id"] = request.state.user_id
        doc_id = get_store().insert("telemetry_logs", data)
        return {"success": True, "id": doc_id}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": "Failed to save telemetry."})

@app.get("/api/telemetry")
async def get_telemetry(request: Request):
    try:
        logs = [x for x in get_store().list("telemetry_logs", limit=1000)
                if x.get("owner_id") == request.state.user_id][:20]
        return {"success": True, "count": len(logs), "logs": logs}
    except Exception:
        return JSONResponse(status_code=500, content={"error": "Failed to read telemetry."})

@app.post("/api/pipeline/job")
async def save_pipeline_job(request: Request):
    try:
        data = await request.json()
        data["owner_id"] = request.state.user_id
        doc_id = get_store().insert("pipeline_jobs", data)
        return {"success": True, "id": doc_id}
    except Exception:
        return JSONResponse(status_code=500, content={"error": "Failed to save job."})

@app.get("/api/pipeline/jobs")
async def get_pipeline_jobs(request: Request):
    try:
        jobs = [x for x in get_store().list("pipeline_jobs", limit=1000)
                if x.get("owner_id") == request.state.user_id][:10]
        return {"success": True, "count": len(jobs), "jobs": jobs}
    except Exception:
        return JSONResponse(status_code=500, content={"error": "Failed to read jobs."})


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str, request: Request):
    job = get_job_queue().get(job_id, request.state.user_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"success": True, "job_id": job["id"], "project_id": job["project_id"],
            "status": job["status"], "stage": job.get("stage"), "progress": job.get("progress") or {},
            "attempts": job.get("attempts", 0), "error": job.get("error")}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request):
    if not get_job_queue().cancel(job_id, request.state.user_id):
        raise HTTPException(status_code=409, detail="Only queued jobs can be cancelled.")
    return {"success": True, "job_id": job_id, "status": "CANCELLED"}


@app.get("/api/projects/{project_id}/artifacts/{artifact_id}/url")
async def get_artifact_signed_url(project_id: str, artifact_id: str, request: Request):
    project = request.state.project
    artifact = next((a for a in project.get("artifacts", []) if a.get("id") == artifact_id), None)
    if not artifact or not artifact.get("bucket") or not artifact.get("path"):
        raise HTTPException(status_code=404, detail="Artifact not found.")
    signed_url = get_object_storage().signed_url(artifact["bucket"], artifact["path"])
    return {"success": True, "url": signed_url, "expires_in": settings.SIGNED_URL_TTL_SECONDS}

# ==========================================
# 4.5. PROJECTS DIRECTORY & SELECTION API
# ==========================================

@app.get("/api/projects")
async def get_projects_list(request: Request):
    projects = []
    for row in get_project_repository().list(request.state.user_id):
        data = row.get("data") or {}
        created = row.get("updated_at") or row.get("created_at") or ""
        try:
            modified = datetime.fromisoformat(created.replace("Z", "+00:00")).timestamp()
        except Exception:
            modified = 0
        projects.append({"project_id": row["id"], "filename": row.get("filename"),
            "resolution": data.get("resolution"), "fps": data.get("fps"),
            "duration": data.get("duration"), "total_frames": data.get("total_frames"),
            "keyframes": data.get("number_of_final_keyframes"), "trajectory_points": data.get("trajectory_points"),
            "created_at": created, "status": row.get("status", "QUEUED"),
            "last_modified_timestamp": modified, "last_modified_iso": created,
            "is_active": bool(latest_results and latest_results.get("project_id") == row["id"])})
    projects.sort(key=lambda item: item["last_modified_timestamp"], reverse=True)
    return {"success": True, "count": len(projects), "projects": projects}


@app.post("/api/projects/select")
@app.get("/api/projects/select")
async def select_project_endpoint(request: Request, project_id: str = Query(...)):
    """
    Selects a video project by filename, loads its results into active state,
    and returns its keyframes, trajectory, total_frames, duration, fps, resolution.
    """
    global latest_results
    project = request.state.project
    loaded_data = project.get("data") or {}
    if loaded_data.get("success"):
        restore_project_artifacts(project)

    loaded_data["project_id"] = project_id
    loaded_data["owner_id"] = request.state.user_id
    save_cached_results(loaded_data)

    return {
        "success": True,
        "message": f"Project '{loaded_data.get('filename')}' selected successfully",
        "data": {
            **loaded_data,
            "filename": loaded_data.get("filename"),
            "resolution": loaded_data.get("resolution"),
            "width": loaded_data.get("width"),
            "height": loaded_data.get("height"),
            "fps": loaded_data.get("fps"),
            "duration": loaded_data.get("duration"),
            "total_frames": loaded_data.get("total_frames"),
            "keyframes": loaded_data.get("number_of_final_keyframes", len(loaded_data.get("keyframes", []))),
            "trajectory_points": loaded_data.get("trajectory_points", len(loaded_data.get("trajectory", []))),
            "keyframes_list": loaded_data.get("keyframes", [])[:50],
            "trajectory": loaded_data.get("trajectory", [])
        }
    }


# ==========================================
# 4.8. STAGE 04: CAMERA POSE (COLMAP) + DEPTH  (heavy compute runs in Colab)
# ==========================================

def _resolve_project(project: Optional[str]):
    """(results, slug) for the named project, or the active one when `project` is omitted."""
    results = None
    if project:
        if latest_results and latest_results.get("project_id") == project:
            results = latest_results
        elif latest_results and latest_results.get("filename") == project:
            results = latest_results
        else:
            cache = get_project_cache_path(project)
            if os.path.exists(cache):
                with open(cache, "r", encoding="utf-8") as f:
                    results = json.load(f)
    else:
        results = latest_results
    if not results or not results.get("keyframes"):
        raise HTTPException(status_code=404, detail="No processed project with keyframes. Upload and process a video first.")
    return results, results.get("project_slug") or project_slug(results["filename"])


def _stage04_dir(slug: str) -> str:
    return os.path.join(STAGE04_STORAGE, slug)


def _project_keyframes_dir(slug: str) -> str:
    per_project = os.path.join(KEYFRAMES_DIR, slug)
    return per_project if os.path.isdir(per_project) else KEYFRAMES_DIR


def _project_frames_dir(slug: str) -> str:
    per_project = os.path.join(FRAMES_DIR, slug)
    return per_project if os.path.isdir(per_project) else FRAMES_DIR


@app.get("/api/stage04/status")
def stage04_status(project: Optional[str] = None):
    results, slug = _resolve_project(project)
    summary_path = os.path.join(_stage04_dir(slug), "summary.json")
    summary = None
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    return {"success": True, "project": results["filename"], "project_slug": slug,
            "keyframes": len(results["keyframes"]), "results_imported": summary is not None,
            "summary": summary}


@app.get("/api/stage04/notebook")
def stage04_notebook():
    if not os.path.isfile(stage04_service.NOTEBOOK_PATH):
        raise HTTPException(status_code=404, detail="Colab notebook is missing from the backend.")
    return FileResponse(stage04_service.NOTEBOOK_PATH, media_type="application/x-ipynb+json",
                        filename="aero3d_stage04_colab.ipynb")


@app.get("/api/stage04/export")
def stage04_export(project: Optional[str] = None):
    """Builds and downloads the package (keyframes + manifest + scripts) to run in Colab."""
    results, slug = _resolve_project(project)
    out_zip = os.path.join(_stage04_dir(slug), f"aero3d_stage04_{slug}.zip")
    try:
        stage04_service.export_package(results, _project_keyframes_dir(slug), _project_frames_dir(slug), out_zip, slug)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return FileResponse(out_zip, media_type="application/zip", filename=os.path.basename(out_zip))


@app.get("/api/stage04/export_info")
def stage04_export_info(project: Optional[str] = None):
    """Same checks as the export, without building the zip: keyframe count, gap warnings."""
    results, slug = _resolve_project(project)
    kfs = results["keyframes"]
    on_disk = [k for k in kfs if k.get("filename") and os.path.isfile(os.path.join(_project_keyframes_dir(slug), k["filename"]))]
    gaps = stage04_service._gap_stats(on_disk) if on_disk else {}
    fills = stage04_service.plan_gap_fills(on_disk, results.get("frames") or [], _project_frames_dir(slug)) if on_disk else []
    return {"success": True, "project": results["filename"], "keyframes": len(kfs), "keyframes_on_disk": len(on_disk),
            "gap_fill_frames": len(fills),
            "ready": len(on_disk) >= stage04_service.MIN_KEYFRAMES, "keyframe_gaps": gaps,
            "min_keyframes": stage04_service.MIN_KEYFRAMES}


@app.post("/api/stage04/import")
def stage04_import(file: UploadFile = File(...), project: Optional[str] = None):
    """Imports stage04_results.zip produced by the Colab notebook."""
    results, slug = _resolve_project(project)
    stage_dir = _stage04_dir(slug)
    os.makedirs(stage_dir, exist_ok=True)
    incoming = os.path.join(stage_dir, "incoming.zip")
    try:
        _save_upload_limited(file, incoming, settings.MAX_UPLOAD_BYTES)
        summary = stage04_service.import_results(stage_dir, slug, len(results["keyframes"]), incoming)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        try:
            os.remove(incoming)
        except OSError:
            pass
    _persist_project_artifacts(slug)
    return {"success": True, "summary": summary}


@app.get("/api/stage04/scene")
def stage04_scene(project: Optional[str] = None, max_points: int = 25000):
    _, slug = _resolve_project(project)
    try:
        scene = stage04_service.load_scene(_stage04_dir(slug), max(1000, min(max_points, 100000)))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"success": True, **scene}


@app.get("/api/stage04/depth/{frame_index}")
def stage04_depth_preview(frame_index: int, project: Optional[str] = None):
    """Depth preview for a video frame index (0-based); covers keyframes and gap-fill frames."""
    _, slug = _resolve_project(project)
    path = stage04_service.depth_preview_path(_stage04_dir(slug), frame_index)
    if not path:
        raise HTTPException(status_code=404, detail=f"No depth map for frame {frame_index}.")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/stage04/depth_info/{frame_index}")
def stage04_depth_info(frame_index: int, project: Optional[str] = None):
    _, slug = _resolve_project(project)
    info = stage04_service.depth_info(_stage04_dir(slug), frame_index)
    if not info:
        raise HTTPException(status_code=404, detail=f"No depth report entry for frame {frame_index}.")
    return {"success": True, **info}


@app.post("/api/stage04/run")
def stage04_run(request: Request, project: Optional[str] = None, device: str = "cpu", matcher: str = "auto",
                run_depth: bool = True, num_threads: int = 4, max_features: int = 3072):
    """Queue real COLMAP/depth work for the Render background worker."""
    project_row = request.state.project
    results = project_row.get("data") or {}
    if not results.get("keyframes"):
        raise HTTPException(status_code=400, detail="Process a video before starting Stage 04.")
    job_id = str(uuid.uuid4())
    project_id = project_row["id"]
    get_job_queue().enqueue({"id": job_id, "project_id": project_id, "owner_id": request.state.user_id,
        "job_type": "stage04", "input_bucket": None, "input_path": None,
        "max_attempts": settings.JOB_MAX_ATTEMPTS,
        "params": {"device": device, "matcher": matcher, "run_depth": run_depth,
                   "num_threads": num_threads, "max_features": max_features}})
    return JSONResponse(status_code=202, content={"success": True, "job_id": job_id,
        "project_id": project_id, "status": "QUEUED"})


@app.get("/api/stage04/run_progress")
def stage04_run_progress(request: Request):
    project_id = request.query_params.get("project_id")
    if not project_id:
        return {"status": "IDLE", "stage": "", "message": "No active project"}
    jobs = get_store().list("pipeline_jobs", limit=1000)
    row = next((j for j in jobs if j.get("project_id") == project_id and j.get("job_type") == "stage04"
                and j.get("owner_id") == request.state.user_id), None)
    return row or {"status": "IDLE", "stage": "", "message": "No Stage 04 job"}


# ==========================================
# 4.9. STAGE 06: DENSE POINT CLOUD (fuse aligned depth maps into a colored .ply)
# ==========================================

@app.post("/api/stage06/dense")
def stage06_dense(project: Optional[str] = None, pixel_stride: int = 2):
    """Fuse the Stage 04 depth maps + poses into one dense colored point cloud (COLMAP units)."""
    results, slug = _resolve_project(project)
    stage_dir = _stage04_dir(slug)
    if not os.path.isfile(os.path.join(stage_dir, "results", "model", "images.txt")):
        raise HTTPException(status_code=400, detail="Run Stage 04 (pose + depth) first.")
    out_ply = os.path.join(stage_dir, "dense.ply")
    try:
        stats = fusion.build_dense_cloud(stage_dir, _project_keyframes_dir(slug), _project_frames_dir(slug),
                                         out_ply, pixel_stride=max(1, pixel_stride),
                                         masks_dir=os.path.join(stage_dir, "results", "masks"))
    except (FileNotFoundError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    stats["units"] = "COLMAP world units (arbitrary scale, not metres); metric scale comes from Stage 07."
    with open(os.path.join(stage_dir, "dense_info.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    _persist_project_artifacts(slug)
    return {"success": True, **stats}


@app.get("/api/stage06/info")
def stage06_info(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    info_path = os.path.join(_stage04_dir(slug), "dense_info.json")
    if not os.path.isfile(info_path):
        raise HTTPException(status_code=404, detail="No dense cloud built yet for this project.")
    with open(info_path, "r", encoding="utf-8") as f:
        return {"success": True, **json.load(f)}


@app.get("/api/stage06/dense.ply")
def stage06_download(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    ply = os.path.join(_stage04_dir(slug), "dense.ply")
    if not os.path.isfile(ply):
        raise HTTPException(status_code=404, detail="No dense cloud built yet for this project.")
    return FileResponse(ply, media_type="application/octet-stream", filename=f"{slug}_dense.ply")


# ==========================================
# 4.10. STAGE 07: GEOREFERENCING (align to GPS -> metres + RMSE)
# ==========================================

def _find_gps_csv(results: Dict[str, Any]) -> Optional[str]:
    """A per-project GPS file the user can drop in (frame_index,lat,lon,alt). None -> simulate."""
    fname = results.get("filename", "") or ""
    stem = os.path.splitext(fname)[0]
    for base in (os.path.join(PROJECT_ROOT, "uploads"), VIDEOS_DIR):
        for cand in (f"{fname}.gps.csv", f"{stem}.gps.csv", f"{stem}.csv"):
            p = os.path.join(base, cand)
            if os.path.isfile(p):
                return p
    return None


@app.post("/api/stage07/georeference")
def stage07_georeference(project: Optional[str] = None, holdout_every: int = 4):
    """Align the reconstruction to GPS (real CSV if present, else simulated) -> metric ENU + RMSE."""
    results, slug = _resolve_project(project)
    try:
        report = georef.georeference(_stage04_dir(slug), results, project_gps_csv=_find_gps_csv(results),
                                     holdout_every=max(2, holdout_every))
    except (FileNotFoundError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    _persist_project_artifacts(slug)
    return {"success": True, **report}


@app.get("/api/stage07/report")
def stage07_report(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "georef.json")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Project not georeferenced yet.")
    with open(p, "r", encoding="utf-8") as f:
        return {"success": True, **json.load(f)}


@app.get("/api/stage07/dense_metric.ply")
def stage07_metric_ply(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "dense_metric.ply")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="No metric cloud yet; run georeferencing first.")
    return FileResponse(p, media_type="application/octet-stream", filename=f"{slug}_dense_metric.ply")


@app.get("/api/stage07/track.geojson")
def stage07_track(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    out = os.path.join(_stage04_dir(slug), "track.geojson")
    try:
        exporter.export_camera_track_geojson(_stage04_dir(slug), out)
    except (RuntimeError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return FileResponse(out, media_type="application/geo+json", filename=f"{slug}_track.geojson")


# ==========================================
# 4.11. EXPORTS & DENSE-CLOUD PREVIEW
# ==========================================

@app.get("/api/stage06/dense.las")
def stage06_las(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    ply = os.path.join(_stage04_dir(slug), "dense.ply")
    if not os.path.isfile(ply):
        raise HTTPException(status_code=404, detail="Build the dense cloud first.")
    out = os.path.join(_stage04_dir(slug), "dense.las")
    try:
        exporter.export_las(ply, out)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return FileResponse(out, media_type="application/octet-stream", filename=f"{slug}_dense.las")


@app.get("/api/stage06/preview")
def stage06_preview(project: Optional[str] = None, max_points: int = 60000):
    """Downsampled dense cloud as JSON (points + colors) for the in-app 3D viewer."""
    _, slug = _resolve_project(project)
    ply = os.path.join(_stage04_dir(slug), "dense.ply")
    if not os.path.isfile(ply):
        raise HTTPException(status_code=404, detail="Build the dense cloud first.")
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(ply)
    P = np.asarray(pcd.points)
    C = np.asarray(pcd.colors)
    cap = max(1000, min(max_points, 150000))
    if len(P) > cap:
        idx = np.sort(np.random.default_rng(0).choice(len(P), cap, replace=False))
        P, C = P[idx], C[idx]
    return {"success": True, "point_count": int(len(P)), "total_points": int(len(pcd.points)),
            "points": [round(float(v), 4) for v in P.ravel()],
            "colors": [int(v) for v in np.clip(C.ravel() * 255, 0, 255).astype(int)]}


# ==========================================
# 4.12. STAGE 08: CONFIDENCE / COVERAGE MAP
# ==========================================

@app.post("/api/stage08/confidence")
def stage08_confidence(project: Optional[str] = None):
    """Per-point viewpoint-coverage confidence + coverage-gap stats; recolours the dense cloud."""
    _, slug = _resolve_project(project)
    try:
        rep = confidence.compute_confidence(_stage04_dir(slug))
    except (FileNotFoundError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    _persist_project_artifacts(slug)
    return {"success": True, **{k: v for k, v in rep.items() if k != "confidence_ply"}}


@app.get("/api/stage08/report")
def stage08_report(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "confidence.json")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="No confidence map computed yet.")
    with open(p, "r", encoding="utf-8") as f:
        return {"success": True, **json.load(f)}


@app.get("/api/stage08/confidence.ply")
def stage08_ply(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "dense_confidence.ply")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Compute the confidence map first.")
    return FileResponse(p, media_type="application/octet-stream", filename=f"{slug}_confidence.ply")


@app.get("/api/stage08/preview")
def stage08_preview(project: Optional[str] = None, max_points: int = 60000):
    """Confidence-coloured dense cloud as JSON (turbo: red = weakly observed) for the viewer."""
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "dense_confidence.ply")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Compute the confidence map first.")
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(p)
    P = np.asarray(pcd.points)
    C = np.asarray(pcd.colors)
    cap = max(1000, min(max_points, 150000))
    if len(P) > cap:
        idx = np.sort(np.random.default_rng(0).choice(len(P), cap, replace=False))
        P, C = P[idx], C[idx]
    return {"success": True, "point_count": int(len(P)),
            "points": [round(float(v), 4) for v in P.ravel()],
            "colors": [int(v) for v in np.clip(C.ravel() * 255, 0, 255).astype(int)]}


# ==========================================
# 4.13. STAGE 09.1: TEXTURED MESH (stretch)
# ==========================================

@app.post("/api/stage09/mesh")
def stage09_mesh(project: Optional[str] = None):
    """Poisson surface mesh from the dense cloud -> OBJ + GLB. Degrades gracefully if it fails."""
    _, slug = _resolve_project(project)
    stage_dir = _stage04_dir(slug)
    try:
        rep = meshing.build_mesh(stage_dir)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:                       # stretch feature: never hard-fail the run
        rep = {"available": False, "reason": str(e)}
    with open(os.path.join(stage_dir, "mesh.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    _persist_project_artifacts(slug)
    return {"success": True, "mesh": rep}


@app.get("/api/stage09/report")
def stage09_report(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "mesh.json")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="No mesh built yet.")
    with open(p, "r", encoding="utf-8") as f:
        return {"success": True, "mesh": json.load(f)}


@app.get("/api/stage09/mesh.obj")
def stage09_obj(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "mesh.obj")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="Build the mesh first.")
    return FileResponse(p, media_type="application/octet-stream", filename=f"{slug}_mesh.obj")


@app.get("/api/stage09/mesh.glb")
def stage09_glb(project: Optional[str] = None):
    _, slug = _resolve_project(project)
    p = os.path.join(_stage04_dir(slug), "mesh.glb")
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="No GLB mesh available.")
    return FileResponse(p, media_type="model/gltf-binary", filename=f"{slug}_mesh.glb")


# ==========================================
# 5. STATIC FILES & FRONTEND HOSTING
# ==========================================

# Only the frontend's own assets are served statically. The former "/storage" and "/uploads" mounts
# exposed every project's frames, keyframes, result JSONs and raw videos to any caller; those files
# are now reachable only through the validated /api/... endpoints (which scope to the active project).
app.mount("/assets", StaticFiles(directory=os.path.join(PROJECT_ROOT, "assets")), name="assets")

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(PROJECT_ROOT, "index.html"))

ROOT_STATIC_EXTENSIONS = {".html", ".ico", ".png", ".svg", ".jpg", ".webmanifest"}

@app.get("/{filename}")
async def serve_root_file(filename: str):
    # Only plain static frontend files directly inside the project root; never source,
    # git metadata or anything reached through backslashes / ".." segments.
    target = os.path.realpath(os.path.join(PROJECT_ROOT, filename))
    if (os.path.dirname(target) == os.path.realpath(PROJECT_ROOT)
            and os.path.isfile(target)
            and os.path.splitext(target)[1].lower() in ROOT_STATIC_EXTENSIONS):
        return FileResponse(target)
    return FileResponse(os.path.join(PROJECT_ROOT, "index.html"))

if __name__ == "__main__":
    import uvicorn
    print("==================================================")
    print(" Aero3D Video Processing FastAPI Backend")
    print(f" Database: {DB_NAME} (backend: {get_store().backend})")
    print(" Serving at: http://localhost:8000")
    print("==================================================")
    uvicorn.run(app, host="0.0.0.0", port=8000)

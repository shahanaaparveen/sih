"""Private Supabase Storage adapter for project inputs and generated artifacts."""
import mimetypes
import os
from urllib.parse import quote
from urllib.parse import urlsplit, urlunsplit
from typing import Optional

from config import settings


class SupabaseObjectStorage:
    def __init__(self):
        if not (settings.SUPABASE_URL and settings.SUPABASE_SERVICE_ROLE_KEY):
            raise RuntimeError("Supabase object storage is not configured")
        from supabase import create_client
        self.client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)

    def healthy(self) -> bool:
        try:
            self.client.storage.list_buckets()
            return True
        except Exception:
            return False

    def upload_file(self, bucket: str, object_path: str, local_path: str) -> str:
        content_type = mimetypes.guess_type(local_path)[0] or "application/octet-stream"
        if os.path.getsize(local_path) > 6 * 1024 * 1024:
            from tusclient import client as tus_client
            parts = urlsplit(settings.SUPABASE_URL)
            host = parts.netloc
            if host.endswith(".supabase.co") and not host.endswith(".storage.supabase.co"):
                host = host[:-len(".supabase.co")] + ".storage.supabase.co"
            endpoint = urlunsplit((parts.scheme, host, "/storage/v1/upload/resumable", "", ""))
            uploader_client = tus_client.TusClient(endpoint, headers={
                "Authorization": f"Bearer {settings.SUPABASE_SERVICE_ROLE_KEY}",
                "apikey": settings.SUPABASE_SERVICE_ROLE_KEY,
                "x-upsert": "true",
            })
            with open(local_path, "rb") as stream:
                uploader = uploader_client.uploader(
                    file_stream=stream,
                    chunk_size=6 * 1024 * 1024,
                    metadata={"bucketName": bucket, "objectName": object_path,
                              "contentType": content_type, "cacheControl": "3600"})
                uploader.upload()
        else:
            with open(local_path, "rb") as stream:
                self.client.storage.from_(bucket).upload(
                    path=object_path, file=stream,
                    file_options={"content-type": content_type, "upsert": "true"})
        return object_path

    def download_file(self, bucket: str, object_path: str, local_path: str) -> str:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        import httpx
        key = settings.SUPABASE_SERVICE_ROLE_KEY
        url = settings.SUPABASE_URL.rstrip("/") + "/storage/v1/object/" + quote(bucket, safe="") + "/" + quote(object_path, safe="/")
        with httpx.stream("GET", url, headers={"apikey": key, "Authorization": f"Bearer {key}"}, timeout=None) as response:
            response.raise_for_status()
            with open(local_path, "wb") as stream:
                for chunk in response.iter_bytes(1024 * 1024):
                    stream.write(chunk)
        return local_path

    def signed_url(self, bucket: str, object_path: str, expires_in: Optional[int] = None) -> str:
        response = self.client.storage.from_(bucket).create_signed_url(
            object_path, expires_in or settings.SIGNED_URL_TTL_SECONDS)
        return response.get("signedURL") or response.get("signedUrl")

    def remove_project(self, bucket: str, project_id: str) -> None:
        listing = self.client.storage.from_(bucket).list(project_id)
        paths = [f"{project_id}/{item['name']}" for item in listing if item.get("name")]
        if paths:
            self.client.storage.from_(bucket).remove(paths)


_storage = None


def get_object_storage() -> SupabaseObjectStorage:
    global _storage
    if _storage is None:
        _storage = SupabaseObjectStorage()
    return _storage

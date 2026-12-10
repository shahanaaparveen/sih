"""Owner-scoped persistent project metadata repository."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import settings
from db.store import get_store


class ProjectRepository:
    def __init__(self):
        self.client = None
        if settings.USE_SUPABASE:
            self.client = get_store().client

    def upsert(self, project: Dict[str, Any]) -> None:
        if self.client:
            row = {k: project.get(k) for k in ("id", "owner_id", "filename", "status", "data", "artifacts")}
            row["updated_at"] = datetime.now(timezone.utc).isoformat()
            self.client.table("aero3d_projects").upsert(row).execute()
        else:
            get_store().insert("projects", {**project, "id": project["id"]})

    def get(self, project_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
        if self.client:
            rows = (self.client.table("aero3d_projects").select("*").eq("id", project_id)
                    .eq("owner_id", owner_id).limit(1).execute().data or [])
            return rows[0] if rows else None
        return next((p for p in get_store().list("projects", limit=10000)
                     if p.get("id") == project_id and p.get("owner_id") == owner_id), None)

    def list(self, owner_id: str) -> List[Dict[str, Any]]:
        if self.client:
            return (self.client.table("aero3d_projects").select("*").eq("owner_id", owner_id)
                    .order("updated_at", desc=True).limit(1000).execute().data or [])
        return [p for p in get_store().list("projects", limit=10000) if p.get("owner_id") == owner_id]


_repo = None


def get_project_repository() -> ProjectRepository:
    global _repo
    if _repo is None:
        _repo = ProjectRepository()
    return _repo

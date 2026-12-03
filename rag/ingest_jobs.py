"""In-memory ingest job registry for async ``POST /upload/{id}/complete``."""

from __future__ import annotations

import threading
import uuid
from typing import Any

from rag.logging_setup import get_logger

logger = get_logger("rag.ingest_jobs")


class IngestJobStore:
    """Thread-safe job records for pollable upload-complete work."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create(
        self,
        *,
        upload_id: str,
        filename: str,
        doc_id: str = "",
    ) -> dict[str, Any]:
        """Insert a ``processing`` job and return its public payload."""
        job_id = str(uuid.uuid4())
        status_url = f"/upload/jobs/{job_id}"
        record = {
            "job_id": job_id,
            "upload_id": upload_id,
            "doc_id": doc_id,
            "filename": filename,
            "status": "processing",
            "status_url": status_url,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = record
        return dict(record)

    def get(self, job_id: str) -> dict[str, Any] | None:
        """Return a copy of the job record, or ``None``."""
        with self._lock:
            record = self._jobs.get(job_id)
            return dict(record) if record is not None else None

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        """Mark a job ready and store the ingest result."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            record["status"] = "ready"
            record["result"] = result
            record["error"] = None
            if result.get("doc_id"):
                record["doc_id"] = result["doc_id"]

    def fail(self, job_id: str, error: str, *, doc_id: str | None = None) -> None:
        """Mark a job failed with an error string."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            record["status"] = "failed"
            record["error"] = error
            if doc_id:
                record["doc_id"] = doc_id


def public_job_view(record: dict[str, Any]) -> dict[str, Any]:
    """Shape a job record for HTTP (include result once finished)."""
    status = str(record.get("status") or "processing")
    body: dict[str, Any] = {
        "job_id": record.get("job_id"),
        "upload_id": record.get("upload_id"),
        "doc_id": record.get("doc_id"),
        "filename": record.get("filename"),
        "status": status,
        "status_url": record.get("status_url"),
    }
    if status == "ready" and isinstance(record.get("result"), dict):
        body["result"] = record["result"]
    if status == "failed":
        body["error"] = record.get("error") or "ingest failed"
    return body

"""Isolated per-document ingest subprocess (``RAG_INGEST_WORKER``).

Default is ``inline`` when ``QDRANT_MODE=embedded`` because the local-mode
SQLite store holds a process file lock. Default is ``subprocess`` when
``QDRANT_MODE=server``. Requesting ``subprocess`` in embedded mode logs a
warning and falls back to ``inline`` unless ``RAG_INGEST_WORKER_ALLOW_EMBEDDED=1``.

The parent process must survive worker OOM, SIGKILL, timeout, and non-zero
exit: the watchdog kills with SIGTERM then SIGKILL using RSS/RssAnon from
``/proc/<pid>/status`` (never ``RLIMIT_AS``).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

from rag.config import (
    INGEST_WORKER_INLINE,
    INGEST_WORKER_SUBPROCESS,
    resolve_ingest_worker_max_mb,
    resolve_ingest_worker_timeout_sec,
)
from rag.logging_setup import get_logger

logger = get_logger("rag.ingest_worker")

WORKER_TERM_GRACE_SEC = 5.0
WORKER_POLL_SEC = 0.2
TEST_HOOK_ENV = "RAG_INGEST_WORKER_TEST_HOOK"
FAKE_EMBED_ENV = "RAG_INGEST_WORKER_FAKE_EMBED"
ALLOW_EMBEDDED_ENV = "RAG_INGEST_WORKER_ALLOW_EMBEDDED"


class IngestWorkerError(RuntimeError):
    """Raised when the ingest worker exits without a successful result."""

    def __init__(self, message: str, *, reason: str = "worker_failed") -> None:
        """Attach a stable ``reason`` token for catalog ``ingest_error``."""
        super().__init__(message)
        self.reason = reason


class WorkerMemoryExceeded(IngestWorkerError):
    """Worker RSS/RssAnon exceeded ``RAG_INGEST_WORKER_MAX_MB``."""

    def __init__(self, message: str) -> None:
        super().__init__(message, reason="worker_memory_exceeded")


class WorkerTimeout(IngestWorkerError):
    """Worker exceeded ``RAG_INGEST_WORKER_TIMEOUT_SEC``."""

    def __init__(self, message: str) -> None:
        super().__init__(message, reason="worker_timeout")


class WorkerCrashed(IngestWorkerError):
    """Worker died from a signal or non-zero exit."""

    def __init__(self, message: str, *, reason: str = "worker_crashed") -> None:
        super().__init__(message, reason=reason)


def _env_flag(name: str) -> bool:
    """Return whether a truthy env flag is set."""
    raw = os.getenv(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def resolve_ingest_worker_mode() -> str:
    """Return ``inline`` or ``subprocess`` after applying Qdrant-mode rules."""
    from rag.qdrant_backend import qdrant_mode

    raw = os.getenv("RAG_INGEST_WORKER", "").strip().lower()
    backend = qdrant_mode()
    if not raw:
        return INGEST_WORKER_SUBPROCESS if backend == "server" else INGEST_WORKER_INLINE
    if raw not in {INGEST_WORKER_INLINE, INGEST_WORKER_SUBPROCESS}:
        logger.warning(
            "Unknown RAG_INGEST_WORKER=%r; using inline",
            raw,
        )
        return INGEST_WORKER_INLINE
    if raw == INGEST_WORKER_SUBPROCESS and backend != "server":
        if _env_flag(ALLOW_EMBEDDED_ENV):
            logger.warning(
                "RAG_INGEST_WORKER=subprocess with QDRANT_MODE=%s "
                "(embedded SQLite is process-locked; "
                "RAG_INGEST_WORKER_ALLOW_EMBEDDED=1 honors the override)",
                backend,
            )
            return INGEST_WORKER_SUBPROCESS
        logger.warning(
            "RAG_INGEST_WORKER=subprocess is incompatible with "
            "QDRANT_MODE=%s (embedded SQLite file lock); falling back to inline",
            backend,
        )
        return INGEST_WORKER_INLINE
    return raw


def parse_status_rss_mb(status_text: str) -> float:
    """Return RssAnon MiB from a ``/proc/*/status`` blob, else VmRSS."""
    anon_kb = 0
    rss_kb = 0
    for line in status_text.splitlines():
        if line.startswith("RssAnon:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    anon_kb = int(parts[1])
                except ValueError:
                    anon_kb = 0
        elif line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    rss_kb = int(parts[1])
                except ValueError:
                    rss_kb = 0
    kb = anon_kb if anon_kb > 0 else rss_kb
    return kb / 1024.0


def worker_rss_mb(pid: int) -> float:
    """Read worker RSS/RssAnon in MiB; ``0`` if ``/proc`` is unavailable."""
    path = Path(f"/proc/{pid}/status")
    if not path.is_file():
        return 0.0
    try:
        return parse_status_rss_mb(path.read_text(encoding="utf-8"))
    except OSError:
        return 0.0


def _terminate_worker(proc: Any) -> None:
    """SIGTERM then SIGKILL a worker subprocess."""
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + WORKER_TERM_GRACE_SEC
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            return
        proc.wait(timeout=2)


def _apply_test_hook() -> None:
    """Optional test-only crash/alloc hooks (never used in production)."""
    hook = os.getenv(TEST_HOOK_ENV, "").strip().lower()
    if not hook:
        return
    if hook == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if hook == "exit1":
        raise SystemExit(1)
    if hook == "alloc":
        blobs: list[bytearray] = []
        while True:
            blobs.append(bytearray(16 * 1024 * 1024))
            time.sleep(0.05)


def run_ingest_worker_process(job: Mapping[str, Any]) -> dict[str, Any]:
    """Spawn ``python -m rag.ingest_worker`` for one document and wait.

    Raises:
        WorkerMemoryExceeded: RSS/RssAnon cap hit.
        WorkerTimeout: wall-clock timeout hit.
        WorkerCrashed: signal or non-zero exit without a result file.
    """
    import subprocess

    max_mb = resolve_ingest_worker_max_mb()
    timeout_sec = resolve_ingest_worker_timeout_sec()
    with tempfile.TemporaryDirectory(prefix="rag-ingest-job-") as tmp:
        tmp_path = Path(tmp)
        job_path = tmp_path / "job.json"
        result_path = tmp_path / "result.json"
        job_path.write_text(
            json.dumps(dict(job), ensure_ascii=False),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["OMP_THREAD_LIMIT"] = "1"
        env["RAG_SKIP_DEFAULT_APP"] = "1"
        env["RAG_INGEST_WORKER"] = INGEST_WORKER_INLINE
        stderr_path = tmp_path / "stderr.log"
        with stderr_path.open("wb") as stderr_handle:
            proc = subprocess.Popen(  # noqa: S603 - fixed interpreter, argv list
                [
                    sys.executable,
                    "-m",
                    "rag.ingest_worker",
                    "--job",
                    str(job_path),
                    "--result",
                    str(result_path),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=stderr_handle,
            )
            started = time.monotonic()
            try:
                while proc.poll() is None:
                    if max_mb > 0:
                        rss = worker_rss_mb(proc.pid)
                        if rss >= float(max_mb):
                            _terminate_worker(proc)
                            raise WorkerMemoryExceeded(
                                f"ingest worker pid={proc.pid} rss={rss:.0f} MiB "
                                f"exceeded RAG_INGEST_WORKER_MAX_MB={max_mb}"
                            )
                    if timeout_sec > 0 and (time.monotonic() - started) >= timeout_sec:
                        _terminate_worker(proc)
                        raise WorkerTimeout(
                            f"ingest worker pid={proc.pid} exceeded "
                            f"RAG_INGEST_WORKER_TIMEOUT_SEC={timeout_sec}"
                        )
                    time.sleep(WORKER_POLL_SEC)
            except BaseException:
                _terminate_worker(proc)
                raise
        exit_code = proc.returncode
        logger.info(
            "Ingest worker pid=%s exited code=%s",
            proc.pid,
            exit_code,
        )
        if result_path.is_file():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("ok") is True:
                result = payload.get("result")
                if isinstance(result, dict):
                    return result
            if isinstance(payload, dict) and payload.get("ok") is False:
                raise WorkerCrashed(
                    str(payload.get("error") or "ingest worker failed"),
                    reason=str(payload.get("reason") or "worker_failed"),
                )
        if exit_code is None:
            raise WorkerCrashed("ingest worker vanished without an exit code")
        if exit_code < 0:
            sig = -exit_code
            raise WorkerCrashed(
                f"ingest worker killed by signal {sig}",
                reason="worker_signal",
            )
        if exit_code != 0:
            try:
                stderr = stderr_path.read_bytes()
            except OSError:
                stderr = b""
            detail = stderr.decode("utf-8", errors="replace")[:500]
            raise WorkerCrashed(
                f"ingest worker exited {exit_code}: {detail}".strip(),
                reason="worker_exit",
            )
        raise WorkerCrashed("ingest worker exited 0 without a result file")


def _run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one ingest job in this process (worker entry)."""
    _apply_test_hook()
    if _env_flag(FAKE_EMBED_ENV):
        from rag.embeddings import TEXT_EMBEDDING_DIM

        def _fake(texts: list[str], **_kwargs: object) -> list[list[float]]:
            """Deterministic vectors for subprocess tests."""
            return [
                [float(len(text) % 97) / 97.0] * TEXT_EMBEDDING_DIM for text in texts
            ]

        import rag.figure_index as figure_index
        import rag.ingest as ingest_mod

        ingest_mod.get_ingest_embeddings = _fake  # type: ignore[method-assign]
        figure_index.get_ingest_embeddings = _fake  # type: ignore[method-assign]
    from rag.ingest import ingest_job_inline

    return ingest_job_inline(job)


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``python -m rag.ingest_worker --job JOB --result RESULT``."""
    import argparse

    parser = argparse.ArgumentParser(description="RAG per-document ingest worker")
    parser.add_argument("--job", required=True, help="Path to job JSON")
    parser.add_argument("--result", required=True, help="Path to write result JSON")
    args = parser.parse_args(argv)
    job_path = Path(args.job)
    result_path = Path(args.result)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    if not isinstance(job, dict):
        raise SystemExit("job JSON must be an object")
    try:
        result = _run_job(job)
        payload = {"ok": True, "result": result}
        result_path.write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - serialized for the parent
        payload = {
            "ok": False,
            "error": str(exc),
            "reason": getattr(exc, "reason", type(exc).__name__),
        }
        try:
            result_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Failed to write worker error result")
        logger.exception("Ingest worker failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

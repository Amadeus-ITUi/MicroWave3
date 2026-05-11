from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

STATUS_PENDING = "pending"
STATUS_IN_PROGRESS = "in_progress"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
TERMINAL_STATUS = {STATUS_SUCCEEDED, STATUS_FAILED}


class CreateTaskReq(BaseModel):
    task_type: str = Field(default="single_step_sim")
    payload: dict[str, Any]
    idempotency_key: Optional[str] = None


class TaskHeartbeatReq(BaseModel):
    worker_id: str
    lease_seconds: int = 120


class WorkerHeartbeatReq(BaseModel):
    worker_id: str
    status: str = "idle"
    meta: dict[str, Any] = Field(default_factory=dict)


class SubmitResultReq(BaseModel):
    worker_id: str
    status: str
    result: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None


class RelayStorage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _init_db(self) -> None:
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        conn = self._conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error_json TEXT,
                    idempotency_key TEXT UNIQUE,
                    worker_id TEXT,
                    lease_until REAL,
                    attempt INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workers (
                    worker_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    heartbeat_at REAL NOT NULL,
                    meta_json TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status, created_at)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_lease_until ON tasks(lease_until)")
        finally:
            conn.close()

    @staticmethod
    def _json_load(raw: Optional[str]) -> Any:
        if not raw:
            return None
        return json.loads(raw)

    @classmethod
    def _row_to_task(cls, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "task_type": row["task_type"],
            "status": row["status"],
            "payload": cls._json_load(row["payload_json"]),
            "result": cls._json_load(row["result_json"]),
            "error": cls._json_load(row["error_json"]),
            "idempotency_key": row["idempotency_key"],
            "worker_id": row["worker_id"],
            "attempt": row["attempt"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _requeue_expired_locked(self, conn: sqlite3.Connection) -> None:
        now = time.time()
        conn.execute(
            """
            UPDATE tasks
            SET status=?, worker_id=NULL, lease_until=NULL, updated_at=?
            WHERE status=? AND lease_until IS NOT NULL AND lease_until < ?
            """,
            (STATUS_PENDING, now, STATUS_IN_PROGRESS, now),
        )

    def create_task(self, req: CreateTaskReq) -> dict[str, Any]:
        with self._lock:
            conn = self._conn()
            try:
                if req.idempotency_key:
                    old = conn.execute(
                        "SELECT * FROM tasks WHERE idempotency_key=?",
                        (req.idempotency_key,),
                    ).fetchone()
                    if old:
                        return self._row_to_task(old)

                now = time.time()
                task_id = req.payload.get("task_id") or str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO tasks (id, task_type, status, payload_json, idempotency_key, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        req.task_type,
                        STATUS_PENDING,
                        json.dumps(req.payload, ensure_ascii=False),
                        req.idempotency_key,
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                return self._row_to_task(row)
            finally:
                conn.close()

    def claim_task(
        self,
        worker_id: str,
        lease_seconds: int,
        task_type: str,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._conn()
            try:
                self._requeue_expired_locked(conn)
                row = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE status=? AND task_type=?
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (STATUS_PENDING, task_type),
                ).fetchone()
                if not row:
                    return None

                now = time.time()
                lease_until = now + max(30, int(lease_seconds))
                conn.execute(
                    """
                    UPDATE tasks
                    SET status=?, worker_id=?, lease_until=?, attempt=attempt+1, updated_at=?
                    WHERE id=?
                    """,
                    (STATUS_IN_PROGRESS, worker_id, lease_until, now, row["id"]),
                )
                row2 = conn.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
                return self._row_to_task(row2)
            finally:
                conn.close()

    def heartbeat_task(self, task_id: str, req: TaskHeartbeatReq) -> dict[str, Any]:
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                if not row:
                    raise KeyError("task_not_found")
                if row["worker_id"] != req.worker_id:
                    raise PermissionError("worker_mismatch")

                now = time.time()
                lease_until = now + max(30, int(req.lease_seconds))
                conn.execute(
                    "UPDATE tasks SET lease_until=?, updated_at=? WHERE id=?",
                    (lease_until, now, task_id),
                )
                row2 = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                return self._row_to_task(row2)
            finally:
                conn.close()

    def submit_result(self, task_id: str, req: SubmitResultReq) -> dict[str, Any]:
        if req.status not in TERMINAL_STATUS:
            raise ValueError("status_must_be_succeeded_or_failed")

        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                if not row:
                    raise KeyError("task_not_found")
                if row["worker_id"] != req.worker_id:
                    raise PermissionError("worker_mismatch")
                if row["status"] in TERMINAL_STATUS:
                    return self._row_to_task(row)

                now = time.time()
                conn.execute(
                    """
                    UPDATE tasks
                    SET status=?, result_json=?, error_json=?, lease_until=NULL, updated_at=?
                    WHERE id=?
                    """,
                    (
                        req.status,
                        json.dumps(req.result, ensure_ascii=False) if req.result is not None else None,
                        json.dumps(req.error, ensure_ascii=False) if req.error is not None else None,
                        now,
                        task_id,
                    ),
                )
                row2 = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                return self._row_to_task(row2)
            finally:
                conn.close()

    def get_task(self, task_id: str) -> dict[str, Any]:
        conn = self._conn()
        try:
            row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            if not row:
                raise KeyError("task_not_found")
            return self._row_to_task(row)
        finally:
            conn.close()

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT id, status, attempt, worker_id, updated_at FROM tasks WHERE id=?",
                (task_id,),
            ).fetchone()
            if not row:
                raise KeyError("task_not_found")
            return dict(row)
        finally:
            conn.close()

    def upsert_worker_heartbeat(self, req: WorkerHeartbeatReq) -> dict[str, Any]:
        with self._lock:
            conn = self._conn()
            try:
                now = time.time()
                conn.execute(
                    """
                    INSERT INTO workers (worker_id, status, heartbeat_at, meta_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(worker_id) DO UPDATE SET
                        status=excluded.status,
                        heartbeat_at=excluded.heartbeat_at,
                        meta_json=excluded.meta_json
                    """,
                    (req.worker_id, req.status, now, json.dumps(req.meta, ensure_ascii=False)),
                )
                row = conn.execute("SELECT * FROM workers WHERE worker_id=?", (req.worker_id,)).fetchone()
                return dict(row)
            finally:
                conn.close()


def create_app(db_path: str) -> FastAPI:
    app = FastAPI(title="Microwave Relay Server", version="v0")
    storage = RelayStorage(db_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        now = time.time()
        return {"ok": True, "ts": now, "data": {"ts": now}}

    @app.get("/api/v1/ping")
    def ping() -> dict[str, Any]:
        now = time.time()
        return {"ok": True, "ts": now, "data": {"ts": now}}

    @app.post("/api/v1/tasks")
    def create_task(req: CreateTaskReq) -> dict[str, Any]:
        try:
            task = storage.create_task(req)
            return {"ok": True, "data": task}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/tasks/claim")
    def claim_task(
        worker_id: str = Query(...),
        lease_seconds: int = Query(120),
        task_type: str = Query("single_step_sim"),
    ) -> dict[str, Any]:
        task = storage.claim_task(worker_id=worker_id, lease_seconds=lease_seconds, task_type=task_type)
        return {"ok": True, "data": {"task": task}}

    @app.post("/api/v1/tasks/{task_id}/heartbeat")
    def task_heartbeat(task_id: str, req: TaskHeartbeatReq) -> dict[str, Any]:
        try:
            task = storage.heartbeat_task(task_id, req)
            return {"ok": True, "data": task}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/v1/tasks/{task_id}/result")
    def task_result(task_id: str, req: SubmitResultReq) -> dict[str, Any]:
        try:
            task = storage.submit_result(task_id, req)
            return {"ok": True, "data": task}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/tasks/{task_id}")
    def get_task(task_id: str) -> dict[str, Any]:
        try:
            return {"ok": True, "data": storage.get_task(task_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/tasks/{task_id}/status")
    def get_task_status(task_id: str) -> dict[str, Any]:
        try:
            return {"ok": True, "data": storage.get_task_status(task_id)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/workers/heartbeat")
    def worker_heartbeat(req: WorkerHeartbeatReq) -> dict[str, Any]:
        row = storage.upsert_worker_heartbeat(req)
        return {"ok": True, "data": row}

    return app


DB_PATH = os.environ.get("RELAY_DB_PATH", "./relay_server/relay.db")
app = create_app(DB_PATH)

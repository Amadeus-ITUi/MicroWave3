from __future__ import annotations

import argparse
import http.client
import json
import shutil
import socket
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional


class RelayError(RuntimeError):
    pass


class RelayHttpClient:
    def __init__(
        self,
        base_url: str,
        timeout_s: float = 120.0,
        max_retries: int = 5,
        retry_base_s: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s

    def request(self, method: str, path: str, body: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        last_err: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                req = urllib.request.Request(url=url, data=payload, method=method, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                if not obj.get("ok", False):
                    raise RelayError(str(obj.get("error") or obj.get("detail") or "relay returned ok=false"))
                if "data" in obj:
                    return obj["data"]
                return obj
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                RelayError,
                http.client.RemoteDisconnected,
                ConnectionResetError,
                BrokenPipeError,
                OSError,
            ) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_base_s * (2 ** (attempt - 1)))

        raise RelayError(f"request failed: {method} {path}, err={last_err}")

    def ping(self) -> dict[str, Any]:
        return self.request("GET", "/api/v1/ping")

    def claim_task(self, worker_id: str, lease_seconds: int) -> Optional[dict[str, Any]]:
        query = urllib.parse.urlencode(
            {
                "worker_id": worker_id,
                "lease_seconds": str(lease_seconds),
                "task_type": "single_step_sim",
            }
        )
        data = self.request("GET", f"/api/v1/tasks/claim?{query}")
        return data.get("task")

    def heartbeat_task(self, task_id: str, worker_id: str, lease_seconds: int) -> dict[str, Any]:
        body = {"worker_id": worker_id, "lease_seconds": lease_seconds}
        return self.request("POST", f"/api/v1/tasks/{urllib.parse.quote(task_id)}/heartbeat", body)

    def submit_result(
        self,
        task_id: str,
        worker_id: str,
        status: str,
        result: Optional[dict[str, Any]],
        error: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        body = {
            "worker_id": worker_id,
            "status": status,
            "result": result,
            "error": error,
        }
        return self.request("POST", f"/api/v1/tasks/{urllib.parse.quote(task_id)}/result", body)

    def worker_heartbeat(self, worker_id: str, status: str, meta: dict[str, Any]) -> dict[str, Any]:
        body = {"worker_id": worker_id, "status": status, "meta": meta}
        return self.request("POST", "/api/v1/workers/heartbeat", body)


class ConnectionMonitor:
    def __init__(self, client: RelayHttpClient, role: str, interval_s: float = 60.0):
        self.client = client
        self.role = role
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_ok: Optional[bool] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        while not self._stop.is_set():
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                self.client.ping()
                if self._last_ok is False:
                    print(f"[{ts}] [{self.role}] connection restored")
                print(f"[{ts}] [{self.role}] connection ok")
                self._last_ok = True
            except Exception as exc:
                print(f"[{ts}] [{self.role}] connection error: {exc}")
                self._last_ok = False
            self._stop.wait(self.interval_s)


class TaskHeartbeatThread:
    def __init__(self, client: RelayHttpClient, task_id: str, worker_id: str, lease_seconds: int = 120):
        self.client = client
        self.task_id = task_id
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self) -> None:
        interval = max(10, self.lease_seconds // 3)
        while not self._stop.is_set():
            try:
                self.client.heartbeat_task(self.task_id, self.worker_id, self.lease_seconds)
            except Exception as exc:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{ts}] [worker] task heartbeat error task_id={self.task_id}: {exc}")
            self._stop.wait(interval)


class ComsolSingleStepRunner:
    def __init__(self, project_root: str, mph_file: str, work_tmp_dir: str, export_label: str = "数据 1", mock: bool = False):
        self.project_root = Path(project_root)
        self.mph_file = Path(mph_file)
        self.work_tmp_dir = Path(work_tmp_dir)
        self.export_label = export_label
        self.mock = mock
        self.work_tmp_dir.mkdir(parents=True, exist_ok=True)

        if not self.mock:
            if not self.mph_file.exists():
                raise FileNotFoundError(f"mph file not found: {self.mph_file}")

    def _run_mock(self, initial_temp_text: str, angle_deg: float, heat_time_s: float) -> dict[str, Any]:
        # mock用于联调，保留输入并追加元信息
        result_text = initial_temp_text + f"\n% mock angle_deg={angle_deg}, heat_time_s={heat_time_s}\n"
        return {
            "result_temp_text": result_text,
            "avg_temp": None,
        }

    def run_single_step(self, task_id: str, initial_temp_text: str, angle_deg: float, heat_time_s: float) -> dict[str, Any]:
        if self.mock:
            return self._run_mock(initial_temp_text, angle_deg, heat_time_s)

        task_dir = self.work_tmp_dir / f"task_{task_id}_{uuid.uuid4().hex[:8]}"
        task_dir.mkdir(parents=True, exist_ok=True)
        initial_temp_file = task_dir / "temp_initial.txt"

        try:
            initial_temp_file.write_text(initial_temp_text, encoding="utf-8")

            import sys

            if str(self.project_root) not in sys.path:
                sys.path.insert(0, str(self.project_root))

            from COMSOL_Agent.COMSOLModel import COMSOLModel  # type: ignore

            model = COMSOLModel(
                mph_file=str(self.mph_file),
                export_dir=str(task_dir),
                save_copy_dir=str(task_dir),
                initial_temp_file=str(initial_temp_file),
                export_label=self.export_label,
            )

            model.iteration = 0
            run_result = model.run(sita=float(angle_deg), period=float(heat_time_s), save_copy=False)
            export_path = Path(run_result["export_path"])
            result_temp_text = export_path.read_text(encoding="utf-8", errors="ignore")
            avg_temp = run_result.get("avg_temp")
            model.close()

            return {
                "result_temp_text": result_temp_text,
                "avg_temp": avg_temp,
            }
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Windows COMSOL single-step worker")
    p.add_argument("--relay-url", default="http://122.51.42.209:18080")
    p.add_argument("--worker-id", default=f"win-worker-{socket.gethostname()}")
    p.add_argument("--project-root", default=r"F:\XMX\microwave_worker\microwave_comsol")
    p.add_argument("--mph-file", default=r"F:\XMX\microwave_worker\microwave_comsol\Env\comsol\oven_env.mph")
    p.add_argument("--work-tmp-dir", default=r"F:\XMX\microwave_worker\work_tmp")
    p.add_argument("--export-label", default="数据 1")
    p.add_argument("--claim-interval", type=float, default=2.0)
    p.add_argument("--lease-seconds", type=int, default=120)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--monitor-interval", type=float, default=60.0)
    p.add_argument("--mock", action="store_true", help="run without COMSOL for protocol debug")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    client = RelayHttpClient(
        base_url=args.relay_url,
        timeout_s=args.timeout,
        max_retries=args.retries,
    )
    monitor = ConnectionMonitor(client, role="win-worker", interval_s=args.monitor_interval)
    monitor.start()

    runner = ComsolSingleStepRunner(
        project_root=args.project_root,
        mph_file=args.mph_file,
        work_tmp_dir=args.work_tmp_dir,
        export_label=args.export_label,
        mock=args.mock,
    )

    print("[worker] started")
    print(f"[worker] relay={args.relay_url}")
    print(f"[worker] worker_id={args.worker_id}")
    print(f"[worker] mph_file={args.mph_file}")
    print(f"[worker] mock={args.mock}")

    try:
        while True:
            try:
                client.worker_heartbeat(args.worker_id, "idle", {"host": socket.gethostname()})
            except Exception as exc:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{ts}] [worker] worker heartbeat error: {exc}")

            try:
                task = client.claim_task(worker_id=args.worker_id, lease_seconds=args.lease_seconds)
            except Exception as exc:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{ts}] [worker] claim error: {exc}")
                time.sleep(args.claim_interval)
                continue

            if not task:
                time.sleep(args.claim_interval)
                continue

            task_id = task["id"]
            payload = task["payload"] or {}
            print(f"[worker] claimed task_id={task_id}")

            hb = TaskHeartbeatThread(client, task_id=task_id, worker_id=args.worker_id, lease_seconds=args.lease_seconds)
            hb.start()
            started = time.time()
            try:
                angle_deg = float(payload["angle_deg"])
                heat_time_s = float(payload["heat_time_s"])
                initial_temp_text = str(payload["initial_temp_text"])

                result_data = runner.run_single_step(
                    task_id=task_id,
                    initial_temp_text=initial_temp_text,
                    angle_deg=angle_deg,
                    heat_time_s=heat_time_s,
                )
                result = {
                    "schema_version": "single_step_result_v2",
                    "task_id": task_id,
                    "duration_s": time.time() - started,
                    "avg_temp": result_data.get("avg_temp"),
                    "result_temp_text": result_data["result_temp_text"],
                }
                client.submit_result(task_id, args.worker_id, "succeeded", result=result, error=None)
                print(f"[worker] task succeeded task_id={task_id}, duration_s={result['duration_s']:.2f}")
            except Exception as exc:
                err = {
                    "code": "ERR_WORKER_EXECUTE",
                    "message": f"{type(exc).__name__}: {exc}",
                    "retryable": True,
                    "traceback": traceback.format_exc(limit=5),
                }
                try:
                    client.submit_result(task_id, args.worker_id, "failed", result=None, error=err)
                except Exception as submit_exc:
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[{ts}] [worker] submit_result failed task_id={task_id}: {submit_exc}")
                print(f"[worker] task failed task_id={task_id}, err={err['message']}")
            finally:
                hb.stop()
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()

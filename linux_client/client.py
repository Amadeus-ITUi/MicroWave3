from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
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
                http.client.IncompleteRead,
                http.client.HTTPException,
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

    def create_task(self, payload: dict[str, Any], idempotency_key: str) -> dict[str, Any]:
        body = {
            "task_type": "single_step_sim",
            "payload": payload,
            "idempotency_key": idempotency_key,
        }
        return self.request("POST", "/api/v1/tasks", body)

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        return self.request("GET", f"/api/v1/tasks/{urllib.parse.quote(task_id)}/status")

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self.request("GET", f"/api/v1/tasks/{urllib.parse.quote(task_id)}")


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


def _validate_inputs(initial_file: str, angle_deg: float, heat_time_s: float) -> None:
    if not Path(initial_file).exists():
        raise ValueError(f"initial_file not found: {initial_file}")
    if angle_deg < 0 or angle_deg > 360:
        raise ValueError(f"angle_deg out of range [0, 360]: {angle_deg}")
    if heat_time_s <= 0:
        raise ValueError(f"heat_time_s must be > 0: {heat_time_s}")


def submit_single_step(
    initial_file: str,
    output_file: str,
    angle_deg: float,
    heat_time_s: float,
    *,
    relay_url: str,
    timeout_s: float = 120.0,
    retries: int = 5,
    poll_s: float = 2.0,
    wait_timeout_s: float = 180.0,
    idempotency_key: Optional[str] = None,
    monitor_interval_s: float = 60.0,
) -> dict[str, Any]:
    _validate_inputs(initial_file, angle_deg, heat_time_s)

    initial_temp_text = Path(initial_file).read_text(encoding="utf-8")
    payload_task_id = str(uuid.uuid4())
    idem = idempotency_key or payload_task_id
    payload = {
        "schema_version": "single_step_sim_v2",
        "task_id": payload_task_id,
        "angle_deg": float(angle_deg),
        "heat_time_s": float(heat_time_s),
        "initial_temp_text": initial_temp_text,
        "idempotency_key": idem,
    }

    client = RelayHttpClient(base_url=relay_url, timeout_s=timeout_s, max_retries=retries)
    monitor = ConnectionMonitor(client, role="linux-client", interval_s=monitor_interval_s)
    monitor.start()
    try:
        task = client.create_task(payload=payload, idempotency_key=idem)
        task_id = task["id"]
        print(f"[linux] task submitted id={task_id}, status={task['status']}")

        start = time.time()
        while True:
            status_obj = client.get_task_status(task_id)
            status = status_obj["status"]
            if status in ("succeeded", "failed"):
                break
            if time.time() - start > wait_timeout_s:
                raise RelayError(f"wait result timeout task_id={task_id}")
            time.sleep(poll_s)

        task_full = client.get_task(task_id)
        status = task_full["status"]
        if status == "failed":
            return {
                "task_id": task_id,
                "status": status,
                "avg_temp": None,
                "duration_s": None,
                "output_file": output_file,
                "error": task_full.get("error"),
            }

        result = task_full.get("result") or {}
        result_temp_text = result.get("result_temp_text")
        if result_temp_text is None:
            raise RelayError("missing result_temp_text")

        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result_temp_text, encoding="utf-8")

        return {
            "task_id": task_id,
            "status": status,
            "avg_temp": result.get("avg_temp"),
            "duration_s": result.get("duration_s"),
            "output_file": str(out_path),
            "error": None,
        }
    finally:
        monitor.stop()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Linux single-step COMSOL client")
    p.add_argument("--relay-url", default="http://122.51.42.209:18080")
    p.add_argument("--initial-file", required=True)
    p.add_argument("--output-file", required=True)
    p.add_argument("--angle-deg", required=True, type=float)
    p.add_argument("--heat-time-s", required=True, type=float)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--wait-timeout", type=float, default=180.0)
    p.add_argument("--idempotency-key", default=None)
    p.add_argument("--monitor-interval", type=float, default=60.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = submit_single_step(
        initial_file=args.initial_file,
        output_file=args.output_file,
        angle_deg=args.angle_deg,
        heat_time_s=args.heat_time_s,
        relay_url=args.relay_url,
        timeout_s=args.timeout,
        retries=args.retries,
        poll_s=args.poll,
        wait_timeout_s=args.wait_timeout,
        idempotency_key=args.idempotency_key,
        monitor_interval_s=args.monitor_interval,
    )
    print(f"[linux] result={json.dumps(result, ensure_ascii=False)}")
    if result["status"] == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

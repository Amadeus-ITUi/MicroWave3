from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from .client import ConnectionMonitor, RelayError, RelayHttpClient

FIXED_ANGLES = [i * 15 for i in range(24)]


def _step_prefix(round_idx: int, step_idx: int, angle_deg: int) -> str:
    return f"round_{round_idx:03d}_step_{step_idx:03d}_deg_{angle_deg:03d}"


def _submit_single_step_text(
    client: RelayHttpClient,
    initial_temp_text: str,
    angle_deg: float,
    heat_time_s: float,
    *,
    poll_s: float,
    wait_timeout_s: float,
    idempotency_key: str,
) -> dict[str, Any]:
    payload_task_id = str(uuid.uuid4())
    payload = {
        "schema_version": "single_step_sim_v2",
        "task_id": payload_task_id,
        "angle_deg": float(angle_deg),
        "heat_time_s": float(heat_time_s),
        "initial_temp_text": initial_temp_text,
        "idempotency_key": idempotency_key,
    }

    task = client.create_task(payload=payload, idempotency_key=idempotency_key)
    task_id = task["id"]
    print(f"[linux-v1] step submit task_id={task_id}, angle={angle_deg}, heat_time_s={heat_time_s}")

    start = time.time()
    while True:
        try:
            status_obj = client.get_task_status(task_id)
            status = status_obj["status"]
        except Exception as exc:
            # Transient network/server hiccup: keep polling within overall timeout.
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{now}] [linux-v1] status poll transient error task_id={task_id}: {exc}")
            if time.time() - start > wait_timeout_s:
                raise RelayError(f"wait result timeout task_id={task_id}, last_err={exc}") from exc
            time.sleep(poll_s)
            continue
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
            "result_temp_text": None,
            "avg_temp": None,
            "duration_s": None,
            "error": task_full.get("error"),
        }

    result = task_full.get("result") or {}
    result_temp_text = result.get("result_temp_text")
    if result_temp_text is None:
        raise RelayError("missing result_temp_text")

    return {
        "task_id": task_id,
        "status": status,
        "result_temp_text": result_temp_text,
        "avg_temp": result.get("avg_temp"),
        "duration_s": result.get("duration_s"),
        "error": None,
    }


def _parse_comsol_points(raw_text: str) -> list[tuple[float, float, float, float]]:
    points: list[tuple[float, float, float, float]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        try:
            x = float(parts[0])
            y = float(parts[1])
            z = float(parts[2])
            t = float(parts[3])
        except ValueError:
            continue
        points.append((x, y, z, t))
    if not points:
        raise ValueError("no valid data rows parsed from raw COMSOL text")
    return points


def _extract_top_surface_points(
    points: list[tuple[float, float, float, float]],
    z_tol: float,
) -> tuple[list[tuple[float, float, float]], float]:
    z_max = max(p[2] for p in points)
    top = [(x, y, t) for (x, y, z, t) in points if abs(z - z_max) <= z_tol]
    if not top:
        raise ValueError(f"no top-surface points found with z_tol={z_tol}, z_max={z_max}")
    return top, z_max


def _idw_interpolate(
    samples: list[tuple[float, float, float]],
    xq: float,
    yq: float,
    *,
    k: int = 8,
    power: float = 2.0,
) -> float:
    dists: list[tuple[float, float]] = []
    for x, y, t in samples:
        dx = x - xq
        dy = y - yq
        d2 = dx * dx + dy * dy
        if d2 == 0.0:
            return t
        dists.append((d2, t))

    dists.sort(key=lambda it: it[0])
    nearest = dists[: max(1, min(k, len(dists)))]

    w_sum = 0.0
    wt_sum = 0.0
    for d2, t in nearest:
        # weight = 1 / d^power; d^2 -> d2^(power/2)
        w = 1.0 / (d2 ** (power / 2.0))
        w_sum += w
        wt_sum += w * t
    return wt_sum / w_sum


def _resample_top_surface_to_32x32(
    top_points: list[tuple[float, float, float]],
) -> list[tuple[int, int, float]]:
    xs = [p[0] for p in top_points]
    ys = [p[1] for p in top_points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_span = x_max - x_min
    y_span = y_max - y_min
    if x_span == 0.0 or y_span == 0.0:
        raise ValueError("invalid top-surface XY range for resampling")

    grid: list[tuple[int, int, float]] = []
    for y_idx in range(32):
        yq = y_min + y_span * (y_idx / 31.0)
        for x_idx in range(32):
            xq = x_min + x_span * (x_idx / 31.0)
            tq = _idw_interpolate(top_points, xq, yq, k=8, power=2.0)
            grid.append((x_idx, y_idx, tq))
    return grid


def _compute_cov(grid: list[tuple[int, int, float]], base_temp_k: float) -> dict[str, Any]:
    temps = [t for _, _, t in grid]
    temp_mean = statistics.fmean(temps)
    temp_std = statistics.pstdev(temps) if len(temps) > 1 else 0.0
    delta_mean = temp_mean - base_temp_k

    if delta_mean <= 0:
        return {
            "temp_mean": temp_mean,
            "temp_std": temp_std,
            "delta_mean": delta_mean,
            "cov": None,
            "reason": "delta_mean_le_0",
        }

    cov = temp_std / delta_mean
    return {
        "temp_mean": temp_mean,
        "temp_std": temp_std,
        "delta_mean": delta_mean,
        "cov": cov,
        "reason": None,
    }


def _load_duration_sequence(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema_version") != "v1_duration_sequence":
        raise ValueError("duration sequence schema_version must be v1_duration_sequence")
    steps = obj.get("steps")
    if not isinstance(steps, list) or len(steps) != 24:
        raise ValueError("duration sequence must contain exactly 24 steps")

    normalized: list[dict[str, Any]] = []
    for i, step in enumerate(steps):
        angle = int(step["angle_deg"])
        expected = FIXED_ANGLES[i]
        if angle != expected:
            raise ValueError(f"step[{i}] angle must be {expected}, got {angle}")
        heat_time = float(step["heat_time_s"])
        if heat_time < 0 or heat_time > 1:
            raise ValueError(f"step[{i}] heat_time_s out of range [0,1]: {heat_time}")
        normalized.append(
            {
                "step_idx": i,
                "angle_deg": angle,
                "heat_time_s": heat_time,
            }
        )

    return {
        "schema_version": "v1_duration_sequence",
        "sequence_id": str(obj.get("sequence_id") or path.stem),
        "base_temp_k": float(obj.get("base_temp_k", 293.15)),
        "steps": normalized,
    }


def _generate_random_duration_sequence(seed: Optional[int], base_temp_k: float) -> dict[str, Any]:
    rng = random.Random(seed)
    steps = []
    for i, angle in enumerate(FIXED_ANGLES):
        steps.append(
            {
                "step_idx": i,
                "angle_deg": angle,
                "heat_time_s": rng.uniform(0.0, 1.0),
            }
        )
    return {
        "schema_version": "v1_duration_sequence",
        "sequence_id": f"random_{int(time.time())}",
        "base_temp_k": base_temp_k,
        "steps": steps,
    }


def run_v1_sequence(
    *,
    relay_url: str,
    initial_file: str,
    data_root: str = "/home/angela/MicroWave3/data",
    run_id: str = "test",
    duration_sequence_file: Optional[str] = None,
    base_temp_k: float = 293.15,
    random_seed: Optional[int] = None,
    round_idx: int = 1,
    timeout_s: float = 120.0,
    retries: int = 5,
    poll_s: float = 2.0,
    wait_timeout_s: float = 180.0,
    monitor_interval_s: float = 60.0,
    z_tol: float = 1e-6,
) -> dict[str, Any]:
    initial_path = Path(initial_file)
    if not initial_path.exists():
        raise FileNotFoundError(f"initial file not found: {initial_file}")

    run_dir = Path(data_root) / run_id
    input_dir = run_dir / "input"
    raw_dir = run_dir / "output" / "raw"
    grid_dir = run_dir / "output" / "32x32"
    input_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)

    if duration_sequence_file:
        sequence = _load_duration_sequence(Path(duration_sequence_file))
    else:
        sequence = _generate_random_duration_sequence(seed=random_seed, base_temp_k=base_temp_k)

    if "base_temp_k" not in sequence:
        sequence["base_temp_k"] = base_temp_k
    base_temp_k = float(sequence["base_temp_k"])

    duration_path = run_dir / "duration_sequence.json"
    duration_path.write_text(json.dumps(sequence, ensure_ascii=False, indent=2), encoding="utf-8")

    cov_summary_path = grid_dir / "cov_summary.json"
    cov_records: list[dict[str, Any]] = []

    client = RelayHttpClient(base_url=relay_url, timeout_s=timeout_s, max_retries=retries)
    monitor = ConnectionMonitor(client, role="linux-client", interval_s=monitor_interval_s)
    monitor.start()

    current_input_text = initial_path.read_text(encoding="utf-8")
    step_results: list[dict[str, Any]] = []

    try:
        for step in sequence["steps"]:
            step_idx = int(step["step_idx"])
            angle_deg = int(step["angle_deg"])
            heat_time_s = float(step["heat_time_s"])
            prefix = _step_prefix(round_idx, step_idx, angle_deg)

            input_file = input_dir / f"{prefix}_input.txt"
            raw_file = raw_dir / f"{prefix}_raw.txt"
            grid_file = grid_dir / f"{prefix}_32x32.txt"

            input_file.write_text(current_input_text, encoding="utf-8")

            idem = f"{run_id}:round{round_idx}:step{step_idx}:angle{angle_deg}:time{heat_time_s:.6f}"
            task_result = _submit_single_step_text(
                client=client,
                initial_temp_text=current_input_text,
                angle_deg=angle_deg,
                heat_time_s=heat_time_s,
                poll_s=poll_s,
                wait_timeout_s=wait_timeout_s,
                idempotency_key=idem,
            )

            if task_result["status"] == "failed":
                raise RelayError(f"step failed step_idx={step_idx}, error={task_result['error']}")

            result_temp_text = task_result["result_temp_text"]
            raw_file.write_text(result_temp_text, encoding="utf-8")

            points = _parse_comsol_points(result_temp_text)
            top_points, z_max = _extract_top_surface_points(points, z_tol=z_tol)
            grid = _resample_top_surface_to_32x32(top_points)
            with grid_file.open("w", encoding="utf-8") as f:
                for x_idx, y_idx, temp_k in grid:
                    f.write(f"{x_idx} {y_idx} {temp_k:.12f}\n")

            cov_info = _compute_cov(grid, base_temp_k=base_temp_k)
            cov_record = {
                "round_idx": round_idx,
                "step_idx": step_idx,
                "angle_deg": angle_deg,
                "heat_time_s": heat_time_s,
                "base_temp_k": base_temp_k,
                "z_max": z_max,
                "temp_mean": cov_info["temp_mean"],
                "temp_std": cov_info["temp_std"],
                "delta_mean": cov_info["delta_mean"],
                "cov": cov_info["cov"],
                "reason": cov_info["reason"],
                "raw_file": str(raw_file.relative_to(run_dir)),
                "grid_file": str(grid_file.relative_to(run_dir)),
                "task_id": task_result["task_id"],
                "duration_s": task_result["duration_s"],
            }
            cov_records.append(cov_record)
            cov_summary_path.write_text(json.dumps(cov_records, ensure_ascii=False, indent=2), encoding="utf-8")

            step_results.append(
                {
                    "step_idx": step_idx,
                    "angle_deg": angle_deg,
                    "heat_time_s": heat_time_s,
                    "task_id": task_result["task_id"],
                    "raw_file": str(raw_file),
                    "grid_file": str(grid_file),
                    "cov": cov_info["cov"],
                }
            )

            # next step input = current raw output
            current_input_text = result_temp_text
            print(
                f"[linux-v1] step={step_idx:03d} angle={angle_deg} heat_time_s={heat_time_s:.4f} "
                f"cov={cov_info['cov']}"
            )
    finally:
        monitor.stop()

    summary = {
        "schema_version": "v1_run_summary",
        "run_id": run_id,
        "round_idx": round_idx,
        "initial_file": str(initial_path),
        "duration_sequence_file": str(duration_path),
        "base_temp_k": base_temp_k,
        "steps": step_results,
        "cov_summary_file": str(cov_summary_path),
    }
    summary_file = run_dir / "run_summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V1 24-step continuous simulation client")
    p.add_argument("--relay-url", default="http://122.51.42.209:18080")
    p.add_argument("--initial-file", default="/home/angela/MicroWave3/initial_txt/temp_initial_293.15.txt")
    p.add_argument("--data-root", default="/home/angela/MicroWave3/data")
    p.add_argument("--run-id", default="test")
    p.add_argument("--duration-sequence-file", default=None)
    p.add_argument("--base-temp-k", type=float, default=293.15)
    p.add_argument("--random-seed", type=int, default=None)
    p.add_argument("--round-idx", type=int, default=1)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--wait-timeout", type=float, default=180.0)
    p.add_argument("--monitor-interval", type=float, default=60.0)
    p.add_argument("--z-tol", type=float, default=1e-6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_v1_sequence(
        relay_url=args.relay_url,
        initial_file=args.initial_file,
        data_root=args.data_root,
        run_id=args.run_id,
        duration_sequence_file=args.duration_sequence_file,
        base_temp_k=args.base_temp_k,
        random_seed=args.random_seed,
        round_idx=args.round_idx,
        timeout_s=args.timeout,
        retries=args.retries,
        poll_s=args.poll,
        wait_timeout_s=args.wait_timeout,
        monitor_interval_s=args.monitor_interval,
        z_tol=args.z_tol,
    )
    print(f"[linux-v1] summary={json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()

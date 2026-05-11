from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .client import ConnectionMonitor, RelayError, RelayHttpClient
from .recurrent_sac import RecurrentSACPlanner
from .v1_sequence import (
    _compute_cov,
    _extract_top_surface_points,
    _parse_comsol_points,
    _resample_top_surface_to_32x32,
    _step_prefix,
    _submit_single_step_text,
)
from .v2_planner import build_random_adjustment_plan, validate_round_plan

FIXED_ANGLES = [i * 15 for i in range(24)]
LEARNING_ROUND_IDX = 1
TOTAL_ROUNDS = 4
LEARNING_HEAT_TIME_S = 0.1
ADJUSTMENT_TOTAL_HEAT_TIME_S = 7.2

RoundPlannerFn = Callable[[dict[str, Any]], dict[str, Any]]


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _load_json_file(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_grid_as_matrix_txt(path: Path, grid: list[tuple[int, int, float]]) -> None:
    matrix = [[0.0 for _ in range(32)] for _ in range(32)]
    for x_idx, y_idx, temp_k in grid:
        matrix[y_idx][x_idx] = float(temp_k)
    with path.open("w", encoding="utf-8") as f:
        for row in matrix:
            f.write(" ".join(f"{v:.12f}" for v in row) + "\n")


def _build_round_history_feature(
    rl_records: list[dict[str, Any]],
    *,
    window: int = 3,
    action_dim: int = 24,
) -> list[float]:
    # Flatten recent rounds as [action_24..., cov_delta] blocks.
    block_dim = action_dim + 1
    if not rl_records:
        return [0.0] * (window * block_dim)

    blocks: list[list[float]] = []
    for r in rl_records[-window:]:
        action = list((r.get("action") or {}).get("heat_times_s") or [])
        action = [float(v) for v in action[:action_dim]]
        if len(action) < action_dim:
            action = action + [0.0] * (action_dim - len(action))
        reward_obj = r.get("reward") or {}
        cov_start = reward_obj.get("cov_start")
        cov_end = reward_obj.get("cov_end")
        cov_delta = 0.0
        if cov_start is not None and cov_end is not None:
            cov_delta = float(cov_end) - float(cov_start)
        blocks.append(action + [cov_delta])

    while len(blocks) < window:
        blocks.insert(0, [0.0] * block_dim)
    flat: list[float] = []
    for b in blocks:
        flat.extend(b)
    return flat


def _estimate_initial_temp_mean(initial_temp_text: str, base_temp_k: float, z_tol: float) -> float:
    try:
        points = _parse_comsol_points(initial_temp_text)
        top_points, _ = _extract_top_surface_points(points, z_tol=z_tol)
        grid = _resample_top_surface_to_32x32(top_points)
        cov_info = _compute_cov(grid, base_temp_k=base_temp_k)
        return float(cov_info["temp_mean"])
    except Exception:
        return float(base_temp_k)


def _build_learning_round_plan() -> dict[str, Any]:
    steps = []
    for i, angle in enumerate(FIXED_ANGLES):
        steps.append(
            {
                "step_idx": i,
                "angle_deg": angle,
                "heat_time_s": LEARNING_HEAT_TIME_S,
            }
        )
    return {
        "schema_version": "v2_round_plan",
        "planner": "fixed_learning",
        "round_idx": LEARNING_ROUND_IDX,
        "total_heat_time_s": LEARNING_HEAT_TIME_S * len(FIXED_ANGLES),
        "steps": steps,
    }


def _default_round_planner(request_json: dict[str, Any], random_seed: Optional[int]) -> dict[str, Any]:
    constraints = request_json["constraints"]
    return build_random_adjustment_plan(
        round_idx=int(request_json["round_idx"]),
        angles=[int(v) for v in constraints["angles"]],
        total_heat_time_s=float(constraints["total_heat_time_s"]),
        seed=random_seed,
    )


def run_v2_sequence(
    *,
    relay_url: str,
    initial_file: str,
    data_root: str = "/home/angela/MicroWave3/data",
    run_id: str = "test_v2",
    base_temp_k: float = 293.15,
    random_seed: Optional[int] = None,
    timeout_s: float = 120.0,
    retries: int = 5,
    poll_s: float = 2.0,
    wait_timeout_s: float = 180.0,
    monitor_interval_s: float = 60.0,
    z_tol: float = 1e-6,
    round_planner: Optional[RoundPlannerFn] = None,
    planner_mode: str = "random",
    max_episodes: int = 1,
    max_rl_steps: Optional[int] = None,
    resume: bool = True,
) -> dict[str, Any]:
    if max_episodes <= 0:
        raise ValueError(f"max_episodes must be > 0, got {max_episodes}")
    if max_rl_steps is not None and max_rl_steps <= 0:
        raise ValueError(f"max_rl_steps must be > 0, got {max_rl_steps}")

    initial_path = Path(initial_file)
    if not initial_path.exists():
        raise FileNotFoundError(f"initial file not found: {initial_file}")

    run_dir = Path(data_root) / run_id
    input_dir = run_dir / "input"
    raw_dir = run_dir / "output" / "raw"
    grid_dir = run_dir / "output" / "32x32"
    planner_dir = run_dir / "algorithm"
    learning_dir = run_dir / "learning_circle"
    rl_dir = run_dir / "rl"
    micro_dir = run_dir / "micro"
    tensors_obs_dir = run_dir / "tensors" / "obs"
    tensors_next_obs_dir = run_dir / "tensors" / "next_obs"
    run_config_file = run_dir / "run_config.json"
    rl_steps_file = rl_dir / "rl_steps.jsonl"
    micro_steps_file = micro_dir / "micro_steps.jsonl"
    episode_summary_file = rl_dir / "episode_summary.json"
    input_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)
    planner_dir.mkdir(parents=True, exist_ok=True)
    learning_dir.mkdir(parents=True, exist_ok=True)
    rl_dir.mkdir(parents=True, exist_ok=True)
    micro_dir.mkdir(parents=True, exist_ok=True)
    tensors_obs_dir.mkdir(parents=True, exist_ok=True)
    tensors_next_obs_dir.mkdir(parents=True, exist_ok=True)

    cov_summary_path = grid_dir / "cov_summary.json"
    duration_path = run_dir / "duration_sequence.json"
    summary_file = run_dir / "run_summary.json"

    cov_records: list[dict[str, Any]] = []
    rl_records: list[dict[str, Any]] = []
    round_plans: list[dict[str, Any]] = []
    step_results: list[dict[str, Any]] = []

    run_config = {
        "schema_version": "v3_run_config",
        "run_id": run_id,
        "algorithm": planner_mode,
        "resume": bool(resume),
        "max_episodes": int(max_episodes),
        "max_rl_steps": int(max_rl_steps) if max_rl_steps is not None else None,
        "rl_step_definition": "one_round_decision",
        "micro_step_definition": "one_comsol_call",
        "angles": FIXED_ANGLES,
        "learning_round": {
            "round_idx": LEARNING_ROUND_IDX,
            "heat_time_s_each": LEARNING_HEAT_TIME_S,
            "total_heat_time_s": LEARNING_HEAT_TIME_S * len(FIXED_ANGLES),
        },
        "adjust_round": {
            "round_start_idx": LEARNING_ROUND_IDX + 1,
            "total_heat_time_s": ADJUSTMENT_TOTAL_HEAT_TIME_S,
            "min_heat_time_s": 0.0,
        },
        "created_at": _now_iso(),
    }
    run_config_file.write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    if resume:
        cov_obj = _load_json_file(cov_summary_path)
        if isinstance(cov_obj, list):
            cov_records = [v for v in cov_obj if isinstance(v, dict)]
        rl_records = _load_jsonl(rl_steps_file)
        duration_obj = _load_json_file(duration_path)
        if isinstance(duration_obj, dict) and isinstance(duration_obj.get("rounds"), list):
            round_plans = [v for v in duration_obj["rounds"] if isinstance(v, dict)]
        summary_obj = _load_json_file(summary_file)
        if isinstance(summary_obj, dict) and isinstance(summary_obj.get("steps"), list):
            step_results = [v for v in summary_obj["steps"] if isinstance(v, dict)]
    else:
        rl_steps_file.write_text("", encoding="utf-8")
        micro_steps_file.write_text("", encoding="utf-8")

    client = RelayHttpClient(base_url=relay_url, timeout_s=timeout_s, max_retries=retries)
    monitor = ConnectionMonitor(client, role="linux-client-v3", interval_s=monitor_interval_s)
    monitor.start()

    initial_text = initial_path.read_text(encoding="utf-8")
    initial_temp_mean = _estimate_initial_temp_mean(
        initial_temp_text=initial_text,
        base_temp_k=base_temp_k,
        z_tol=z_tol,
    )
    micro_records = _load_jsonl(micro_steps_file) if resume else []
    global_micro_step = 0
    if micro_records:
        global_micro_step = int(micro_records[-1].get("global_micro_step") or 0)

    global_rl_step = 0
    if rl_records:
        global_rl_step = int(rl_records[-1].get("global_rl_step") or 0)

    latest_episode_id = 0
    if rl_records:
        latest_episode_id = int(rl_records[-1].get("episode_id") or 0)
    elif micro_records:
        latest_episode_id = int(micro_records[-1].get("episode_id") or 0)

    stop_reason: Optional[str] = None
    latest_learn_rate_file: Optional[Path] = None

    sac_planner: Optional[RecurrentSACPlanner] = None
    if round_planner is not None:
        active_planner = round_planner
    elif planner_mode == "recurrent_sac":
        sac_planner = RecurrentSACPlanner(
            run_dir=run_dir,
            action_dim=len(FIXED_ANGLES),
            total_heat_time_s=ADJUSTMENT_TOTAL_HEAT_TIME_S,
            random_seed=random_seed,
        )
        active_planner = sac_planner.plan
    else:
        active_planner = lambda request_json: _default_round_planner(request_json, random_seed)

    try:
        start_episode = 1
        if resume and latest_episode_id > 0:
            start_episode = latest_episode_id + 1

        for episode_id in range(start_episode, max_episodes + 1):
            latest_episode_id = episode_id
            if max_rl_steps is not None and global_rl_step >= max_rl_steps:
                stop_reason = "max_rl_steps_reached_before_episode"
                break

            current_input_text = initial_text
            learning_rate_records: list[dict[str, Any]] = []
            learn_rate_file = learning_dir / f"learn_rate_24_ep_{episode_id:04d}.json"

            for round_idx in range(1, TOTAL_ROUNDS + 1):
                if round_idx >= 2 and max_rl_steps is not None and global_rl_step >= max_rl_steps:
                    stop_reason = "max_rl_steps_reached"
                    break

                round_micro_start_idx = global_micro_step
                round_cov_start = cov_records[-1]["cov"] if cov_records else None
                history_feature = _build_round_history_feature(
                    rl_records,
                    window=3,
                    action_dim=len(FIXED_ANGLES),
                )
                state_file_rel = None
                if round_idx >= 2:
                    global_rl_step += 1
                    state_file_abs = tensors_obs_dir / f"rl_step_{global_rl_step:06d}_temp_32x32.txt"
                    try:
                        state_points = _parse_comsol_points(current_input_text)
                        state_top, _ = _extract_top_surface_points(state_points, z_tol=z_tol)
                        state_grid = _resample_top_surface_to_32x32(state_top)
                        _write_grid_as_matrix_txt(state_file_abs, state_grid)
                        state_file_rel = str(state_file_abs.relative_to(run_dir))
                        if round_cov_start is None:
                            state_cov = _compute_cov(state_grid, base_temp_k=base_temp_k)
                            round_cov_start = state_cov["cov"]
                    except Exception:
                        state_file_rel = None

                if round_idx == LEARNING_ROUND_IDX:
                    round_plan = _build_learning_round_plan()
                else:
                    algo_request = {
                        "schema_version": "v2_algo_request",
                        "run_id": run_id,
                        "episode_id": episode_id,
                        "round_idx": round_idx,
                        "phase": "adjustment",
                        "constraints": {
                            "num_steps": len(FIXED_ANGLES),
                            "angles": FIXED_ANGLES,
                            "min_heat_time_s": 0.0,
                            "total_heat_time_s": ADJUSTMENT_TOTAL_HEAT_TIME_S,
                        },
                        "state": {
                            "previous_round_idx": round_idx - 1,
                            "executed_steps": len(step_results),
                            "cov_records_count": len(cov_records),
                            "cov_current": round_cov_start,
                            "history_feature": history_feature,
                            "state_temp_32x32_file": state_file_rel,
                            "learn_rate_24_file": str(learn_rate_file.relative_to(run_dir))
                            if learn_rate_file.exists()
                            else None,
                        },
                    }
                    req_file = planner_dir / f"episode_{episode_id:04d}_round_{round_idx:03d}_request.json"
                    req_file.write_text(json.dumps(algo_request, ensure_ascii=False, indent=2), encoding="utf-8")

                    planned = active_planner(algo_request)
                    round_plan = validate_round_plan(
                        planned,
                        round_idx=round_idx,
                        angles=FIXED_ANGLES,
                        total_heat_time_s=ADJUSTMENT_TOTAL_HEAT_TIME_S,
                    )
                    plan_file = planner_dir / f"episode_{episode_id:04d}_round_{round_idx:03d}_plan.json"
                    plan_file.write_text(json.dumps(round_plan, ensure_ascii=False, indent=2), encoding="utf-8")

                round_plans.append({"episode_id": episode_id, **round_plan})
                round_last_cov: Optional[float] = None
                round_last_grid: Optional[list[tuple[int, int, float]]] = None
                round_prev_temp_mean: Optional[float] = (
                    cov_records[-1]["temp_mean"] if cov_records else initial_temp_mean
                )

                for step in round_plan["steps"]:
                    step_idx = int(step["step_idx"])
                    angle_deg = int(step["angle_deg"])
                    heat_time_s = float(step["heat_time_s"])
                    prefix = _step_prefix(round_idx, step_idx, angle_deg)
                    input_file = input_dir / f"ep_{episode_id:04d}_{prefix}_input.txt"
                    raw_file = raw_dir / f"ep_{episode_id:04d}_{prefix}_raw.txt"
                    grid_file = grid_dir / f"ep_{episode_id:04d}_{prefix}_32x32.txt"
                    input_file.write_text(current_input_text, encoding="utf-8")

                    idem = (
                        f"{run_id}:ep{episode_id}:round{round_idx}:step{step_idx}:angle{angle_deg}:"
                        f"time{heat_time_s:.9f}"
                    )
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
                        raise RelayError(
                            f"step failed episode_id={episode_id}, round_idx={round_idx}, "
                            f"step_idx={step_idx}, error={task_result['error']}"
                        )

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
                        "episode_id": episode_id,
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
                    round_last_cov = cov_info["cov"]
                    round_last_grid = grid

                    if round_idx == LEARNING_ROUND_IDX:
                        if round_prev_temp_mean is not None and heat_time_s > 0:
                            heating_rate = (cov_info["temp_mean"] - round_prev_temp_mean) / heat_time_s
                        else:
                            heating_rate = None
                        learning_rate_records.append(
                            {
                                "step_idx": step_idx,
                                "angle_deg": angle_deg,
                                "heat_time_s": heat_time_s,
                                "temp_mean": cov_info["temp_mean"],
                                "prev_temp_mean": round_prev_temp_mean,
                                "heating_rate_k_per_s": heating_rate,
                            }
                        )
                    round_prev_temp_mean = cov_info["temp_mean"]

                    step_results.append(
                        {
                            "episode_id": episode_id,
                            "round_idx": round_idx,
                            "step_idx": step_idx,
                            "angle_deg": angle_deg,
                            "heat_time_s": heat_time_s,
                            "task_id": task_result["task_id"],
                            "raw_file": str(raw_file),
                            "grid_file": str(grid_file),
                            "cov": cov_info["cov"],
                        }
                    )

                    global_micro_step += 1
                    micro_record = {
                        "schema_version": "v3_micro_step",
                        "run_id": run_id,
                        "episode_id": episode_id,
                        "global_micro_step": global_micro_step,
                        "global_rl_step": global_rl_step if round_idx >= 2 else None,
                        "round_idx": round_idx,
                        "step_idx": step_idx,
                        "angle_deg": angle_deg,
                        "heat_time_s": heat_time_s,
                        "task_id": task_result["task_id"],
                        "input_file": str(input_file.relative_to(run_dir)),
                        "raw_file": str(raw_file.relative_to(run_dir)),
                        "grid_file": str(grid_file.relative_to(run_dir)),
                        "temp_mean": cov_info["temp_mean"],
                        "temp_std": cov_info["temp_std"],
                        "delta_mean": cov_info["delta_mean"],
                        "cov": cov_info["cov"],
                        "duration_s": task_result["duration_s"],
                        "status": task_result["status"],
                        "created_at": _now_iso(),
                    }
                    _append_jsonl(micro_steps_file, micro_record)
                    current_input_text = result_temp_text
                    print(
                        f"[linux-v3] ep={episode_id:04d} round={round_idx:03d} step={step_idx:03d} "
                        f"angle={angle_deg} heat_time_s={heat_time_s:.6f} cov={cov_info['cov']}"
                    )

                if round_idx == LEARNING_ROUND_IDX:
                    learn_rate_obj = {
                        "schema_version": "v3_learn_rate_24",
                        "run_id": run_id,
                        "episode_id": episode_id,
                        "round_idx": LEARNING_ROUND_IDX,
                        "steps": learning_rate_records,
                        "created_at": _now_iso(),
                    }
                    learn_rate_file.write_text(json.dumps(learn_rate_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                    (learning_dir / "learn_rate_24.json").write_text(
                        json.dumps(learn_rate_obj, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    latest_learn_rate_file = learning_dir / "learn_rate_24.json"
                else:
                    action_heat_times = [float(v["heat_time_s"]) for v in round_plan["steps"]]
                    round_cov_end = round_last_cov
                    if round_cov_start is not None and round_cov_end is not None:
                        reward_value = round_cov_start - round_cov_end
                    elif round_cov_end is not None:
                        reward_value = -round_cov_end
                    else:
                        reward_value = 0.0

                    next_state_file_rel = None
                    if round_last_grid is not None:
                        next_state_file_abs = tensors_next_obs_dir / f"rl_step_{global_rl_step:06d}_temp_32x32.txt"
                        _write_grid_as_matrix_txt(next_state_file_abs, round_last_grid)
                        next_state_file_rel = str(next_state_file_abs.relative_to(run_dir))

                    rl_record = {
                        "schema_version": "v3_rl_step",
                        "run_id": run_id,
                        "episode_id": episode_id,
                        "global_rl_step": global_rl_step,
                        "round_idx": round_idx,
                        "state_ref": {
                            "temp_32x32_file": state_file_rel,
                            "cov_current": round_cov_start,
                            "learn_rate_24_file": str(learn_rate_file.relative_to(run_dir))
                            if learn_rate_file.exists()
                            else None,
                            "history_feature": history_feature,
                        },
                        "action": {
                            "type": "round_plan_24",
                            "planner": round_plan.get("planner"),
                            "heat_times_s": action_heat_times,
                            "sum_heat_time_s": sum(action_heat_times),
                        },
                        "reward": {
                            "value": reward_value,
                            "cov_start": round_cov_start,
                            "cov_end": round_cov_end,
                        },
                        "next_state_ref": {
                            "temp_32x32_file": next_state_file_rel,
                            "cov_next": round_cov_end,
                        },
                        "done": round_idx == TOTAL_ROUNDS,
                        "micro_step_range": {
                            "start_idx": round_micro_start_idx + 1,
                            "end_idx": global_micro_step,
                        },
                        "created_at": _now_iso(),
                    }
                    rl_records.append(rl_record)
                    _append_jsonl(rl_steps_file, rl_record)
                    if sac_planner is not None:
                        sac_planner.observe_rl_step(rl_record)

            if stop_reason is not None:
                break
        else:
            stop_reason = "max_episodes_reached"
    finally:
        monitor.stop()
        if sac_planner is not None:
            sac_planner.save_checkpoint()

    sequence = {
        "schema_version": "v3_duration_sequence",
        "run_id": run_id,
        "base_temp_k": base_temp_k,
        "rounds": round_plans,
    }
    duration_path = run_dir / "duration_sequence.json"
    duration_path.write_text(json.dumps(sequence, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "schema_version": "v3_run_summary",
        "run_id": run_id,
        "initial_file": str(initial_path),
        "duration_sequence_file": str(duration_path),
        "base_temp_k": base_temp_k,
        "total_rounds_per_episode": TOTAL_ROUNDS,
        "total_episodes": latest_episode_id,
        "total_rl_steps": global_rl_step,
        "max_episodes": int(max_episodes),
        "max_rl_steps": int(max_rl_steps) if max_rl_steps is not None else None,
        "stop_reason": stop_reason,
        "steps": step_results,
        "cov_summary_file": str(cov_summary_path),
        "rl_steps_file": str(rl_steps_file),
        "micro_steps_file": str(micro_steps_file),
        "learn_rate_24_file_latest": str(latest_learn_rate_file) if latest_learn_rate_file else None,
    }
    summary_file = run_dir / "run_summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    episode_summary = {
        "schema_version": "v3_episode_summary",
        "run_id": run_id,
        "episode_id_latest": latest_episode_id,
        "total_rl_steps": len(rl_records),
        "total_micro_steps": global_micro_step,
        "max_episodes": int(max_episodes),
        "max_rl_steps": int(max_rl_steps) if max_rl_steps is not None else None,
        "stop_reason": stop_reason,
        "created_at": _now_iso(),
    }
    episode_summary_file.write_text(json.dumps(episode_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V3 4-round continuous simulation client")
    p.add_argument("--relay-url", default="http://122.51.42.209:18080")
    p.add_argument("--initial-file", default="/home/angela/MicroWave3/initial_txt/temp_initial_293.15.txt")
    p.add_argument("--data-root", default="/home/angela/MicroWave3/data")
    p.add_argument("--run-id", default="test_v3")
    p.add_argument("--base-temp-k", type=float, default=293.15)
    p.add_argument("--random-seed", type=int, default=None)
    p.add_argument("--planner-mode", default="random", choices=["random", "recurrent_sac"])
    p.add_argument("--max-episodes", type=int, default=1)
    p.add_argument("--max-rl-steps", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--wait-timeout", type=float, default=180.0)
    p.add_argument("--monitor-interval", type=float, default=60.0)
    p.add_argument("--z-tol", type=float, default=1e-6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_v2_sequence(
        relay_url=args.relay_url,
        initial_file=args.initial_file,
        data_root=args.data_root,
        run_id=args.run_id,
        base_temp_k=args.base_temp_k,
        random_seed=args.random_seed,
        planner_mode=args.planner_mode,
        max_episodes=args.max_episodes,
        max_rl_steps=args.max_rl_steps,
        resume=args.resume,
        timeout_s=args.timeout,
        retries=args.retries,
        poll_s=args.poll,
        wait_timeout_s=args.wait_timeout,
        monitor_interval_s=args.monitor_interval,
        z_tol=args.z_tol,
    )
    print(f"[linux-v3] summary={json.dumps(summary, ensure_ascii=False)}")


def run_v3_sequence(**kwargs: Any) -> dict[str, Any]:
    return run_v2_sequence(**kwargs)


if __name__ == "__main__":
    main()

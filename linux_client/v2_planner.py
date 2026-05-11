from __future__ import annotations

import random
import time
from typing import Any


def build_random_adjustment_plan(
    *,
    round_idx: int,
    angles: list[int],
    total_heat_time_s: float = 7.2,
    seed: int | None = None,
) -> dict[str, Any]:
    if round_idx < 2:
        raise ValueError(f"adjustment round_idx must be >=2, got {round_idx}")
    if total_heat_time_s < 0:
        raise ValueError(f"total_heat_time_s must be >=0, got {total_heat_time_s}")
    if not angles:
        raise ValueError("angles must not be empty")

    # Use round_idx offset so each adjustment round gets a different random draw.
    base_seed = int(time.time()) if seed is None else int(seed)
    rng = random.Random(base_seed + round_idx * 10007)

    weights = [rng.random() for _ in angles]
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("random weights sum must be > 0")

    steps: list[dict[str, Any]] = []
    for i, angle in enumerate(angles):
        heat_time_s = total_heat_time_s * weights[i] / weight_sum
        steps.append(
            {
                "step_idx": i,
                "angle_deg": int(angle),
                "heat_time_s": float(heat_time_s),
            }
        )

    return {
        "schema_version": "v2_round_plan",
        "planner": "random",
        "round_idx": round_idx,
        "total_heat_time_s": float(total_heat_time_s),
        "steps": steps,
    }


def validate_round_plan(
    plan: dict[str, Any],
    *,
    round_idx: int,
    angles: list[int],
    total_heat_time_s: float,
    sum_tol: float = 1e-6,
) -> dict[str, Any]:
    if plan.get("schema_version") != "v2_round_plan":
        raise ValueError("plan schema_version must be v2_round_plan")
    if int(plan.get("round_idx")) != int(round_idx):
        raise ValueError(f"plan round_idx must be {round_idx}")

    steps = plan.get("steps")
    if not isinstance(steps, list) or len(steps) != len(angles):
        raise ValueError(f"plan steps length must be {len(angles)}")

    normalized_steps: list[dict[str, Any]] = []
    total = 0.0
    for i, step in enumerate(steps):
        angle = int(step["angle_deg"])
        expected_angle = angles[i]
        if angle != expected_angle:
            raise ValueError(f"plan step[{i}] angle must be {expected_angle}, got {angle}")

        heat_time_s = float(step["heat_time_s"])
        if heat_time_s < 0:
            raise ValueError(f"plan step[{i}] heat_time_s must be >=0, got {heat_time_s}")

        total += heat_time_s
        normalized_steps.append(
            {
                "step_idx": i,
                "angle_deg": angle,
                "heat_time_s": heat_time_s,
            }
        )

    if abs(total - total_heat_time_s) > sum_tol:
        raise ValueError(
            f"plan total heat_time_s must be {total_heat_time_s}±{sum_tol}, got {total}"
        )

    return {
        "schema_version": "v2_round_plan",
        "planner": str(plan.get("planner") or "unknown"),
        "round_idx": int(round_idx),
        "total_heat_time_s": float(total_heat_time_s),
        "steps": normalized_steps,
    }

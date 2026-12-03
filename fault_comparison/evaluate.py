"""Replay the unmodified Stage 2 WBC for the two Stage 3 fault protocols."""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from wiping_tools.trajectory import (
    FORCE_TARGET,
    LANE_TIME,
    PAD_SIZE,
    PERIOD,
    REGION_MIN,
    REGION_SIZE,
    STROKE_TIME,
    STROKES,
    WIPE_TIME,
    Trial,
    WholeBodyController,
    build_model,
    sweep,
)

OUTPUT = ROOT / "results"
PULSE = 20.0
PULSE_START = STROKE_TIME / 2
PULSE_DURATION = 0.25
SCORE_DT = 0.020
SEEDS = (1, 2, 3)


def rollout(
    controller, label, seed, *, pulse=0.0, force_zero=False, load_zero=False, guard=True
):
    """Reuse the Stage 2 planner, controller, and physical contact model."""
    m, d = controller.model, controller.data
    pre_reset_time = float(d.time)
    controller.reset(seed)
    goal = np.r_[controller.start_xy, controller.initial_mount[2]]
    goal_z = goal[2]
    filtered_force = 0.0
    filtered_load = np.zeros(m.nv)
    phase = "hold"
    stable_t = 0.0
    wipe_start = None
    stop = None
    contact_seen = False
    rows = []
    poses = [d.qpos.copy()]
    ticks_per_sample = round(SCORE_DT / PERIOD)
    for k in range(round(45 / PERIOD)):
        t = k * PERIOD
        true_force, load, extra = controller.wrench()
        force_observation = 0.0 if force_zero else true_force
        filtered_force += 0.25 * (force_observation - filtered_force)
        filtered_load += 0.20 * ((0 if load_zero else load) - filtered_load)
        contact_seen |= extra
        if phase == "hold" and t >= 1:
            phase = "lower"
        if phase == "lower":
            goal_z -= 0.012 * PERIOD
            if filtered_force >= 1:
                phase, load_start = "load", t
        if phase in {"load", "wipe"}:
            goal_z += PERIOD * np.clip(
                controller.trial.gain * (filtered_force - FORCE_TARGET), -0.07, 0.07
            )
        if phase == "load":
            stable_t = (
                stable_t + PERIOD if abs(filtered_force - FORCE_TARGET) <= 0.45 else 0.0
            )
            if stable_t >= 0.40 or t - load_start >= 4:
                phase, wipe_start = "wipe", t
        if phase == "wipe":
            goal[:2] = sweep(t - wipe_start)
            if t - wipe_start >= WIPE_TIME:
                phase, retract_start = "retract", t
        if phase == "retract":
            goal_z += 0.035 * PERIOD
            if t - retract_start >= 1.4:
                break
        goal[2] = np.clip(goal_z, 0.62, 1.03)
        plan_time = (
            t - wipe_start
            if wipe_start is not None
            else np.interp(
                goal[2],
                [
                    controller.trial.height
                    - (FORCE_TARGET - 0.98) / controller.trial.stiffness,
                    controller.initial_mount[2],
                ],
                [0, -1],
            )
        )
        controller.control(goal, filtered_load, plan_time)
        wipe_tick = round(plan_time / PERIOD)
        lifting = (
            pulse
            and phase == "wipe"
            and round(PULSE_START / PERIOD)
            <= wipe_tick
            < round((PULSE_START + PULSE_DURATION) / PERIOD)
        )
        d.xfrc_applied[controller.arm, 2] = pulse if lifting else 0.0
        for _ in range(round(PERIOD / m.opt.timestep)):
            mj.mj_step(m, d)
            _, _, extra = controller.wrench(with_load=False)
            contact_seen |= extra
        mj.mj_forward(m, d)
        measured, _, extra = controller.wrench(with_load=False)
        contact_seen |= extra
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[controller.base, 8], -1, 1))))
        drift = float(
            np.linalg.norm(
                d.xpos[controller.feet, :2] - controller.foot_pos[:, :2], axis=1
            ).max()
        )
        pose_bad = not np.isfinite(d.qpos).all()
        sampling = (k + 1) % ticks_per_sample == 0
        row = {
            "time_s": round((k + 1) * PERIOD, 6),
            "phase": phase,
            "wipe_elapsed_s": None
            if wipe_start is None
            else round((k + 1) * PERIOD - wipe_start, 6),
            "true_force_n": float(measured),
            "force_observation_n": float(0.0 if force_zero else measured),
            "pulse_n": pulse if lifting else 0.0,
            "pad_x": float(d.site_xpos[controller.pad, 0]),
            "pad_y": float(d.site_xpos[controller.pad, 1]),
            "pad_z": float(d.site_xpos[controller.pad, 2]),
            "pad_gap_m": float(
                d.site_xpos[controller.pad, 2]
                - controller.trial.height
                - PAD_SIZE / 2 * np.abs(d.site_xmat[controller.pad, 6:8]).sum()
            ),
            "target_x": float(goal[0]),
            "target_y": float(goal[1]),
            "pad_normal_z": float(d.site_xmat[controller.pad, 8]),
            "tilt_deg": tilt,
            "foot_drift_m": drift,
        }
        if sampling:
            stop = next(
                (
                    reason
                    for hit, reason in [
                        (guard and measured > 35, "excess_force"),
                        (
                            d.xpos[controller.base, 2] < 0.41 or tilt > 53 or pose_bad,
                            "balance",
                        ),
                    ]
                    if hit
                ),
                None,
            )
            rows.append(row)
            poses.append(d.qpos.copy())
        if stop:
            break
    d.xfrc_applied[:] = 0
    if stop is None and phase != "retract":
        stop = "timeout"
    return save_result(
        label, seed, rows, poses, stop, wipe_start, pre_reset_time, contact_seen
    )


def save_result(label, seed, rows, poses, stop, wipe_start, pre_reset_time, contact):
    time = np.array([row["time_s"] for row in rows])
    force = np.array([row["true_force_n"] for row in rows])
    xy = np.array([[r["pad_x"], r["pad_y"]] for r in rows])
    target = np.array([[r["target_x"], r["target_y"]] for r in rows])
    window = np.array([r["phase"] == "wipe" for r in rows])
    in_band = (force >= 9) & (force <= 11)
    band = (in_band & window).sum() / round(WIPE_TIME / SCORE_DT)
    centers = [
        np.arange(n) * 0.01 + 0.005 for n in np.round(REGION_SIZE / 0.01).astype(int)
    ]
    grid = REGION_MIN + np.stack(np.meshgrid(*centers), axis=-1)
    contacted = xy[(force >= 1) & window]
    coverage = (
        (abs(grid[..., None, :] - contacted) < PAD_SIZE / 2)
        .all(axis=-1)
        .any(axis=-1)
        .mean()
    )
    strokes = 0
    back_in_band = None
    pulse_end = None
    minimum = None
    maximum_gap = None
    flags = np.array([row["pulse_n"] > 0 for row in rows])
    if wipe_start is not None:
        for i in range(STROKES):
            offset = i * (STROKE_TIME + LANE_TIME) + STROKE_TIME
            near_xy = np.linalg.norm(xy - sweep(offset), axis=1) <= 0.03
            strokes += int(
                (near_xy & (abs(time - wipe_start - offset) <= 1) & (force >= 1)).any()
            )
        if flags.any():
            pulse_end = wipe_start + PULSE_START + PULSE_DURATION
            timespan = (time > wipe_start + PULSE_START) & (time <= pulse_end + 1e-8)
            minimum = float(force[timespan].min())
            maximum_gap = float(
                max(
                    r["pad_gap_m"]
                    for r, valid in zip(rows, timespan, strict=True)
                    if valid
                )
            )
            for idx in np.flatnonzero(time >= pulse_end - 1e-8):
                if in_band[idx : idx + 10].size == 10 and in_band[idx : idx + 10].all():
                    back_in_band = round(float(time[idx] - pulse_end), 3)
                    break
    result = {
        "case": label,
        "seed": seed,
        "wipe_start_s": wipe_start,
        "stop": stop,
        "elapsed_s": float(time[-1]),
        "strokes": strokes,
        "coverage": float(coverage),
        "in_band_fraction": float(band),
        "peak_force_n": float(force.max()),
        "force_during_pulse_min_n": minimum,
        "pulse_end_s": pulse_end,
        "max_gap_during_pulse_m": maximum_gap,
        "reentry_s": back_in_band,
        "contact_lost": minimum is not None and minimum < 0.001,
        "other_table_contact": contact,
        "pre_reset_time_s": pre_reset_time,
        "xy_rmse_mm": float(
            1000 * np.sqrt(np.mean(np.sum((xy[window] - target[window]) ** 2, axis=1)))
        )
        if window.any()
        else None,
        "passed": bool(
            stop is None and strokes == 3 and coverage >= 0.8 and band >= 0.8
        ),
    }
    dest = OUTPUT / f"{label}_{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (dest / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez_compressed(dest / "states.npz", qpos=np.stack(poses))
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lift-sweep", action="store_true")
    parser.add_argument("--lift-repeat", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trial = Trial()
    name = "repeat" if args.lift_repeat else "lift" if args.lift_sweep else "main"
    model = build_model(OUTPUT / f"stage2_scene_{name}.xml", trial)
    controller = WholeBodyController(model, trial)
    results = []
    if args.lift_repeat:
        for seed in SEEDS[1:]:
            results.append(rollout(controller, "lift35", seed, pulse=35.0))
        (OUTPUT / "lift_repeat.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        return
    if args.lift_sweep:
        for force in (20, 35, 50, 75, 100):
            results.append(rollout(controller, f"lift{force}", 1, pulse=force))
        (OUTPUT / "lift_metrics.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        return
    for seed in SEEDS:
        results.append(rollout(controller, "nominal", seed))
        results.append(rollout(controller, "pulse", seed, pulse=PULSE))
        results.append(rollout(controller, "force_zero", seed, force_zero=True))
        results.append(rollout(controller, "reset", seed))
    results.append(rollout(controller, "both_zero", 1, force_zero=True, load_zero=True))
    (OUTPUT / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

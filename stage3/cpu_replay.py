"""Evaluate the TA's exported ONNX actor in native CPU MuJoCo."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

# The supplied scene uses analytical clearance checks for bodies that have no
# physical collider. These capsule coordinates are from LearningRLjax/task.py.
CAPSULES = (
    ("base_link", (-0.03, -0.06, -0.01), (-0.03, 0.06, -0.01), 0.08),
    ("torso_link", (-0.01, 0, 0.07), (-0.01, 0, 0.15), 0.09),
    ("left_knee_link", (0, 0, -0.05), (0, 0, -0.22), 0.045),
    ("right_knee_link", (0, 0, -0.05), (0, 0, -0.22), 0.045),
    ("left_thigh_pitch_link", (0, 0, -0.02), (0, 0, -0.18), 0.045),
    ("right_thigh_pitch_link", (0, 0, -0.02), (0, 0, -0.18), 0.045),
    ("left_arm_yaw_link", (0, 0, 0), (0, 0, -0.19), 0.035),
    ("right_arm_yaw_link", (0, 0, 0), (0, 0, -0.19), 0.035),
    ("left_elbow_yaw_link", (0, 0, 0), (0.138, 0, 0), 0.032),
    ("right_elbow_yaw_link", (-0.03, 0, 0), (0.138, 0, 0), 0.032),
)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass(frozen=True)
class Case:
    name: str = "nominal"
    group: str = "reference"
    height: float = 0.80
    friction: float = 0.50
    stiffness: float = 2000.0
    seed: int | None = None
    pulse_n: float = 0.0
    pulse_s: float = 0.0
    force_mode: str = "measured"


def setup_policy(model_dir):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_dir / "policy.onnx"), options, providers=["CPUExecutionProvider"]
    )


def make_model(robot, config):
    """Apply the scene documented by config.yaml and LearningRLjax/scene.py."""
    spec = mj.MjSpec.from_string(robot.read_text(encoding="utf-8"))
    spec.option.timestep = config["sim_dt"]
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mj.mjtSolver.mjSOL_NEWTON
    spec.option.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    spec.option.iterations, spec.option.ls_iterations = 50, 30
    spec.option.impratio = config["physics"]["impratio"]
    for body in spec.bodies:
        for geom in list(body.geoms):
            if geom.name == "ground":
                geom.name, geom.contype, geom.conaffinity, geom.condim = (
                    "floor",
                    1,
                    2,
                    3,
                )
                geom.friction = [1.0, 0.005, 0.0001]
            else:
                spec.delete(geom)
    for item in [*spec.meshes, *spec.sensors]:
        spec.delete(item)
    for foot, side in zip(FEET, (1, -1), strict=True):
        for x in (-0.045, 0.095):
            for y in (-0.022, 0.042):
                spec.body(foot).add_geom(
                    type=mj.mjtGeom.mjGEOM_SPHERE,
                    pos=[x, side * y, -0.035],
                    size=[0.01, 0, 0],
                    contype=2,
                    conaffinity=1,
                    condim=3,
                    priority=1,
                    friction=[1, 0.005, 0.0001],
                    density=0,
                )
    pad = config["scene"]["pad"]
    arm = spec.body(pad["body"])
    half_pad = np.asarray(pad["box_size"]) / 2
    centre_pad = np.asarray(pad["box_centre_in_body"])
    face = centre_pad - [0, 0, half_pad[2]]
    arm.add_geom(
        name="pad",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=centre_pad,
        size=half_pad,
        contype=0,
        conaffinity=0,
        mass=pad["mass"],
    )
    r = 0.004
    xs = centre_pad[0] + np.linspace(-half_pad[0] + r, half_pad[0] - r, 3)
    ys = centre_pad[1] + np.linspace(-half_pad[1] + r, half_pad[1] - r, 3)
    for x in xs:
        for y in ys:
            arm.add_geom(
                type=mj.mjtGeom.mjGEOM_SPHERE,
                pos=[x, y, face[2] + r],
                size=[r, 0, 0],
                contype=4,
                conaffinity=8,
                condim=3,
                friction=[pad["friction"], 0.005, 0.0001],
                solref=pad["solref_per_point"],
                density=0,
            )
    arm.add_site(name="pad_face", pos=face)
    arm.add_site(
        name="pad_touch",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=face,
        size=[half_pad[0] + 0.002, half_pad[1] + 0.002, 0.006],
    )
    spec.add_sensor(
        name="pad_force",
        type=mj.mjtSensor.mjSENS_TOUCH,
        objtype=mj.mjtObj.mjOBJ_SITE,
        objname="pad_touch",
    )
    table = config["scene"]["table"]
    half = np.asarray(table["size_xyz"]) / 2
    center = np.array(
        [
            table["front_edge_x"] + half[0],
            table["centre_y"],
            table["top_height"] - half[2],
        ]
    )
    spec.worldbody.add_geom(
        name="table",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=half,
        pos=center,
        contype=8,
        conaffinity=4,
        condim=3,
        friction=[table["friction"], 0.005, 0.0001],
    )
    motors = config["actuators"]
    for name, armature, effort in zip(
        motors["joint_order"], motors["armature"], motors["effort_limit"], strict=True
    ):
        spec.joint(name).armature = armature
        spec.actuator(name).ctrlrange = [-effort, effort]
    return spec.compile(), center, half, half_pad


def run(model_dir, robot, out, case=Case(), policy=None, shared_scene=None):
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
    cfg["scene"]["table"].update(top_height=case.height, friction=case.friction)
    cfg["scene"]["pad"].update(
        friction=case.friction,
        solref_per_point=[-case.stiffness, -60 * (case.stiffness / 2000) ** 0.5],
    )
    if policy is None:
        policy = setup_policy(model_dir)
    if policy.get_inputs()[0].shape != [1, 79] or policy.get_outputs()[0].shape != [
        1,
        23,
    ]:
        raise ValueError("Expected the TA's 79-input, 23-output wiping policy.")
    if shared_scene is None:
        m, table, half_table, half_pad = make_model(robot, cfg)
        d = mj.MjData(m)
    else:
        m, table, half_table, half_pad, d = shared_scene
    names = cfg["actions"]["joint_names"]
    qs = [m.joint(j).qposadr.item() for j in names]
    vs = [m.joint(j).dofadr.item() for j in names]
    motors = [m.actuator(j).id for j in names]
    before_reset = float(d.time) if shared_scene is not None and d.time > 0 else None
    mj.mj_resetData(m, d)
    d.qpos[:7] = cfg["init_state"]["base_qpos"]
    d.qpos[qs] = cfg["init_state"]["joint_pos"]
    mj.mj_forward(m, d)
    previous = np.zeros(23, dtype=np.float32)
    offsets = np.asarray(cfg["actions"]["offset"], dtype=np.float32)
    ref_q = np.asarray(cfg["default_joint_pos"]["values"], dtype=np.float32)
    kp, kd, effort = (
        np.asarray(cfg["actuators"][key], dtype=np.float32)
        for key in ("stiffness", "damping", "effort_limit")
    )
    foot_ids = [m.body(name).id for name in FEET]
    feet_initial = d.xpos[foot_ids, :2].copy()
    base, site = m.body("base_link").id, m.site("pad_face").id
    sensor = m.sensor("pad_force").adr.item()
    arm = m.body(cfg["scene"]["pad"]["body"]).id
    rng = np.random.default_rng(case.seed) if case.seed is not None else None
    capsule_ids = [m.body(row[0]).id for row in CAPSULES]
    capsule_points = np.stack([np.linspace(a, b, 5) for _, a, b, _ in CAPSULES])
    capsule_radii = np.array([r for _, _, _, r in CAPSULES])[:, None]
    path = cfg["path"]
    corners = np.asarray(path["corners_xy"], dtype=np.float32)
    distances = np.r_[
        np.float32(0), np.linalg.norm(np.diff(corners, axis=0), axis=1).cumsum()
    ]
    dt = 1 / cfg["policy_frequency_hz"]

    def goal(t):
        s = np.clip(
            np.float32((t - path["hold_start_s"]) * path["speed"]), 0, distances[-1]
        )
        i = np.clip(
            np.searchsorted(distances, s, side="right") - 1, 0, len(corners) - 2
        )
        f = (s - distances[i]) / (distances[i + 1] - distances[i])
        return corners[i] + f * (corners[i + 1] - corners[i])

    def read_observation(t):
        rotation = d.xmat[base].reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        c, s = np.cos(heading), np.sin(heading)
        xy_err = goal(t) - d.site_xpos[site, :2]
        terms = {
            "pad_xy_error": [[c, s], [-s, c]] @ xy_err,
            "pad_force": d.sensordata[sensor],
            "joint_pos_rel": d.qpos[qs] - ref_q,
            "joint_vel": d.qvel[vs],
            "base_ang_vel": d.qvel[3:6],
            "projected_gravity": -rotation[2],
            "last_action": previous,
            "path_phase": min(
                t / float(path["hold_start_s"] + distances[-1] / path["speed"]), 1
            ),
        }
        if case.force_mode != "measured":
            terms["pad_force"] = {"zero": 0.0, "constant": 10.0}[case.force_mode]
        if rng is not None:
            for field in cfg["observations"]["terms"]:
                if field["train_noise"]:
                    term = terms[field["name"]]
                    noise = field["train_noise"]
                    terms[field["name"]] = term + rng.uniform(
                        -noise, noise, np.shape(term)
                    )
        return np.concatenate(
            [
                np.atleast_1d(terms[field["name"]] * field["scale"]).astype(np.float32)
                for field in cfg["observations"]["terms"]
            ]
        )[None]

    def clearance():
        rotation = d.xmat[capsule_ids].reshape(-1, 3, 3)
        world = (
            capsule_points @ rotation.transpose(0, 2, 1) + d.xpos[capsule_ids, None, :]
        )
        box = np.abs(world - table) - half_table
        sdf = np.linalg.norm(np.maximum(box, 0), axis=-1) + np.minimum(
            box.max(axis=-1), 0
        )
        return np.minimum(sdf - capsule_radii, world[:, :, 2] - capsule_radii).min()

    rows = []
    poses = [d.qpos.copy()]
    pulse_start = 8.0
    pulse_end = pulse_start + case.pulse_s
    stop = None
    term = cfg["terminations"]
    for k in range(round(path["episode_s"] / dt)):
        previous = policy.run(["actions"], {"obs": read_observation(k * dt)})[0][0]
        if not np.isfinite(previous).all():
            raise ArithmeticError("ONNX returned a nonfinite joint action.")
        target = offsets + cfg["actions"]["scale"] * previous.clip(
            *cfg["actions"]["clip"]
        )
        for _ in range(cfg["decimation"]):
            d.ctrl[motors] = (kp * (target - d.qpos[qs]) - kd * d.qvel[vs]).clip(
                -effort, effort
            )
            d.xfrc_applied[arm, 2] = (
                case.pulse_n if pulse_start <= k * dt < pulse_end else 0
            )
            mj.mj_step(m, d)
        t = (k + 1) * dt
        pad_xy = d.site_xpos[site, :2]
        target_xy = goal(t)
        force = float(d.sensordata[sensor])
        drift = float(np.linalg.norm(d.xpos[foot_ids, :2] - feet_initial, axis=1).max())
        tilt = float(np.degrees(np.arccos(d.xmat[base, 8].clip(-1, 1))))
        gap = float(clearance())
        rows.append(
            {
                "time_s": t,
                "pad_x": float(pad_xy[0]),
                "pad_y": float(pad_xy[1]),
                "ref_x": float(target_xy[0]),
                "ref_y": float(target_xy[1]),
                "force_n": force,
                "xy_error_cm": float(np.linalg.norm(pad_xy - target_xy) * 100),
                "foot_drift_cm": 100 * drift,
                "gap_m": gap,
                "base_z_m": float(d.qpos[2]),
                "base_tilt_deg": tilt,
            }
        )
        poses.append(d.qpos.copy())
        for label, violated in (
            ("base_height", d.qpos[2] < term["base_height_below"]),
            ("base_tilt", tilt > term["tilt_above_deg"]),
            ("foot_drift", drift > term["foot_drift_above"]),
            ("illegal_contact", gap < -term["illegal_contact_tol"]),
            ("excess_force", force > term["pad_force_above"]),
        ):
            if violated:
                stop = label
                break
        if stop:
            break

    data = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    window = (data["time_s"] >= path["hold_start_s"] + 1) & (
        data["time_s"] <= path["end_s"]
    )
    band = data["force_n"][window]
    edge = np.asarray(path["corners_xy"], dtype=float)
    grid_x, grid_y = np.meshgrid(
        np.arange(edge[:, 0].min() - half_pad[0], edge[:, 0].max() + half_pad[0], 0.01)
        + 0.005,
        np.arange(edge[:, 1].min() - half_pad[1], edge[:, 1].max() + half_pad[1], 0.01)
        + 0.005,
        indexing="ij",
    )
    contact = (
        (data["force_n"] >= 1)
        & (data["time_s"] >= path["hold_start_s"])
        & (data["time_s"] <= path["end_s"])
    )
    covered = (
        (np.abs(grid_x[..., None] - data["pad_x"][contact]) < half_pad[0])
        & (np.abs(grid_y[..., None] - data["pad_y"][contact]) < half_pad[1])
    ).any(axis=-1)
    good = (data["force_n"] >= 9) & (data["force_n"] <= 11)
    episode_window = (
        round(path["end_s"] / dt) - round((path["hold_start_s"] + 1) / dt) + 1
    )
    strict_band = ((band >= 9) & (band <= 11)).sum() / episode_window
    endpoint_times = path["hold_start_s"] + distances[[1, 3, 5]] / path["speed"]
    endpoint_checks = []
    for corner, time in zip(corners[[1, 3, 5]], endpoint_times, strict=True):
        distance = np.hypot(data["pad_x"] - corner[0], data["pad_y"] - corner[1])
        endpoint_checks.append(
            bool(
                (
                    (np.abs(data["time_s"] - time) <= 1.0)
                    & (distance <= 0.03)
                    & (data["force_n"] >= 1)
                ).any()
            )
        )
    recovery = None
    if case.pulse_n:
        after = np.flatnonzero(data["time_s"] >= pulse_end - 1e-9)
        for idx in after:
            if good[idx : idx + 10].size == 10 and good[idx : idx + 10].all():
                recovery = float(data["time_s"][idx] - pulse_end)
                break
    result = {
        **asdict(case),
        "completed_s": rows[-1]["time_s"],
        "early_termination": stop,
        "xy_rmse_cm": float(np.sqrt(np.mean(data["xy_error_cm"][window] ** 2)))
        if band.size
        else None,
        "force_mean_n": float(band.mean()) if band.size else None,
        "force_sd_n": float(band.std()) if band.size else None,
        "in_7_13_fraction": float(((band > 7) & (band < 13)).mean())
        if band.size
        else None,
        "in_9_11_fraction": float(((band >= 9) & (band <= 11)).mean())
        if band.size
        else None,
        "coverage": float(covered.mean()),
        "in_band_full_window": float(strict_band),
        "peak_force_n": float(data["force_n"].max()),
        "max_base_tilt_deg": float(data["base_tilt_deg"].max()),
        "max_foot_drift_cm": float(data["foot_drift_cm"].max()),
        "endpoints": endpoint_checks,
        "strokes": sum(endpoint_checks),
        "pass": bool(
            stop is None
            and all(endpoint_checks)
            and strict_band >= 0.8
            and covered.mean() >= 0.8
        ),
        "force_during_pulse_min_n": float(
            data["force_n"][
                (data["time_s"] > pulse_start) & (data["time_s"] <= pulse_end)
            ].min()
        )
        if case.pulse_n and rows[-1]["time_s"] > pulse_start
        else None,
        "pulse_recovery_s": recovery,
        "reset_probe_previous_time_s": before_reset,
        "reset_probe_start_time_s": 0.0 if before_reset is not None else None,
    }
    if out is None:
        return result
    out.mkdir(parents=True, exist_ok=True)
    with (out / "trace.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        out / "states.npz",
        qpos=np.stack(poses),
        covered=covered,
        grid_x=grid_x,
        grid_y=grid_y,
    )
    return result


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=here / "inputs")
    parser.add_argument(
        "--robot",
        type=Path,
        default=here.parent
        / "robot_description/vendor/rpo_description/mjcf/rpo.xml",
    )
    parser.add_argument("--out", type=Path, default=here / "results")
    args = parser.parse_args()
    print(json.dumps(run(args.model_dir, args.robot, args.out), indent=2))

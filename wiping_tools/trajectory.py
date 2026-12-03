"""Floating-base whole-body trajectory tracking with normal force feedback."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from scipy.linalg import lstsq as qr_lstsq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .contract import smoothstep
from .sim import joint_data, make_model, matching_values

PERIOD = 0.005
PAD_SIZE = 0.10
# World x is table depth and y runs left/right. Align the ROI laterally
# with the right-shoulder pitch axis in a straight, centered stance.
REGION_SIZE = np.array([0.30, 0.40])
REGION_CENTER = np.array([0.24, -0.12175])
REGION_MIN = REGION_CENTER - REGION_SIZE / 2
TABLE_CENTER = np.array([0.44, REGION_CENTER[1]])
STROKES = 3
FORCE_TARGET = 10.0
FORCE_BAND = (9.0, 11.0)
MIN_FORCE_FRACTION = 0.80
STROKE_TIME = 6.0
LANE_TIME = 1.8
WIPE_TIME = STROKES * STROKE_TIME + (STROKES - 1) * LANE_TIME
START_CLEARANCE = 0.055
PUSH_START = 9.5
PUSH_DURATION = 0.18


@dataclass(frozen=True)
class Trial:
    height: float = 0.80
    stiffness: float = 500.0
    friction: float = 0.20
    gain: float = 0.019
    seed: int = 1
    push_force: float = 0.0
    floor_friction: float | None = None
    torso_yaw_weight: float = 0.30


def sweep(t):
    """Three 30 cm strokes with two 10 cm depth steps between strokes."""
    start = REGION_MIN + PAD_SIZE / 2
    t = np.clip(t, 0, WIPE_TIME)
    lane = min(int(t / (STROKE_TIME + LANE_TIME)), STROKES - 1)
    elapsed = t - lane * (STROKE_TIME + LANE_TIME)
    u = smoothstep(elapsed / STROKE_TIME)
    depth = lane + (
        smoothstep((elapsed - STROKE_TIME) / LANE_TIME) if lane < STROKES - 1 else 0
    )
    return start + [
        PAD_SIZE * depth,
        (REGION_SIZE[1] - PAD_SIZE) * (1 - u if lane % 2 else u),
    ]


def build_model(path, trial):
    def configure(root):
        root.find("option").set("integrator", "implicitfast")
        world = root.find("worldbody")
        ground = world.find("geom[@name='ground']")
        ground.attrib.update(condim="3", rgba="0.18 0.22 0.27 1")
        table = world.find("body[@name='table']")
        table.set("pos", f"{TABLE_CENTER[0]} {TABLE_CENTER[1]} {trial.height - 0.025}")
        base = world.find("body[@name='base_link']")
        if trial.floor_friction is not None:
            friction = f"{trial.floor_friction} 0.2 0.2"
            ground.set("friction", friction)
            for body in base.iter("body"):
                if body.get("name") in {
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                }:
                    for geom in body.findall("geom"):
                        if geom.get("contype") == "1":
                            geom.set("friction", friction)
        arm = next(
            b for b in base.iter("body") if b.get("name") == "right_elbow_yaw_link"
        )
        pad = arm.find("body[@name='wiping_pad']")
        pad.set("pos", "0.105 0 -0.060")
        pad.find("geom").set("mass", "0.10")
        ET.SubElement(arm, "site", name="pad_mount", pos="0.105 0 -0.065", size="0.004")
        ET.SubElement(
            pad,
            "joint",
            name="pad_compression",
            type="slide",
            axis="0 0 1",
            range="-0.004 0.038",
            stiffness=str(trial.stiffness),
            damping="14",
            armature="0.035",
        )
        pair = root.find("contact/pair[@geom1='wiping_pad_geom']")
        pair.attrib.update(
            margin="0.003", solref="0.020 1", solimp="0.90 0.95 0.004 0.5 2"
        )
        # The outline is visual only. Contact remains with the single tabletop geom.
        for axis in range(2):
            for side in (-1, 1):
                pos = np.array([0.0, 0.0, 0.0255])
                pos[:2] = REGION_CENTER - TABLE_CENTER
                pos[axis] += side * REGION_SIZE[axis] / 2
                size = [*REGION_SIZE / 2, 0.0005]
                size[axis] = 0.0015
                ET.SubElement(
                    table,
                    "geom",
                    type="box",
                    pos=" ".join(map(str, pos)),
                    size=" ".join(map(str, size)),
                    contype="0",
                    conaffinity="0",
                    rgba="0.97 0.95 0.81 1",
                )

    return make_model(
        path, friction=trial.friction, table_height=trial.height, configure=configure
    )


class WholeBodyController:
    def __init__(self, model, trial):
        self.model = model
        self.data = mj.MjData(model)
        self.trial = trial
        jg = joint_data()
        names = list(jg.RPO_JOINT_NAMES)
        joint_ids = [model.joint(name).id for name in names]
        self.qa = model.jnt_qposadr[joint_ids]
        self.va = model.jnt_dofadr[joint_ids]
        self.ai = np.array([model.actuator(name).id for name in names])
        self.limits = matching_values(names, jg.EFFORT_LIMIT)
        model.actuator_ctrlrange[self.ai] = np.column_stack([-self.limits, self.limits])
        model.dof_armature[self.va] = matching_values(names, jg.ARMATURE)
        self.bounds = model.jnt_range[joint_ids]
        self.nominal = np.array([jg.NOMINAL_JOINT_POS.get(n, 0.0) for n in names])
        self.base = model.body("base_link").id
        self.torso = model.body("torso_link").id
        self.shoulder = model.body("right_arm_pitch_link").id
        self.arm = model.body("right_elbow_yaw_link").id
        self.mount = model.site("pad_mount").id
        self.pad = model.site("pad_center").id
        self.pad_geom = model.geom("wiping_pad_geom").id
        self.table = model.geom("wiping_table").id
        self.ground = model.geom("ground").id
        self.collision_geoms = np.flatnonzero(model.geom_group == 3)
        self.slide = model.joint("pad_compression").qposadr[0]
        self.feet = [
            model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")
        ]
        self.dynamics_dofs = np.r_[np.arange(6), self.va]
        self.identity = np.eye(model.nv)
        self.kp = matching_values(names, jg.STIFFNESS) * 1.65
        self.kd = matching_values(names, jg.DAMPING) * 1.25
        self.torso_index = names.index("torso_joint")
        self.torso_qa = self.qa[self.torso_index]
        self.torso_va = self.va[self.torso_index]
        self.right_arm = np.array(
            [
                i
                for i, n in enumerate(names)
                if n.startswith(("right_arm_", "right_elbow_"))
            ]
        )
        self.left_arm = np.array(
            [
                names.index(n)
                for n in (
                    "left_arm_pitch_joint",
                    "left_arm_roll_joint",
                    "left_elbow_pitch_joint",
                )
            ]
        )
        self.nominal[self.left_arm] = [0.65, 0.25, 0.25]
        self.set_start()

    def jacobian(self, body, pos):
        jp, jr = np.zeros((2, 3, self.model.nv))
        mj.mj_jac(self.model, self.data, jp, jr, pos, body)
        return jp, jr

    def tasks(self):
        d = self.data
        jp, jr = self.jacobian(self.arm, d.site_xpos[self.mount])
        com = np.zeros((3, self.model.nv))
        mj.mj_jacSubtreeCom(self.model, d, com, self.base)
        stance = [np.vstack(self.jacobian(b, d.xpos[b])) for b in self.feet]
        return jp, jr, com, np.vstack(stance)

    def set_start(self):
        m, d = self.model, self.data
        d.qpos[self.qa] = self.nominal
        d.qpos[2] -= 0.004
        mj.mj_forward(m, d)
        self.foot_pos = np.array([[-0.045, 0.132, 0.0435], [-0.045, -0.132, 0.0435]])
        self.foot_rot = np.tile(np.eye(3), (2, 1, 1))
        self.com_home = np.array(
            [-0.024, -0.012, 0.60 + 0.4 * (self.trial.height - 0.70)]
        )
        self.start_xy = sweep(0)
        initial = np.r_[self.start_xy, self.trial.height + START_CLEARANCE]
        self.fit_pose(initial, facing=True)
        self.posture = d.qpos[self.qa].copy()
        self.joint_target = self.posture.copy()
        self.initial_mount = d.site_xpos[self.mount].copy()
        self.initial_normal = d.site_xmat[self.mount].reshape(3, 3)[:, 2].copy()
        self.start_state = d.qpos.copy()
        self.prepare_postures()
        self.reset(self.trial.seed)

    def reset(self, seed):
        m, d = self.model, self.data
        self.seed = seed
        mj.mj_resetData(m, d)
        d.qpos[:] = self.start_state
        # Use the same three small reset perturbations in each test cell.
        rng = np.random.default_rng(seed)
        indices = self.qa[self.right_arm]
        d.qpos[indices] = np.clip(
            d.qpos[indices] + rng.uniform(-0.005, 0.005, len(indices)),
            self.bounds[self.right_arm, 0],
            self.bounds[self.right_arm, 1],
        )
        mj.mj_forward(m, d)
        self.initial_shoulder_y = float(d.xpos[self.shoulder, 1])
        self.initial_torso_yaw_deg = float(
            np.degrees(np.arctan2(d.xmat[self.torso, 3], d.xmat[self.torso, 0]))
        )

    def prepare_postures(self):
        """Use collision-aware IK to regularize the online whole-body solve."""
        d = self.data
        z_contact = self.trial.height - (FORCE_TARGET - 0.98) / self.trial.stiffness
        self.plan_t = np.unique(
            np.r_[
                np.linspace(-1, 0, 8),
                np.linspace(0, WIPE_TIME, 42),
                np.arange(STROKES) * (STROKE_TIME + LANE_TIME),
            ]
        )
        plan = []
        home = self.com_home.copy()
        for t in self.plan_t:
            xy = sweep(max(0, t))
            depth = (xy[0] - self.start_xy[0]) / (REGION_SIZE[0] - PAD_SIZE)
            self.com_home = home + [
                0.035 * depth,
                0.10 * (xy[1] - self.start_xy[1]),
                -0.027 * depth,
            ]
            target_z = (
                z_contact
                if t >= 0
                else z_contact + t * (z_contact - self.initial_mount[2])
            )
            self.fit_pose(np.r_[xy, target_z], max_nfev=26)
            plan.append(
                np.r_[
                    d.qpos[self.qa],
                    d.subtree_com[self.base],
                    d.xmat[self.torso].reshape(3, 3)[:, 2],
                ]
            )
        self.com_home = home
        self.plan = np.array(plan)

    def fit_pose(self, target, max_nfev=100, *, facing=False):
        """Initialize a coherent stance with a horizontal forearm above the table."""
        m, d = self.model, self.data
        seed = np.r_[
            d.qpos[:3],
            Rotation.from_quat(d.qpos[3:7], scalar_first=True).as_rotvec(),
            d.qpos[self.qa],
        ]
        lo = np.r_[[-0.30, -0.32, 0.48, -0.5, -0.5, -0.60], self.bounds[:, 0] + 0.012]
        hi = np.r_[[0.35, 0.32, 0.78, 0.5, 0.65, 1.1], self.bounds[:, 1] - 0.012]

        def residual(q):
            d.qpos[:3] = q[:3]
            d.qpos[3:7] = Rotation.from_rotvec(q[3:6]).as_quat(scalar_first=True)
            d.qpos[self.qa] = q[6:]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            alignment = (
                [
                    2.5 * d.xmat[self.torso, 3],
                    10 * (d.xpos[self.shoulder, 1] - REGION_CENTER[1]),
                    q[5],
                ]
                if facing
                else []
            )
            # Keep the original facing/shoulder alignment solve at reset. During
            # planning, prefer a neutral waist without constraining its range.
            neutral_waist = (
                [self.trial.torso_yaw_weight * q[6 + self.torso_index]]
                if self.trial.torso_yaw_weight and not facing
                else []
            )
            return np.r_[
                10 * self.foot_error(),
                3 * (target - d.site_xpos[self.mount]),
                0.65 * self.pad_attitude()[:2],
                3 * (self.com_home - d.subtree_com[self.base]),
                0.06 * (seed - q),
                0.30 * (seed[6 + self.left_arm] - q[6 + self.left_arm]),
                0.30 * q[3:5],
                0.15 * (q[5] - seed[5]),
                8 * np.maximum(0.012 - self.clearances(), 0),
                alignment,
                neutral_waist,
            ]

        sol = least_squares(
            residual,
            np.clip(seed, lo + 1e-7, hi - 1e-7),
            bounds=(lo, hi),
            max_nfev=max_nfev,
        )
        residual(sol.x)
        mj.mj_forward(m, d)

    def clearances(self):
        return np.array(
            [
                mj.mj_geomDistance(self.model, self.data, g, self.table, 0.025, None)
                for g in self.collision_geoms
            ]
        )

    @staticmethod
    def orientation_error(current, desired):
        return 0.5 * np.cross(current.T, desired.T).sum(axis=0)

    def foot_error(self):
        d = self.data
        return np.concatenate(
            [
                np.r_[p - d.xpos[b], self.orientation_error(d.xmat[b].reshape(3, 3), r)]
                for b, p, r in zip(self.feet, self.foot_pos, self.foot_rot, strict=True)
            ]
        )

    def pad_attitude(self):
        normal = self.data.site_xmat[self.mount].reshape(3, 3)[:, 2]
        return np.cross(normal, [0, 0, 1])

    def wrench(self, *, with_load=True):
        m, d = self.model, self.data
        force_z = 0.0
        generalized = np.zeros(m.nv) if with_load else None
        non_pad_contact = False
        for i, pair in enumerate(d.contact):
            if self.table not in pair.geom:
                continue
            if self.pad_geom not in pair.geom:
                non_pad_contact |= pair.efc_address >= 0
                continue
            local = np.zeros(6)
            mj.mj_contactForce(m, d, i, local)
            frame = pair.frame.reshape(3, 3)
            sign = 1 if pair.geom[1] == self.pad_geom else -1
            f = sign * frame.T @ local[:3]
            if with_load:
                jp, jr = self.jacobian(m.geom_bodyid[self.pad_geom], pair.pos)
                generalized += jp.T @ f + jr.T @ (sign * frame.T @ local[3:])
            force_z += max(float(f[2]), 0.0)
        return force_z, generalized, non_pad_contact

    def control(self, goal, pad_generalized, plan_time):
        """Solve differential IK over the floating base and all actuated joints."""
        _m, d = self.model, self.data
        jp, jr, com, stance = self.tasks()
        _, chest = self.jacobian(self.torso, d.xpos[self.torso])
        jac = np.vstack([stance, jp, jr[:2], com, chest[:2]])
        idx = self.dynamics_dofs
        posture, com_goal, chest_goal = np.split(
            [np.interp(plan_time, self.plan_t, column) for column in self.plan.T],
            [len(self.qa), len(self.qa) + 3],
        )
        chest_normal = d.xmat[self.torso].reshape(3, 3)[:, 2]
        chest_error = np.cross(chest_normal, chest_goal)[:2]
        error = np.r_[
            self.foot_error(),
            goal - d.site_xpos[self.mount],
            self.pad_attitude()[:2],
            com_goal - d.subtree_com[self.base],
            chest_error,
        ]
        weight = np.r_[
            np.full(12, 7.0), [2.0, 2.0, 3.8], [1.6, 1.6], [3.0, 3.0, 1.8], [0.9, 0.9]
        ]
        a = np.vstack(
            [weight[:, None] * jac[:, idx], 0.31 * self.identity[self.va][:, idx]]
        )
        rhs = np.r_[weight * error, 0.31 * (posture - d.qpos[self.qa])]
        if self.trial.torso_yaw_weight:
            yaw_weight = self.trial.torso_yaw_weight
            a = np.vstack([a, yaw_weight * self.identity[self.torso_va, idx]])
            rhs = np.r_[rhs, -yaw_weight * d.qpos[self.torso_qa]]
        active = np.ones(len(idx), dtype=bool)
        for _ in range(len(self.qa) + 1):
            dq = np.zeros(len(idx))
            system = a[:, active]
            try:
                dq[active] = np.linalg.lstsq(system, rhs, rcond=1e-5)[0]
            except np.linalg.LinAlgError:
                dq[active] = qr_lstsq(system, rhs, cond=1e-5, lapack_driver="gelsy")[0]
            q = d.qpos[self.qa]
            blocked = active[6:] & (
                ((q < self.bounds[:, 0] + 0.025) & (dq[6:] < 0))
                | ((q > self.bounds[:, 1] - 0.025) & (dq[6:] > 0))
            )
            if not blocked.any():
                break
            active[6:] &= ~blocked
        dq = np.clip(dq[6:], -0.15, 0.15)
        self.joint_target = np.clip(
            q + dq, self.bounds[:, 0] + 0.012, self.bounds[:, 1] - 0.012
        )

        # Calculate a quasi-static gravity/load feedforward under double support.
        # These wrenches are used in the calculation only. Physics provides the
        # actual floor and table forces, and the base receives no actuator.
        loads = d.qfrc_bias[idx] - d.qfrc_passive[idx] - 0.50 * pad_generalized[idx]
        ground_jac = []
        for foot in self.feet:
            point = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ [0.025, 0, -0.043]
            ground_jac.extend(self.jacobian(foot, point))
        support = np.vstack(ground_jac)[:, idx].T
        scale = np.tile([1.0, 1.0, 1.0, 0.06, 0.07, 0.04], 2)
        correction = (
            np.linalg.lstsq(support[:6] * scale, loads[:6], rcond=None)[0] * scale
        )
        feedforward = loads[6:] - (support @ correction)[6:]
        torques = (
            feedforward + self.kp * (self.joint_target - q) - self.kd * d.qvel[self.va]
        )
        d.ctrl[self.ai] = np.clip(torques, -self.limits, self.limits)

    def run(self, output, *, video=False, video_seconds=None, timeout=64.0):
        m, d = self.model, self.data
        output.mkdir(parents=True, exist_ok=True)
        rows = []
        coverage = np.zeros((100, 100), dtype=bool)
        x, y = (REGION_MIN + (np.arange(100)[:, None] + 0.5) * REGION_SIZE / 100).T
        grid = np.stack(np.meshgrid(x, y), axis=0).reshape(2, -1)
        camera = mj.MjvCamera()
        camera.lookat[:] = [0.20, -0.11, 0.60]
        camera.distance, camera.azimuth, camera.elevation = 2.25, 132, -26
        renderer = mj.Renderer(m, height=720, width=1280) if video else None
        writer = (
            imageio.get_writer(
                output / "rollout.mp4", fps=25, codec="libx264", quality=7
            )
            if video
            else None
        )
        phase = "hold"
        stable_t = 0.0
        wipe_start = None
        goal = np.r_[self.start_xy, self.initial_mount[2]]
        goal_z = goal[2]
        filtered_force = 0.0
        filtered_load = np.zeros(m.nv)
        fell = False
        unexpected_contact = False
        wipe_samples = 0
        in_band_samples = 0
        try:
            for k in range(round(timeout / PERIOD)):
                t = k * PERIOD
                force, load, extra_contact = self.wrench()
                filtered_force += 0.25 * (force - filtered_force)
                filtered_load += 0.20 * (load - filtered_load)
                unexpected_contact |= extra_contact
                if phase == "hold" and t >= 1.0:
                    phase = "lower"
                if phase == "lower":
                    goal_z -= 0.012 * PERIOD
                    if filtered_force >= 1.0:
                        phase = "load"
                        load_start = t
                if phase in {"load", "wipe"}:
                    limit = 0.07
                    goal_z += PERIOD * np.clip(
                        self.trial.gain * (filtered_force - FORCE_TARGET), -limit, limit
                    )
                if phase == "load":
                    stable_t = (
                        stable_t + PERIOD
                        if abs(filtered_force - FORCE_TARGET) <= 0.45
                        else 0.0
                    )
                    if stable_t >= 0.40 or t - load_start >= 4.0:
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
                            self.trial.height
                            - (FORCE_TARGET - 0.98) / self.trial.stiffness,
                            self.initial_mount[2],
                        ],
                        [0, -1],
                    )
                )
                self.control(goal, filtered_load, plan_time)
                if self.trial.push_force:
                    pushing = (
                        phase == "wipe"
                        and PUSH_START <= plan_time < PUSH_START + PUSH_DURATION
                    )
                    d.xfrc_applied[self.torso, 1] = (
                        self.trial.push_force if pushing else 0.0
                    )
                # Physical forces and contacts always come from mj_step.
                samples = []
                for _ in range(round(PERIOD / m.opt.timestep)):
                    mj.mj_step(m, d)
                    sample, _, collision = self.wrench(with_load=False)
                    samples.append(sample)
                    unexpected_contact |= collision
                if phase == "wipe":
                    wipe_samples += len(samples)
                    in_band_samples += sum(
                        FORCE_BAND[0] <= value <= FORCE_BAND[1] for value in samples
                    )
                mj.mj_forward(m, d)
                position = d.site_xpos[self.pad].copy()
                rotation = d.site_xmat[self.pad].reshape(3, 3)
                tilt = float(
                    np.degrees(
                        np.arccos(np.clip(d.xmat[self.base].reshape(3, 3)[2, 2], -1, 1))
                    )
                )
                foot_drift = float(
                    np.linalg.norm(
                        d.xpos[self.feet, :2] - self.foot_pos[:, :2], axis=1
                    ).max()
                )
                if (
                    phase == "wipe"
                    and np.mean(samples) >= 1.0
                    and rotation[2, 2] > 0.94
                ):
                    footprint = np.linalg.solve(
                        rotation[:2, :2], grid - position[:2, None]
                    )
                    coverage |= np.all(
                        np.abs(footprint) <= PAD_SIZE / 2, axis=0
                    ).reshape(coverage.shape)
                rows.append(
                    (
                        d.time,
                        phase,
                        *goal,
                        *position,
                        np.mean(samples),
                        min(samples),
                        max(samples),
                        d.qpos[self.slide],
                        tilt,
                        foot_drift,
                        coverage.mean(),
                        extra_contact,
                        d.qpos[self.torso_qa],
                        d.qpos[self.qa[3]],
                        d.qpos[self.qa[9]],
                        np.arctan2(d.xmat[self.torso, 3], d.xmat[self.torso, 0]),
                    )
                )
                if (
                    writer
                    and k % round(0.04 / PERIOD) == 0
                    and (video_seconds is None or t < video_seconds)
                ):
                    renderer.update_scene(d, camera=camera)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                    writer.append_data(renderer.render())
                if (
                    d.xpos[self.base, 2] < 0.41
                    or tilt > 53
                    or not np.isfinite(d.qpos).all()
                ):
                    fell = True
                    break
        finally:
            if writer:
                writer.close()
                renderer.close()
        header = (
            "time_s",
            "phase",
            "target_x",
            "target_y",
            "mount_target_z",
            "pad_x",
            "pad_y",
            "pad_z",
            "force_n",
            "force_min_n",
            "force_max_n",
            "compression_m",
            "base_tilt_deg",
            "foot_drift_m",
            "coverage",
            "other_table_contact",
            "torso_yaw_rad",
            "left_knee_rad",
            "right_knee_rad",
            "chest_yaw_rad",
        )
        with (output / "trace.csv").open("w", newline="", encoding="utf-8") as file:
            stream = csv.writer(file)
            stream.writerow(header)
            stream.writerows(rows)
        np.save(output / "coverage.npy", coverage)
        wipe = np.array([row[2:14] for row in rows if row[1] == "wipe"]).reshape(-1, 12)
        waist = np.degrees([row[16] for row in rows if row[1] == "wipe"])
        chest = np.degrees([row[-1] for row in rows if row[1] == "wipe"])
        force_fraction = in_band_samples / max(wipe_samples, 1)
        complete = phase == "retract" and not fell
        result = {
            **asdict(self.trial),
            "seed": self.seed,
            "complete": complete,
            "fell": fell,
            "other_table_contact": unexpected_contact,
            "initial_mount_xyz": self.initial_mount.tolist(),
            "initial_pad_normal": self.initial_normal.tolist(),
            "initial_shoulder_y_m": self.initial_shoulder_y,
            "region_center_y_m": float(REGION_CENTER[1]),
            "initial_torso_yaw_deg": self.initial_torso_yaw_deg,
            "coverage": float(coverage.mean()),
            "force_band_fraction": force_fraction,
            "wipe_waist_yaw_peak_abs_deg": float(np.abs(waist).max())
            if len(waist)
            else None,
            "wipe_waist_yaw_range_deg": float(np.ptp(waist)) if len(waist) else None,
            "wipe_chest_yaw_peak_abs_deg": float(np.abs(chest).max())
            if len(chest)
            else None,
            "wipe_physics_samples": wipe_samples,
            "in_band_physics_samples": in_band_samples,
            "wipe_force_min_n": float(wipe[:, 7].min()) if len(wipe) else None,
            "wipe_force_max_n": float(wipe[:, 8].max()) if len(wipe) else None,
            "peak_force_n": float(max(row[10] for row in rows)),
            "peak_tilt_deg": float(max(row[12] for row in rows)),
            "max_foot_drift_m": float(max(row[13] for row in rows)),
            "duration_s": float(d.time),
        }
        result["pass"] = bool(
            complete
            and wipe_samples
            and force_fraction >= MIN_FORCE_FRACTION
            and result["coverage"] >= 0.8
        )
        (output / "summary.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=float, default=Trial.height)
    parser.add_argument("--stiffness", type=float, default=Trial.stiffness)
    parser.add_argument("--friction", type=float, default=Trial.friction)
    parser.add_argument("--gain", type=float, default=Trial.gain)
    parser.add_argument("--seed", type=int, default=Trial.seed)
    parser.add_argument(
        "--push-force",
        type=float,
        default=Trial.push_force,
        help="Optional lateral torso disturbance (N)",
    )
    parser.add_argument(
        "--floor-friction",
        type=float,
        help="Override sliding friction for the feet and floor",
    )
    parser.add_argument(
        "--torso-yaw-weight",
        type=float,
        default=Trial.torso_yaw_weight,
        help="Least-squares weight for neutral waist yaw (0 disables it)",
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--video-seconds",
        type=float,
        help="Record an excerpt while simulating the full trial",
    )
    parser.add_argument("--timeout", type=float, default=64)
    args = parser.parse_args()
    if not np.isfinite(args.torso_yaw_weight) or args.torso_yaw_weight < 0:
        parser.error("--torso-yaw-weight must be finite and nonnegative")
    trial = Trial(
        args.height,
        args.stiffness,
        args.friction,
        args.gain,
        args.seed,
        args.push_force,
        args.floor_friction,
        args.torso_yaw_weight,
    )
    model = build_model(args.out / "scenario.xml", trial)
    print(
        json.dumps(
            WholeBodyController(model, trial).run(
                args.out,
                video=args.video,
                video_seconds=args.video_seconds,
                timeout=args.timeout,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

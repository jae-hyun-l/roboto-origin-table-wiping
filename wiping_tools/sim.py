"""Measured CPU physics diagnostic. This is NOT a trained policy or an RL result.

Run from the LearningRL root with ``python -m wiping_tools.sim``. The local
diagnostic uses simulator force and kinematics intentionally; neither is an
approved hardware observation. The full-body RL controller is a separate task.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from .contract import CoverageGrid, WipingContract, reference_xy, smoothstep

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "robot_description/vendor/rpo_description"


def joint_data():
    path = (
        ROOT
        / "robot_description/robot_description/robots/roboparty_rpo/joint_groups.py"
    )
    spec = importlib.util.spec_from_file_location("rpo_joint_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quat_rpy(rpy):
    r, p, y = np.asarray(rpy) / 2
    cr, sr, cp, sp, cy, sy = (
        np.cos(r),
        np.sin(r),
        np.cos(p),
        np.sin(p),
        np.cos(y),
        np.sin(y),
    )
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def make_model(
    output, *, supported=False, friction=0.6, table_height=0.74, configure=None
):
    """Keep the vendor source unchanged; generate an auditable scenario copy."""
    root = ET.parse(VENDOR / "mjcf/rpo.xml").getroot()
    root.find("compiler").set("meshdir", str((VENDOR / "meshes").resolve()))
    root.find("option").attrib.update(
        timestep="0.0025", solver="Newton", iterations="40"
    )
    world = root.find("worldbody")
    for hfield in list(root.find("asset").findall("hfield")):
        root.find("asset").remove(hfield)
    base = world.find("body[@name='base_link']")
    if supported:
        base.remove(base.find("joint[@type='free']"))
    # Match the source URDF's collision geometry, rather than collide all visual meshes.
    for geom in base.iter("geom"):
        geom.attrib.update(contype="0", conaffinity="0")
    urdf = ET.parse(VENDOR / "urdf/rpo.urdf").getroot()
    for link in urdf.findall("link"):
        body = next(
            (b for b in base.iter("body") if b.get("name") == link.get("name")), None
        )
        if body is None:
            continue
        for collision in link.findall("collision"):
            origin = collision.find("origin")
            pos = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
            rpy = [
                float(v)
                for v in (
                    origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
                ).split()
            ]
            attrs = {
                "pos": pos,
                "quat": " ".join(map(str, quat_rpy(rpy))),
                "contype": "1",
                "conaffinity": "0",
                "group": "3",
                "rgba": "0.5 0.5 0.5 0.15",
                "solref": "0.01 1",
            }
            geo = collision.find("geometry")
            if (box := geo.find("box")) is not None:
                attrs.update(
                    type="box",
                    size=" ".join(str(float(v) / 2) for v in box.get("size").split()),
                )
            elif (cyl := geo.find("cylinder")) is not None:
                attrs.update(
                    type="cylinder",
                    size=f"{cyl.get('radius')} {float(cyl.get('length')) / 2}",
                )
            elif (sphere := geo.find("sphere")) is not None:
                attrs.update(type="sphere", size=sphere.get("radius"))
            elif (mesh := geo.find("mesh")) is not None:
                attrs.update(type="mesh", mesh=Path(mesh.get("filename")).stem)
            else:
                continue
            ET.SubElement(body, "geom", attrs)
    arm = next(b for b in base.iter("body") if b.get("name") == "right_elbow_yaw_link")
    pad = ET.SubElement(arm, "body", name="wiping_pad", pos="0.10 0 -0.035")
    ET.SubElement(
        pad,
        "geom",
        name="wiping_pad_geom",
        type="box",
        size="0.05 0.05 0.005",
        mass="0.02",
        contype="1",
        conaffinity="0",
        rgba="0.05 0.7 0.75 1",
        solref="0.02 1",
    )
    ET.SubElement(
        pad, "site", name="pad_center", pos="0 0 -0.005", size="0.006", rgba="1 0.4 0 1"
    )
    table = ET.SubElement(
        world, "body", name="table", pos=f"0.56 -0.10 {table_height - 0.025}"
    )
    ET.SubElement(
        table,
        "geom",
        name="wiping_table",
        type="box",
        size="0.35 0.35 0.025",
        contype="2",
        conaffinity="1",
        rgba="0.72 0.54 0.34 1",
        friction=f"{friction} .005 .0001",
    )
    for x in (-0.28, 0.28):
        for y in (-0.28, 0.28):
            ET.SubElement(
                table,
                "geom",
                type="box",
                pos=f"{x} {y} {-table_height / 2}",
                size=f"0.02 0.02 {max(table_height / 2 - 0.03, 0.01)}",
                contype="0",
                conaffinity="0",
                rgba="0.3 0.3 0.32 1",
            )
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    ET.SubElement(
        contact,
        "pair",
        geom1="wiping_pad_geom",
        geom2="wiping_table",
        condim="3",
        friction=f"{friction} {friction} .005 .0001 .0001",
        solref="0.02 1",
    )
    ET.SubElement(
        world,
        "camera",
        name="evidence",
        pos="1.85 -2.2 1.6",
        xyaxes="0.78 0.63 0 -0.23 0.28 0.93",
    )
    if configure is not None:
        configure(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    # Pass mesh bytes through MuJoCo's VFS, which also supports Unicode Windows paths.
    root.find("compiler").set("meshdir", "")
    assets = {
        p.name: p.read_bytes() for p in (VENDOR / "meshes").iterdir() if p.is_file()
    }
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)


def matching_values(names, values):
    import re

    return np.array(
        [next(v for p, v in values.items() if re.fullmatch(p, name)) for name in names]
    )


class Diagnostic:
    def __init__(self, model, *, adaptive=True, lift_first=False, seed=0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ik_data = mujoco.MjData(model)
        self.adaptive = adaptive
        self.lift_first = lift_first
        self.seed = seed
        jg = joint_data()
        self.names = list(jg.RPO_JOINT_NAMES)
        self.jids = np.array([model.joint(n).id for n in self.names])
        self.qa = model.jnt_qposadr[self.jids]
        self.va = model.jnt_dofadr[self.jids]
        self.ai = np.array([model.actuator(n).id for n in self.names])
        self.nominal = np.array([jg.NOMINAL_JOINT_POS.get(n, 0.0) for n in self.names])
        self.kp = matching_values(self.names, jg.STIFFNESS)
        self.kd = matching_values(self.names, jg.DAMPING)
        self.limit = matching_values(self.names, jg.EFFORT_LIMIT)
        model.actuator_ctrlrange[self.ai] = np.column_stack([-self.limit, self.limit])
        model.dof_armature[self.va] = matching_values(self.names, jg.ARMATURE)
        self.arm = np.array(
            [
                i
                for i, n in enumerate(self.names)
                if n.startswith("right_") and ("arm_" in n or "elbow_" in n)
            ]
        )
        self.site = model.site("pad_center").id
        self.pad_geom = model.geom("wiping_pad_geom").id
        self.table_geom = model.geom("wiping_table").id
        self.base = model.body("base_link").id
        self.target = self.nominal.copy()
        self.data.qpos[self.qa] = self.nominal
        if seed:
            self.data.qpos[self.qa[self.arm]] += np.random.default_rng(seed).uniform(
                -0.005, 0.005, len(self.arm)
            )
        mujoco.mj_forward(model, self.data)
        self.initial_site = self.data.site_xpos[self.site].copy()
        self.feet = [
            model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")
        ]
        self.initial_feet = self.data.xpos[self.feet, :2].copy()
        self.z = 0.0
        self.rows = []
        self.coverage = CoverageGrid()

    def contact_force(self):
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if {int(c.geom1), int(c.geom2)} == {self.pad_geom, self.table_geom}:
                f = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, f)
                total += abs(float(f[0]))
        return total

    def ik(self, position):
        m, d = self.model, self.ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qa[self.arm]] = self.target[self.arm]
        for _ in range(12):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rot = d.site_xmat[self.site].reshape(3, 3)
            normal = rot[:, 2]
            error = np.r_[
                position - d.site_xpos[self.site],
                np.cross(normal, [0, 0, 1])[:2] * 0.12,
            ]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            jac = np.vstack(
                [jp[:, self.va[self.arm]], jr[:2, self.va[self.arm]] * 0.12]
            )
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(5), error)
            q = d.qpos[self.qa[self.arm]] + np.clip(delta, -0.08, 0.08)
            limits = m.jnt_range[self.jids[self.arm]]
            d.qpos[self.qa[self.arm]] = np.clip(
                q, limits[:, 0] + 0.03, limits[:, 1] - 0.03
            )
            if np.linalg.norm(error) < 1e-4:
                break
        self.target[self.arm] = d.qpos[self.qa[self.arm]]

    def run(self, duration, table_height, video=None):
        m, d = self.model, self.data
        renderer = mujoco.Renderer(m, height=720, width=1280) if video else None
        writer = (
            imageio.get_writer(video, fps=25, codec="libx264", quality=7)
            if video
            else None
        )
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.25, -0.10, 0.55]
        camera.distance, camera.azimuth, camera.elevation = 2.3, 140, -18
        try:
            for k in range(round(duration / 0.02)):
                t = k * 0.02
                fn = self.contact_force()
                if t < 2:
                    target = self.initial_site * (1 - smoothstep(t / 2)) + np.array(
                        [0.25, -0.235, table_height + 0.05]
                    ) * smoothstep(t / 2)
                    if self.lift_first:
                        above = np.array(
                            [
                                self.initial_site[0],
                                self.initial_site[1],
                                table_height + 0.10,
                            ]
                        )
                        if t < 1:
                            target = self.initial_site + (
                                above - self.initial_site
                            ) * smoothstep(t)
                        else:
                            target = above + (
                                np.array([0.25, -0.235, table_height + 0.05]) - above
                            ) * smoothstep(t - 1)
                    phase = "approach"
                elif t < 5:
                    target = np.array(
                        [
                            0.25,
                            -0.235,
                            table_height + 0.05 - 0.055 * smoothstep((t - 2) / 3),
                        ]
                    )
                    phase = "lower"
                elif t < 20:
                    if self.adaptive:
                        self.z = float(
                            np.clip(self.z + 0.00012 * (fn - 0.6), -0.018, 0.04)
                        )
                    target = np.r_[reference_xy(t - 5), table_height - 0.003 + self.z]
                    phase = "wipe"
                else:
                    target = np.r_[
                        reference_xy(15), table_height + 0.06 * smoothstep((t - 20) / 2)
                    ]
                    phase = "retract"
                self.ik(target)
                for _ in range(8):
                    torque = (
                        self.kp * (self.target - d.qpos[self.qa])
                        - self.kd * d.qvel[self.va]
                    )
                    torque += d.qfrc_bias[self.va]
                    d.ctrl[self.ai] = np.clip(torque, -self.limit, self.limit)
                    mujoco.mj_step(m, d)
                mujoco.mj_forward(m, d)
                fn = self.contact_force()
                pos = d.site_xpos[self.site].copy()
                normal = d.site_xmat[self.site].reshape(3, 3)[:, 2]
                tilt = float(
                    np.arccos(np.clip(d.xmat[self.base].reshape(3, 3)[2, 2], -1, 1))
                )
                if phase == "wipe":
                    self.coverage.update(
                        pos, fn, normal, rotation=d.site_xmat[self.site].reshape(3, 3)
                    )
                self.rows.append(
                    {
                        "t": t,
                        "phase": phase,
                        "target_x": target[0],
                        "target_y": target[1],
                        "target_z": target[2],
                        "pad_x": pos[0],
                        "pad_y": pos[1],
                        "pad_z": pos[2],
                        "force_n": fn,
                        "base_height": float(d.xpos[self.base, 2]),
                        "tilt_rad": tilt,
                        "coverage": self.coverage.fraction,
                        "saturated": int(np.any(abs(torque) > self.limit)),
                        "foot_drift_m": float(
                            np.max(
                                np.linalg.norm(
                                    self.data.xpos[self.feet, :2] - self.initial_feet,
                                    axis=1,
                                )
                            )
                        ),
                    }
                )
                if renderer and k % 2 == 0:
                    renderer.update_scene(d, camera=camera)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    writer.append_data(renderer.render())
                if d.xpos[self.base, 2] < 0.4 or tilt > 0.9:
                    break
        finally:
            if writer:
                writer.close()
            if renderer:
                renderer.close()
        return self.summary()

    def summary(self):
        wipe = [r for r in self.rows if r["phase"] == "wipe"]
        forces = np.array([r["force_n"] for r in wipe])
        return {
            "controller": "IK + PD diagnostic; not a learned policy",
            "oracle_force_feedback": self.adaptive,
            "lift_first": self.lift_first,
            "seed": self.seed,
            "duration_s": self.rows[-1]["t"] + 0.02,
            "wipe_frames": len(wipe),
            "max_force_n": float(max(r["force_n"] for r in self.rows)),
            "contact_fraction": float((forces > 0.05).mean()) if len(forces) else 0,
            "force_compliant_fraction": float(
                ((forces >= 0.05) & (forces <= 1.0)).mean()
            )
            if len(forces)
            else 0,
            "roi_coverage": self.coverage.fraction,
            "max_tilt_deg": float(np.rad2deg(max(r["tilt_rad"] for r in self.rows))),
            "max_foot_drift_m": max(r["foot_drift_m"] for r in self.rows),
            "fell": bool(
                self.rows[-1]["base_height"] < 0.4 or self.rows[-1]["tilt_rad"] > 0.9
            ),
        }

    def save(self, out):
        with (out / "trace.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        fig, ax = plt.subplots(
            3, 1, figsize=(10, 7), sharex=True, constrained_layout=True
        )
        t = [r["t"] for r in self.rows]
        ax[0].plot(
            t, [r["force_n"] for r in self.rows], label="Simulated pad contact force"
        )
        ax[0].axhline(1, color="crimson", ls="--", label="Stage 1 assumption: 1 N")
        ax[0].set_ylabel("Normal force (N)")
        ax[0].legend()
        ax[1].plot(t, [r["target_z"] for r in self.rows], label="Reference")
        ax[1].plot(t, [r["pad_z"] for r in self.rows], label="Measured")
        ax[1].set_ylabel("Pad height (m)")
        ax[1].legend()
        ax[2].plot(t, np.rad2deg([r["tilt_rad"] for r in self.rows]))
        ax[2].set_ylabel("Base tilt (deg)")
        ax[2].set_xlabel("Simulation time (s)")
        fig.suptitle("Physics diagnostic; no trained policy")
        fig.savefig(out / "diagnostic.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        ax.imshow(
            self.coverage.covered,
            origin="lower",
            extent=[
                self.coverage.x[0],
                self.coverage.x[-1],
                self.coverage.y[0],
                self.coverage.y[-1],
            ],
            cmap="Blues",
            vmin=0,
            vmax=1,
        )
        ax.plot(
            [r["pad_x"] for r in self.rows],
            [r["pad_y"] for r in self.rows],
            color="darkorange",
            lw=1,
        )
        ax.set(
            xlabel="World x (m)",
            ylabel="World y (m)",
            title="Effective contact coverage of diagnostic ROI",
        )
        fig.savefig(out / "coverage.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--supported",
        action="store_true",
        help="Remove floating base for explicitly supported arm diagnostic",
    )
    parser.add_argument("--friction", type=float, default=0.6)
    parser.add_argument("--table-height", type=float, default=0.74)
    parser.add_argument("--duration", type=float, default=22.0)
    parser.add_argument("--position-only", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--lift-first", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = make_model(
        args.out / "scenario.xml",
        supported=args.supported,
        friction=args.friction,
        table_height=args.table_height,
    )
    sim = Diagnostic(
        model,
        adaptive=not args.position_only,
        lift_first=args.lift_first,
        seed=args.seed,
    )
    summary = sim.run(
        args.duration,
        args.table_height,
        str(args.out / "diagnostic.mp4") if args.video else None,
    )
    sim.save(args.out)
    summary.update(
        supported=args.supported,
        friction=args.friction,
        table_height=args.table_height,
        model_sha256=hashlib.sha256(
            (args.out / "scenario.xml").read_bytes()
        ).hexdigest(),
        contract=WipingContract().__dict__,
        scope="Physics diagnostic only. No trained policy, dirt removal, or hardware result.",
    )
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

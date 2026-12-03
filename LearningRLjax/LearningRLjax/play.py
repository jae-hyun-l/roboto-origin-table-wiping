"""Play a LearningRL-RPO-Wipe checkpoint in CPU MuJoCo (not the Warp training sim): one spec episode from the start
pose, deterministic actions, noise-free observations. Writes <run>/play/<model>_metrics.json and, with --video, an mp4
(side view and table close-up, with the path, the current waypoint and a force/error overlay).

    MUJOCO_GL=egl python -m LearningRLjax.play <run_dir> [--checkpoint model_3000.pkl] [--video]
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

from . import ik, scene, task

STROKE = (task.HOLD_START + 1.0, task.PATH_END_S)  # s: the window the wiping metrics are taken over (contact built up)


def mlp(params, x):
    for i, layer in enumerate(params):
        x = x @ layer["W"] + layer["b"]
        if i < len(params) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return x


def yaw_of(R):
    return np.arctan2(R[1, 0], R[0, 0])


class Player:
    def __init__(
        self, params, table_height=task.TABLE_HEIGHT, pad_solref=task.PAD_SOLREF, pad_friction=task.PAD_FRICTION
    ):
        self.p = params
        self.m = scene.build(table_height=table_height, pad_solref=pad_solref, pad_friction=pad_friction)
        self.d = mujoco.MjData(self.m)
        self.limits = scene.soft_limits(self.m)
        B, Q, P, feet = ik.start_poses(self.m, [0.0], table_height)
        self.base0, self.q0, self.pad0, self.foot0 = B[0], Q[0], P[0], feet
        self.site = self.m.site("pad_face").id
        self.feet = [self.m.body(f).id for f in task.FEET]
        self.torso = self.m.body(task.TORSO).id
        self.base = 1

    def reset(self):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[:7] = self.base0
        d.qpos[7:] = self.q0
        mujoco.mj_forward(self.m, d)
        self.a_last = np.zeros(task.J, np.float32)
        self.t = 0

    def measure(self):
        d = self.d
        R0 = d.xmat[self.base].reshape(3, 3)
        wpt, phase = task.waypoint(np.float32(self.t * task.DT))
        wpt, phase = np.asarray(wpt), float(phase)
        pad = d.site_xpos[self.site].copy()
        padR = d.site_xmat[self.site].reshape(3, 3)
        err_w = wpt - pad[:2]
        yaw = yaw_of(R0)
        c, s = np.cos(yaw), np.sin(yaw)
        err_b = np.array([c * err_w[0] + s * err_w[1], -s * err_w[0] + c * err_w[1]])
        drift = np.linalg.norm(d.xpos[self.feet, :2] - self.foot0, axis=-1)
        return dict(
            R0=R0,
            wpt=wpt,
            phase=phase,
            pad=pad,
            pad_z=padR[:, 2].copy(),
            err_w=err_w,
            err_b=err_b,
            force=float(d.sensordata[0]),
            drift=drift,
            torso_yaw=yaw_of(d.xmat[self.torso].reshape(3, 3)),
        )

    def obs(self, x):
        d = self.d
        Rt = x["R0"].T
        q, qd = d.qpos[7:], d.qvel[6:]
        o = [
            x["err_b"] * task.ERR_SCALE,
            [x["force"] * task.FORCE_SCALE],
            q - task.DEFAULT_Q,
            qd * task.QD_SCALE,
            d.qvel[3:6] * task.W_SCALE,
            Rt @ np.array([0, 0, -1.0]),
            self.a_last,
            [x["phase"]],
        ]
        return np.concatenate([np.asarray(v, np.float32).ravel() for v in o])

    def step(self):
        """One policy step; returns the step's measurements and the termination reason (or None)."""
        x0 = self.measure()
        a = mlp(self.p["actor"], self.obs(x0)[None])[0].astype(np.float32)
        target = task.DEFAULT_Q + task.ACTION_SCALE * np.clip(a, -task.ACTION_CLIP, task.ACTION_CLIP)
        d = self.d
        for _ in range(task.DECIMATION):
            q, qd = d.qpos[7:], d.qvel[6:]
            d.ctrl[:] = np.clip(task.KP * (target - q) - task.KD * qd, -task.EFFORT, task.EFFORT)
            mujoco.mj_step(self.m, d)
        self.a_last, self.t = a, self.t + 1
        x = self.measure()
        x["tilt"] = float(np.arccos(np.clip(x["R0"][2, 2], -1, 1)))
        x["pad_tilt"] = float(np.arccos(np.clip(x["pad_z"][2], -1, 1)))
        x["height"] = float(d.qpos[2])
        x["gap"] = self.gap()
        reason = None
        if x["height"] < task.MIN_HEIGHT:
            reason = "height"
        elif x["tilt"] > task.MAX_TILT:
            reason = "tilt"
        elif x["drift"].max() > task.MAX_FOOT_DRIFT:
            reason = "foot_drift"
        elif x["gap"] < -task.CONTACT_TOL:
            reason = "illegal_contact"
        elif x["force"] > task.MAX_FORCE:
            reason = "force"
        return x, reason

    def gap(self):
        d, hx = self.d, task.TABLE_HALF[0]
        c = np.array([task.TABLE_FRONT_X + hx, task.TABLE_Y, self.m.geom("table").pos[2]])
        h = np.array(task.TABLE_HALF)
        out = np.inf
        for b, p0, p1, r in task.BODY_CAPSULES:
            i = self.m.body(b).id
            s = np.linspace(0, 1, task.CAPSULE_SAMPLES)[:, None]
            pts = d.xpos[i] + ((1 - s) * np.array(p0) + s * np.array(p1)) @ d.xmat[i].reshape(3, 3).T
            q = np.abs(pts - c) - h
            sdf = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
            out = min(out, float(np.min(sdf - r)), float(np.min(pts[:, 2] - r)))
        return out


def summarize(log, reason, steps):
    t = np.arange(1, len(log) + 1) * task.DT
    w = (t >= STROKE[0]) & (t <= STROKE[1])
    err = np.array([np.linalg.norm(x["err_w"]) for x in log])
    F = np.array([x["force"] for x in log])
    drift = np.array([x["drift"].max() for x in log])
    out = {
        "completed_s": float(steps * task.DT),
        "terminated": reason,
        "stroke_err_rms_cm": float(np.sqrt(np.mean(err[w] ** 2)) * 100) if w.any() else None,
        "stroke_err_max_cm": float(err[w].max() * 100) if w.any() else None,
        "stroke_force_mean": float(F[w].mean()) if w.any() else None,
        "stroke_force_std": float(F[w].std()) if w.any() else None,
        "stroke_force_in_7_13": float(((F[w] > 7) & (F[w] < 13)).mean()) if w.any() else None,
        "stroke_contact_frac": float((F[w] > 1).mean()) if w.any() else None,
        "force_max": float(F.max()),
        "foot_drift_max_cm": float(drift.max() * 100),
        "pad_tilt_max_deg": float(np.degrees(max(x["pad_tilt"] for x in log))),
        "pad_tilt_mean_deg": float(np.degrees(np.mean([x["pad_tilt"] for x in log]))),
        "torso_yaw_max_deg": float(np.degrees(max(abs(x["torso_yaw"]) for x in log))),
        "base_height_min": float(min(x["height"] for x in log)),
    }
    # coverage: share of the 40 x 30 cm region's 1 cm cells the pad face swept while pressing (> 1 N)
    xs = np.arange(min(task.REGION_X) - task.PAD_HALF[0], max(task.REGION_X) + task.PAD_HALF[0], 0.01) + 0.005
    ys = np.arange(task.REGION_Y[0] - task.PAD_HALF[1], task.REGION_Y[1] + task.PAD_HALF[1], 0.01) + 0.005
    hit = np.zeros((len(xs), len(ys)), bool)
    for x in log:
        if x["force"] > 1.0:
            hit |= (np.abs(xs[:, None] - x["pad"][0]) < task.PAD_HALF[0]) & (
                np.abs(ys[None] - x["pad"][1]) < task.PAD_HALF[1]
            )
    out["region_coverage"] = float(hit.mean())
    # per stroke (path segments 0, 2, 4; 1 and 3 are the 10 cm shifts): RMS error and mean force
    dist = np.clip((t - task.HOLD_START) * task.SPEED, 0.0, task.PATH_LEN)
    seg = np.clip(np.searchsorted(task._CUM, dist, side="right") - 1, 0, len(task._SEG) - 1)
    for k, sg in enumerate((0, 2, 4)):
        sel = (seg == sg) & (t > task.HOLD_START) & (dist < task.PATH_LEN)
        if sel.any():
            out[f"stroke{k + 1}_err_rms_cm"] = float(np.sqrt(np.mean(err[sel] ** 2)) * 100)
            out[f"stroke{k + 1}_force_mean"] = float(F[sel].mean())
    return out


def render_video(player, log, qpos_log, path, fps=25):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=15)

    m = scene.build(render=True, table_height=float(player.m.geom("table").pos[2] + task.TABLE_HALF[2]))
    d = mujoco.MjData(m)
    W, H = 640, 540
    r = mujoco.Renderer(m, H, W)
    cams = []
    for az, el, dist, look in ((112.0, -12.0, 1.6, (0.1, -0.2, 0.58)), (180.0, -58.0, 1.0, (0.24, -0.18, 0.8))):
        c = mujoco.MjvCamera()
        c.type, c.azimuth, c.elevation, c.distance, c.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, az, el, dist, look
        cams.append(c)
    z = float(player.m.geom("table").pos[2] + task.TABLE_HALF[2]) + 0.001
    path_pts = [np.r_[p, z] for p in task.CORNERS]
    trail = []
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    every = int(round(1 / (fps * task.DT)))
    for k in range(0, len(log), every):
        x = log[k]
        d.qpos[:] = qpos_log[k]
        mujoco.mj_forward(m, d)
        if x["force"] > 1.0:
            trail.append(np.r_[x["pad"][:2], z])
        frames = []
        for c in cams:
            r.update_scene(d, c)
            sc = r.scene

            def add(type_, size, pos, rgba, mat=np.eye(3).ravel()):
                if sc.ngeom >= sc.maxgeom:
                    return
                g = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    type_,
                    np.asarray(size, np.float64),
                    np.asarray(pos, np.float64),
                    np.asarray(mat, np.float64),
                    np.asarray(rgba, np.float32),
                )
                sc.ngeom += 1

            for a, b in zip(path_pts[:-1], path_pts[1:]):
                g = sc.geoms[sc.ngeom]
                add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.002, 0, 0], a, [1, 1, 1, 0.8])
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002, a, b)
            for p in trail[::3]:
                add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.006, 0.0005, 0], p, [0.2, 0.9, 0.3, 0.6])
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], np.r_[x["wpt"], z + 0.01], [1, 0.15, 0.1, 1])
            frames.append(r.render())
        img = Image.fromarray(np.concatenate(frames, 1))
        dr = ImageDraw.Draw(img)
        F = x["force"]
        col = (40, 200, 60) if 7 < F < 13 else (230, 160, 30) if F > 1 else (220, 60, 60)
        dr.rectangle([0, 0, 2 * W, 28], fill=(0, 0, 0))
        dr.text((8, 7), f"t {(k + 1) * task.DT:5.1f} s   phase {x['phase']:.2f}", fill=(255, 255, 255), font=font)
        dr.text((230, 7), f"pad force {F:5.1f} N", fill=col, font=font)
        dr.text((400, 7), f"XY error {np.linalg.norm(x['err_w']) * 100:4.1f} cm", fill=(255, 255, 255), font=font)
        dr.text((590, 7), f"foot drift {x['drift'].max() * 100:4.1f} cm", fill=(255, 255, 255), font=font)
        dr.text((770, 7), f"pad tilt {np.degrees(x['pad_tilt']):4.1f} deg", fill=(255, 255, 255), font=font)
        bar = int(min(F, 20.0) / 20.0 * 300)
        dr.rectangle([940, 6, 940 + 300, 20], outline=(255, 255, 255))
        dr.rectangle([940, 6, 940 + bar, 20], fill=col)
        for f_ in (7, 10, 13):
            xx = 940 + int(f_ / 20 * 300)
            dr.line([xx, 4, xx, 22], fill=(255, 255, 255))
        writer.append_data(np.asarray(img))
    writer.close()


def load_actor(path):
    """Actor params of a training checkpoint (.pkl) or of an exported policy (.npz: W0, b0, W1, ...)."""
    if path.endswith(".npz"):
        z = np.load(path)
        return {"actor": [{"W": z[f"W{i}"], "b": z[f"b{i}"]} for i in range(len([k for k in z.files if k[0] == "W"]))]}
    from .train import load

    return load(path)["params"]


def export_actor(params, path):
    """The deterministic policy (actor mean) as a plain .npz: obs (ACTOR_DIM) -> W0, b0, ELU, ..., W3, b3 -> action."""
    np.savez(path, **{f"{k}{i}": np.asarray(layer[k]) for i, layer in enumerate(params["actor"]) for k in ("W", "b")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="a run directory, or (with an .npz --checkpoint) any output directory")
    ap.add_argument("--checkpoint", default=None, help="model_<it>.pkl in run_dir, or a path to an exported .npz")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--export", default=None, help="also write the actor as an .npz here")
    ap.add_argument("--table_height", type=float, default=task.TABLE_HEIGHT)
    args = ap.parse_args()
    from .train import latest

    if args.checkpoint and args.checkpoint.endswith(".npz"):
        ck = args.checkpoint
    else:
        ck = os.path.join(args.run_dir, args.checkpoint) if args.checkpoint else latest(args.run_dir)
    params = load_actor(ck)
    if args.export:
        export_actor(params, args.export)
    pl = Player(params, table_height=args.table_height)
    pl.reset()
    log, qpos_log, reason = [], [], None
    for _ in range(task.MAX_EPISODE):
        x, reason = pl.step()
        log.append(x)
        qpos_log.append(pl.d.qpos.copy())
        if reason:
            break
    res = summarize(log, reason, len(log))
    res["checkpoint"] = os.path.basename(ck)
    out = os.path.join(args.run_dir, "play")
    os.makedirs(out, exist_ok=True)
    name = os.path.splitext(os.path.basename(ck))[0]
    with open(os.path.join(out, f"{name}_metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    if args.video:
        vp = os.path.join(out, f"{name}.mp4")
        render_video(pl, log, qpos_log, vp)
        print(f"video: {vp}")


if __name__ == "__main__":
    main()

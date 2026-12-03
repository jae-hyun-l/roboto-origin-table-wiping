"""N parallel RPO wipe envs on MuJoCo Warp (through `mujoco.mjx`, impl="warp"; structure as HCRLlab's
hcrl_xsoma/sim.py).

`step` advances every env by one 50 Hz policy step: 4 PD substeps, then terminations, rewards, resets and observations.
Kinematic quantities (pad, feet, torso, capsules) are read from the last substep's forward pass, 5 ms before the step's
end.

Training resets start an episode at a random point of the path (`start_mix` of them at its beginning, as the spec's
episodes do) from an IK pose with the pad hovering over that waypoint; evaluation always starts at the beginning.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import warp as wp
from mujoco import mjx

from . import ik, scene, task

wp.config.log_level = wp.LOG_WARNING
DIVERGED = 1e3


@dataclasses.dataclass
class EnvCfg:
    num_envs: int = 4096
    nconmax: int = 24  # contacts per world: 8 sole spheres + up to 8 pad-table box contacts
    njmax: int = 160  # constraint rows per world: 4 per pyramidal contact, joint limits, 23 frictionloss rows
    start_mix: float = 0.5  # share of resets at the path's beginning (the rest start mid-path)
    n_starts: int = 32  # mid-path start poses
    mid_hover: float = (
        -0.002
    )  # m: mid-path starts put the pad ON the table (slightly pressed), to meet the force reward
    table_height: float = task.TABLE_HEIGHT
    pad_solref: tuple = task.PAD_SOLREF
    pad_friction: float = task.PAD_FRICTION
    seed: int = 0


class State(NamedTuple):
    data: mjx.Data
    obs: jax.Array  # (N, ACTOR_DIM)
    critic: jax.Array  # (N, CRITIC_DIM)
    a_last: jax.Array  # (N, J) last raw action
    t: jax.Array  # (N,) episode time in steps (path time, from the start pose's time)
    steps: jax.Array  # (N,) steps since the reset
    ep_sums: jax.Array  # (N, len(TERMS))
    key: jax.Array


class Info(NamedTuple):
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    m: dict  # per-env metrics of the step (before the reset)


def _quat_yaw(R):
    return jnp.arctan2(R[..., 1, 0], R[..., 0, 0])


def _box_sdf(p, center, half):
    q = jnp.abs(p - center) - half
    return jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1) + jnp.minimum(jnp.max(q, -1), 0.0)


class Env:
    def __init__(self, cfg: EnvCfg = EnvCfg()):
        self.cfg = c = cfg
        self.N = N = c.num_envs
        self.m = m = scene.build(table_height=c.table_height, pad_solref=c.pad_solref, pad_friction=c.pad_friction)
        self.limits = jnp.asarray(scene.soft_limits(m))
        self.site = m.site("pad_face").id
        self.feet = np.asarray([m.body(f).id for f in task.FEET])
        self.torso = m.body(task.TORSO).id
        self.cap_body = np.asarray([m.body(b).id for b, *_ in task.BODY_CAPSULES])
        s = np.linspace(0.0, 1.0, task.CAPSULE_SAMPLES, dtype=np.float32)[:, None]
        self.cap_pts = np.stack([(1 - s) * np.asarray(a) + s * np.asarray(b) for _, a, b, _ in task.BODY_CAPSULES])
        self.cap_r = np.asarray([r for *_, r in task.BODY_CAPSULES], np.float32)
        hx, hy, hz = task.TABLE_HALF
        self.table_c = np.asarray([task.TABLE_FRONT_X + hx, task.TABLE_Y, c.table_height - hz], np.float32)
        self.table_h = np.asarray(task.TABLE_HALF, np.float32)
        # start poses: index 0 is the spec's start (t = 0); the rest are spread over the path for training
        times = np.r_[0.0, np.linspace(task.HOLD_START, task.PATH_END_S, c.n_starts)].astype(np.float32)
        hovers = [task.HOVER] + [c.mid_hover] * c.n_starts
        B, Q, P, feet = ik.start_poses(m, times, c.table_height, hovers)
        self.start_base = jnp.asarray(B)
        R = np.zeros((len(B), 9))
        for i, b in enumerate(B):
            mujoco.mju_quat2Mat(R[i], b[3:7].astype(np.float64))
        self.start_R = jnp.asarray(R.reshape(-1, 3, 3), jnp.float32)  # (pitch only: the start heading is 0)
        self.start_t = jnp.asarray(np.round(times / task.DT).astype(np.int32))
        self.start_q, self.start_pad = jnp.asarray(Q), jnp.asarray(P)
        self.foot0 = jnp.asarray(feet)
        self.mx = mjx.put_model(m, impl="warp")
        self.dx = mjx.make_data(m, impl="warp", naconmax=N * c.nconmax, njmax=c.njmax)

    # ------------------------------------------------------------------ physics
    def physics(self, data, target):
        def one(d, tg):
            def sub(_, dd):
                return mjx.step(self.mx, dd.replace(ctrl=task.torques(dd.qpos[7:], dd.qvel[6:], tg)))

            return jax.lax.fori_loop(0, task.DECIMATION, sub, d)

        return jax.vmap(one)(data, target)

    # ------------------------------------------------------------------ resets
    def _reset(self, s: State, done, key, train: bool):
        N = self.N
        k_i, k_mix = jax.random.split(key)
        if train:
            idx = jax.random.randint(k_i, (N,), 1, self.start_q.shape[0])
            idx = jnp.where(jax.random.uniform(k_mix, (N,)) < self.cfg.start_mix, 0, idx)
        else:
            idx = jnp.zeros((N,), jnp.int32)
        qpos = jnp.concatenate((self.start_base[idx], self.start_q[idx]), -1)
        on, d = done[:, None], s.data
        d = d.replace(
            qpos=jnp.where(on, qpos, d.qpos),
            qvel=jnp.where(on, 0.0, d.qvel),
            qacc_warmstart=jnp.where(on, 0.0, d.qacc_warmstart),
            sensordata=jnp.where(on, 0.0, d.sensordata),
        )
        return s._replace(
            data=d,
            a_last=jnp.where(on, 0.0, s.a_last),
            t=jnp.where(done, self.start_t[idx], s.t),
            steps=jnp.where(done, 0, s.steps),
            ep_sums=jnp.where(on, 0.0, s.ep_sums),
        ), idx

    def init(self, key, train: bool = True) -> State:
        N = self.N
        k_reset, key = jax.random.split(key)
        data = jax.vmap(lambda q: self.dx.replace(qpos=q))(jnp.zeros((N, self.m.nq), jnp.float32))
        s = State(
            data,
            jnp.zeros((N, task.ACTOR_DIM)),
            jnp.zeros((N, task.CRITIC_DIM)),
            jnp.zeros((N, task.J)),
            jnp.zeros((N,), jnp.int32),
            jnp.zeros((N,), jnp.int32),
            jnp.zeros((N, len(task.TERMS))),
            key,
        )
        s, idx = self._reset(s, jnp.ones((N,), bool), k_reset, train)
        return self._observe(s, jnp.ones((N,), bool), idx, s.data, key)

    # ------------------------------------------------------------------ quantities of a state
    def measure(self, data, t):
        """Per-env task quantities from the last substep's kinematics and sensors."""
        R0 = data.xmat[:, 1]  # base_link
        yaw = _quat_yaw(R0)
        c, s_ = jnp.cos(yaw), jnp.sin(yaw)
        pad = data.site_xpos[:, self.site]
        padR = data.site_xmat[:, self.site].reshape(-1, 3, 3)
        wpt, phase = task.waypoint(t.astype(jnp.float32) * task.DT)
        err_w = wpt - pad[:, :2]
        err_b = jnp.stack((c * err_w[:, 0] + s_ * err_w[:, 1], -s_ * err_w[:, 0] + c * err_w[:, 1]), -1)
        force = data.sensordata[:, 0]
        drift = jnp.linalg.norm(data.xpos[:, self.feet, :2] - self.foot0, axis=-1)
        torso_yaw = _quat_yaw(data.xmat[:, self.torso])
        # capsule sample points in world: (N, n_caps, samples, 3)
        Pb, Rb = data.xpos[:, self.cap_body], data.xmat[:, self.cap_body]
        pts = Pb[:, :, None, :] + jnp.einsum("nkij,ksj->nksi", Rb, jnp.asarray(self.cap_pts))
        r = jnp.asarray(self.cap_r)[None, :, None]
        table_gap = _box_sdf(pts, jnp.asarray(self.table_c), jnp.asarray(self.table_h)) - r
        floor_gap = pts[..., 2] - r
        cap_gap = jnp.minimum(table_gap, floor_gap).min(-1)  # (N, n_caps)
        gap = cap_gap.min(-1)
        return dict(
            err_w=err_w,
            err_b=err_b,
            force=force,
            drift=drift,
            pad_z=padR[:, :, 2],
            torso_yaw=torso_yaw,
            gap=gap,
            cap_gap=cap_gap,
            phase=phase,
            height=data.qpos[:, 2],
            R0=R0,
            pad=pad,
            wpt=wpt,
        )

    def _observe(self, s: State, reset, idx, data, key):
        """Observations of the post-step state. A just-reset env's kinematics are stale: its pad is the start pose's."""
        x = self.measure(data, s.t)
        pad_xy = jnp.where(reset[:, None], self.start_pad[idx, :2], x["pad"][:, :2])
        wpt, phase = task.waypoint(s.t.astype(jnp.float32) * task.DT)
        err_w = wpt - pad_xy
        yaw = jnp.where(reset, 0.0, _quat_yaw(x["R0"]))
        c, s_ = jnp.cos(yaw), jnp.sin(yaw)
        err_b = jnp.stack((c * err_w[:, 0] + s_ * err_w[:, 1], -s_ * err_w[:, 0] + c * err_w[:, 1]), -1)
        force = jnp.where(reset, 0.0, x["force"])
        qp, qv = data.qpos, data.qvel
        R = jnp.where(reset[:, None, None], self.start_R[idx], x["R0"])
        Rt = jnp.swapaxes(R, -1, -2)
        w_b = qv[:, 3:6]  # MuJoCo's free-joint angular velocity is already in the body frame
        v_b = jnp.einsum("nij,nj->ni", Rt, qv[:, :3])
        g_b = jnp.einsum("nij,j->ni", Rt, jnp.asarray([0.0, 0.0, -1.0]))
        actor, critic = task.observations(err_b, force, qp[:, 7:], qv[:, 6:], w_b, g_b, s.a_last, phase, v_b, key)
        return s._replace(obs=actor, critic=critic)

    # ------------------------------------------------------------------ one policy step
    def step(self, s: State, action, train: bool = True) -> tuple[State, Info]:
        key, k_reset, k_obs = jax.random.split(s.key, 3)
        a = action.astype(jnp.float32)
        target = task.DEFAULT_Q + task.ACTION_SCALE * jnp.clip(a, -task.ACTION_CLIP, task.ACTION_CLIP)
        data = self.physics(s.data, target)
        t, steps = s.t + 1, s.steps + 1
        x = self.measure(data, t)
        diverged = ~(jnp.isfinite(data.qpos).all(-1) & jnp.isfinite(data.qvel).all(-1)) | (
            jnp.abs(data.qvel) > DIVERGED
        ).any(-1)
        tilt = jnp.arccos(jnp.clip(x["R0"][:, 2, 2], -1.0, 1.0))
        terminated = (
            (x["height"] < task.MIN_HEIGHT)
            | (tilt > task.MAX_TILT)
            | (x["drift"].max(-1) > task.MAX_FOOT_DRIFT)
            | (x["gap"] < -task.CONTACT_TOL)
            | (x["force"] > task.MAX_FORCE)
            | diverged
        )
        truncated = (t >= task.MAX_EPISODE) & ~terminated
        terms = task.reward_terms(
            x["err_w"], x["force"], x["drift"], x["pad_z"], x["torso_yaw"], a, s.a_last, data.qpos[:, 7:], self.limits
        )
        parts = jnp.stack([task.WEIGHTS[k] * terms[k] for k in task.TERMS], -1) * task.DT
        parts = jnp.where(diverged[:, None], 0.0, parts)
        reward = parts.sum(-1)
        done = terminated | truncated
        m = dict(
            err=jnp.linalg.norm(x["err_w"], axis=-1),
            force=x["force"],
            drift=x["drift"].max(-1),
            tilt=tilt,
            pad_tilt=jnp.arccos(jnp.clip(x["pad_z"][:, 2], -1.0, 1.0)),
            torso_yaw=x["torso_yaw"],
            gap=x["gap"],
            height=x["height"],
            cap_gap=x["cap_gap"],
            t=t,
            steps=steps,
            ep_sums=s.ep_sums + parts,
            diverged=diverged,
            pad=x["pad"],
            wpt=x["wpt"],
        )
        s1 = s._replace(data=data, a_last=a, t=t, steps=steps, ep_sums=s.ep_sums + parts, key=key)
        s1, idx = self._reset(s1, done, k_reset, train)
        s1 = self._observe(s1, done, idx, s1.data, k_obs)
        return s1, Info(reward, terminated, truncated, m)

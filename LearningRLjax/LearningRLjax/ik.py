"""Start poses (CPU MuJoCo, damped least squares on finite differences): the pad level and `hover` over a waypoint, the
feet flat on their nominal footprints, every body >= 2 cm clear of the table.

Whole-body: the free variables are the base's x, height and pitch, one symmetric leg pitch chain (thigh, knee, ankle),
the waist yaw and the right arm. A small pull toward the nominal stance keeps the legs straight wherever the arm alone
reaches, so the far stroke's poses crouch and lean only as much as they must.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import task

ARM = [
    task.DOF.index(n)
    for n in ("right_arm_pitch", "right_arm_roll", "right_arm_yaw", "right_elbow_pitch", "right_elbow_yaw")
]
LEGS = [[task.DOF.index(f"{s}_{j}") for s in ("left", "right")] for j in ("thigh_pitch", "knee", "ankle_pitch")]
TORSO = task.DOF.index("torso")
NOMINAL_BASE = np.array([0.0, 0.0, task.NOMINAL_HEIGHT, 1.0, 0.0, 0.0, 0.0])
CLEARANCE = 0.02  # m: from the table, for every collider in task.BODY_CAPSULES


def _unpack(v, q_ref):
    bx, bz, pitch = v[:3]
    base = np.array([bx, 0.0, bz, np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0])
    q = q_ref.copy()
    for k, idx in enumerate(LEGS):
        q[idx] = v[3 + k]
    q[TORSO] = v[6]
    q[ARM] = v[7:12]
    return base, q


def _pack(base, q):
    pitch = 2 * np.arctan2(base[5], base[3])
    return np.r_[base[0], base[2], pitch, [q[idx[0]] for idx in LEGS], q[TORSO], q[ARM]]


class _Kin:
    def __init__(self, m, table_height):
        self.m, self.d = m, mujoco.MjData(m)
        self.site = m.site("pad_face").id
        self.feet = [m.body(f).id for f in task.FEET]
        self.caps = [
            (m.body(b).id, np.linspace(0, 1, 5)[:, None] * (np.array(p1) - p0) + p0, r)
            for b, p0, p1, r in ((b, np.array(p0), p1, r) for b, p0, p1, r in task.BODY_CAPSULES)
        ]
        hx, hy, hz = task.TABLE_HALF
        self.table_c = np.array([task.TABLE_FRONT_X + hx, task.TABLE_Y, table_height - hz])
        self.table_h = np.array(task.TABLE_HALF)
        self.set(NOMINAL_BASE, task.NOMINAL_ARRAY)
        self.foot_pos = np.stack([self.d.xpos[f].copy() for f in self.feet])

    def set(self, base, q):
        self.d.qpos[:7], self.d.qpos[7:] = base, q
        mujoco.mj_kinematics(self.m, self.d)

    def pad(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3)[:, 2].copy()

    def gaps(self):
        out = []
        for b, pts, r in self.caps:
            pw = self.d.xpos[b] + pts @ self.d.xmat[b].reshape(3, 3).T
            q = np.abs(pw - self.table_c) - self.table_h
            out.append(np.min(np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)) - r)
        return np.array(out)


def solve(kin: _Kin, target, base0, q0, iters: int = 300):
    """(base qpos (7,), joints (J,)): pad face centre at `target` (3,), pad level, feet in place, clear of the table."""
    m = kin.m
    lo, hi = m.jnt_range[1:, 0] * 0.9, m.jnt_range[1:, 1] * 0.9
    v = _pack(base0, q0)
    v_nom = _pack(NOMINAL_BASE, np.asarray(task.DEFAULT_Q, np.float64))
    reg = np.r_[[0.3, 0.3, 0.3], [0.05] * 3, 0.1, [0.01] * 5]

    def residual(v):
        base, q = _unpack(v, q0)
        kin.set(base, q)
        p, z = kin.pad()
        feet = []
        for f, p0 in zip(kin.feet, kin.foot_pos):
            feet += list(kin.d.xpos[f] - p0) + list(0.3 * kin.d.xmat[f].reshape(3, 3)[:2, 2])
        clear = 3.0 * np.maximum(CLEARANCE - kin.gaps(), 0.0)
        return np.r_[target - p, 0.3 * z[:2], -np.asarray(feet), -clear, -reg * (v - v_nom)]

    def clip(v):
        base, q = _unpack(v, q0)
        return _pack(base, np.clip(q, lo, hi))

    for _ in range(iters):
        r = residual(v)
        Jm = np.zeros((len(r), len(v)))
        for k in range(len(v)):
            dv = v.copy()
            dv[k] += 1e-5
            Jm[:, k] = (residual(v) - residual(dv)) / 1e-5
        v = clip(v + 0.5 * np.linalg.solve(Jm.T @ Jm + 1e-4 * np.eye(len(v)), Jm.T @ r))
    base, q = _unpack(v, q0)
    return base, q.astype(np.float32)


def start_poses(m, times_s, height: float = task.TABLE_HEIGHT, hovers=None):
    """For each episode start time: the base qpos (7), the joint positions (J), the pad face position; and the nominal
    feet xy. `hovers` (m, per pose; default task.HOVER) is the pad's height over the table top."""
    import jax.numpy as jnp

    kin = _Kin(m, height)
    base, q, B, Q, P = NOMINAL_BASE.copy(), np.asarray(task.DEFAULT_Q, np.float64), [], [], []
    hovers = [task.HOVER] * len(times_s) if hovers is None else hovers
    for t, hv in zip(times_s, hovers):
        wp, _ = task.waypoint(jnp.asarray(t, jnp.float32))
        base, q = solve(kin, np.r_[np.asarray(wp), height + hv], base, q)
        kin.set(base, q)
        B.append(base.astype(np.float32))
        Q.append(q)
        P.append(kin.pad()[0])
        q = q.astype(np.float64)
    return np.stack(B), np.stack(Q), np.stack(P).astype(np.float32), kin.foot_pos[:, :2].astype(np.float32)

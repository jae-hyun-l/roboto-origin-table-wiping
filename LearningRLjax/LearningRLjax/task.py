"""LearningRL-RPO-Wipe: constants, the wiping path, observations, rewards and terminations, as pure JAX functions.

The RPO stands squarely facing a table (top `TABLE_HEIGHT`) and wipes a 40 x 30 cm region with a 10 x 10 x 1 cm pad on
its right forearm at ~10 N, feet planted. Everything is in the robot's start frame (base at the origin, facing +x),
which is also the world frame: episodes always start there.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

# ------------------------------------------------------------- robot (robot_description roboparty_rpo/joint_groups.py)
DOF = (
    "left_thigh_yaw",
    "left_thigh_roll",
    "left_thigh_pitch",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_thigh_yaw",
    "right_thigh_roll",
    "right_thigh_pitch",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "torso",
    "left_arm_pitch",
    "left_arm_roll",
    "left_arm_yaw",
    "left_elbow_pitch",
    "left_elbow_yaw",
    "right_arm_pitch",
    "right_arm_roll",
    "right_arm_yaw",
    "right_elbow_pitch",
    "right_elbow_yaw",
)
J = len(DOF)
NOMINAL_Q = {
    "left_thigh_pitch": -0.1,
    "left_knee": 0.3,
    "left_ankle_pitch": -0.2,
    "left_arm_pitch": 0.18,
    "left_arm_roll": 0.06,
    "left_elbow_pitch": 0.78,
    "right_thigh_pitch": -0.1,
    "right_knee": 0.3,
    "right_ankle_pitch": -0.2,
    "right_arm_pitch": 0.18,
    "right_arm_roll": -0.06,
    "right_elbow_pitch": 0.78,
}
# Action offset and joint-position observation reference: the stance, right arm in the pre-wipe pose (arm-only IK of the
# pad level over the first waypoint, rounded). The walk's nominal arm would be inside the table.
WIPE_ARM = {
    "right_arm_pitch": -0.404,
    "right_arm_roll": -0.752,
    "right_arm_yaw": -0.344,
    "right_elbow_pitch": 0.232,
    "right_elbow_yaw": 0.809,
}
NOMINAL_ARRAY = np.asarray([NOMINAL_Q.get(n, 0.0) for n in DOF], np.float32)
DEFAULT_Q = np.asarray([WIPE_ARM.get(n, NOMINAL_Q.get(n, 0.0)) for n in DOF], np.float32)
NOMINAL_HEIGHT = 0.75


def _gains(n):
    """(kp, kd, armature, effort) of RPO_CFG's actuator group for joint n."""
    if n.endswith("knee") or n == "torso":
        return 150.0, 5.0, 0.01, 120.0
    if "thigh" in n:
        return 100.0, 3.3, 0.01, 120.0
    if "ankle" in n or "_arm_" in n:
        return 40.0, 2.0, 0.01, 27.0
    if n.endswith("elbow_pitch"):
        return 30.0, 1.5, 0.01, 27.0
    return 20.0, 1.0, 0.01, 27.0  # elbow_yaw


GAINS = [_gains(n) for n in DOF]
KP = np.asarray([g[0] for g in GAINS], np.float32)
KD = np.asarray([g[1] for g in GAINS], np.float32)
EFFORT = np.asarray([g[3] for g in GAINS], np.float32)
ACTION_SCALE, ACTION_CLIP = 0.25, 10.0  # joint target = DEFAULT_Q + 0.25 clip(a, -10, 10), as the walk
SOFT_LIMIT = 0.9
SIM_DT, DECIMATION = 0.005, 4  # 50 Hz control
DT = SIM_DT * DECIMATION
EPISODE_S = 45.0
MAX_EPISODE = int(round(EPISODE_S / DT))  # 2250 steps

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
TORSO = "torso_link"
SOLE_X, SOLE_Y, SOLE_Z, SOLE_R = (-0.045, 0.095), (-0.022, 0.042), -0.045, 0.01  # left foot; right mirrored in y

# ------------------------------------------------------------------ pad and table
PAD_BODY = "right_elbow_yaw_link"  # forearm: +x along it, -z its underside at elbow_yaw 0
PAD_HALF = (0.05, 0.05, 0.005)
PAD_POS = (0.08, 0.0, -0.032 - PAD_HALF[2])  # under the forearm mesh (z in [-0.032, 0.032])
PAD_MASS = 0.05
PAD_SOLREF = (-2000.0, -60.0)  # per grid point: stiffness N/m, damping N s/m (9 points: ~18 N/mm, a stiff sponge)
PAD_GRID, PAD_GRID_R = 3, 0.004
PAD_FRICTION = 0.5
TABLE_HEIGHT = 0.80
TABLE_FRONT_X = 0.12  # ~7 cm clear of the pelvis' front (x 0.054, top z 0.82 = table height): 3 cm was hit in 0.5 s
TABLE_Y = -0.18
TABLE_HALF = (0.35, 0.45, 0.025)

# ------------------------------------------------------------------ path (pad face centre, start frame)
REGION_Y = (-0.33, -0.03)  # 30 cm strokes centred on the right shoulder (y -0.18)
REGION_X = (
    0.17,
    0.27,
    0.37,
)  # stroke depths, 10 cm apart; the pad's back edge at the table edge (arm-only reach ~0.27)
SPEED = 0.03  # m/s along the path
HOLD_START = 3.0  # s at the first waypoint (press down) before the first stroke
HOVER = 0.02  # m: the pad starts this far above the first waypoint


def _corners():
    pts, ys = [], (REGION_Y[0], REGION_Y[1])
    for i, x in enumerate(REGION_X):
        a, b = (ys[0], ys[1]) if i % 2 == 0 else (ys[1], ys[0])
        pts += [(x, a), (x, b)]
    return np.asarray(pts, np.float32)


CORNERS = _corners()  # (6, 2): stroke ends; a 10 cm shift in x links consecutive strokes
_SEG = np.linalg.norm(np.diff(CORNERS, axis=0), axis=-1)
PATH_LEN = float(_SEG.sum())  # 1.1 m
_CUM = np.concatenate(([0.0], np.cumsum(_SEG))).astype(np.float32)
PATH_END_S = HOLD_START + PATH_LEN / SPEED  # ~39.7 s; the pad holds the last waypoint after


def waypoint(t_s):
    """Pad target (..., 2) and path phase (...,) in [0, 1] at episode time t_s (s)."""
    d = jnp.clip((t_s - HOLD_START) * SPEED, 0.0, PATH_LEN)
    i = jnp.clip(jnp.searchsorted(jnp.asarray(_CUM), d, side="right") - 1, 0, len(_SEG) - 1)
    c, cum, seg = jnp.asarray(CORNERS), jnp.asarray(_CUM), jnp.asarray(_SEG)
    f = (d - cum[i]) / seg[i]
    p = c[i] + f[..., None] * (c[i + 1] - c[i])
    return p, jnp.clip(t_s / PATH_END_S, 0.0, 1.0)


# ---------------------------------------------------------------- illegal contact (kinematic: the table and the floor)
# (body, from, to, radius) capsules in body frames (the pad and soles, the legal contacts, are not listed). Penetrating
# the table or the floor by more than CONTACT_TOL ends the episode.
BODY_CAPSULES = (
    ("base_link", (-0.03, -0.06, -0.01), (-0.03, 0.06, -0.01), 0.08),  # mesh x <= 0.054, z in [-0.09, 0.069]
    ("torso_link", (-0.01, 0.0, 0.07), (-0.01, 0.0, 0.15), 0.09),  # mesh x <= 0.082, z in [-0.016, 0.242]
    ("left_knee_link", (0.0, 0.0, -0.05), (0.0, 0.0, -0.22), 0.045),
    ("right_knee_link", (0.0, 0.0, -0.05), (0.0, 0.0, -0.22), 0.045),
    ("left_thigh_pitch_link", (0.0, 0.0, -0.02), (0.0, 0.0, -0.18), 0.045),
    ("right_thigh_pitch_link", (0.0, 0.0, -0.02), (0.0, 0.0, -0.18), 0.045),
    ("left_arm_yaw_link", (0.0, 0.0, 0.0), (0.0, 0.0, -0.19), 0.035),
    ("right_arm_yaw_link", (0.0, 0.0, 0.0), (0.0, 0.0, -0.19), 0.035),
    ("left_elbow_yaw_link", (0.0, 0.0, 0.0), (0.138, 0.0, 0.0), 0.032),
    ("right_elbow_yaw_link", (-0.03, 0.0, 0.0), (0.138, 0.0, 0.0), 0.032),
)
CAPSULE_SAMPLES = 5
CONTACT_TOL = 0.003

# ------------------------------------------------------------------ terminations
MIN_HEIGHT = 0.41
MAX_TILT = math.radians(37.0)
MAX_FOOT_DRIFT = 0.08
MAX_FORCE = 35.0

# ------------------------------------------------------------------ observations
OBS_NOISE = {"err": 0.005, "force": 0.5, "q": 0.01, "qd": 1.5, "w": 0.2, "g": 0.05}
ERR_SCALE, FORCE_SCALE, QD_SCALE, W_SCALE = 10.0, 0.1, 0.05, 0.25
ACTOR_DIM = 2 + 1 + J + J + 3 + 3 + J + 1  # 79
CRITIC_DIM = ACTOR_DIM + 3 + 2 + 1  # + base linear velocity, noise-free pad error and force


def observations(err_b, force, q, qd, w_b, g_b, a_last, phase, v_b, key):
    """Actor (noisy) and critic observations. err_b: pad XY error to the waypoint in the base (heading) frame."""
    ks = jax.random.split(key, 6)
    n = lambda k, x, s: x + s * jax.random.uniform(k, x.shape, minval=-1.0, maxval=1.0)  # noqa: E731
    ON = OBS_NOISE
    clean = [
        err_b * ERR_SCALE,
        force[..., None] * FORCE_SCALE,
        q - DEFAULT_Q,
        qd * QD_SCALE,
        w_b * W_SCALE,
        g_b,
        a_last,
        phase[..., None],
    ]
    noisy = [
        n(ks[0], err_b, ON["err"]) * ERR_SCALE,
        n(ks[1], force[..., None], ON["force"]) * FORCE_SCALE,
        n(ks[2], q, ON["q"]) - DEFAULT_Q,
        n(ks[3], qd, ON["qd"]) * QD_SCALE,
        n(ks[4], w_b, ON["w"]) * W_SCALE,
        n(ks[5], g_b, ON["g"]),
        a_last,
        phase[..., None],
    ]
    actor = jnp.concatenate(noisy, -1)
    critic = jnp.concatenate(clean + [v_b, err_b * ERR_SCALE, force[..., None] * FORCE_SCALE], -1)
    return actor, critic


# ------------------------------------------------------------------ rewards (Isaac Lab convention: weight * term * dt)
WEIGHTS = {
    "pad_track": 2.0,
    "force": 3.0,
    "force_excess": -1.0,
    "foot_drift": -2.0,
    "pad_tilt": -0.5,
    "torso_yaw": -1.0,
    "action_rate": -0.01,
    "joint_limits": -2.0,
    "alive": 1.0,
}
TERMS = tuple(WEIGHTS)
TRACK_STD, TRACK_STD_COARSE, TRACK_COARSE = 0.03, 0.15, 0.3  # m, m, share: the coarse kernel still pulls from 10+ cm
TRACK_CONTACT = (
    3.0  # N: tracking pays in full from this pad force up (wiping is tracking ON the table; hovering pays 0)
)
FORCE_TARGET, FORCE_STD, FORCE_LIMIT = 10.0, 3.0, 13.0
DRIFT_STD = 0.03  # m
TILT_STD = 0.1  # rad
YAW_STD = 0.35  # rad: the far stroke needs ~10 deg of waist yaw (whole-body IK); 0.2 priced it out


def force_reward(f):
    """1 at the target; a Gaussian around it, plus linear partial credit (0.3 at the target) while pressing up to it."""
    gauss = jnp.exp(-jnp.square((f - FORCE_TARGET) / FORCE_STD))
    ramp = 0.3 * jnp.clip(f / FORCE_TARGET, 0.0, 1.0)
    return jnp.where(f < FORCE_TARGET, 0.7 * gauss + ramp, gauss)


def reward_terms(err, force, drift, pad_z, torso_yaw, a, a_last, q, limits):
    """err (N,2) pad XY error (m); force (N,) pad normal force (N); drift (N,2) foot distances from their start (m);
    pad_z (N,3) the pad face's normal (up) axis; torso_yaw (N,) torso yaw from the start (rad)."""
    below, above = limits[:, 0] - q, q - limits[:, 1]
    e2 = jnp.sum(jnp.square(err), -1)
    return {
        "pad_track": (
            TRACK_COARSE * jnp.exp(-e2 / TRACK_STD_COARSE**2) + (1 - TRACK_COARSE) * jnp.exp(-e2 / TRACK_STD**2)
        )
        * jnp.clip(force / TRACK_CONTACT, 0.0, 1.0),
        "force": force_reward(force),
        "force_excess": jnp.clip(force - FORCE_LIMIT, 0.0, None) / 5.0,
        "foot_drift": jnp.sum(jnp.square(drift / DRIFT_STD), -1),
        "pad_tilt": jnp.sum(jnp.square(pad_z[..., :2]), -1) / math.sin(TILT_STD) ** 2,
        "torso_yaw": jnp.square(torso_yaw / YAW_STD),
        "action_rate": jnp.sum(jnp.square(a - a_last), -1),
        "joint_limits": jnp.sum(jnp.clip(below, 0.0, None) + jnp.clip(above, 0.0, None), -1),
        "alive": jnp.ones_like(force),
    }


def torques(q, qd, target):
    """Explicit PD (RPO_CFG's DelayedPDActuator at zero delay), clipped at the motor ratings."""
    return jnp.clip(KP * (target - q) - KD * qd, -EFFORT, EFFORT)

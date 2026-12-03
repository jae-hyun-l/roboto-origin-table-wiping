"""The MuJoCo scene of the RPO wipe task: the vendored `rpo.xml` with a forearm pad, a table and point-contact soles.

Changes to the MJCF, all task-only (`RPO_CFG` and the vendored files are untouched):

- Solver options as XSoma's MJWarp scene (5 ms, implicitfast, Newton, pyramidal cone, impratio 1), since MuJoCo Warp has
  no PGS.
- Every mesh collider is removed (`render=True` keeps the meshes as visual-only geoms). The robot touches the world
  through 8 sole spheres (corners of each foot's sole) and the pad only; every other body contact is detected
  kinematically (`task.BODY_CAPSULES` against the table and the floor, in env.py) and ends the episode, so it never
  has to be simulated.
- The pad: a rigid 10 x 10 x 1 cm box on the underside of `right_elbow_yaw_link` (which has no collider in rpo.urdf).
  Its face touches the table through a 3 x 3 grid of compliant contact points (`task.PAD_SOLREF`, the pad stiffness),
  under a touch sensor (its normal force) and a site at the face centre (its position and orientation).
- The table: a static slab whose top is `table_height`, in front of the robot. It collides with the pad only.
"""

from __future__ import annotations

import mujoco
import numpy as np

from . import task


def rpo_mjcf() -> str:
    from robot_description.paths import mjcf_path

    return mjcf_path("roboparty_rpo")


def _sole_spheres():
    """(body, pos, radius) of each foot's 4 sole spheres, from the ankle_roll meshes' bounding boxes."""
    out = []
    for body, s in (("left_ankle_roll_link", 1.0), ("right_ankle_roll_link", -1.0)):
        for x in task.SOLE_X:
            for y in task.SOLE_Y:
                out.append((body, (x, s * y, task.SOLE_Z + task.SOLE_R), task.SOLE_R))
    return out


def build(
    render: bool = False,
    table_height: float = task.TABLE_HEIGHT,
    pad_solref=task.PAD_SOLREF,
    pad_friction: float = task.PAD_FRICTION,
    fixed_base: bool = False,
) -> mujoco.MjModel:
    """`fixed_base` (tests only) welds the base to the world at the nominal stance: qpos is then the 23 joints."""
    spec = mujoco.MjSpec.from_file(rpo_mjcf())
    if fixed_base:
        spec.delete(spec.joint("floating_base_joint"))
        spec.body("base_link").pos = [0.0, 0.0, task.NOMINAL_HEIGHT]
    o = spec.option
    o.timestep = task.SIM_DT
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.solver = mujoco.mjtSolver.mjSOL_NEWTON
    o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    o.impratio = 1.0
    o.iterations, o.ls_iterations = 50, 30
    for b in spec.bodies:
        for g in list(b.geoms):
            if g.name == "ground":
                g.name, g.contype, g.conaffinity, g.condim = "floor", 1, 2, 3
                g.friction = [1.0, 0.005, 0.0001]
            elif render and g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.contype, g.conaffinity, g.group = 0, 0, 2
            else:
                spec.delete(g)
    if not render:
        for m in list(spec.meshes):
            spec.delete(m)
    for s in list(spec.sensors):
        spec.delete(s)
    for body, pos, r in _sole_spheres():
        spec.body(body).add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            pos=pos,
            size=[r, 0, 0],
            contype=2,
            conaffinity=1,
            condim=3,
            priority=1,
            friction=[1.0, 0.005, 0.0001],
            density=0,
            group=3,
        )
    arm = spec.body(task.PAD_BODY)
    px, pz = task.PAD_POS[0], task.PAD_POS[2]
    arm.add_geom(
        name="pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=task.PAD_POS,
        size=task.PAD_HALF,
        contype=0,
        conaffinity=0,
        mass=task.PAD_MASS,
        rgba=[0.15, 0.45, 0.9, 1],
    )
    face = pz - task.PAD_HALF[2]
    # the pad face's contact: an n x n grid of small spheres, each a damped spring (`pad_solref`, MuJoCo's direct
    # stiffness/damping form), so the load spreads over the face at a small tilt instead of sitting on one box corner
    n, r = task.PAD_GRID, task.PAD_GRID_R
    for i in range(n):
        for j in range(n):
            gx = px + (i / (n - 1) - 0.5) * 2 * (task.PAD_HALF[0] - r)
            gy = (j / (n - 1) - 0.5) * 2 * (task.PAD_HALF[1] - r)
            arm.add_geom(
                name=f"pad_c{i}{j}",
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=[gx, gy, face + r],
                size=[r, 0, 0],
                contype=4,
                conaffinity=8,
                condim=3,
                friction=[pad_friction, 0.005, 0.0001],
                solref=list(pad_solref),
                density=0,
                group=3,
            )
    arm.add_site(name="pad_face", pos=[px, 0.0, face])
    arm.add_site(
        name="pad_touch",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[px, 0.0, face],
        size=[task.PAD_HALF[0] + 0.002, task.PAD_HALF[1] + 0.002, 0.006],
        rgba=[0, 0, 0, 0],
    )
    spec.add_sensor(
        name="pad_force", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="pad_touch"
    )
    hx, hy, hz = task.TABLE_HALF
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, hz],
        pos=[task.TABLE_FRONT_X + hx, task.TABLE_Y, table_height - hz],
        contype=8,
        conaffinity=4,
        condim=3,
        friction=[pad_friction, 0.005, 0.0001],
        rgba=[0.55, 0.4, 0.28, 1],
    )
    for name, (kp, kd, arm_, effort) in zip(task.DOF, task.GAINS):
        spec.joint(f"{name}_joint").armature = arm_
        spec.actuator(f"{name}_joint").ctrlrange = [-effort, effort]
    if render:  # table legs (visual only)
        for sx in (-1, 1):
            for sy in (-1, 1):
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.02, 0.02, (table_height - 2 * hz) / 2],
                    pos=[
                        task.TABLE_FRONT_X + hx + sx * (hx - 0.04),
                        task.TABLE_Y + sy * (hy - 0.04),
                        (table_height - 2 * hz) / 2,
                    ],
                    contype=0,
                    conaffinity=0,
                    group=2,
                    rgba=[0.45, 0.32, 0.22, 1],
                )
        spec.worldbody.add_light(pos=[0.5, -1.0, 3.0], dir=[-0.2, 0.3, -1.0], diffuse=[0.7, 0.7, 0.7], castshadow=True)
        spec.worldbody.add_camera(name="side", pos=[0.45, -2.1, 1.35], xyaxes=[1, 0, 0, 0, 0.42, 0.91])
        spec.worldbody.add_camera(name="top", pos=[1.25, -0.45, 1.75], xyaxes=[0.3, 0.95, 0, -0.75, 0.24, 0.62])
    m = spec.compile()
    joints = tuple(m.joint(j).name.removesuffix("_joint") for j in range(0 if fixed_base else 1, m.njnt))
    assert joints == task.DOF, f"joint order {joints} != task.DOF"
    return m


def soft_limits(m: mujoco.MjModel) -> np.ndarray:
    """(J, 2) soft joint limits (Isaac Lab's soft_joint_pos_limit_factor around each range's midpoint)."""
    r = m.jnt_range[1:].astype(np.float32)
    mid, half = r.mean(-1), (r[:, 1] - r[:, 0]) / 2 * task.SOFT_LIMIT
    return np.stack((mid - half, mid + half), -1)

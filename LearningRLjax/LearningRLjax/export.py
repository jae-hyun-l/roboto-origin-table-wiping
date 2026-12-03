"""Export a checkpoint as a run directory in LearningRLlab's format: policy.onnx (+ policy.onnx.data) and config.yaml.

The ONNX graph is the deterministic policy (the actor mean) laid out as LearningRLlab's exports: input `obs` [1, 79],
output `actions` [1, 23], Gemm (transB) + Elu layers, opset 18, weights as external data in policy.onnx.data.
config.yaml describes everything a MuJoCo harness needs to run it: observation layout, action map, PD, scene and path.

    python -m LearningRLjax.export <run_dir> [--checkpoint model_4000.pkl] [--out <dir>]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import yaml

from . import ik, scene, task
from .env import EnvCfg
from .play import load_actor, mlp
from .ppo import PPOCfg

JOINTS = [f"{n}_joint" for n in task.DOF]


def write_onnx(params, out_dir):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits, x = [], [], "obs"
    layers = params["actor"]
    for i, layer in enumerate(layers):
        W = np.asarray(layer["W"], np.float32).T  # (out, in): Gemm with transB=1, as torch's Linear export
        b = np.asarray(layer["b"], np.float32)
        inits += [numpy_helper.from_array(W, f"mlp.{2 * i}.weight"), numpy_helper.from_array(b, f"mlp.{2 * i}.bias")]
        y = "actions" if i == len(layers) - 1 else f"h{i}"
        nodes.append(helper.make_node("Gemm", [x, f"mlp.{2 * i}.weight", f"mlp.{2 * i}.bias"], [y], transB=1))
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Elu", [y], [f"e{i}"], alpha=1.0))
            y = f"e{i}"
        x = y
    graph = helper.make_graph(
        nodes,
        "rpo_wipe_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, task.ACTOR_DIM])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, task.J])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    path = os.path.join(out_dir, "policy.onnx")
    onnx.save_model(model, path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="policy.onnx.data", size_threshold=0)  # fmt: skip
    # the exported graph must reproduce the numpy policy
    from onnx.reference import ReferenceEvaluator

    obs = np.random.default_rng(0).normal(size=(1, task.ACTOR_DIM)).astype(np.float32)
    got = ReferenceEvaluator(onnx.load(path)).run(None, {"obs": obs})[0]
    assert np.allclose(got, mlp(layers, obs), atol=1e-4), "ONNX export does not match the policy"
    return path


def _f(x):
    return [round(float(v), 6) for v in np.ravel(x)]


def config(run_name, checkpoint):
    m = scene.build()
    base, q0, pad0, feet = ik.start_poses(m, [0.0])
    ecfg, pcfg = EnvCfg(), PPOCfg()
    terms, i = [], 0
    for name, dim, scale, noise, desc in (
        ("pad_xy_error", 2, task.ERR_SCALE, task.OBS_NOISE["err"],
         "waypoint - pad face centre, xy, rotated into the base's heading (yaw-only) frame, m"),
        ("pad_force", 1, task.FORCE_SCALE, task.OBS_NOISE["force"], "pad normal force (touch sensor over the face), N"),
        ("joint_pos_rel", task.J, 1.0, task.OBS_NOISE["q"], "q - default_joint_pos.values, rad"),
        ("joint_vel", task.J, task.QD_SCALE, task.OBS_NOISE["qd"], "qd, rad/s"),
        ("base_ang_vel", 3, task.W_SCALE, task.OBS_NOISE["w"], "base angular velocity in the base frame, rad/s"),
        ("projected_gravity", 3, 1.0, task.OBS_NOISE["g"], "R_base^T (0, 0, -1)"),
        ("last_action", task.J, 1.0, 0.0, "the previous raw action (before scale/clip)"),
        ("path_phase", 1, 1.0, 0.0, "clip(t / path.end_s, 0, 1), t = episode time, s"),
    ):  # fmt: skip
        terms.append({"name": name, "dim": dim, "slice": [i, i + dim], "scale": scale, "train_noise": noise,
                      "meaning": desc})  # fmt: skip
        i += dim
    assert i == task.ACTOR_DIM
    return {
        "policy_frequency_hz": 1.0 / task.DT,
        "sim_frequency_hz": 1.0 / task.SIM_DT,
        "sim_dt": task.SIM_DT,
        "decimation": task.DECIMATION,
        "robot": "roboparty_rpo",
        "task": "LearningRL-RPO-Wipe",
        "trainer": "LearningRLjax (JAX PPO on MuJoCo Warp 3.17)",
        "run": {"name": run_name, "checkpoint": checkpoint},
        "onnx": {"input": "obs [1, 79]", "output": "actions [1, 23]", "layers": "256-128-64 ELU, deterministic mean"},
        "observations": {
            "total_dim": task.ACTOR_DIM,
            "order": "obs = concat(term_value * scale for term in terms); train_noise is uniform +-, before scaling",
            "terms": terms,
        },
        "actions": {
            "total_dim": task.J,
            "type": "JointPositionAction",
            "joint_names": JOINTS,
            "scale": task.ACTION_SCALE,
            "clip": [-task.ACTION_CLIP, task.ACTION_CLIP],
            "offset": _f(task.DEFAULT_Q),
            "target": "q_target = offset + scale * clip(action, -10, 10), held for the 4 physics substeps",
        },
        "default_joint_pos": {"joint_order": JOINTS, "values": _f(task.DEFAULT_Q)},
        "init_state": {
            "base_qpos": _f(base[0]),
            "joint_pos": _f(q0[0]),
            "pad_face_pos": _f(pad0[0]),
            "note": "standing, pad level and path.hover above the first waypoint",
        },  # fmt: skip
        "actuators": {
            "model": "explicit PD every physics substep, no delay: tau = clip(kp (q_target - q) - kd qd, +-effort)",
            "joint_order": JOINTS,
            "stiffness": _f(task.KP),
            "damping": _f(task.KD),
            "armature": _f([g[2] for g in task.GAINS]),
            "frictionloss": _f(m.dof_frictionloss[6:]),
            "effort_limit": _f(task.EFFORT),
            "velocity_limit": "not enforced",
        },
        "physics": {
            "mjcf": "robot_description vendor rpo_description/mjcf/rpo.xml, edited by LearningRLjax/scene.py",
            "integrator": "implicitfast",
            "solver": "Newton",
            "cone": "pyramidal",
            "impratio": 1.0,
            "robot_contacts": "4 sole spheres per foot (r 1 cm) and the pad grid only; other bodies do not "
            "collide (touching the table or floor ends the episode)",
        },  # fmt: skip
        "scene": {
            "table": {
                "top_height": task.TABLE_HEIGHT,
                "front_edge_x": task.TABLE_FRONT_X,
                "centre_y": task.TABLE_Y,
                "size_xyz": _f(2 * np.asarray(task.TABLE_HALF)),
                "friction": task.PAD_FRICTION,
            },  # fmt: skip
            "pad": {
                "body": task.PAD_BODY,
                "box_centre_in_body": _f(task.PAD_POS),
                "box_size": _f(2 * np.asarray(task.PAD_HALF)),
                "mass": task.PAD_MASS,
                "contact": f"{task.PAD_GRID}x{task.PAD_GRID} spheres (r {task.PAD_GRID_R} m) flush with the face",
                "solref_per_point": _f(task.PAD_SOLREF),
                "solref_meaning": "(-stiffness N/m, -damping N s/m)",
                "friction": task.PAD_FRICTION,
            },  # fmt: skip
            "frame": "world = the robot's start frame: base at (0, 0), facing +x, z up",
        },
        "path": {
            "corners_xy": [_f(c) for c in task.CORNERS],
            "speed": task.SPEED,
            "hold_start_s": task.HOLD_START,
            "hover": task.HOVER,
            "end_s": round(task.PATH_END_S, 4),
            "episode_s": task.EPISODE_S,
            "waypoint": "hold corner 0 for hold_start_s, then move along the corners at speed; hold the last",
        },  # fmt: skip
        "terminations": {
            "timeout_s": task.EPISODE_S,
            "base_height_below": task.MIN_HEIGHT,
            "tilt_above_deg": 37.0,
            "foot_drift_above": task.MAX_FOOT_DRIFT,
            "pad_force_above": task.MAX_FORCE,
            "illegal_contact_tol": task.CONTACT_TOL,
        },  # fmt: skip
        "rewards": {"weights": dict(task.WEIGHTS), "times_dt": True},
        "ppo": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(pcfg).items()},
        "env": {"num_envs": ecfg.num_envs, "start_mix": ecfg.start_mix, "mid_path_starts": ecfg.n_starts},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default=None, help="model_<it>.pkl in run_dir, or a path to an exported .npz")
    ap.add_argument("--out", default=None, help="default: <run_dir>/<run name>/, LearningRLlab's layout")
    args = ap.parse_args()
    from .train import latest

    if args.checkpoint and args.checkpoint.endswith(".npz"):
        ck = args.checkpoint
    else:
        ck = os.path.join(args.run_dir, args.checkpoint) if args.checkpoint else latest(args.run_dir)
    run = os.path.basename(os.path.normpath(args.run_dir))
    out = args.out or os.path.join(args.run_dir, run)
    os.makedirs(out, exist_ok=True)
    print(write_onnx(load_actor(ck), out))
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(config(run, os.path.basename(ck)), f, sort_keys=False, default_flow_style=None, width=120)
    print(os.path.join(out, "config.yaml"))


if __name__ == "__main__":
    main()

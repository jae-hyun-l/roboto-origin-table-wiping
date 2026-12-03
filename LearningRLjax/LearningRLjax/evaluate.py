"""Batch evaluation on MuJoCo Warp: `--episodes` spec episodes (start at the first waypoint) per setting, deterministic
actions, the training's observation noise. Optional sweeps over table height, pad stiffness and pad friction.

    python -m LearningRLjax.evaluate <run_dir> [--checkpoint model_4000.pkl] [--grid]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import ppo, task
from .env import Env, EnvCfg
from .train import latest, load

STROKE = (task.HOLD_START + 1.0, task.PATH_END_S)
GRID = {"table_height": (0.75, 0.80, 0.85), "pad_k": (1000.0, 4000.0), "pad_friction": (0.3, 0.5, 0.8, 1.0)}


def run(params, episodes, **env_kw):
    env = Env(EnvCfg(num_envs=episodes, **env_kw))
    s = env.init(jax.random.PRNGKey(7), train=False)

    def body(s, _):
        a = ppo.act_mean(params, s.obs)
        s1, info = env.step(s, a, train=False)
        return s1, (info.m["err"], info.m["force"], info.terminated, info.m["drift"])

    _, (err, F, term, drift) = jax.jit(lambda s: jax.lax.scan(body, s, None, length=task.MAX_EPISODE))(s)
    err, F, term, drift = (np.asarray(x) for x in (err, F, term, drift))
    alive = np.cumsum(term, 0) == 0  # (T, N): before the first termination (envs reset after it)
    t = np.arange(1, task.MAX_EPISODE + 1) * task.DT
    w = ((t >= STROKE[0]) & (t <= STROKE[1]))[:, None] & alive
    done = alive[-1]
    rms = np.sqrt((np.square(err) * w).sum(0) / np.maximum(w.sum(0), 1))
    band = (((F > 7) & (F < 13)) * w).sum(0) / np.maximum(w.sum(0), 1)
    return {
        "episodes": int(episodes),
        "completed": float(done.mean()),
        "err_rms_cm_mean": float(rms.mean() * 100),
        "err_rms_cm_worst": float(rms.max() * 100),
        "force_mean": float((F * w).sum() / max(w.sum(), 1)),
        "force_in_7_13_mean": float(band.mean()),
        "force_in_7_13_worst": float(band.min()),
        "force_max": float((F * alive).max()),
        "foot_drift_max_cm": float((drift * alive).max() * 100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--grid", action="store_true", help="also sweep table height x pad stiffness x pad friction (24)")
    args = ap.parse_args()
    ck = os.path.join(args.run_dir, args.checkpoint) if args.checkpoint else latest(args.run_dir)
    params = jax.tree.map(jnp.asarray, load(ck)["params"])
    out = {"checkpoint": os.path.basename(ck), "nominal": run(params, args.episodes)}
    print("nominal", json.dumps(out["nominal"]), flush=True)
    if args.grid:
        out["grid"] = []
        for h, k, mu in itertools.product(*GRID.values()):
            r = run(
                params, args.episodes, table_height=h, pad_solref=(-k, -60.0 * np.sqrt(k / 2000.0)), pad_friction=mu
            )
            r.update(table_height=h, pad_k=k, pad_friction=mu)
            out["grid"].append(r)
            print(f"h {h} k {k} mu {mu}", json.dumps(r), flush=True)
    name = os.path.splitext(os.path.basename(ck))[0]
    os.makedirs(os.path.join(args.run_dir, "play"), exist_ok=True)
    with open(os.path.join(args.run_dir, "play", f"{name}_eval.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

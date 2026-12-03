# LearningRLjax

PPO in JAX on MuJoCo Warp, for tasks that are too slow to iterate on in Isaac Lab. It runs on the host GPU in its own
venv, not in the Isaac Lab container, and imports nothing from Isaac Lab or LearningRLlab.

One task so far: **LearningRL-RPO-Wipe**. The RPO stands facing a 0.80 m table and wipes a 40 x 30 cm region with a
10 x 10 x 1 cm pad on its right forearm, at about 10 N, with both feet planted.

On an RTX 4090 at 4096 envs, the simulation plus PPO runs at about 570k env steps/s. One 98k-step PPO iteration takes
0.17 s, and 4000 iterations take 12 minutes.

## The trained policy

`policies/rpo_wipe.npz` holds the policy's weights. Replay one spec episode, with a video, using:

```bash
MUJOCO_GL=egl JAX_PLATFORMS=cpu PYTHONPATH=LearningRLjax:robot_description \
  ~/.cache/learningrl/jax-venv/bin/python -m LearningRLjax.play /tmp/wipe --checkpoint LearningRLjax/policies/rpo_wipe.npz --video
```

The policy is the actor mean: four dense layers `W0, b0 ... W3, b3` with ELU between them, taking the 79-dim
observation of `task.observations` to 23 actions. Joint targets are `task.DEFAULT_Q + 0.25 * clip(a, -10, 10)`. Results
are in `CHANGELOG.md`.

`python -m LearningRLjax.export <run_dir> --checkpoint LearningRLjax/policies/rpo_wipe.npz --out <dir>` writes it as
`policy.onnx` + `policy.onnx.data` + `config.yaml`.

To run it in your own MuJoCo harness, follow `play.Player`, which implements the observation, the PD control and the
50 Hz / 5 ms timing in about 100 lines of numpy.

## Setup (once)

```bash
uv venv --python 3.11 ~/.cache/learningrl/jax-venv
uv pip install --python ~/.cache/learningrl/jax-venv/bin/python -r LearningRLjax/requirements.txt
```

`requirements.txt` is XSoma's pinned JAX 0.7.2 / MuJoCo Warp 3.17 / CUDA 12 stack, plus `imageio-ffmpeg` for videos.
`robot_description` needs `gitman install` first, because the RPO's `mjcf/rpo.xml` comes from its vendor checkout.

## Train, play

From the repo root:

```bash
export PYTHONPATH=LearningRLjax:robot_description XLA_PYTHON_CLIENT_PREALLOCATE=false
~/.cache/learningrl/jax-venv/bin/python -m LearningRLjax.train --run_name wipe --iterations 4000
MUJOCO_GL=egl JAX_PLATFORMS=cpu ~/.cache/learningrl/jax-venv/bin/python -m LearningRLjax.play <run_dir> --video
```

Runs go to `../logs/rsl_rl/learningrl_rpo_wipe/<date>_<name>/` (override with `--log_root`). Each run directory holds:

- `model_<it>.pkl`: numpy parameters
- `metrics.jsonl`: one line per iteration
- `config.json`

`--set ppo.entropy_coef=0.01 env.start_mix=0.3 w.force=4` overrides fields of `PPOCfg`, `EnvCfg` or the reward weights.
`--resume <run_dir>` continues a run, and `--init_from <ckpt>` starts a new run from a checkpoint's parameters.

`play` runs one episode from the spec's start in **CPU MuJoCo**, not the Warp training simulator. Actions are
deterministic and observations are noise-free. It writes `<run>/play/model_<it>_metrics.json` and, with `--video`,
`model_<it>.mp4`. The video has two views: a front-right view of the robot, and a close-up of the table showing the path,
the current waypoint (red), the pad's pressing trail (green) and a force gauge marked at 7/10/13 N.

## Files

| File | Contents |
|---|---|
| `task.py` | Constants, the path, observations, rewards, terminations, PD |
| `scene.py` | The MJCF edits: pad and contact grid, touch sensor, table, sole spheres, solver options |
| `ik.py` | Whole-body start poses (CPU, damped least squares) |
| `env.py` | N envs on MuJoCo Warp (`mujoco.mjx`, impl="warp"): physics, resets, measurements, observations |
| `ppo.py` | rsl_rl's PPO: clipped surrogate and value loss, GAE, adaptive KL learning rate, time-out bootstrap |
| `train.py` | Training loop: the rollout is a `lax.scan` over env steps, compiled once |
| `play.py` | CPU MuJoCo playback, metrics, video; `--export` writes a checkpoint's actor as an `.npz` |
| `export.py` | A checkpoint as LearningRLlab's export layout: `policy.onnx` + `policy.onnx.data` + `config.yaml` (obs layout, action map, PD, scene, path) |
| `evaluate.py` | Batches of spec episodes on Warp, with observation noise; `--grid` sweeps table height x pad stiffness x friction |
| `CHANGELOG.md` | The task as built (vs the spec) and every training run |

# ROBOTO_ORIGIN table wiping

ASE 381P Group 5 developed two controllers for a humanoid robot that wipes a 40 × 30 cm rectangle with a pad attached to its right forearm. The target normal force is 10 N. This handoff runs both controllers in native CPU MuJoCo and includes the exact weights for the final PPO actor.

## Successful rollouts

Both examples complete all three sweeps in native CPU MuJoCo using a 0.80 m table. Click either GIF for the complete accelerated MP4.

| Stage 2 model-based whole-body control | Stage 3 trained PPO policy |
| --- | --- |
| [![Model-based controller completing all three table-wiping sweeps](media/stage2-wbc.gif)](https://raw.githubusercontent.com/jae-hyun-l/roboto-origin-table-wiping/main/media/stage2-wbc.mp4) | [![Trained PPO policy completing all three table-wiping sweeps](media/stage3-ppo.gif)](https://raw.githubusercontent.com/jae-hyun-l/roboto-origin-table-wiping/main/media/stage3-ppo.mp4) |
| [Full rollout, 2× speed](https://raw.githubusercontent.com/jae-hyun-l/roboto-origin-table-wiping/main/media/stage2-wbc.mp4) | [Full rollout, 3× speed](https://raw.githubusercontent.com/jae-hyun-l/roboto-origin-table-wiping/main/media/stage3-ppo.mp4) |

## Setup

The CPU lock targets **Windows and Python 3.12**. Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands in PowerShell. Use a short clone path such as `C:\src` to keep paths to Python dependencies and robot meshes within Windows' limits.

```powershell
git clone https://github.com/jae-hyun-l/roboto-origin-table-wiping.git
cd roboto-origin-table-wiping
uv venv --python 3.12 .venv
uv pip sync --link-mode copy --python .\.venv\Scripts\python.exe requirements.lock.txt
$python = '.\.venv\Scripts\python.exe'
& $python scripts/fetch_robot.py
```

`fetch_robot.py` downloads the exact Roboparty asset revision in `configs/robot_asset.json` and verifies the MJCF/URDF hashes after normalizing line endings. The vendor meshes and their license remain in that downloaded checkout. Video rendering requires a working MuJoCo OpenGL context. The evaluation and curve plots can run without opening a render window.

## Quick reproduction

```powershell
& $python scripts/run_stage2.py --out out/stage2_nominal
& $python stage3/cpu_replay.py --out out/stage3_nominal
& $python -m pytest wiping_tools/test_contract.py -q
```

- **Stage 2 WBC.** `configs/stage2_wbc_nominal.json` contains the nominal table, pad and controller settings. The online controller runs whole-body differential IK, force feedback and joint PD with contact-load and gravity compensation. Look for `out/stage2_nominal/summary.json` and `trace.csv`. Add `--video` for a rendered rollout.
- **Stage 3 PPO.** `stage3/inputs/` contains the ONNX actor, external weights and matching YAML. Its observations include the simulated normal contact force. The actor drives all 23 joint targets through low-level PD. Look for `out/stage3_nominal/metrics.json`, `trace.csv` and `states.npz`. The nominal result completes all three strokes with about **5.5 mm XY RMSE**, **95.4%** of scored time in 9–11 N and **99.1%** coverage. CPU replay uses the frozen actor.

## Reproduce the reported evaluations

```powershell
# Historical Stage 2 matrix, 8 scene combinations × 3 pose seeds
& $python -m wiping_tools.trajectory_trials --out out/stage2_matrix --workers 3

# Stage 3 PPO, 134 CPU rollouts including repeated runs and controlled diagnostics
& $python stage3/evaluate.py --workers 8
& $python stage3/figures.py
& $python stage3/media.py

# Stage 2 WBC under the same pulse and force-observation fault inputs
& $python fault_comparison/evaluate.py
& $python fault_comparison/evaluate.py --lift-sweep
& $python fault_comparison/evaluate.py --lift-repeat
& $python fault_comparison/summarize.py
& $python fault_comparison/render.py
```

On a machine with fewer CPU cores, pass `--workers 1`. Stage 3 traces and generated media go in `stage3/evidence/`. The model-based comparison writes `fault_comparison/results/` and `fault_comparison/media/`. The archived `results/` files give reference numbers for a new run. The stage presentation displays the subset at 0.80 m with friction 0.30, 0.50 and 0.80. The code also reproduces the broader diagnostics collected for the project.

### How to read the results

- **Coverage** is the fraction of the marked rectangle swept by the pad during contact, based on its simulated footprint. **Force-band time** is the fraction of the planned scoring window measured at 9–11 N. Task pass also requires safe completion and reaching all three stroke ends.
- **Contact recovery** means a single episode continues after the pad loses contact. At 20 N for 0.25 s, the PPO run lost contact and completed the wipe. At 35 N for 0.25 s, all three WBC trials re-established contact and completed the wipe. The PPO trial stopped on foot drift.
- **Force-signal failure** means the force input is held at zero while MuJoCo continues to measure the real simulated force. The evaluation guard stopped all three runs for both controllers. Each controller passed three fresh runs after feedback was restored and the simulator was reset. Those retries are reset results. The Stage 2 WBC kept its separate load compensation enabled in the primary zero-input test.
- Each controller retains its own pad model, starting pose and stroke timing. Both comparison protocols use a 0.80 m tabletop, the same force perturbation profile and the same 35 N observation-fault stop threshold.

## Source and attribution

Implementation lives in [Mark Helwig's LearningRL repository, `student/ryan-rpo-wipe`](https://github.com/mark-helwig/LearningRL/tree/student/ryan-rpo-wipe). The `LearningRLjax/` and associated `robot_description/` code here are copied from [commit `aa58462`](https://github.com/mark-helwig/LearningRL/tree/aa58462b6aa096d4060c0cf802a506a2c4d23086) under the included [MIT license](LICENSE). The archived NumPy actor weights in that branch match the external ONNX tensor bytes in this handoff after converting matrix layout. [Artifact hashes](configs/artifacts.sha256) identify both forms of the actor.

This repository brings that implementation together with the team's Stage 2 WBC and subsequent CPU evaluation. Group 5 members are Jae-Hyun Lee, Shrihari Arunachalam, Bohao Li and Ryan Grassman. The archived [upstream training instructions](LearningRLjax/README.md) document the separate JAX/CUDA Warp environment. For that workflow, use `scripts/fetch_robot.py` above in place of upstream's `gitman install`, then set the documented `PYTHONPATH` with `LearningRLjax` and `robot_description` from this repository. Use the CPU lock for replay and the original training requirements for GPU training.

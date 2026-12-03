# LearningRL-RPO-Wipe CHANGELOG

## The task as built, vs the spec

The spec's items are all implemented as written, except for the deviations below. Each one was forced by something a
run showed.

| Spec | Built | Why |
|---|---|---|
| Table ~0.80 m, robot squarely facing, region centred on the right shoulder | Top 0.80 m, front edge 12 cm ahead of the base origin. Strokes at x = 0.17 / 0.27 / 0.37 m, y from -0.33 to -0.03 m (shoulder y = -0.18) | The RPO's pelvis top is at 0.82 m, level with the table. With the edge at 8 cm, the pelvis reached it within 0.5 s of pressing (w0-w2). The first stroke puts the pad's back edge on the table edge |
| Rigid 10 x 10 x 1 cm pad; collider added task-only | Box (50 g) under `right_elbow_yaw_link`. Its face contacts the table through 3 x 3 compliant points, 2000 N/m and 60 N s/m each (~18 N/mm in total) | `RPO_CFG` and the vendor files are untouched. **The stiffness is our guess:** replace it with your WBC model's pad values (`task.PAD_SOLREF`) |
| Episodes start standing, pad just above the first waypoint | Evaluation (`play.py`) always starts there: pad 2 cm above (0.17, -0.33). Training also starts half of its episodes mid-path, from whole-body IK poses with the pad resting on the table | Training from the first waypoint only never found contact (w0). The far stroke's starts must already crouch, shift and yaw to reach the table |
| Actions: joint position targets, 23 joints, as the walk | Same scale (0.25) and clip. The offset is the stance with the right arm in the pre-wipe pose (`task.WIPE_ARM`) | The walk's nominal arm is inside the table, so every early episode ended at step 1 |
| Rewards: pad XY tracking +2 | +2 x clip(F / 3 N, 0, 1) x (0.3 exp(-e^2 / 0.15^2) + 0.7 exp(-e^2 / 0.03^2)) | Ungated, the policy hovered over the path forever (w0, w1). A single 4 cm kernel gave no gradient once the pad fell 10 cm behind (w3) |
| Force near 10 N with partial credit while building up: +3 | 0.3 min(F / 10, 1) + 0.7 exp(-((F - 10) / 3)^2) below 10 N, exp(-((F - 10) / 3)^2) above | |
| Force above 13 N: -1 | (F - 13)+ / 5 | |
| Foot drift: -2 | sum over feet of (drift / 3 cm)^2 | |
| Pad tilt: -0.5 | \|xy of the pad normal\|^2 / sin^2(0.1 rad) | |
| Torso yaw deviation: -1 | (yaw / 0.35 rad)^2 | The far stroke needs ~10 deg of waist yaw: without it the pelvis-table clearance caps the pad at x = 0.35, 1 cm above the table (IK). A 0.2 rad kernel priced the yaw out, and stroke 3 stalled at x = 0.30 (w4, w5) |
| Action rate, joint limits, alive | -0.01, -2 (soft limits at 0.9), +1 | |
| Terminations | As specified. "Illegal body contact" is kinematic: 10 capsules (base, torso, thighs, knees, upper arms, forearms) more than 3 mm into the table slab or the floor | The pad and the soles are the only simulated robot contacts |
| PPO 256/128/64 ELU, 50 Hz, lr 3e-4, no symmetry | Same. rsl_rl's PPO in JAX: adaptive KL lr from 3e-4, floored at 1e-4; init std 0.3; entropy 0.005; 24 steps x 4096 envs; 5 epochs x 4 minibatches | The adaptive lr fell to 2e-5 and stalled w3 |
| Actor obs | As specified: pad XY error (base heading frame), force, joint pos/vel, base angular velocity, projected gravity, last action, path phase. Uniform noise: +-5 mm, +-0.5 N, +-0.01 rad, +-1.5 rad/s, +-0.2 rad/s, +-0.05 | Noise levels are our choice |
| Critic | Actor obs (noise-free) + base linear velocity + noise-free error and force | |

The path: 3 s pressing at the first waypoint, then 1.1 m at 3 cm/s (strokes of 30 cm, 10 cm shifts). The pad reaches the
last waypoint at 39.7 s and holds it until the 45 s timeout.

The simulator is MuJoCo Warp 3.17 through `mujoco.mjx`: 5 ms physics, explicit PD at RPO_CFG's gains with no actuator
delay. Domain randomization: none; the pass bar is the nominal setup only.

## Runs

All runs: 4096 envs, ~570k env steps/s on the RTX 4090. "CPU play" is one spec episode replayed in CPU MuJoCo.

| Run | Change | Result |
|---|---|---|
| w0 | First build | Hovers over the path (0.8 cm XY), 0 N: contact meant termination |
| w1 | Mid-path starts put the pad on the table | Lifts off the table again |
| w2 | XY tracking pays only in contact; std 0.5 -> 0.3 | Still no contact. Cause: the pelvis was 3 cm from the table edge |
| w3 | Table edge 8 -> 12 cm, strokes 10 cm further out; 3 x 3 pad contact grid | Contact 91 %, F 9.3 N, 76 % in 7-13 N; stops following the path (14 cm) |
| w4 | Coarse + fine tracking kernel; lr floor 1e-4 | CPU play: completes 45 s, F 9.5 +- 2.1 N, 96 % in band. Strokes 1-2 track at ~1-2 cm; stroke 3 stalls at x = 0.29 (30 cm error) |
| w5 | Whole-body IK start poses (crouch, base shift, waist yaw); from w4 | Strokes 1-2 at <= 2 cm; stroke 3 stalls at x = 0.31 |
| w6 | Torso yaw kernel 0.2 -> 0.35 rad; from w5 | Stroke 3 tracked: RMS 4.7 / 1.7 / 3.5 cm per stroke, F 9.3 +- 2.2 N, 95 % in band, 82 % coverage. Stroke 1's inner end lags (11 cm) |
| **w7** | Tracking 0.5/0.5 -> 0.3 coarse / 0.7 fine; from w6, 4000 it | **Shipped** as `policies/rpo_wipe.npz` (model_4000). Results below |
| w7s | The final code, from scratch, 8000 it (seed 2) | CPU play: 45 s, RMS 1.1 / 1.0 / 1.2 cm, F 9.1 +- 2.6 N, 93 % in band, 97 % coverage. The recipe reproduces without the fine-tuning chain |

## Result (w7 model_4000 = `policies/rpo_wipe.npz`)

**CPU MuJoCo**, one spec episode (`play.py`), deterministic, no observation noise:

- Completes the 45 s with no termination.
- Pad XY error over the strokes: **0.56 cm RMS**, 1.1 cm max. Per stroke 0.42 / 0.26 / 0.86 cm.
- Force **9.8 +- 0.5 N**, 100 % of the stroke time in 7-13 N, peak 11.9 N.
- Region coverage 99.9 % (1 cm cells swept while pressing).
- Feet drift at most 1.5 cm, pad tilt at most 3.1 deg, waist yaw at most 7.4 deg, base height 0.73 m at the lowest.

**MuJoCo Warp**, 64 spec episodes with the training's observation noise (`evaluate.py`): 64/64 complete, RMS 0.51 cm
(worst 0.55), 99.7 % in band, peak 16.5 N.

**Grid** (`evaluate.py --grid`, 64 episodes each; informational, since the bar was the nominal setup and training used
no randomization). Pad stiffness k is per contact point (x 9 for the pad), and damping scales with sqrt(k):

| Table | k = 1000 N/m, mu 0.3 / 0.5 / 0.8 / 1.0 | k = 4000 N/m, mu 0.3 / 0.5 / 0.8 / 1.0 |
|---|---|---|
| 0.80 m | 64 / 64 / 64 / 63 of 64 complete; RMS 0.4-1.3 cm; 99 % in band | 64 of 64 each; RMS 0.4-1.4 cm; 94-98 % in band |
| 0.75 m, 0.85 m | 0 complete | 0 complete |

So at the nominal height the policy passes 8/8 stiffness x friction settings, and higher friction costs tracking
(sliding the pad is harder). At +-5 cm of table height it fails 16/16. It was trained at 0.80 m only, and nothing it
observes tells it the table's height (the spec's observation has no pad height), so it presses at the trained height.
Matching the WBC's 24/24 needs table height (and pad stiffness) randomized in training, plus the pad's height above
the table, or the table height, in the observation.

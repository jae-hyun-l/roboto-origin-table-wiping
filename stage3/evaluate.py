"""Run frozen-actor CPU diagnostics. See README.md for the experiment protocol."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import mujoco as mj
import yaml
from cpu_replay import Case, make_model, run, setup_policy

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "inputs"
ROBOT = ROOT.parent / "robot_description/vendor/rpo_description/mjcf/rpo.xml"
SEEDS = (11, 23, 37, 59, 83, 101, 131, 167, 197, 233, 269, 307)


def matrix():
    cases = [Case()]
    cases += [Case(f"noisy_{seed}", "repeat", seed=seed) for seed in SEEDS]
    cases += [
        Case(
            f"surface_k{k}_mu{mu:g}_{seed}",
            "surface",
            friction=mu,
            stiffness=k,
            seed=seed,
        )
        for k, mu, seed in product(
            (1000, 2000, 4000), (0.30, 0.50, 0.80, 1.00), SEEDS[:5]
        )
    ]
    cases += [
        Case(f"height_{h:.2f}_{seed}", "height", height=h, seed=seed)
        for h, seed in product(
            (0.75, 0.77, 0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.85), SEEDS[:5]
        )
    ]
    cases += [
        Case("height_low_video", "video", height=0.75),
        Case("height_high_video", "video", height=0.85),
        Case("surface_video", "video", stiffness=4000, friction=1.0),
        Case("force_constant", "ablation", force_mode="constant"),
    ]
    cases += [
        Case(
            f"pulse_{force}n_{duration:g}s", "recovery", pulse_n=force, pulse_s=duration
        )
        for force, duration in product((20, 35, 50), (0.25, 0.5))
    ]
    return cases


def worker(job):
    robot, target, case = job
    path = target / "runs" / case.name
    return run(MODEL, robot, path, case)


def reset_experiment(robot, output):
    cfg = yaml.safe_load((MODEL / "config.yaml").read_text(encoding="utf-8"))
    scene = make_model(robot, cfg)
    shared = (*scene, mj.MjData(scene[0]))
    policy = setup_policy(MODEL)
    rows = []
    for i, seed in enumerate(SEEDS[:3], 1):
        fault = Case(f"reset_{i}_sensor_zero", "ablation", seed=seed, force_mode="zero")
        restart = Case(f"reset_{i}_restart", "reset", seed=seed)
        for case in (fault, restart):
            rows.append(
                run(MODEL, robot, output / "runs" / case.name, case, policy, shared)
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, default=ROBOT)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cases = matrix()
    files = [(args.robot.resolve(), args.output.resolve(), c) for c in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        metrics = []
        for i, row in enumerate(pool.map(worker, files), 1):
            metrics.append(row)
            if i % 10 == 0 or i == len(cases):
                print(f"CPU rollouts {i}/{len(cases)}", flush=True)
    metrics += reset_experiment(args.robot, args.output)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Saved {len(metrics)} episodes and their traces", flush=True)


if __name__ == "__main__":
    main()

"""Run the 2×2×2 trial matrix with three paired pose perturbations per cell."""

import argparse
import csv
import itertools
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .trajectory import Trial, WholeBodyController, build_model


def run_cell(job):
    root, trial, resume = job
    cell = (
        root
        / f"h{round(100 * trial.height)}_k{int(trial.stiffness)}_mu{round(10 * trial.friction):02d}"
    )
    scene = cell / "scenario.xml"
    ctl = None
    rows = []
    for seed in (1, 2, 3):
        folder = cell / f"seed_{seed}"
        summary = folder / "summary.json"
        if resume and summary.is_file() and (folder / "trace.csv").is_file():
            cached = json.loads(summary.read_text(encoding="utf-8"))
            expected = {**asdict(trial), "seed": seed}
            if all(cached.get(key) == value for key, value in expected.items()):
                rows.append({"case": f"{cell.name}/seed_{seed}", **cached})
                continue
        if ctl is None:
            ctl = WholeBodyController(build_model(scene, trial), trial)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(scene, folder / "scenario.xml")
        ctl.reset(seed)
        metrics = ctl.run(folder)
        rows.append({"case": f"{cell.name}/seed_{seed}", **metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep matching trials already recorded in --out",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    combinations = itertools.product((0.70, 0.80), (500.0, 1000.0), (0.20, 0.40))
    jobs = [(args.out, Trial(h, k, mu), args.resume) for h, k, mu in combinations]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for cell in executor.map(run_cell, jobs):
            rows.extend(cell)
            print(
                cell[0]["case"].split("/")[0],
                sum(row["pass"] for row in cell),
                "/ 3 passed",
                flush=True,
            )
    (args.out / "trials.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.out / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

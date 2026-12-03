"""Run the archived Stage 2 whole-body controller with a JSON trial config."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wiping_tools.trajectory import Trial, WholeBodyController, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage2_wbc_nominal.json")
    parser.add_argument("--out", type=Path, default=ROOT / "out/stage2_nominal")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    trial = Trial(**json.loads(args.config.read_text(encoding="utf-8")))
    model = build_model(args.out / "scenario.xml", trial)
    summary = WholeBodyController(model, trial).run(args.out, video=args.video)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

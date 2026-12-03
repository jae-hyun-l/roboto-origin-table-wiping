"""Summarize the WBC and PPO trials and plot physical and observation faults."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
PPO = HERE.parent / "stage3/evidence/runs"


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def trace(run):
    return np.genfromtxt(run / "trace.csv", names=True, delimiter=",", encoding="utf-8")


def summary():
    wbc = read(OUT / "metrics.json")
    grid = read(OUT / "lift_metrics.json")
    repeat_path = OUT / "lift_repeat.json"
    ppo = {"pulse20": "pulse_20n_0.25s", "pulse35": "pulse_35n_0.25s"}
    report = {
        "wbc_pulse": [r for r in wbc if r["case"] == "pulse"],
        "wbc_fault": [r for r in wbc if r["case"] == "force_zero"],
        "wbc_reset": [r for r in wbc if r["case"] == "reset"],
        "wbc_nominal": [r for r in wbc if r["case"] == "nominal"],
        "wbc_both_zero": next(r for r in wbc if r["case"] == "both_zero"),
        "wbc_detachment": next(r for r in grid if r["case"] == "lift35"),
        "wbc_detachment_repeats": [r for r in grid if r["case"] == "lift35"]
        + (read(repeat_path) if repeat_path.is_file() else []),
        "wbc_pulse_sweep": grid,
        **{
            f"ppo_{name}": read(PPO / folder / "metrics.json")
            for name, folder in ppo.items()
        },
        "ppo_fault": [
            read(PPO / f"reset_{i}_sensor_zero/metrics.json") for i in (1, 2, 3)
        ],
        "ppo_reset": [read(PPO / f"reset_{i}_restart/metrics.json") for i in (1, 2, 3)],
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def plot(report):
    teal, orange, ink = "#087F80", "#B95630", "#102C43"
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 11,
            "axes.labelcolor": ink,
            "text.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.1, 4.15), layout="constrained")
    for ax, magnitude in zip(axes[:2], (20, 35), strict=True):
        wbc = trace(OUT / f"lift{magnitude}_1")
        ppo = trace(PPO / f"pulse_{magnitude}n_0.25s")
        ax.axhspan(9, 11, color="#DCEFEB")
        ax.axvspan(-0.25, 0, color="#F6E8DB", alpha=0.7)
        t0 = report["wbc_detachment"]["pulse_end_s"]
        ax.plot(
            wbc["time_s"] - t0, wbc["true_force_n"], color=teal, label="Model-based WBC"
        )
        ax.plot(ppo["time_s"] - 8.25, ppo["force_n"], color=orange, label="PPO")
        if magnitude == 35:
            ax.scatter(
                ppo["time_s"][-1] - 8.25,
                ppo["force_n"][-1],
                color=orange,
                marker="x",
                s=46,
            )
            ax.annotate(
                "PPO stop",
                (ppo["time_s"][-1] - 8.25, ppo["force_n"][-1]),
                xytext=(5, 7),
                textcoords="offset points",
                fontsize=9,
            )
        ax.set(
            xlim=(-0.75, 1.5),
            ylim=(-1, 33),
            xlabel="Seconds from load release",
            ylabel="Measured force (N)",
            title=f"{magnitude} N upward load for 0.25 s",
        )
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    a = axes[2]
    wbc = trace(OUT / "force_zero_1")
    ppo = trace(PPO / "reset_1_sensor_zero")
    a.axhline(35, color="#748794", ls="--", label="35 N safety guard")
    a.plot(wbc["time_s"], wbc["true_force_n"], color=teal, label="Model-based WBC")
    a.plot(ppo["time_s"], ppo["force_n"], color=orange, label="PPO")
    a.axhline(0, color="#5B6B77", lw=1, ls=":", label="Force input = 0 N")
    a.set(
        xlim=(0, 19),
        ylim=(-2, 54),
        xlabel="Seconds from episode start",
        ylabel="Force (N)",
        title="Force input fixed at zero",
    )
    a.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(OUT / "force_comparison.png", dpi=185, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(summary())

"""Create publication figures and an exhibit data file from CPU rollout logs."""

import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent / "evidence"
FIG = ROOT / "figures"
INK, TEAL, ORANGE, MUTED = "#10283a", "#087f80", "#cb592e", "#647989"
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#b0bfca",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 190,
    }
)


def trace(name):
    return np.atleast_1d(
        np.genfromtxt(ROOT / "runs" / name / "trace.csv", delimiter=",", names=True)
    )


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def path_panel(ax, row):
    d = trace(row["name"])
    with np.load(ROOT / "runs" / row["name"] / "states.npz") as s:
        x, y, cover = s["grid_x"], s["grid_y"], s["covered"]
        ax.pcolormesh(
            y,
            x,
            cover,
            shading="nearest",
            cmap=LinearSegmentedColormap.from_list("coverage", ["#e8eef2", "#b6dedc"]),
        )
    rr = np.array(
        [
            [0.17, -0.33],
            [0.17, -0.03],
            [0.27, -0.03],
            [0.27, -0.33],
            [0.37, -0.33],
            [0.37, -0.03],
        ]
    )
    ax.plot(rr[:, 1], rr[:, 0], "--", color=MUTED, lw=1.4, label="Command")
    ax.plot(d["pad_y"], d["pad_x"], color=TEAL, lw=2.2, label="Pad center")
    ax.scatter(rr[[0, 1, 3, 5], 1], rr[[0, 1, 3, 5], 0], s=22, zorder=5, color=INK)
    for label, (xx, yy) in zip(("Start", "1", "2", "3"), rr[[0, 1, 3, 5]], strict=True):
        ax.annotate(
            label, (yy, xx), xytext=(4, 6), textcoords="offset points", fontsize=10
        )
    ax.set(
        xlabel="Lateral y (m), robot right → left",
        ylabel="Depth x (m), away from robot",
        xlim=(-0.397, 0.043),
        ylim=(0.108, 0.435),
        aspect="equal",
    )


def diagnostics(ax, rows):
    ax.axhspan(9, 11, color="#d4ecea", label="9–11 N target band")
    for row, label, color in rows:
        d = trace(row["name"])
        ax.plot(d["time_s"], d["force_n"], color=color, label=label, lw=1.45)
        if row["early_termination"]:
            ax.scatter(d["time_s"][-1], d["force_n"][-1], color=color, marker="x", s=44)
    ax.set(xlabel="Episode time (s)", ylabel="Pad normal force (N)")
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False, loc="upper right", fontsize=10)


def summarize(items):
    def mean(key):
        vals = [r[key] for r in items if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    causes = Counter(r["early_termination"] or "completed" for r in items)
    return {
        "n": len(items),
        "passed": sum(r["pass"] for r in items),
        "completed": causes["completed"],
        "strokes": mean("strokes"),
        "force": mean("in_band_full_window"),
        "coverage": mean("coverage"),
        "xy_mm": mean("xy_rmse_cm") * 10 if mean("xy_rmse_cm") is not None else None,
        "stop_s": mean("completed_s"),
        "causes": dict(causes),
    }


def matrix_figure(surface):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.65), layout="constrained")
    for ax, title, key in zip(
        axes,
        ("Task passes / 5", "Mean 9–11 N time (%)", "Mean coverage (%)"),
        ("passed", "force", "coverage"),
        strict=True,
    ):
        vals = np.array(
            [[r[key] for r in surface if r["k"] == k] for k in (1000, 2000, 4000)]
        )
        ax.imshow(
            vals / (5 if key == "passed" else 1),
            vmin=0,
            vmax=1,
            cmap=LinearSegmentedColormap.from_list(
                "teal", ["#f8e5dc", "#f6f9fb", "#158788"]
            ),
        )
        ax.set(
            title=title,
            xticks=range(4),
            xticklabels=[".30", ".50", ".80", "1.00"],
            yticks=range(3),
            yticklabels=["1,000", "2,000", "4,000"],
            xlabel="Friction μ",
        )
        ax.set_ylabel("Stiffness per point (N/m)" if ax is axes[0] else "")
        for i, j in np.ndindex(vals.shape):
            v = vals[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}/5" if key == "passed" else f"{100 * v:.0f}",
                va="center",
                ha="center",
                fontweight="bold",
                color="white" if v / (5 if key == "passed" else 1) > 0.9 else INK,
            )
    save(fig, "surface_grid")


def main():
    FIG.mkdir(exist_ok=True)
    data = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    rows = {r["name"]: r for r in data}
    nominal, low, high = [
        rows[n] for n in ("nominal", "height_low_video", "height_high_video")
    ]
    reset, fault = rows["reset_1_restart"], rows["reset_1_sensor_zero"]
    pulses = [r for r in data if r["group"] == "recovery"]
    recovering = [
        r
        for r in pulses
        if r["pass"]
        and r["pulse_recovery_s"] is not None
        and r["force_during_pulse_min_n"] < 1
    ]
    recovery = (
        min(recovering, key=lambda r: (r["pulse_n"], r["pulse_s"]))
        if recovering
        else min(pulses, key=lambda r: (not r["pass"], r["force_during_pulse_min_n"]))
    )

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11.5, 4.1), layout="constrained", width_ratios=(1, 1.4)
    )
    path_panel(a, nominal)
    a.legend(loc="lower right", fontsize=9, frameon=False)
    diagnostics(b, [(nominal, "Nominal", TEAL)])
    for t in (13.0, 26.333, 39.667):
        b.axvline(t, color=MUTED, lw=0.8, ls=":")
    save(fig, "nominal_path_force")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    diagnostics(
        a,
        [
            (nominal, "0.80 m", TEAL),
            (low, "0.75 m", "#2a5d9d"),
            (high, "0.85 m", ORANGE),
        ],
    )
    a.set_xlim(0, 13)
    for row, color in [(nominal, TEAL), (low, "#2a5d9d"), (high, ORANGE)]:
        d = trace(row["name"])
        b.plot(
            d["time_s"],
            d["gap_m"] * 100,
            color=color,
            lw=1.8,
            label=f"{row['height']:.2f} m",
        )
        if row["early_termination"]:
            b.scatter(
                d["time_s"][-1], d["gap_m"][-1] * 100, color=color, marker="x", s=44
            )
    b.axhline(-0.3, lw=0.9, color=MUTED, ls="--", label="Clearance trip threshold")
    b.set(xlim=(0, 13), xlabel="Episode time (s)", ylabel="Minimum body clearance (cm)")
    b.legend(frameon=False, fontsize=10)
    save(fig, "height_diagnosis")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    same_seed = [
        (rows["height_0.80_11"], "0.80 m, seed 11", TEAL),
        (rows["height_0.79_11"], "0.79 m, seed 11", ORANGE),
    ]
    diagnostics(a, same_seed)
    for row, label, color in same_seed:
        d = trace(row["name"])
        b.plot(d["time_s"], 100 * d["gap_m"], color=color, lw=1.8, label=label)
        if row["early_termination"]:
            b.scatter(
                d["time_s"][-1], 100 * d["gap_m"][-1], color=color, marker="x", s=44
            )
    b.axhline(-0.3, lw=0.9, color=MUTED, ls="--", label="Clearance trip threshold")
    a.set_xlim(24, 33)
    b.set(
        xlim=(24, 33), xlabel="Episode time (s)", ylabel="Minimum body clearance (cm)"
    )
    b.legend(frameon=False, fontsize=10)
    save(fig, "height_near_paired")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    diagnostics(
        a, [(recovery, "Mechanical interruption", ORANGE), (nominal, "Nominal", TEAL)]
    )
    a.axvspan(8, 8 + recovery["pulse_s"], alpha=0.16, color=ORANGE)
    a.set_xlim(7.25, 11.75)
    diagnostics(
        b,
        [
            (reset, "Fresh attempt, signal restored", TEAL),
            (fault, "Force input fixed at zero", ORANGE),
        ],
    )
    b.set_xlim(0, 15)
    save(fig, "recovery_reset")

    fig, a = plt.subplots(figsize=(7.25, 4.25), layout="constrained")
    diagnostics(
        a,
        [
            (nominal, "Measured force", TEAL),
            (fault, "Zero input", ORANGE),
            (rows["force_constant"], "Constant 10 N input", "#2a5d9d"),
        ],
    )
    save(fig, "force_input_ablation")

    surface = [
        {
            "k": k,
            "mu": mu,
            **summarize(
                [
                    r
                    for r in data
                    if r["group"] == "surface"
                    and r["stiffness"] == k
                    and r["friction"] == mu
                ]
            ),
        }
        for k in (1000, 2000, 4000)
        for mu in (0.30, 0.50, 0.80, 1.00)
    ]
    heights = [
        {
            "height": h,
            **summarize(
                [r for r in data if r["group"] == "height" and r["height"] == h]
            ),
        }
        for h in (0.75, 0.77, 0.78, 0.79, 0.80, 0.81, 0.82, 0.83, 0.85)
    ]
    matrix_figure(surface)
    fig, a = plt.subplots(figsize=(7.8, 4.15), layout="constrained")
    a.plot(
        [100 * r["height"] for r in heights],
        [r["passed"] for r in heights],
        "o-",
        lw=2,
        color=TEAL,
        label="Task passes",
    )
    a.plot(
        [100 * r["height"] for r in heights],
        [r["completed"] for r in heights],
        "s--",
        lw=1.4,
        color=MUTED,
        label="Reached 45 s",
    )
    a.set(
        xlabel="Table height (cm)",
        ylabel="Trials out of 5",
        yticks=range(6),
        ylim=(-0.25, 5.35),
    )
    a.grid(axis="y", alpha=0.25)
    a.legend(frameon=False)
    save(fig, "height_passes")
    repeats = [r for r in data if r["group"] == "repeat"]
    summary = {
        "n": len(data),
        "nominal": nominal,
        "repeats": summarize(repeats),
        "repeat_rows": repeats,
        "surface": surface,
        "heights": heights,
        "pulses": pulses,
        "recovery": recovery,
        "resets": [r for r in data if r["group"] == "reset"],
        "faults": [r for r in data if r["group"] == "ablation"],
        "low": low,
        "high": high,
        "surface_video": rows["surface_video"],
    }
    (ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

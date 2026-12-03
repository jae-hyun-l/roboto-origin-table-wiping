"""Render saved CPU trajectories with RPO's vendor meshes and metric overlays."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from evaluate import ROBOT
from figures import ROOT, trace
from PIL import Image, ImageDraw, ImageFont

VID = ROOT / "videos"
STILLS = ROOT / "stills"
SIZE = (1280, 720)
REGION = np.array(
    [
        [0.17, -0.33],
        [0.17, -0.03],
        [0.27, -0.03],
        [0.27, -0.33],
        [0.37, -0.33],
        [0.37, -0.03],
    ]
)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
WHITE, SOFT, BG, TEAL, WARN = "#f7fbff", "#b0c5cf", "#10283a", "#58d7ce", "#ffae78"


def font(size, bold=False):
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def display_model(robot, height):
    """Build a render-only visual model. Recorded qpos drives the unmodified meshes."""
    robot = robot.resolve()
    prev = Path.cwd()
    try:
        os.chdir(robot.parent)
        spec = mj.MjSpec.from_file(robot.name)
        for body in spec.bodies:
            for geom in list(body.geoms):
                if geom.name != "ground" and geom.type != mj.mjtGeom.mjGEOM_MESH:
                    spec.delete(geom)
                else:
                    geom.group = 0
                    geom.contype = geom.conaffinity = 0
        world = spec.worldbody
        world.add_geom(
            name="table_visual",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.47, -0.18, height - 0.025],
            size=[0.35, 0.45, 0.025],
            rgba=[0.5, 0.32, 0.2, 1],
            contype=0,
            conaffinity=0,
        )
        for x in (0.15, 0.79):
            for y in (-0.59, 0.23):
                world.add_geom(
                    type=mj.mjtGeom.mjGEOM_BOX,
                    pos=[x, y, (height - 0.05) / 2],
                    size=[0.024, 0.024, (height - 0.05) / 2],
                    rgba=[0.27, 0.19, 0.15, 1],
                    contype=0,
                    conaffinity=0,
                )
        spec.body("right_elbow_yaw_link").add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.08, 0, -0.037],
            size=[0.05, 0.05, 0.005],
            rgba=[0.08, 0.82, 0.74, 1],
            contype=0,
            conaffinity=0,
        )
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
        spec.visual.quality.shadowsize = 1024
        return spec.compile()
    finally:
        os.chdir(prev)


def point(x, y):
    return (969 + (y + 0.38) / 0.40 * 252, 608 - (x - 0.12) / 0.30 * 168)


def draw_frame(
    model, data, renderer, camera, poses, tr, result, idx, label, speed, note=None
):
    data.qpos[:] = poses[idx]
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    frame = Image.new("RGB", SIZE, BG)
    frame.paste(Image.fromarray(renderer.render()), (0, 0))
    pen = ImageDraw.Draw(frame)
    pen.rectangle((920, 0, 923, 720), fill=TEAL)
    pen.text((950, 35), label, fill=WHITE, font=font(24, True))
    pen.text((950, 76), f"CPU MuJoCo   {speed:g}x video", fill=SOFT, font=font(18))
    step = tr[max(0, idx - 1)]
    t, force = idx * 0.02, float(step["force_n"]) if idx else 0.0
    pen.text((950, 120), f"{t:05.2f} s", fill=WHITE, font=font(37, True))
    pen.text((950, 194), "Pad normal force", fill=SOFT, font=font(19))
    pen.text(
        (950, 223),
        f"{force:5.2f} N",
        fill=TEAL if 9 <= force <= 11 else WARN,
        font=font(41, True),
    )
    pen.text((950, 298), f"Table {result['height']:.2f} m", fill=WHITE, font=font(21))
    pen.text(
        (950, 328), f"k {result['stiffness']:g} N/m per point", fill=SOFT, font=font(18)
    )
    pen.text((950, 356), f"Friction {result['friction']:.2f}", fill=SOFT, font=font(18))
    if result["pulse_n"] and 8 <= t < 8 + result["pulse_s"]:
        note = "Contact interruption"
    if result["early_termination"] and idx == len(poses) - 1:
        note = {
            "illegal_contact": "Body clearance stop",
            "foot_drift": "Foot drift stop",
            "base_tilt": "Base tilt stop",
            "excess_force": "Force limit stop",
        }.get(result["early_termination"], result["early_termination"])
    if note:
        pen.text((950, 399), note, fill=WARN, font=font(19, True))
    pen.line([point(x, y) for x, y in REGION], fill=SOFT, width=2)
    n = max(1, idx - 1)
    xy = [
        point(x, y) for x, y in zip(tr["pad_x"][:n:4], tr["pad_y"][:n:4], strict=True)
    ]
    if len(xy) > 1:
        pen.line(xy, fill=TEAL, width=3)
    for column, col in [("ref", WHITE), ("pad", TEAL)]:
        x, y = point(step[f"{column}_x"], step[f"{column}_y"])
        pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=col)
    pen.text((950, 638), "Top view from robot stance", fill=SOFT, font=font(17))
    return frame


def render(
    name, output, title, robot, speed=1, start=0, end=None, still_at=(), note=None
):
    result = json.loads(
        (ROOT / "runs" / name / "metrics.json").read_text(encoding="utf-8")
    )
    tr = trace(name)
    with np.load(ROOT / "runs" / name / "states.npz") as stored:
        poses = stored["qpos"]
    m = display_model(robot, result["height"])
    d = mj.MjData(m)
    if m.nq != poses.shape[1]:
        raise ValueError(
            "Visual model and trajectory must use the same RPO joint order."
        )
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.22, -0.1, 0.63]
    camera.distance, camera.azimuth, camera.elevation = 2.10, 118, -19
    lo, hi = (
        round(start / 0.02),
        min(len(poses) - 1, round(end / 0.02) if end else len(poses) - 1),
    )
    fps = 20
    keep = range(max(1, int(np.ceil((hi - lo) * 0.02 * fps / speed))))
    enc = None
    if output:
        comm = [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        enc = subprocess.Popen(comm, stdin=subprocess.PIPE)
    try:
        with mj.Renderer(m, height=720, width=920) as renderer:

            def frame(index):
                return draw_frame(
                    m, d, renderer, camera, poses, tr, result, index, title, speed, note
                )

            for timestamp, target in still_at:
                frame(min(len(poses) - 1, round(timestamp / 0.02))).save(
                    STILLS / f"{target}.png"
                )
            if enc is not None:
                for i in keep:
                    enc.stdin.write(
                        frame(min(hi, lo + round(i * speed / (fps * 0.02)))).tobytes()
                    )
                final = frame(hi).tobytes()
                for _ in range(fps):
                    enc.stdin.write(final)
    finally:
        if enc is not None:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError(f"FFmpeg failed for {name}")
    print(f"Rendered {name}", flush=True)


def concatenate(names, output):
    manifest = VID / "concat.txt"
    manifest.write_text(
        "".join(f"file '{name}.mp4'\n" for name in names), encoding="ascii"
    )
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            manifest.name,
            "-c",
            "copy",
            output.name,
        ],
        cwd=VID,
        check=True,
    )
    manifest.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", type=Path, default=ROBOT)
    parser.add_argument("--posters-only", action="store_true")
    opts = parser.parse_args()
    VID.mkdir(exist_ok=True)
    STILLS.mkdir(exist_ok=True)
    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    recovery = summary["recovery"]["name"]
    sets = [
        (
            "nominal",
            "nominal_3x",
            "Nominal run",
            3,
            0,
            None,
            [
                (0, "nominal_start"),
                (13, "nominal_stroke1"),
                (26.34, "nominal_stroke2"),
                (39.66, "nominal_stroke3"),
                (9, "cover_frame"),
            ],
            None,
        ),
        (
            "surface_video",
            "surface_stress_3x",
            "Stiff, high friction",
            3,
            0,
            None,
            [(25, "surface_stress")],
            None,
        ),
        (
            "height_0.79_11",
            "near_height_failure_2x",
            "Table 1 cm lower",
            2,
            0,
            None,
            [(29.96, "height_near_stop")],
            "Same pose at reset",
        ),
        (
            "height_low_video",
            "low_table",
            "Low table",
            1,
            0,
            None,
            [(45, "height_low")],
            None,
        ),
        (
            "height_high_video",
            "high_table",
            "High table",
            1,
            0,
            None,
            [(45, "height_high")],
            None,
        ),
        (
            recovery,
            "contact_recovery",
            "Contact recovery",
            0.75,
            6.8,
            13.3,
            [
                (8.18, "recovery_contact_lost"),
                (8.55, "recovery_contact_restored"),
                (39.66, "recovery_finished"),
            ],
            None,
        ),
        (
            "reset_1_sensor_zero",
            "force_input_fault",
            "Force feedback lost",
            1,
            0,
            None,
            [(45, "reset_fault")],
            "Actor receives 0 N",
        ),
        (
            "reset_1_restart",
            "reset_restart_4x",
            "Reset and restart",
            4,
            0,
            None,
            [(0, "reset_start"), (39.66, "reset_finish")],
            "Force signal restored",
        ),
    ]
    for name, stem, label, speed, start, end, stills, note in sets:
        render(
            name,
            None if opts.posters_only else VID / f"{stem}.mp4",
            label,
            opts.robot,
            speed,
            start,
            end,
            stills,
            note,
        )
    if not opts.posters_only:
        concatenate(
            ["contact_recovery", "force_input_fault", "reset_restart_4x"],
            VID / "recovery_and_reset.mp4",
        )


if __name__ == "__main__":
    main()

"""Render the WBC comparison from the saved MuJoCo positions and force trace."""

import csv
import json
import subprocess

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from evaluate import OUTPUT, ROOT, Trial, build_model
from PIL import Image, ImageDraw, ImageFont

MEDIA = ROOT / "media"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def font(size, bold=False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)


def encode(
    renderer, model, camera, name, title, target, start, finish, speed, poster_num=None
):
    data = mj.MjData(model)
    run = OUTPUT / name
    with (run / "trace.csv").open(newline="", encoding="utf-8") as f:
        trace = list(csv.DictReader(f))
    with np.load(run / "states.npz") as bundle:
        q = bundle["qpos"].copy()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    stop = {"excess_force": "35 N guard tripped", "balance": "Balance stop"}.get(
        metrics["stop"], ""
    )

    def frame(index, poster=False):
        r = trace[max(0, index - 1)]
        data.qpos[:] = q[index]
        mj.mj_forward(model, data)
        renderer.update_scene(data, camera=camera)
        im = Image.new("RGB", (1280, 720), "#102C43")
        im.paste(Image.fromarray(renderer.render()), (0, 0))
        pen = ImageDraw.Draw(im)
        pen.rectangle((911, 0, 914, 720), fill="#76DBD2")
        pen.text((946, 36), title, fill="white", font=font(25, True))
        pen.text(
            (946, 78), f"Stage 2 WBC   {speed:g}x video", fill="#B6D3DD", font=font(18)
        )
        pen.text(
            (946, 130), f"{index * 0.02:05.2f} s", fill="white", font=font(37, True)
        )
        pen.text((946, 201), "Measured pad force", fill="#B6D3DD", font=font(19))
        measured = float(r["true_force_n"]) if index else 0.0
        pen.text(
            (946, 235),
            f"{measured:5.2f} N",
            fill="#76DBD2" if 9 <= measured <= 11 else "#FFAE78",
            font=font(40, True),
        )
        pen.text((946, 315), "Normal-force input", fill="#B6D3DD", font=font(19))
        pen.text(
            (946, 347),
            f"{float(r['force_observation_n']):5.2f} N",
            fill="white",
            font=font(28, True),
        )
        if float(r["pulse_n"]):
            status = f"{float(r['pulse_n']):g} N upward load"
        elif index == len(q) - 1 and stop:
            status = stop
        else:
            status = r["phase"].capitalize()
        pen.text(
            (946, 427),
            status,
            fill="#FFAE78"
            if float(r["pulse_n"]) or (index == len(q) - 1 and stop)
            else "white",
            font=font(22, True),
        )
        pen.text((946, 633), "Table 0.80 m", fill="#B6D3DD", font=font(19))
        if poster:
            pen.rounded_rectangle(
                (33, 608, 131, 686),
                radius=17,
                fill="#102C43",
                outline="#C7ECE5",
                width=2,
            )
            pen.polygon([(72, 628), (72, 667), (105, 647)], fill="white")
        return im

    first, last = (
        round(start / 0.02),
        min(len(q) - 1, round(finish / 0.02) if finish else len(q) - 1),
    )
    if poster_num is not None:
        frame(min(len(q) - 1, round(poster_num / 0.02)), poster=True).save(
            MEDIA / f"{target}_poster.png"
        )
    fps = 20
    command = [
        FFMPEG,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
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
        str(MEDIA / f"{target}.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        for i in range(int(np.ceil((last - first) * 0.02 * fps / speed))):
            enc.stdin.write(
                frame(min(last, first + round(i * speed / (fps * 0.02)))).tobytes()
            )
        end_frame = frame(last).tobytes()
        for _ in range(fps):
            enc.stdin.write(end_frame)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(f"Could not render {target}")
    print(f"Rendered {target}", flush=True)


def join_clips(output, clips):
    manifest = MEDIA / f"{output}.ffconcat"
    manifest.write_text(
        "".join(f"file '{stem}.mp4'\n" for stem in clips), encoding="ascii"
    )
    subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            manifest.name,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            f"{output}.mp4",
        ],
        cwd=MEDIA,
        check=True,
    )
    manifest.unlink()


def main():
    MEDIA.mkdir(exist_ok=True)
    contact = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    m = build_model(OUTPUT / "stage2_scene_render.xml", Trial())
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.21, -0.11, 0.62]
    camera.distance, camera.azimuth, camera.elevation = 2.13, 128, -22
    with mj.Renderer(m, height=720, width=911) as renderer:
        matched = contact["wbc_pulse"][0]
        t = matched["pulse_end_s"]
        encode(
            renderer,
            m,
            camera,
            "pulse_1",
            "Matched 20 N load",
            "wbc_contact_20n",
            t - 1.05,
            t + 1.4,
            0.75,
            poster_num=t - 0.09,
        )
        example = contact["wbc_detachment"]
        clips = ["wbc_contact_20n"]
        if example:
            t = example["pulse_end_s"]
            name = example["case"] + "_1"
            with (OUTPUT / name / "trace.csv").open(newline="", encoding="utf-8") as f:
                lift_frame = next(
                    float(r["time_s"])
                    for r in csv.DictReader(f)
                    if float(r["pulse_n"])
                    and float(r["true_force_n"]) < 0.001
                    and float(r["pad_gap_m"]) > 0
                )
            encode(
                renderer,
                m,
                camera,
                name,
                "Pad lifts off",
                "wbc_contact_detach",
                t - 1.05,
                t + 1.6,
                0.75,
                poster_num=lift_frame,
            )
            clips.append("wbc_contact_detach")
        join_clips("wbc_contact", clips)
        encode(
            renderer,
            m,
            camera,
            "force_zero_1",
            "Force input set to zero",
            "wbc_force_zero",
            0,
            None,
            4,
            poster_num=contact["wbc_fault"][0]["elapsed_s"],
        )
        encode(
            renderer,
            m,
            camera,
            "reset_1",
            "Restore input and reset",
            "wbc_reset",
            0,
            None,
            4,
        )
    join_clips("wbc_force_zero_and_reset", ["wbc_force_zero", "wbc_reset"])


if __name__ == "__main__":
    main()

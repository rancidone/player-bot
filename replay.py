"""Burn the input overlay into a replay only after recording."""

import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from action_schema import FPS, require_same_schema
from sessions import read_session, session_schema, targets


def replay(directory, output, checkpoint=None):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Replay export needs ffmpeg on PATH.")
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise ValueError(f"Replay already exists at {output}")
    info, rows = read_session(directory)
    # Next to a model's guess, show what it was trained to match: the response to
    # each picture. On its own, a replay shows the input as it was recorded.
    answers = targets(info, rows) if checkpoint else None
    if checkpoint:
        from policy.model import PolicyState, load_model

        model = load_model(checkpoint)
        require_same_schema(model.schema, session_schema(info), checkpoint)
        state = PolicyState(model)
        if model.state_spec:
            from sessions import session_state

            # Feed a state model the recorded state, matched to its inputs by name.
            rows = model.state_spec.align([dict(row) for row in rows], session_state(info))
    with Image.open(directory / rows[0]["frame"]) as first:
        w, h = first.size
    w += w % 2
    h += h % 2
    bar = 64 if checkpoint else 40
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Rendering {len(rows)} frames to {output}")
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{w}x{h + bar}",
            "-framerate",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )
    font = ImageFont.load_default(size=15)

    def overlay(draw, aim, keys, label, color, y, radius):
        x, cy = aim[0] * (w - 1), aim[1] * (h - 1)
        draw.ellipse(
            (x - radius, cy - radius, x + radius, cy + radius), outline=color, width=2
        )
        draw.text(
            (8, y), f"{label}   {' + '.join(keys) or 'idle'}", font=font, fill=color
        )

    last_progress = time.monotonic()
    try:
        for i, row in enumerate(rows):
            with Image.open(directory / row["frame"]) as frame:
                canvas = Image.new("RGB", (w, h + bar), "#151525")
                canvas.paste(frame, (0, 0))
                draw = ImageDraw.Draw(canvas)

                if row.get("bad"):
                    label = "Flagged Bad"
                    color = "#ff6b6b"
                elif "teacher" in row:
                    label = "Coached" if row["teacher"] else "Model"
                    color = "#78fcd7" if row["teacher"] else "#ffad63"
                else:
                    label = "Recorded"
                    color = "#78fcd7"
                shown_keys, shown_aim = row["keys"], row["aim"]
                if answers is not None and answers[i] is not None:
                    shown_keys, shown_aim = answers[i]
                overlay(
                    draw,
                    shown_aim,
                    shown_keys,
                    f"{row['time']:.1f}s  {label}",
                    color,
                    h + 8,
                    8,
                )
                if checkpoint:
                    keys, aim = state.step(frame, hud=row.get("state") if model.state_spec else row.get("hud"))
                    overlay(draw, aim, keys, "Model", "#ffad63", h + 32, 13)
            end = rows[i + 1]["time"] if i + 1 < len(rows) else row["time"] + 1 / info.get("fps", FPS)
            repeats = round((end - rows[0]["time"]) * 30) - round(
                (row["time"] - rows[0]["time"]) * 30
            )
            data = canvas.tobytes()
            for _ in range(repeats):
                process.stdin.write(data)
            now = time.monotonic()
            if now - last_progress >= 5 and i + 1 < len(rows):
                print(f"  Replay: {i + 1}/{len(rows)} frames")
                last_progress = now
    finally:
        try:
            process.stdin.close()
        finally:
            status = process.wait()
    if status:
        raise RuntimeError(f"ffmpeg exited with code {status}")
    print(f"Replay: {output}")

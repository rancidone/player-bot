"""Synthetic recordings for two distinct action schemas."""

import math
import random

from PIL import Image, ImageDraw

from action_schema import ActionSchema, FPS
from sessions import Session


PANEL_SCHEMA = ActionSchema("panel", ("confirm", "cancel"))


def targets(path, seed, count):
    """Generate examples of a cursor selecting highlighted targets."""
    rng = random.Random(seed)
    with Session(path, "practice", seed=seed) as run:
        for i in range(count):
            if i % 6 == 0:
                x = rng.choice([0.24, 0.76]) + rng.uniform(-0.05, 0.05)
                y = rng.choice([0.28, 0.72]) + rng.uniform(-0.05, 0.05)
                hot = rng.random() < 0.5
            image = Image.new("RGB", (384, 240), (19, 22, 37))
            draw = ImageDraw.Draw(image)
            cx = x * image.width + 4 * math.sin(i / 2)
            cy = y * image.height
            shade = (255, 79, 139) if hot else (79, 175, 255)
            draw.ellipse((cx - 15, cy - 15, cx + 15, cy + 15), fill=shade)
            draw.ellipse((182, 109, 202, 130), fill=(128, 208, 95))
            keys = [
                "move_left" if x < 0.5 else "move_right",
                "move_up" if y < 0.5 else "move_down",
            ]
            if hot:
                keys.append("select")
            run.append(image, i / FPS, keys, (cx / image.width, y))


def panel(path, seed, count):
    """Generate pointer responses for a confirmation panel with no movement controls."""
    rng = random.Random(seed)
    with Session(path, "practice", schema=PANEL_SCHEMA, seed=seed) as run:
        for i in range(count):
            if i % 6 == 0:
                confirm = rng.random() < 0.5
                x = rng.choice((0.28, 0.72)) + rng.uniform(-0.06, 0.06)
                y = rng.choice((0.31, 0.69)) + rng.uniform(-0.06, 0.06)
            image = Image.new("RGB", (384, 240), (19, 22, 37))
            draw = ImageDraw.Draw(image)
            cx, cy = round(x * image.width), round(y * image.height)
            color = (128, 208, 95) if confirm else (255, 79, 139)
            draw.rounded_rectangle((cx - 35, cy - 19, cx + 35, cy + 19), radius=6, fill=color)
            run.append(image, i / FPS, ["confirm" if confirm else "cancel"], (x, y))


RECORDERS = {"targets": targets, "panel": panel}

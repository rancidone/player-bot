"""Import local Slime viewport recordings into Player Bot's action schema."""

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

from PIL import Image

from action_schema import FPS, MOVE_KEYS, ActionSchema
from sessions import Session

from .metadata import capture_decision, decision_metadata, layout_metadata, observation_metadata


SCHEMA = ActionSchema("slime", (*MOVE_KEYS, "primary", "dash", "special"), MOVE_KEYS)
# Slime integrations that share the game's controls and its upgrade-choice model.
# The cheater-bot variant keeps its own ID so its checkpoints never load as regular ones.
VARIANTS = (SCHEMA.id, "slime-cheater")
CAPTURE_ACTIONS = {**dict(zip(MOVE_KEYS, MOVE_KEYS)), "fire": "primary", "dash": "dash", "ultimate": "special"}
_BUTTON_ID = re.compile(r"button_[0-9a-f]{12}")


def capture_bindings(controls):
    source = ActionSchema(SCHEMA.id, controls, MOVE_KEYS)
    return {
        key: key if key in MOVE_KEYS or _BUTTON_ID.fullmatch(key)
        else "button_" + hashlib.blake2s(key.encode(), digest_size=6).hexdigest()
        for key in source.actions
    }


def import_recording(capture, output, *, capture_controls=False):
    """Write a self-contained run with viewport images and public action labels."""
    capture, output = Path(capture).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    manifest = json.loads((capture / "session.json").read_text())
    source = manifest.get("source")
    if source not in ("human", "policy") or manifest.get("fps") != FPS:
        raise ValueError(f"Expected a {FPS} FPS human or policy capture.")
    schema, actions = SCHEMA, CAPTURE_ACTIONS
    if capture_controls:
        actions = capture_bindings(manifest.get("controls"))
        schema = ActionSchema(SCHEMA.id, tuple(actions.values()), MOVE_KEYS)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "run"
        previous = -1.0
        with (capture / "samples.jsonl").open() as samples, Session(staged, source, schema=schema) as run:
            layouts = manifest.get("layouts", {})
            for index, line in enumerate(samples, 1):
                try:
                    row = json.loads(line)
                    frame = Path(row["frame"])
                    if frame.name != str(frame) or frame.suffix.lower() not in (".jpg", ".jpeg"):
                        raise ValueError("Expected a JPEG filename in the capture directory.")
                    path = capture / frame
                    if not path.resolve().is_relative_to(capture):
                        raise ValueError("Frame points outside the capture directory.")
                    timestamp = float(row["time"])
                    if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= previous:
                        raise ValueError("Frame times must be finite and increasing.")
                    x, y = map(float, row["aim"])
                    if not (0 <= x <= 1 and 0 <= y <= 1):
                        raise ValueError("Aim coordinates must be between 0 and 1.")
                    keys = row["keys"]
                    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
                        raise ValueError("Expected an action list.")
                    flags = {k: row[k] for k in ("teacher", "edited", "bad", "skip") if type(row.get(k)) is bool}
                    if row.get("observation") is not None:
                        observed = observation_metadata(row["observation"])
                        if layout_id := observed.get("layout_id"):
                            definition = row.get("layout", layouts.get(layout_id))
                            if definition is not None:
                                run.register_layout(layout_id, layout_metadata(definition))
                            if layout_id not in run.info.get("layouts", {}):
                                raise ValueError(f"Missing layout {layout_id!r}.")
                        flags["observation"] = observed
                    if row.get("decision") is not None:
                        flags["decision"] = decision_metadata(row["decision"])
                    elif row.get("decision_features") is not None:
                        flags["decision"] = capture_decision(row["decision_features"])
                    if "decision" in flags:
                        flags["skip"] = True
                        flags.pop("bad", None)
                    elif "offers" in (row.get("menu") or {}) or any(key not in actions for key in keys):
                        flags["skip"] = True
                        flags.pop("bad", None)
                    with Image.open(path, formats=["JPEG"]) as picture:
                        run.append(picture, timestamp, [actions[key] for key in keys if key in actions], (x, y), **flags)
                    previous = timestamp
                except (KeyError, OSError, OverflowError, TypeError, ValueError) as error:
                    raise ValueError(f"Capture row {index}: {error}") from error
            count = run.count
        if not count:
            raise ValueError("The capture has no frames.")
        staged.rename(output)
    return count

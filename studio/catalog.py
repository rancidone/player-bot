"""Workspace paths, run/model discovery, validation, and frame annotation."""

from collections import Counter
import json
from pathlib import Path

from PIL import Image
import torch

from curation import training_bookmarks
from action_schema import DEFAULT_SCHEMA, FPS, HUD_KEYS
from integrations import action_labels, live_integrations
from policy.config import train_defaults
from policy.model import checkpoint_schema
from project_settings import MODELS_DIR, ROOT, RUNS_DIR
from sessions import (
    check_actions,
    practice_bookmarks,
    read_bookmarks,
    read_holdout,
    read_session,
    recording_fingerprint,
    session_schema,
    write_rows,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def safe_name(value):
    if not value or "/" in value or "\\" in value or value in (".", ".."):
        raise ValueError(f"Invalid name: {value!r}")
    return value


def run_summary(path):
    info, rows = read_session(path)
    total = len(rows)
    idle = sum(1 for r in rows if not r["keys"])
    coached = sum(1 for r in rows if r.get("teacher") is True)
    bad = sum(1 for r in rows if r.get("bad"))
    skipped = sum(1 for r in rows if r.get("skip"))
    edited = sum(1 for r in rows if r.get("edited"))
    bookmarks = training_bookmarks(path, info, rows)
    # Saved bookmarks come first; the rest are automatic event clips. The sidebar's
    # "N bookmarked" counts only the ones a person made, like the Reviewer's list,
    # while tags still cover both since the Find-tag filter and training use both.
    auto_clips = len(bookmarks) - len(read_bookmarks(path))
    mid = rows[total // 2]["frame"]
    duration = rows[-1]["time"] if total else 0.0
    sample_hud = next((r.get("hud") for r in rows if r.get("hud")), None)
    hud_len = len(sample_hud) if sample_hud else 0
    raw_fmt = int(info.get("format", 1))
    if raw_fmt >= 3 or any("world" in r for r in rows):
        # Current format supports optional event annotations.
        data_version = 3
        data_label = "v3 · frames and inputs"
    elif raw_fmt >= 2 or hud_len == len(HUD_KEYS):
        data_version = 2
        data_label = "v2 · frames and inputs"
    elif hud_len > 0:
        data_version = 1
        data_label = f"d1 · HUD({hud_len})"
    else:
        data_version = 1
        data_label = "d1 · pixels only"
    size = info.get("save_size")
    if not size:
        try:
            with Image.open(path / rows[0]["frame"]) as img:
                size = img.size
        except Exception:
            pass
    return {
        "name": path.name,
        "path": f"runs/{path.name}",
        "source": info.get("source", "human"),
        "build": info.get("build"),
        "checkpoint": info.get("checkpoint"),
        "data_version": data_version,
        "data_label": data_label,
        "resolution": f"{size[0]}×{size[1]}" if size else None,
        "aspect_ratio": size[0] / size[1] if size else None,
        "action_schema": session_schema(info).to_dict(),
        "frames": total,
        "duration": round(duration, 1),
        "idle_pct": round(100 * idle / max(1, total)),
        "coached": coached,
        "bad": bad,
        "skipped": skipped,
        "edited": edited,
        "tags": sorted({b["tag"] for b in bookmarks}),
        "practice_tags": sorted({b["tag"] for b in practice_bookmarks(bookmarks)}),
        "tag_counts": dict(Counter(b["tag"] for b in bookmarks)),
        "bookmarks": len(bookmarks) - auto_clips,
        "auto_clips": auto_clips,
        "holdout": read_holdout(path),
        "thumb": f"/api/runs/{path.name}/frame/{mid}",
        "mtime": path.stat().st_mtime,
    }


def list_runs():
    if not RUNS_DIR.is_dir():
        return []
    out = []
    for child in RUNS_DIR.iterdir():
        if not child.is_dir() or not (child / "session.json").is_file():
            continue
        try:
            out.append(run_summary(child))
        except Exception:
            continue
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def list_models():
    if not MODELS_DIR.is_dir():
        return []
    out = []
    for child in MODELS_DIR.rglob("*.pt"):
        rel = child.relative_to(MODELS_DIR)
        if any(part.startswith(".") for part in rel.parts):
            continue
        meta = {
            "format": 0,
            "action_schema": None,
            "revision": 1,
            "parent": None,
            "sessions": [],
            "size": None,
            "vision_resolution": None,
            "width": None,
            "gru_dim": 0,
            "pixel_only": False,
            "memory": None,
            "aim_head": None,
            "training_history": [],
        }
        try:
            state = torch.load(child, map_location="cpu", weights_only=True)
            meta["format"] = state.get("format", 0)
            meta["revision"] = int(state.get("revision", 1))
            meta["parent"] = state.get("parent")
            meta["sessions"] = state.get("sessions") or []
            meta["size"] = state.get("size")
            meta["vision_resolution"] = state.get("vision_resolution")
            meta["width"] = state.get("width")
            meta["gru_dim"] = int(state.get("gru_dim", 0))
            meta["pixel_only"] = state.get("hud_keys") == []
            meta["memory"] = state.get("memory")
            meta["aim_head"] = state.get("aim_head")
            meta["training_history"] = state.get("training_history", [])
            meta["action_schema"] = checkpoint_schema(state).to_dict()
        except Exception:
            pass
        st = child.stat()
        rel_str = rel.as_posix()
        out.append({
            "name": rel_str,
            "path": f"models/{rel_str}",
            "mtime": st.st_mtime,
            "bytes": st.st_size,
            **meta,
        })
    out.sort(key=lambda m: m["mtime"], reverse=True)
    return out


def next_model_path():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    n = 1
    while (MODELS_DIR / f"v{n}.pt").exists():
        n += 1
    return f"models/v{n}.pt"


def _safe_model_rel(text):
    parts = [p for p in str(text or "").strip().split("/") if p]
    if not parts:
        raise ValueError("Invalid model name.")
    return "/".join(safe_name(part) for part in parts)


def normalize_model_out(raw):
    text = str(raw or "").strip()
    if not text:
        return next_model_path()
    if text.startswith("models/"):
        text = text[len("models/"):]
    if text.endswith(".pt"):
        text = text[:-3]
    return f"models/{_safe_model_rel(text)}.pt"


def existing_run(raw):
    """A run the UI listed, as runs/<name>, so it can't smuggle a CLI option."""
    text = str(raw or "").strip()
    if text.startswith("runs/"):
        text = text[len("runs/"):]
    rel = f"runs/{safe_name(text)}"
    if not (ROOT / rel / "session.json").is_file():
        raise ValueError(f"Run not found: {raw}")
    return rel


def existing_model(raw):
    """A checkpoint the UI listed, as models/<name>.pt (including subdirectories)."""
    text = str(raw or "").strip()
    if text.startswith("models/"):
        text = text[len("models/"):]
    rel = f"models/{_safe_model_rel(text)}"
    if not rel.endswith(".pt") or not (ROOT / rel).is_file():
        raise ValueError(f"Model not found: {raw}")
    return rel


def catalog_payload():
    return {
        "default_schema": DEFAULT_SCHEMA.to_dict(),
        "fps": FPS,
        "runs": list_runs(),
        "models": list_models(),
        "live_integrations": live_integrations(),
        "action_labels": action_labels(),
        "next_model": next_model_path(),
        # Steps and learning rate a job uses when the Train form leaves them blank.
        "train_defaults": {
            "fresh": dict(zip(("steps", "lr"), train_defaults(False))),
            "tune": dict(zip(("steps", "lr"), train_defaults(True))),
        },
    }


def _apply_bad_skip_flags(row, body):
    """Mutually exclusive bad/skip flags on a single session row."""
    if "bad" in body:
        if body["bad"]:
            row["bad"] = True
            row.pop("skip", None)
        else:
            row.pop("bad", None)
    if "skip" in body:
        if body["skip"]:
            row["skip"] = True
            row.pop("bad", None)
        else:
            row.pop("skip", None)


def annotate_run(run_dir, body):
    """Apply a span or single-frame annotation edit and return the updated summary."""
    info, rows = read_session(run_dir)
    if "start" in body and "end" in body:
        lo = max(0, min(int(body["start"]), int(body["end"])))
        hi = min(len(rows) - 1, max(int(body["start"]), int(body["end"])))
        for i in range(lo, hi + 1):
            row = rows[i]
            if body.get("clear"):
                row.pop("bad", None)
                row.pop("skip", None)
            else:
                _apply_bad_skip_flags(row, body)
    else:
        idx = int(body["index"])
        if idx < 0 or idx >= len(rows):
            raise ValueError("Frame index out of range.")
        original = rows[idx]
        row = original.copy()
        if "keys" in body:
            keys = sorted(set(body["keys"]))
            check_actions(keys, session_schema(info), run_dir)
            row["keys"] = keys
        if "aim" in body:
            ax, ay = body["aim"]
            row["aim"] = [
                round(min(max(float(ax), 0.0), 1.0), 5),
                round(min(max(float(ay), 0.0), 1.0), 5),
            ]
        if "teacher" in body:
            if body["teacher"] is None:
                row.pop("teacher", None)
            else:
                row["teacher"] = bool(body["teacher"])
        if "edited" in body:
            if body["edited"]:
                row["edited"] = True
            else:
                row.pop("edited", None)
        _apply_bad_skip_flags(row, body)
        if not info.get("original_fingerprint") and any(row[k] != original[k] for k in ("keys", "aim")):
            # Keep lineage stable when the reviewer changes an input label.
            info["original_fingerprint"] = recording_fingerprint(run_dir, info, rows)
            tmp = run_dir / "session.json.tmp"
            tmp.write_text(json.dumps(info, indent=2) + "\n")
            tmp.replace(run_dir / "session.json")
        rows[idx] = row
    write_rows(run_dir, rows)
    return run_summary(run_dir)

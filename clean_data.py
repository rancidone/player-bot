"""Export contiguous human demonstrations with the recording's original frame alignment."""

import argparse
import json
import os
import shutil
import tempfile
from itertools import groupby
from pathlib import Path

from curation import training_bookmarks
from project_settings import RUNS_DIR
from sessions import (
    DATA_FORMAT, HOLDOUT_FILE, human_label_kind, read_session,
    recording_fingerprint, session_schema, targets,
)


def human_clips(directory, *, synthetic_demo=False, session=None):
    info, rows = read_session(directory) if session is None else session
    source = info.get("source")
    if synthetic_demo and source == "practice":
        yield 0, ({**info, "original_fingerprint": recording_fingerprint(directory, info, rows)}, rows, [])
        return
    if source not in ("human", "policy"):
        raise ValueError(
            f"{directory}: expected a human recording or a policy recording with takeovers"
        )
    bookmarks = training_bookmarks(directory, info, rows)
    original_fingerprint = recording_fingerprint(directory, info, rows)

    def label_kind(item):
        return human_label_kind(item[1], default_teacher=source == "human")

    for kind, group in groupby(enumerate(rows), label_kind):
        if kind is None:
            continue
        indices = list(group)
        corrected = kind == "correction"
        if len(indices) < 2 and not corrected:
            continue  # A recorded frame needs a subsequent human input.
        first, last = indices[0][0], indices[-1][0]
        clean = [
            {k: row[k] for k in ("frame", "time", "keys", "aim", "observation", "state", "state_targets") if k in row}
            for _, row in indices
        ]
        for row in clean:
            if corrected:
                row["edited"] = True
            if source == "policy" or corrected:
                row["teacher"] = True  # Keep human corrections and coaching eligible for weighting.
        marks = [
            {
                "tag": b["tag"],
                "use": b.get("use", "practice"),
                **({"event": b["event"]} if b.get("event") else {}),
                "start": max(b["start"], first) - first,
                "end": min(b["end"], last) - first,
            }
            for b in bookmarks
            if b["start"] <= last and b["end"] >= first
        ]
        parent = info.get("original_session", Path(directory).name)
        layouts = info.get("layouts", {})
        references = {row["observation"]["layout_id"] for row in clean
                      if row.get("observation", {}).get("layout_id") is not None}
        yield (
            first,
            (
                {
                    "format": DATA_FORMAT if any("observation" in row for row in clean) else 1,
                    **({"layouts": {key: layouts[key] for key in sorted(references)}} if references else {}),
                    "source": source,
                    "action_schema": session_schema(info).to_dict(),
                    **({"state": info["state"]} if "state" in info else {}),
                    "original_session": parent,
                    "original_fingerprint": original_fingerprint,
                    "original_start": info.get("original_start", 0) + first,
                },
                clean,
                marks,
            ),
        )


def export(runs, split, output):
    split = json.loads(split.read_text())
    assigned = {}
    for role in ("train", "valid", "test"):
        for name in split[role]:
            if name in assigned:
                raise ValueError(f"{name} appears in multiple split entries")
            assigned[name] = role
    known = {
        p.parent.name
        for p in runs.glob("*/session.json")
        if not p.parent.name.startswith(".")
    }
    if missing := set(assigned) - known:
        raise ValueError(f"Missing source recordings: {sorted(missing)}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        root.mkdir()
        for name in sorted(known):
            directory = runs / name
            if json.loads((directory / "session.json").read_text()).get(
                "source"
            ) not in ("human", "policy"):
                continue
            role = assigned.get(name, "unassigned")
            source_info, source_rows = read_session(directory)
            decisions = [
                {"time": row["time"], "frame": index, "decision": row["decision"],
                 "teacher": row.get("teacher", source_info["source"] == "human")}
                for index, row in enumerate(source_rows) if "decision" in row
            ]
            if decisions:
                decision_dir = root / role / "decisions"
                decision_dir.mkdir(parents=True, exist_ok=True)
                (decision_dir / f"{name}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in decisions)
                )
            for start, (info, rows, bookmarks) in human_clips(directory, session=(source_info, source_rows)):
                rel = Path(role) / f"{name}-{start:06d}"
                dest = root / rel
                dest.mkdir(parents=True)
                (dest / "session.json").write_text(json.dumps(info))
                (dest / "samples.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
                if bookmarks:
                    (dest / "bookmarks.json").write_text(json.dumps(bookmarks))
                if (directory / HOLDOUT_FILE).is_file():
                    shutil.copyfile(directory / HOLDOUT_FILE, dest / HOLDOUT_FILE)
                for r in rows:
                    src = directory / r["frame"]
                    try:
                        os.link(src, dest / src.name)
                    except OSError:
                        shutil.copyfile(src, dest / src.name)
                manifest.append(
                    {
                        "path": str(rel),
                        "source": name,
                        "split": role,
                        "first": start,
                        "frames": len(rows),
                        "responses": sum(label is not None for label in targets(info, rows)),
                    }
                )
        (root / "split.json").write_text(
            json.dumps({k: split[k] for k in ("train", "valid", "test")}, indent=2)
            + "\n"
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(output)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=RUNS_DIR)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    clips = export(args.runs, args.split, args.out)
    print(
        f"Exported {len(clips)} human clips, {sum(c['responses'] for c in clips)} responses"
    )

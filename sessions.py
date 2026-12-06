"""Recordings are ordinary images plus one line per decision, in capture order."""

import hashlib
import json
import math
import re
import threading
from pathlib import Path


from action_schema import ActionSchema, DEFAULT_SCHEMA, FPS as FPS, HUD_KEYS, KEYS as KEYS, require_same_schema

# 4: optional structured observations may reference layouts scoped to the recording.
DATA_FORMAT = 4
_bookmark_lock = threading.Lock()


def read_bookmarks(directory):
    path = Path(directory) / "bookmarks.json"
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return []


def normalize_bookmark_tag(tag):
    if not isinstance(tag, str) or not 1 <= len(tag.strip()) <= 64 or not tag.strip().isprintable():
        raise ValueError("Enter a tag of 1 to 64 printable characters.")
    return " ".join(tag.lower().split())


def event_count(rows, event, event_frame):
    if (not isinstance(event, str) or not event or type(event_frame) is not int
            or not 0 <= event_frame < len(rows) or event not in (rows[event_frame].get("events") or [])):
        raise ValueError("This event was not logged at that frame.")
    return rows[event_frame]["events"].count(event)


def bookmark_key(bookmark):
    if bookmark.get("source") == "game_event":
        return ("event", bookmark["event"], bookmark["event_frame"])
    return ("span", bookmark["start"], bookmark["end"], bookmark["tag"])


def update_bookmark(directory, start, end, tag, remove=False, replace=None, *,
                    use=None, source=None, event=None, event_frame=None):
    """Keep evidence attached when a reviewer changes the tag, use, or bounds."""
    tag = normalize_bookmark_tag(tag)
    _, rows = read_session(directory)
    if type(start) is not int or type(end) is not int or not 0 <= start <= end < len(rows):
        raise ValueError("Bookmark range is outside this run.")
    if remove and replace is not None:
        raise ValueError("Choose either remove or replace.")
    bookmark = {**(replace or {}), "start": start, "end": end, "tag": tag}
    if replace is None:
        bookmark["source"] = "manual" if source is None else source
        if bookmark["source"] == "legacy" and not remove:
            raise ValueError("Legacy source is reserved for existing bookmarks.")
        if bookmark["source"] not in ("manual", "learned", "game_event", "legacy"):
            raise ValueError("Unknown bookmark source.")
        if bookmark["source"] == "game_event":
            bookmark.update(event=event, event_frame=event_frame)
        elif event is not None or event_frame is not None:
            raise ValueError("Event evidence requires a game event bookmark.")
    else:
        bookmark.setdefault("source", "legacy")
    if bookmark["source"] == "game_event":
        bookmark["event_count"] = event_count(rows, bookmark["event"], bookmark["event_frame"])
    if not remove and replace is None and source in ("game_event", "learned") and use is None:
        raise ValueError("Choose Practice or Analysis only before saving this suggestion.")
    bookmark["use"] = bookmark.get("use", "practice") if use is None else use
    if bookmark["use"] not in ("practice", "analysis"):
        raise ValueError("Choose Practice or Analysis only.")

    key = bookmark_key(bookmark)
    with _bookmark_lock:
        bookmarks = read_bookmarks(directory)
        if replace is not None:
            if replace not in bookmarks:
                raise ValueError("That bookmark changed or was removed. Reopen the run and try again.")
            bookmarks.remove(replace)
        match = next((b for b in bookmarks if bookmark_key(b) == key), None)
        if remove:
            if match and any(match[k] != bookmark[k] for k in ("start", "end", "tag")):
                raise ValueError("That bookmark changed. Reopen the run and try again.")
            if match:
                bookmarks.remove(match)
        elif match is None:
            bookmarks.append(bookmark)
        elif match != bookmark and (replace is not None or source is not None or use is not None):
            raise ValueError("That bookmark already exists. Select it to make changes.")
        bookmarks.sort(key=lambda b: (b["start"], b["end"], b["tag"]))
        path = Path(directory) / "bookmarks.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(bookmarks, indent=2) + "\n")
        tmp.replace(path)
        return bookmarks


HOLDOUT_FILE = "holdout.json"


def model_name(model):
    """A model's name: its file name without .pt, so models/target-policy.pt is "target-policy"."""
    # Only the .pt suffix: Path.stem would cut "target-policy-0.9" down to "target-policy-0".
    return Path(model).name.removesuffix(".pt")


def read_holdout(directory):
    """Names of the models this run is held out from: they must never train on it."""
    try:
        return json.loads((Path(directory) / HOLDOUT_FILE).read_text())["models"]
    except FileNotFoundError:
        return []


def set_holdout(directory, model, held):
    """Hold a run out from a model's training, or release it."""
    name = model_name(model)
    if not name or not all(c.isalnum() or c in "._-" for c in name):
        raise ValueError(f"Invalid model name: {model!r}")
    with _bookmark_lock:
        models = set(read_holdout(directory))
        if held:
            models.add(name)
        else:
            models.discard(name)
        path = Path(directory) / HOLDOUT_FILE
        if models:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"models": sorted(models)}, indent=2) + "\n")
            tmp.replace(path)
        else:
            path.unlink(missing_ok=True)
        return sorted(models)


def held_out(runs, models):
    """{run: [model names]} for each run held out from any of these models."""
    names = {model_name(m) for m in models if m}
    found = {}
    for run in runs:
        hit = sorted(names & set(read_holdout(run)))
        if hit:
            found[str(run)] = hit
    return found


def check_holdout(runs, out, start=None):
    """Refuse to train a model on runs held out from it, or from the model it continues."""
    models = [out]
    if start:
        models.append(start)
        try:
            import torch

            history = torch.load(start, map_location="cpu", weights_only=True).get("training_history") or []
            models += [h["parent"] for h in history if h.get("parent")]
        except (OSError, RuntimeError):
            pass
    blocked = held_out(runs, models)
    if blocked:
        listed = "; ".join(f"{Path(r).name} (held out from {', '.join(m)})" for r, m in blocked.items())
        raise ValueError(f"Won't train on held-out runs: {listed}. Use them for --valid or --test, "
                         "or pass --allow-holdout to train on them anyway.")


def bookmark_frame_tags(bookmarks, count):
    tags = [set() for _ in range(count)]
    for b in bookmarks:
        for i in range(max(0, b["start"]), min(count, b["end"] + 1)):
            tags[i].add(b["tag"])
    return tags


def practice_bookmarks(bookmarks):
    return [b for b in bookmarks if b.get("use", "practice") == "practice"]


def frame_tags(directory, count):
    return bookmark_frame_tags(read_bookmarks(directory), count)


class StateSpec:
    """Optional numeric state an integration records beside each picture.

    `inputs` name the values in each row's `state` list, which a model reads with
    the picture. `targets` name the values in each row's `state_targets` list,
    which only train auxiliary prediction heads. A target may be null on a frame
    where it is undefined. Recordings without a spec carry neither list.
    """

    def __init__(self, inputs=(), targets=()):
        for name, values in (("inputs", inputs), ("targets", targets)):
            if not isinstance(values, (tuple, list)) or any(
                not isinstance(item, str) or not _STATE_NAME.fullmatch(item) for item in values
            ):
                raise ValueError(f"State {name} must be a list of lowercase IDs.")
            if len(set(values)) != len(values):
                raise ValueError(f"State {name} must be unique.")
        self.inputs = tuple(inputs)
        self.targets = tuple(targets)

    def __bool__(self):
        return bool(self.inputs or self.targets)

    def __eq__(self, other):
        return isinstance(other, StateSpec) and (self.inputs, self.targets) == (other.inputs, other.targets)

    def to_dict(self):
        return {"inputs": list(self.inputs), "targets": list(self.targets)}

    def missing(self, source):
        """Names this spec has that `source` does not record."""
        return [name for name in (*self.inputs, *self.targets)
                if name not in source.inputs and name not in source.targets]

    def align(self, rows, source):
        """Rewrite rows recorded with `source` into this spec's order, matching values by name.

        An integration can add, drop or reorder state values between versions, for
        example when a game catalog grows. An input this spec has but the recording
        lacks reads 0; a missing target is undefined (null) and so never trains.
        """
        if source == self:
            return rows
        moves = []
        for field, names, known, fill in (("state", self.inputs, source.inputs, 0.0),
                                          ("state_targets", self.targets, source.targets, None)):
            index = {name: i for i, name in enumerate(known)}
            moves.append((field, [index.get(name) for name in names], fill))
        for row in rows:
            for field, picks, fill in moves:
                values = row.get(field)
                if values is not None:
                    row[field] = [fill if pick is None else values[pick] for pick in picks]
        return rows

    def check_row(self, row, path):
        for field, names, nullable in (("state", self.inputs, False), ("state_targets", self.targets, True)):
            values = row.get(field)
            if values is None:
                continue
            if not isinstance(values, list) or len(values) != len(names) or any(
                not (nullable and value is None) and (
                    type(value) not in (int, float) or not math.isfinite(value))
                for value in values
            ):
                raise ValueError(f"{path}: expected {len(names)} finite {field} values per row.")


_STATE_NAME = re.compile(r"[a-z][a-z0-9_]*")


def session_state(info):
    value = info.get("state")
    if value is None:
        return StateSpec()
    if not isinstance(value, dict) or set(value) - {"inputs", "targets"}:
        raise ValueError("A state spec has inputs and targets lists.")
    return StateSpec(value.get("inputs", ()), value.get("targets", ()))


def recording_state(paths):
    """Every state value the recordings log, by name, in first-seen order.

    Recordings from different versions of an integration may name different values;
    datasets align each to this combined spec. Mixing recordings with and without
    state is refused, since a missing value is not the same as a zero.
    """
    first, *rest = paths
    spec = session_state(read_session_info(first))
    inputs, targets = list(spec.inputs), list(spec.targets)
    for path in rest:
        other = session_state(read_session_info(path))
        if bool(other) != bool(spec):
            raise ValueError(f"{path} {'records' if other else 'does not record'} state values, unlike {first}.")
        inputs += [name for name in other.inputs if name not in inputs]
        targets += [name for name in other.targets if name not in targets]
    return StateSpec(inputs, targets)


class Session:
    def __init__(self, path, source, *, schema=DEFAULT_SCHEMA, state=None, **details):
        self.path = Path(path)
        self.schema = schema
        self.state = state or StateSpec()
        self.path.mkdir(parents=True, exist_ok=False)
        self.info = {
            **details,
            "format": DATA_FORMAT,
            "source": source,
            "fps": FPS,
            "hud_keys": list(HUD_KEYS),
            "controls": list(schema.actions),
            "action_schema": schema.to_dict(),
            **({"state": self.state.to_dict()} if self.state else {}),
        }
        (self.path / "session.json").write_text(json.dumps(self.info, indent=2))
        self.file = (self.path / "samples.jsonl").open("x", buffering=1)
        self.rows = []
        self.count = 0
        self._dirty = False

    def register_layout(self, layout_id, layout):
        layouts = self.info.setdefault("layouts", {})
        if layout_id in layouts:
            if layouts[layout_id] != layout:
                raise ValueError(f"Conflicting definitions for layout {layout_id!r}.")
            return
        layouts[layout_id] = layout
        temporary = self.path / "session.json.tmp"
        temporary.write_text(json.dumps(self.info, indent=2))
        temporary.replace(self.path / "session.json")

    def append(self, image, timestamp, keys, aim, **extra):
        keys = sorted(set(keys))
        check_actions(keys, self.schema, self.path)
        if not self.state and ("state" in extra or "state_targets" in extra):
            raise ValueError(f"{self.path} was not created with a state spec.")
        self.state.check_row(extra, self.path)
        name = f"{self.count:06}.jpg"
        image.convert("RGB").save(self.path / name, quality=85)
        row = {
            **extra,
            "frame": name,
            "time": round(timestamp, 5),
            "keys": keys,
            "aim": [round(float(x), 5) for x in aim],
        }
        self.rows.append(row)
        self.file.write(json.dumps(row) + "\n")
        self.count += 1

    def flag_recent_bad(self, seconds=1.5):
        """Mark the last ~1.5s of model-driven frames as bad decisions."""
        if not self.rows:
            return 0
        cutoff = self.rows[-1]["time"] - seconds
        flagged = 0
        for row in reversed(self.rows):
            if row["time"] < cutoff:
                break
            if row.get("teacher") is False and not row.get("bad"):
                row["bad"] = True
                flagged += 1
        if flagged:
            self._dirty = True
        return flagged

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()
        if self._dirty:
            write_rows(self.path, self.rows)


def write_rows(path, rows):
    path = Path(path)
    tmp = path / "samples.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path / "samples.jsonl")


def policy_record(keys, aim, probs=None):
    """A row's optional "policy" field: what the model itself chose for that picture.

    Model-played runs log it on every frame, including frames a human coached
    (the model keeps watching then, so its choice is known but never sent). It is
    for review only: training and scoring read a row's "keys" and "aim", never this.
    probs holds the probabilities of keys the model decides one by one; ones under
    0.01 are left out to keep rows small.
    """
    record = {"keys": sorted(keys), "aim": [round(float(x), 5) for x in aim]}
    kept = {k: round(float(p), 3) for k, p in (probs or {}).items() if p >= 0.01}
    if kept:
        record["p"] = kept
    return record


def policy_action(row):
    """(keys, aim, probs) the model chose at this row, or None when the row has none (older runs)."""
    found = row.get("policy")
    if not isinstance(found, dict) or "keys" not in found or "aim" not in found:
        return None
    return found["keys"], found["aim"], found.get("p", {})


def session_schema(info):
    schema = ActionSchema.from_dict(info["action_schema"]) if "action_schema" in info else DEFAULT_SCHEMA
    if info.get("controls", list(schema.actions)) != list(schema.actions):
        raise ValueError("The recorded controls do not match the action schema.")
    return schema


def read_session_info(path):
    path = Path(path)
    info = json.loads((path / "session.json").read_text())
    if info.get("format") not in (1, 2, 3, DATA_FORMAT):
        raise ValueError(f"Unsupported session format in {path}")
    try:
        session_schema(info)
        session_state(info)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return info


def recording_schema(paths):
    first, *rest = paths
    schema = session_schema(read_session_info(first))
    for path in rest:
        require_same_schema(session_schema(read_session_info(path)), schema, path)
    return schema


def check_actions(keys, schema, path):
    if unknown := set(keys) - set(schema.actions):
        raise ValueError(f"{path} contains actions outside {schema.id!r}: {', '.join(sorted(unknown))}")


def read_session(path):
    path = Path(path)
    info = read_session_info(path)
    rows = [
        json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()
    ]
    # A game that quits mid-save can log a decision whose picture never landed.
    while rows and not (path / rows[-1]["frame"]).exists():
        rows.pop()
    if not rows:
        raise ValueError(f"No captured frames in {path}")
    check_actions({k for row in rows for k in row["keys"]}, session_schema(info), path)
    if state := session_state(info):
        for row in rows:
            state.check_row(row, path)
    if info["format"] == DATA_FORMAT:
        layouts = info.get("layouts", {})
        if not isinstance(layouts, dict):
            raise ValueError(f"{path}: expected a table of layouts.")
        for row in rows:
            observation = row.get("observation", {})
            if not isinstance(observation, dict):
                raise ValueError(f"{path}: expected an observation object.")
            layout_id = observation.get("layout_id")
            if layout_id is not None and (not isinstance(layout_id, str) or layout_id not in layouts):
                raise ValueError(f"{path}: missing layout {layout_id!r}.")
    return info, rows


def recording_fingerprint(directory, info, rows):
    """Identify a recording using its decisions and a sparse sample of viewport frames."""
    original = info.get("original_fingerprint")
    if isinstance(original, str) and original:
        return original

    digest = hashlib.sha256()
    for row in rows:
        decision = (row["frame"], row["time"], sorted(row["keys"]), row["aim"])
        digest.update(json.dumps(decision, separators=(",", ":")).encode())
        digest.update(b"\n")
    digest.update(b"\0")
    # Sample both endpoints and the intervening quartiles without rereading every frame.
    positions = {round((len(rows) - 1) * part / 4) for part in range(5)}
    for index in sorted(positions):
        frame = Path(directory) / rows[index]["frame"]
        try:
            with frame.open("rb") as stream:
                image_hash = hashlib.file_digest(stream, "sha256").digest()
            digest.update(b"\1" + image_hash)
        except OSError:
            # An excluded frame can be unavailable without invalidating the remaining clips.
            digest.update(b"\0")
    return digest.hexdigest()


def human_label_kind(row, *, default_teacher):
    """Classify usable human input by how it aligns with the picture."""
    if row.get("skip") or row.get("bad"):
        return None
    if row.get("edited"):
        return "correction"
    if row.get("teacher", default_teacher) is True:
        return "recorded"
    return None


def targets(info, rows):
    """What the player did in response to each picture: (keys, aim), or None.

    A human row logs the input held when its picture was taken plus taps since the
    previous decision, so their effects may already be visible. Learning that row's
    own input teaches the model to copy what it sees. In live play the model sees a
    picture and its answer applies until the next one, so the label for picture i
    is the next contiguous recorded human input. A correction takes effect on
    its own frame and creates a boundary for this next-frame alignment.

    Rows that already hold the response to their own picture keep it: model
    decisions (teacher False), frames corrected by hand in the UI (edited), and
    the practice teacher, which decides from the picture it draws.
    """
    if info.get("source") == "practice":
        return [(row["keys"], row["aim"]) for row in rows]
    default_teacher = info.get("source") != "policy"
    kinds = [human_label_kind(row, default_teacher=default_teacher) for row in rows]
    out = []
    for i, row in enumerate(rows):
        if row.get("teacher") is False or row.get("edited"):
            out.append((row["keys"], row["aim"]))
        elif i + 1 < len(rows) and kinds[i] == kinds[i + 1] == "recorded":
            out.append((rows[i + 1]["keys"], rows[i + 1]["aim"]))
        else:
            out.append(None)
    return out

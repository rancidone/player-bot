"""Local temporal bookmark suggestions fitted from bookmarks and review feedback."""

import json
import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from curation import REJECTIONS_FILE, event_suggestions, read_rejections
from sessions import event_count, normalize_bookmark_tag, read_bookmarks, read_session, read_session_info, session_schema

STRIDE = 3
OFFSETS = np.array([-4, -2, 0, 2, 4])
MIN_EXAMPLES = 3
MAX_SUGGESTIONS = 20
# One moment scores high over several seconds, so suggestions keep this many
# span widths of clear footage between them and saved bookmarks.
SEPARATION = 1
MOMENT_FLOOR = 0.3
MAX_SPAN = 3
_rejection_lock = threading.Lock()


@dataclass
class Recording:
    bookmarks: list
    indices: np.ndarray
    features: np.ndarray
    frame_count: int
    rejections: list = field(default_factory=list)


def reference_directories(directory):
    schema = session_schema(read_session_info(directory))
    for candidate in sorted(directory.parent.iterdir()):
        if candidate == directory or not (candidate / "session.json").is_file():
            continue
        try:
            if session_schema(read_session_info(candidate)) == schema:
                yield candidate
        except (OSError, ValueError):
            continue


def suggestion_tags(directory):
    counts = Counter()
    for candidate in reference_directories(directory):
        try:
            counts.update(bookmark["tag"] for bookmark in read_bookmarks(candidate))
        except (OSError, ValueError):
            continue
    return {tag: count for tag, count in counts.items() if count >= MIN_EXAMPLES}


def event_queue(directory):
    _, rows = read_session(directory)
    return event_suggestions(rows, read_bookmarks(directory), read_rejections(directory))


def reject_suggestion(directory, start, end, focus, tag, *, source="learned", event=None, event_frame=None):
    tag = normalize_bookmark_tag(tag)
    _, rows = read_session(directory)
    if (any(type(i) is not int for i in (start, end, focus))
            or not 0 <= start <= end < len(rows) or not 0 <= focus < len(rows)):
        raise ValueError("Suggestion range is outside this run.")
    rejection = {"start": start, "end": end, "focus": focus, "tag": tag}
    if source == "game_event":
        event_count(rows, event, event_frame)
        if focus != event_frame:
            raise ValueError("Event focus must match the logged frame.")
        rejection.update(source=source, event=event, event_frame=event_frame)
    elif source != "learned" or not start <= focus <= end:
        raise ValueError("Invalid learned suggestion.")
    with _rejection_lock:
        rejections = read_rejections(directory)
        if rejection in rejections:
            return
        rejections.append(rejection)
        path = directory / REJECTIONS_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rejections, indent=2) + "\n")
        tmp.replace(path)


def learned_rejections(directory, tag):
    return [b for b in read_rejections(directory) if b["tag"] == tag and b.get("source") != "game_event"]


def recording_features(directory, bookmarks, rejections=()):
    info, rows = read_session(directory)
    actions = session_schema(info).actions
    indices = np.arange(0, len(rows), STRIDE)
    visuals, controls = [], []
    for index in indices:
        row = rows[index]
        try:
            with Image.open(directory / row["frame"]) as image:
                image.draft("RGB", (128, 96))
                thumb = image.convert("RGB").resize((16, 12), Image.Resampling.BOX)
        except OSError:
            # Keep original frame indices when an intermediate JPEG is unavailable.
            thumb = Image.new("RGB", (16, 12))
        pixels = np.asarray(thumb, dtype=np.float32) / 255
        visuals.append(pixels.ravel())
        window = rows[max(0, index - STRIDE + 1):index + 1]
        controls.append([
            *[sum(key in r["keys"] for r in window) / len(window) for key in actions],
            *row.get("aim", (0.5, 0.5)),
        ])
    visuals = np.asarray(visuals)
    neighbors = np.clip(np.arange(len(indices))[:, None] + OFFSETS, 0, len(indices) - 1)
    frames = visuals[neighbors]
    features = np.concatenate((
        frames[:, 2],
        np.abs(np.diff(frames, axis=1)).mean(axis=1),
        np.asarray(controls, dtype=np.float32)[neighbors].reshape(len(indices), -1),
    ), axis=1)
    return Recording(bookmarks, indices, features, len(rows), list(rejections))


def labeled_points(run, spans):
    mask = np.zeros(len(run.indices), dtype=bool)
    widths = []
    for span in spans:
        start, end = span["start"], span["end"]
        if not 0 <= start <= end < run.frame_count:
            continue
        points = (run.indices >= start) & (run.indices <= end)
        if not points.any():
            points[np.argmin(np.abs(run.indices - (start + end) / 2))] = True
        mask |= points
        widths.append(end - start + 1)
    return mask, widths


def fit(examples, tag, target=None):
    """Fit a regularized linear classifier with equal total weight for both classes."""
    features, labels, rejected, widths = [], [], [], []
    for run in examples:
        positive, run_widths = labeled_points(run, run.bookmarks)
        negative, _ = labeled_points(run, run.rejections)
        # Only established reference runs supply unreviewed background examples.
        use = np.ones(len(run.indices), dtype=bool) if run_widths else negative
        features.append(run.features[use])
        labels.append(positive[use])
        rejected.append((negative & ~positive)[use])
        widths.extend(run_widths)
    if len(widths) < MIN_EXAMPLES:
        raise ValueError(f"Add {MIN_EXAMPLES} bookmarks tagged {tag!r} in other recordings first.")
    if target is not None:
        positive, _ = labeled_points(target, target.bookmarks)
        negative, _ = labeled_points(target, target.rejections)
        use = positive | negative
        features.append(target.features[use])
        labels.append(positive[use])
        rejected.append((negative & ~positive)[use])
    x = np.concatenate(features)
    y = np.concatenate(labels)
    hard_negative = np.concatenate(rejected)
    if not y.any() or y.all():
        raise ValueError("The reference recordings need both tagged and untagged footage.")
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.08)
    x = (x - center) / scale
    # Fit weighted least squares with ridge regularization in feature space.
    weight = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum()).astype(np.float32)
    background = ~y & ~hard_negative
    if hard_negative.any() and background.any():
        # Reviewed negatives get four times the total weight of unlabeled background.
        weight[hard_negative] = 0.4 / hard_negative.sum()
        weight[background] = 0.1 / background.sum()
    mean = weight @ x
    x -= mean
    covariance = x.T @ (x * weight[:, None])
    covariance.flat[::len(covariance) + 1] += 2.0
    coefficients = np.linalg.solve(covariance, x.T @ (weight * (2 * y - 1)))
    return center, scale, mean, coefficients, int(np.median(widths))


def suggest(run, model, tag, skip_saved=True):
    """One suggestion per moment, strongest first.

    A moment scores high over several neighboring sample points, often offset
    from where you'd bookmark it. Each suggestion covers the whole stretch that
    scores at least MOMENT_FLOOR of its peak (up to MAX_SPAN typical widths),
    and later peaks within SEPARATION widths of it are dropped.
    """
    center, scale, mean, coefficients, width = model
    scores = ((run.features - center) / scale - mean) @ coefficients
    saved = run.bookmarks if skip_saved else []
    claimed = np.zeros(len(scores), dtype=bool)
    gap = SEPARATION * width
    suggestions = []
    for point in np.argsort(-scores, kind="stable"):
        if scores[point] <= 0:
            break
        if claimed[point]:
            continue
        focus = int(run.indices[point])
        if any(b["start"] <= focus <= b["end"] for b in run.rejections):
            continue
        floor = scores[point] * MOMENT_FLOOR
        low = high = point
        while low > 0 and not claimed[low - 1] and scores[low - 1] >= floor:
            low -= 1
        while high < len(scores) - 1 and not claimed[high + 1] and scores[high + 1] >= floor:
            high += 1
        claimed[low:high + 1] = True
        start = min(int(run.indices[low]), focus - width // 2)
        end = max(int(run.indices[high]), start + width - 1)
        limit = MAX_SPAN * width
        if end - start + 1 > limit:
            start = max(start, focus - limit // 2)
            end = start + limit - 1
        start, end = max(0, start), min(run.frame_count - 1, end)
        if any(start - gap <= b["end"] and b["start"] <= end + gap for b in saved + suggestions):
            continue
        suggestions.append({"start": start, "end": end, "focus": focus, "tag": tag, "source": "learned"})
        if len(suggestions) == MAX_SUGGESTIONS:
            break
    return suggestions


def suggest_bookmarks(directory, tag):
    if not tag:
        raise ValueError("Choose a tag to suggest.")
    examples = []
    for candidate in reference_directories(directory):
        try:
            tagged = [b for b in read_bookmarks(candidate) if b["tag"] == tag]
            rejected = learned_rejections(candidate, tag)
            if tagged or rejected:
                examples.append(recording_features(candidate, tagged, rejected))
        except (OSError, ValueError):
            # Other runs can be old, incomplete, or deleted while scanning.
            continue
    saved = [bookmark for bookmark in read_bookmarks(directory) if bookmark["tag"] == tag]
    rejected = learned_rejections(directory, tag)
    target = recording_features(directory, saved, rejected)
    return suggest(target, fit(examples, tag, target), tag)

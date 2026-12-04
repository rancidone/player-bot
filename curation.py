"""Derive representative bookmarks from one recording and its human annotations."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from sessions import normalize_bookmark_tag, read_bookmarks, session_schema, targets

REJECTIONS_FILE = "bookmark_rejections.json"
PER_EVENT = 4


def read_rejections(directory):
    try:
        return json.loads((Path(directory) / REJECTIONS_FILE).read_text())
    except FileNotFoundError:
        return []


def logged_moments(rows):
    suggestions = []
    start = 0
    for frame, row in enumerate(rows):
        while start < frame and rows[start]["time"] < row["time"] - 2:
            start += 1
        counts = Counter(row.get("events") or ())
        for event, count in counts.items():
            tag = event
            printable = "".join(c if c.isprintable() else " " for c in tag)
            tag = normalize_bookmark_tag(printable.strip()[:64] or "event")
            item = {"source": "game_event", "event": event, "event_frame": frame,
                    "count": count, "tag": tag, "start": start,
                    "end": max(start, frame - 1), "focus": frame}
            suggestions.append(item)
    return suggestions


def pending_moments(suggestions, bookmarks, rejections):
    reviewed = {(b["event"], b["event_frame"]) for b in [*bookmarks, *rejections]
                if b.get("source") == "game_event"}
    by_tag = defaultdict(list)
    for s in suggestions:
        by_tag[s["tag"]].append(s)
    # An older bookmark has no anchor. Match its closest overlapping occurrence
    # so that a single wide bookmark doesn't clear a whole cluster of events.
    for b in bookmarks:
        if b.get("source") == "game_event":
            continue
        candidates = (s for s in by_tag[b["tag"]] if s["start"] <= b["end"] and b["start"] <= s["focus"])
        closest = min(candidates, key=lambda s: abs(b["end"] - s["focus"]), default=None)
        if closest:
            reviewed.add((closest["event"], closest["event_frame"]))
    return [s for s in suggestions if (s["event"], s["event_frame"]) not in reviewed]


def event_suggestions(rows, bookmarks, rejections):
    return pending_moments(logged_moments(rows), bookmarks, rejections)


def reviewed_actions(saved, rows, responses, movement):
    """Find distinctive controls shared by independent human practice examples of a new event."""
    demonstrations = [b for b in saved if b.get("source") == "game_event" and b.get("use") == "practice"]
    if not demonstrations:
        return {}
    frequency = Counter(k for response in responses if response for k in response[0])
    shared, last_frame, counts = {}, {}, Counter()
    for b in sorted(demonstrations, key=lambda b: b["event_frame"]):
        event, frame = b["event"], b["event_frame"]
        if event in last_frame and rows[frame]["time"] - rows[last_frame[event]]["time"] < 2:
            continue
        actions = set()
        for i in range(b["start"], min(b["end"] + 1, frame)):
            if (rows[frame]["time"] - rows[i]["time"] <= 0.8 and responses[i]
                    and rows[i].get("teacher", True) and not (rows[i].get("skip") or rows[i].get("bad"))):
                actions.update(k for k in responses[i][0] if k not in movement
                               and frequency[k] <= 0.2 * len(rows))
        shared[event] = shared.get(event, actions) & actions
        last_frame[event] = frame
        counts[event] += 1
    return {event: keys for event, keys in shared.items() if keys and counts[event] >= 2}


def classify(moment, rows, responses, policy, learned):
    """Use labeled human examples to corroborate a recorded event."""
    event, frame = moment["event"], moment["event_frame"]
    start, end = moment["start"], moment["end"]
    actions = learned.get(event)
    if not actions:
        return "analysis", start, "Logged outcome", 0
    if start >= frame or rows[frame]["time"] - rows[end]["time"] > 0.5:
        return "analysis", start, "Missing lead-up", 0
    for i in range(start, frame + 1):
        row = rows[i]
        if (not row.get("teacher", not policy) or row.get("bad") or row.get("skip")
                or (i < frame and responses[i] is None)):
            return "analysis", start, "Mixed control or flagged frames", 0
    evidence = [
        i for i in range(start, frame)
        if rows[frame]["time"] - rows[i]["time"] <= 0.8
        and actions.intersection(responses[i][0])
    ]
    if not evidence:
        return "analysis", start, "No matching reviewed input", 0
    first = evidence[0]
    while first > start and rows[evidence[0]]["time"] - rows[first - 1]["time"] <= 0.4:
        first -= 1
    return "practice", first, "Matches reviewed input: " + ", ".join(sorted(actions)), len(evidence)


def select_moments(group, rows):
    """Pick non-overlapping representatives, spreading them across time."""
    selected = []
    remaining = group.copy()
    while remaining and len(selected) < PER_EVENT:
        def priority(item):
            bookmark, quality = item
            frame = bookmark["event_frame"]
            time = rows[frame]["time"]
            separation = min((abs(time - rows[b["event_frame"]]["time"]) for b in selected), default=0)
            return bookmark["use"] == "practice", separation, quality, -frame

        chosen, _ = max(remaining, key=priority)
        selected.append(chosen)
        remaining = [(b, q) for b, q in remaining
                     if b["event_frame"] < chosen["start"] or b["start"] > chosen["event_frame"]]
    return selected


def automatic_bookmarks(info, rows, candidates, saved):
    if not candidates:
        return []
    responses = targets(info, rows)
    learned = reviewed_actions(saved, rows, responses, session_schema(info).movement)
    groups = defaultdict(list)
    for moment in candidates:
        use, start, reason, quality = classify(moment, rows, responses, info.get("source") == "policy", learned)
        bookmark = {"source": "heuristic", "event": moment["event"], "event_frame": moment["event_frame"],
                    "event_count": moment["count"], "tag": moment["tag"], "start": start, "end": moment["end"],
                    "use": use, "reason": reason}
        groups[moment["event"]].append((bookmark, quality))
    selected = [b for group in groups.values() for b in select_moments(group, rows)]
    return sorted(selected, key=lambda b: (b["event_frame"], b["event"]))


def curation(directory, info, rows, saved):
    """Human bookmarks and dismissals override the same automatic event on every read."""
    if not any(row.get("events") for row in rows):
        return [], []
    all_events = logged_moments(rows)
    # Select before filtering overrides so correcting a clip doesn't refill the shortlist.
    selected = automatic_bookmarks(info, rows, all_events, saved)
    pending = pending_moments(all_events, saved, read_rejections(directory))
    available = {(s["event"], s["event_frame"]) for s in pending}
    automatic = [b for b in selected if (b["event"], b["event_frame"]) in available]
    return automatic, pending


def training_bookmarks(directory, info, rows):
    saved = read_bookmarks(directory)
    automatic, _ = curation(directory, info, rows, saved)
    return saved + automatic

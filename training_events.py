"""Structured training events carried in the same stream as job output."""

import json

_PREFIX = "@player-bot-training-v1 "
_KINDS = {"plan", "progress", "epoch", "saved", "test"}


def encode_training_event(kind, text, **fields):
    return _PREFIX + json.dumps({"kind": kind, "text": text, **fields}, separators=(",", ":"), allow_nan=False)


def decode_training_event(line):
    if not line.startswith(_PREFIX):
        return None
    try:
        event = json.loads(line[len(_PREFIX):])
    except ValueError:
        return None
    if (isinstance(event, dict) and isinstance(event.get("kind"), str) and event["kind"] in _KINDS
            and isinstance(event.get("text"), str)):
        return event
    return None


def output_text(line):
    event = decode_training_event(line)
    return event["text"] if event else line

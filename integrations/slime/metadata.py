"""Validate the decision metadata retained from an imported recording."""

import math
import re


_ID = re.compile(r"[a-z][a-z0-9_-]*")


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Expected a decision metadata identifier.")
    return value


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite decision feature value.")
    return value


def _features(values):
    if not isinstance(values, dict):
        raise ValueError("Expected named decision features.")
    return {_identifier(key): _number(value) for key, value in values.items()}


def decision_metadata(decision):
    if not isinstance(decision, dict) or decision.get("phase") not in ("offer", "selected"):
        raise ValueError("Expected a decision offer or confirmation.")
    if not isinstance(decision["offers"], list):
        raise ValueError("Expected a list of choices.")
    offers = []
    for offer in decision["offers"]:
        if not isinstance(offer, dict) or type(offer.get("available")) is not bool:
            raise ValueError("Expected an option with a choice ID and availability.")
        offers.append({
            "id": _identifier(offer["id"]),
            "available": offer["available"],
            "features": _features(offer.get("features", {})),
        })
    if len({offer["id"] for offer in offers}) != len(offers):
        raise ValueError("Expected distinct choice IDs.")
    return {
        "phase": decision["phase"],
        "features": _features(decision.get("features", {})),
        "offers": offers,
        "chosen_id": _identifier(decision["chosen_id"]) if decision.get("chosen_id") is not None else None,
    }

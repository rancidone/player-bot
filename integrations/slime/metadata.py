"""Validate the decision metadata retained from an imported recording."""

import hashlib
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
        **({"kind": _identifier(decision["kind"])} if "kind" in decision else {}),
        "phase": decision["phase"],
        "features": _features(decision.get("features", {})),
        "offers": offers,
        "chosen_id": _identifier(decision["chosen_id"]) if decision.get("chosen_id") is not None else None,
    }


def capture_decision(observation):
    """Convert private capture categories to the numeric decision schema."""
    def token(group, value):
        if not isinstance(value, str) or not value:
            raise ValueError("Expected a capture category or option ID.")
        return group + "_" + hashlib.blake2s(value.encode(), digest_size=8).hexdigest()

    def features(item):
        result = _features(item.get("features", {}))
        categories = item.get("categories", {})
        if not isinstance(categories, dict) or any(not isinstance(values, list) for values in categories.values()):
            raise ValueError("Expected named lists of capture categories.")
        for group, values in categories.items():
            for value in values:
                result[token(_identifier(group), value)] = 1
        return result

    chosen = observation.get("chosen_id")
    return decision_metadata({
        "kind": observation["kind"],
        "phase": observation["phase"],
        "features": features(observation),
        "offers": [{"id": token("option", offer["id"]), "available": offer["available"],
                    "features": features(offer)} for offer in observation["offers"]],
        "chosen_id": token("option", chosen) if chosen else None,
    })


def _index(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative index.")
    return value


def _coordinates(values, length):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"Expected {length} map coordinates.")
    values = [_number(value) for value in values]
    if any(not 0 <= value <= 1 for value in values):
        raise ValueError("Expected normalized map coordinates.")
    return values


def layout_metadata(layout):
    if not isinstance(layout, dict):
        raise ValueError("Expected a layout object.")
    rooms = [{"id": _index(room["id"]), "kind": _index(room["kind"]),
              "bounds": _coordinates(room["bounds"], 4)} for room in layout["rooms"]]
    corridors = [{"id": _index(edge["id"]), "from": _index(edge["from"]), "to": _index(edge["to"]),
                  "bounds": _coordinates(edge["bounds"], 4)} for edge in layout["corridors"]]
    room_ids = {room["id"] for room in rooms}
    if len(room_ids) != len(rooms) or len({edge["id"] for edge in corridors}) != len(corridors):
        raise ValueError("Expected unique room and corridor IDs.")
    if any(edge["from"] not in room_ids or edge["to"] not in room_ids for edge in corridors):
        raise ValueError("A corridor references an unknown room.")
    return {"rooms": rooms, "corridors": corridors,
            "gates": [_coordinates(gate, 4) for gate in layout["gates"]]}


def observation_metadata(observation):
    if not isinstance(observation, dict):
        raise ValueError("Expected an observation object.")
    result = {"features": _features(observation.get("features", {}))}
    if "layout_id" not in observation:
        return result
    gates = observation["closed_gates"]
    if not isinstance(gates, list) or any(type(gate) is not bool for gate in gates):
        raise ValueError("Expected a list of gate states.")
    result.update(
        layout_id=_identifier(observation["layout_id"]),
        position=_coordinates(observation["position"], 2),
        rooms=[{"id": _index(room["id"]), "state": _index(room["state"]),
                **({"count": _index(room["count"])} if "count" in room else {})}
               for room in observation["rooms"]],
        closed_gates=gates,
    )
    for key in ("room_id", "corridor_id"):
        if key in observation:
            result[key] = _index(observation[key])
    return result

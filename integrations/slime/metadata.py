"""Validate the decision metadata retained from an imported recording."""

import math
import re


_ID = re.compile(r"[a-z][a-z0-9_-]*")


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Expected a decision metadata identifier.")
    return value


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite, non-negative decision metadata value.")
    return value


def statue_metadata(menu):
    if not isinstance(menu, dict) or menu.get("page") != "statue" or menu.get("phase") not in ("offer", "claimed"):
        raise ValueError("Expected a decision offer or confirmation.")
    if not isinstance(menu["offers"], list) or not isinstance(menu["active_ids"], list):
        raise ValueError("Expected lists of offered and active choices.")
    offers = []
    for offer in menu["offers"]:
        if not isinstance(offer, dict) or not isinstance(offer.get("tags"), list) or type(offer.get("affordable")) is not bool:
            raise ValueError("Expected choice tags and availability.")
        offers.append({
            "id": _identifier(offer["id"]),
            "slot": _identifier(offer["slot"]),
            "tags": sorted({_identifier(tag) for tag in offer["tags"]}),
            "affordable": offer["affordable"],
            "replaces": _identifier(offer["replaces"]) if offer.get("replaces") else "",
        })
    if len({offer["id"] for offer in offers}) != len(offers):
        raise ValueError("Expected distinct choice IDs.")
    return {
        "page": "statue", "phase": menu["phase"],
        "aspect": _identifier(menu["aspect"]),
        "hp": _number(menu["hp"]), "max_hp": _number(menu["max_hp"]), "mana": _number(menu["mana"]),
        "active_ids": [_identifier(id_) for id_ in menu["active_ids"]],
        "cost": {"kind": _identifier(menu["cost"]["kind"]), "amount": _number(menu["cost"]["amount"])},
        "offers": offers,
        "chosen_id": _identifier(menu["chosen_id"]) if menu.get("chosen_id") else None,
    }

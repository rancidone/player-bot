"""Fit and sample Slime upgrade choices from structured observations."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from policy.model import checkpoint_schema

from . import SCHEMA
from .metadata import statue_metadata


WHIM_HEAD_VERSION = 2
CATEGORY_BUCKETS = 128


def _options(menu):
    available = sorted((offer for offer in menu["offers"] if offer["affordable"]), key=lambda offer: offer["id"])
    return [*available, {"id": None}]


def _features(menu, offer):
    walk_away = offer["id"] is None
    categories = [("aspect", menu["aspect"])]
    if not walk_away:
        categories.extend((("slot", offer["slot"]), ("cost", menu["cost"]["kind"])))
        categories.extend(("tag", tag) for tag in offer["tags"])
    # A fixed, stable encoding accepts new category values without a bundled vocabulary.
    buckets = [0.0] * CATEGORY_BUCKETS
    for field, value in categories:
        digest = hashlib.blake2b(f"{field}:{value}".encode(), digest_size=4).digest()
        bucket = int.from_bytes(digest, "little") % CATEGORY_BUCKETS
        buckets[bucket] += 1.0
    return [
        float(walk_away),
        *buckets,
        math.log1p(0 if walk_away else menu["cost"]["amount"]),
        float(bool(offer.get("replaces"))),
        float(offer["id"] in menu["active_ids"]),
        menu["hp"] / max(1, menu["max_hp"]),
        math.log1p(menu["max_hp"]),
        math.log1p(menu["mana"]),
        math.log1p(len(menu["active_ids"])),
    ]


class WhimHead(nn.Sequential):
    """Predict the measured outcome of taking an available action."""

    def __init__(self):
        input_dim = CATEGORY_BUCKETS + 8
        super().__init__(nn.Linear(input_dim, 32), nn.SiLU(), nn.Linear(32, 1), nn.Flatten(0))


def choice_head(adapter_data, *, refit_legacy=False):
    payload = adapter_data.get(SCHEMA.id, {}).get("whim_head")
    if payload is None:
        return None
    version = payload.get("version")
    if version == 1:
        if refit_legacy:
            return None
        raise ValueError("Refit the version 1 Slime choice model with train-whims and the original outcomes.")
    if version != WHIM_HEAD_VERSION:
        raise ValueError(f"Unsupported Slime choice model version {version!r}.")
    with torch.random.fork_rng(devices=[]):
        head = WhimHead()
    head.load_state_dict(payload["weights"])
    return head.eval()


def _read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint_schema(checkpoint).id != SCHEMA.id:
        raise ValueError(f"{path} is not a Slime checkpoint.")
    return checkpoint


def load_whim_head(path):
    head = choice_head(_read_checkpoint(path).get("adapters", {}))
    if head is None:
        raise ValueError(f"{path} has no trained Slime choice model. Use train-whims.")
    return head


def _offer_menu(menu):
    menu = statue_metadata(menu)
    if menu["phase"] != "offer":
        raise ValueError("Expected the observation before the choice.")
    return menu


@torch.inference_mode()
def sample_whim(head, menu, *, generator=None):
    """Sample an available choice ID or None to decline."""
    menu = _offer_menu(menu)
    options = _options(menu)
    features = head[0].weight.new_tensor([_features(menu, option) for option in options])
    values = head(features).float().cpu()
    probabilities = values.softmax(0)
    picked = torch.multinomial(probabilities, 1, generator=generator).item()
    return {
        "chosen_id": options[picked]["id"],
        "options": [
            {"id": option["id"], "value": value, "probability": probability}
            for option, value, probability in zip(options, values.tolist(), probabilities.tolist())
        ],
    }


def _load_outcomes(path):
    features, rewards = [], []
    with Path(path).open() as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                menu, chosen, reward = _offer_menu(row["menu"]), row["chosen_id"], row["reward"]
                if type(reward) not in (float, int) or not math.isfinite(reward):
                    raise ValueError("Expected a finite reward.")
                option = next((option for option in _options(menu) if option["id"] == chosen), None)
                if option is None:
                    raise ValueError(f"Choice {chosen!r} was unavailable.")
                features.append(_features(menu, option))
                rewards.append(reward)
            except (KeyError, OverflowError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not features:
        raise ValueError(f"{path} contains no choice outcomes.")
    x, y = torch.tensor(features, dtype=torch.float32), torch.tensor(rewards, dtype=torch.float32)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError(f"{path} contains values outside the model's numeric range.")
    return x, y


def train_whims(path, parent, output, *, epochs=100, seed=0):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    features, rewards = _load_outcomes(path)
    checkpoint = _read_checkpoint(parent)
    head = choice_head(checkpoint.get("adapters", {}), refit_legacy=True)
    if head is None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            head = WhimHead()
    head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(features), generator=rng).split(64):
            loss = F.mse_loss(head(features[batch]), rewards[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    adapter = checkpoint.setdefault("adapters", {}).setdefault(SCHEMA.id, {})
    adapter["whim_head"] = {
        "version": WHIM_HEAD_VERSION, "weights": head.state_dict(),
        "training": {"examples": len(features), "seed": seed, "epochs": epochs},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent) as target:
        torch.save(checkpoint, target)
        target.flush()
        os.link(target.name, output)
    return len(features)

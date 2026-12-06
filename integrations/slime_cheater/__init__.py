"""Cheater-bot: a separate Slime integration trained with privileged game state.

Cheater-bot recordings and checkpoints use the `slime-cheater` integration ID, so
they never mix with the regular Slime player's data or checkpoints. Besides the
viewport picture, each frame carries numeric state the regular player never sees.
The game checkout computes that state and owns its meaning:

- `state`: exact positions, velocities, and timers of the player, enemies, and
  incoming threats, plus everything else the picture shows. The model reads it
  with each picture, or instead of it with `--state-only`.
- `state_targets`: oracle values such as the intercept aim point and the time
  to the next hit for each movement direction. They train an auxiliary head
  only. Play never reads them.

Values are matched by name, so the game can add or reorder them between versions.

Live actions are still sampled from the model's learned distributions. Controls,
live play, and the upgrade-choice model are shared with `integrations.slime`.
"""

from action_schema import MOVE_KEYS, ActionSchema
from sessions import StateSpec

from ..slime import capture_bindings


ID = "slime-cheater"


def recording_schema(controls):
    """Generic button IDs for the game's controls, under the cheater-bot integration ID."""
    bindings = capture_bindings(controls)
    return bindings, ActionSchema(ID, tuple(bindings.values()), MOVE_KEYS)


def state_spec(announced):
    """The state names a game announced, validated as a recording state spec."""
    if not isinstance(announced, dict):
        raise ValueError("The game did not announce cheater-bot state. Run a game checkout with the oracle hook.")
    spec = StateSpec(announced.get("inputs", ()), announced.get("targets", ()))
    if not spec.inputs:
        raise ValueError("Cheater-bot needs at least one state input from the game.")
    return spec

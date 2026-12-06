"""Sample cheater-bot actions from a model that reads privileged game state."""

import sys

from ..slime.runtime import LivePolicy

from . import ID


class CheaterPolicy(LivePolicy):
    """The regular Slime live policy, plus each frame's privileged state vector.

    The game's state is matched to the checkpoint's inputs by name, so a game that
    adds or reorders values still plays an older checkpoint; inputs the game no
    longer sends read 0. Upgrade choices use the shared Slime choice model when the
    checkpoint has one.
    """

    integration = ID

    def __init__(self, checkpoint, controls, state, threshold=0.5):
        self.game_state = state
        super().__init__(checkpoint, controls, threshold)
        index = {name: i for i, name in enumerate(state.inputs)}
        self.picks = [index.get(name) for name in self.state.model.state_spec.inputs]
        missing = [name for name, pick in zip(self.state.model.state_spec.inputs, self.picks) if pick is None]
        if missing:
            print(f"The game no longer sends {len(missing)} state inputs this checkpoint reads "
                  f"(e.g. {', '.join(missing[:3])}); they read as 0.", file=sys.stderr, flush=True)

    def check_model(self, model):
        if model.schema.id != ID:
            raise ValueError(f"Cheater-bot play needs a {ID!r} checkpoint, not {model.schema.id!r}.")
        if not set(model.state_spec.inputs) & set(self.game_state.inputs):
            raise ValueError("The game exposes none of the cheater-bot state inputs the checkpoint was trained on.")

    def sample(self, frame, *, reset=False, state=None):
        if state is not None:
            state = [0.0 if pick is None else state[pick] for pick in self.picks]
        return super().sample(frame, reset=reset, state=state)

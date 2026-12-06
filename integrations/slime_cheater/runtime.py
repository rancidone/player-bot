"""Sample cheater-bot actions from a model that reads privileged game state."""

from ..slime.runtime import LivePolicy

from . import ID


class CheaterPolicy(LivePolicy):
    """The regular Slime live policy, plus each frame's privileged state vector.

    Upgrade choices use the shared Slime choice model when the checkpoint has one.
    """

    integration = ID

    def __init__(self, checkpoint, controls, state, threshold=0.5):
        self.game_state = state
        super().__init__(checkpoint, controls, threshold)

    def check_model(self, model):
        if model.schema.id != ID:
            raise ValueError(f"Cheater-bot play needs a {ID!r} checkpoint, not {model.schema.id!r}.")
        if model.state_spec.inputs != self.game_state.inputs:
            raise ValueError("The game exposes different cheater-bot state inputs than the checkpoint was trained on.")

"""Sample model actions for a runner that supplies its input bindings."""

from policy.model import PolicyState, load_model

from . import CAPTURE_ACTIONS, SCHEMA, capture_bindings
from .choices import choice_head, sample_choice


class LivePolicy:
    """Live play for the regular Slime player. Subclasses reuse it for other Slime variants."""

    integration = SCHEMA.id

    def __init__(self, checkpoint, controls, threshold=0.5):
        model = load_model(checkpoint)
        self.check_model(model)
        if not 0 <= threshold <= 1:
            raise ValueError("Model threshold must be between zero and one.")

        if model.schema == SCHEMA:
            bindings = {action: key for key, action in CAPTURE_ACTIONS.items() if key in controls}
        else:
            bindings = {action: key for key, action in capture_bindings(controls).items()}
            bindings.update({key: key for key in controls})  # Checkpoints created before generic IDs.
        if not set(model.schema.actions) <= bindings.keys():
            raise ValueError("The runner does not expose all actions in the checkpoint.")

        self.bindings = bindings
        self.ratio = model.ratio
        self.state = PolicyState(model)
        self.threshold = threshold
        self.choice_head = choice_head(model.adapter_data)

    def check_model(self, model):
        if model.schema.id != self.integration:
            raise ValueError("Live Slime play needs a Slime checkpoint.")
        if getattr(model, "state_spec", None):
            raise ValueError("This checkpoint reads privileged state. Play it with --integration slime-cheater.")

    def sample(self, frame, *, reset=False, state=None):
        if reset:
            self.state.reset_memory()
        keys, aim, probabilities = self.state.sample(frame, state, threshold=self.threshold)
        return ([self.bindings[key] for key in keys], aim,
                {self.bindings[key]: p for key, p in probabilities.items()})

    def sample_choice(self, decision):
        return sample_choice(self.choice_head, decision)

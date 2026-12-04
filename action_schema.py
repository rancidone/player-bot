"""Action vocabulary shared by an integration's recordings and checkpoints."""

from dataclasses import dataclass
import re


FPS = 12
HUD_KEYS = ()
DEFAULT_HUD = []
SEE_CLASSES = ("target",)
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]*")


@dataclass(frozen=True)
class ActionSchema:
    """Ordered button IDs and an optional up, left, down, right movement group."""

    id: str
    actions: tuple[str, ...]
    movement: tuple[str, ...] = ()
    progress_events: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.id, str) or not _IDENTIFIER.fullmatch(self.id):
            raise ValueError("The integration ID must start with a lowercase letter and use letters, digits, - or _.")
        for name in ("actions", "movement", "progress_events"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or any(
                not isinstance(item, str) or not _IDENTIFIER.fullmatch(item) for item in values
            ):
                raise ValueError(f"{name} must be a list of lowercase IDs.")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique IDs.")
            object.__setattr__(self, name, tuple(values))
        if not self.actions:
            raise ValueError("An integration needs at least one action.")
        if len(self.movement) not in (0, 4) or not set(self.movement).issubset(self.actions):
            raise ValueError("Movement must be empty or identify four actions in up, left, down, right order.")

    @property
    def movement_columns(self):
        return tuple(self.actions.index(key) for key in self.movement)

    def to_dict(self):
        return {
            "id": self.id,
            "actions": list(self.actions),
            "movement": list(self.movement),
            "progress_events": list(self.progress_events),
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or not {"id", "actions"}.issubset(value):
            raise ValueError("An action schema needs an id and an actions list.")
        allowed = {"id", "actions", "movement", "progress_events"}
        if unknown := value.keys() - allowed:
            raise ValueError(f"Unknown action schema fields: {', '.join(sorted(unknown))}")
        return cls(**value)


MOVE_KEYS = ("move_up", "move_left", "move_down", "move_right")
KEYS = (*MOVE_KEYS, "select")
DEFAULT_SCHEMA = ActionSchema("targets", KEYS, MOVE_KEYS, ("target_selected",))


def require_same_schema(actual, expected, label):
    if actual == expected:
        return
    if actual.id == expected.id:
        raise ValueError(f"{label} uses a different action schema for integration {actual.id!r}.")
    raise ValueError(f"{label} uses a different action schema ({actual.id!r}, expected {expected.id!r}).")

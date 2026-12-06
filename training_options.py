"""Training switches shared by the CLI and Studio jobs."""

import argparse

from policy.config import VISION_RESOLUTIONS


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive whole number")
    return number


# Each key is the argparse destination and, except for the aliases below, the
# trainer argument. This is also the vocabulary used to construct worker argv.
_OPTIONS = {
    "seed": dict(type=int, default=17, help="random seed; vary it to see run-to-run spread"),
    "pick": dict(default="", help="weights for saved epoch: movement F1, other-key F1, and aim-error penalty (default: move=1,keys=1,aim=0.05)"),
    "steps_per_epoch": dict(type=positive, help="fix the number of batches between validations"),
    "focus_share": dict(type=float, help="fraction of samples drawn from the focus tag"),
    "coach_weight": dict(type=positive, default=4, help="weight of coached frames (default: 4)"),
    "memory": dict(choices=("2f", "0.5s", "1.0s", "2.0s"), default="2f",
                   help="visual lookback window (default: 2f)"),
    "width": dict(choices=("small", "medium", "large"), default="medium",
                  help="vision backbone width for new models"),
    "vision_resolution": dict(choices=tuple(VISION_RESOLUTIONS),
                              help="input and aim-grid resolution for new models (default: 240x160)"),
    "gru_dim": dict(type=int, default=128, help="GRU memory size (0 disables GRU, default: 128)"),
    "seq_len": dict(type=positive, default=16, help="recurrent training clip length (default: 16)"),
    "lr": dict(type=float, help="learning rate (default: 0.0015, or 0.0005 with --from-model)"),
    "aim_weight": dict(type=float, default=4.0, help="aim loss weight relative to keys (default: 4.0)"),
    "state_weight": dict(type=float, default=1.0,
                         help="oracle state-target loss weight for recordings that log them (default: 1.0)"),
    "state_only": dict(action="store_true",
                       help="new model reads only the recorded state and never looks at the picture"),
    "see_weight": dict(type=float, choices=(0.0,), default=0.0, help=argparse.SUPPRESS),
    "progress_weight": dict(type=int, default=0, help="extra passes for curated human progress clips"),
    "no_augment": dict(action="store_true", help="disable brightness and contrast jitter during training"),
    "overwrite": dict(action="store_true", help="replace a checkpoint, archiving the prior revision"),
    "steps": dict(type=positive, help="optimizer steps, rounded to whole epochs (default: 7500, or 2500 when continuing)"),
    "epochs": dict(type=positive, help="train exactly this many epochs instead of a step budget"),
    "all_practice": dict(action="store_true", help="give all practice bookmarks one extra pass per epoch"),
    "focus_tag": dict(help="give demonstrations with this practice tag one extra pass per epoch"),
}
_GROUPS = (("steps", "epochs"), ("all_practice", "focus_tag"))


def _flag(name):
    return "--" + name.replace("_", "-")


def add_training_options(parser):
    groups = {}
    for names in _GROUPS:
        groups.update(dict.fromkeys(names, parser.add_mutually_exclusive_group()))
    for name, specification in _OPTIONS.items():
        groups.get(name, parser).add_argument(_flag(name), **specification)


def training_kwargs(args):
    """Convert parsed training switches to the keyword arguments used by the trainer."""
    values = {name: getattr(args, name) for name in _OPTIONS if name != "epochs"}
    values["memory_preset"] = values.pop("memory")
    values["augment"] = not values.pop("no_augment")
    return values


def training_flags(values, *, studio=False):
    """Build the same CLI switches from a Studio form or trainer keyword arguments."""
    values = dict(values)
    if "augment" in values:
        values["no_augment"] = values["augment"] is False
    if not studio and "memory_preset" in values:
        values["memory"] = values["memory_preset"]
    if studio and values.get("steps"):
        values.pop("epochs", None)
    flags = []
    for name, specification in _OPTIONS.items():
        value = values.get(name)
        if value is None or value == "":
            continue
        flag = _flag(name)
        if specification.get("action") == "store_true":
            if value:
                flags.append(flag)
            continue
        value = specification.get("type", str)(value)
        if "choices" in specification and value not in specification["choices"]:
            raise ValueError(f"Invalid {flag}: {value!r}")
        flags.append(f"{flag}={value}")
    return flags

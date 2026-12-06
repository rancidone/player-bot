"""Shared constants, device selection, and config helpers for behavioral cloning."""

from pathlib import Path

from action_schema import SEE_CLASSES as SEE_CLASSES

SIZE = (240, 160)
LARGE_SIZE = (480, 320)
VISION_STRIDE = 16
# Input dimensions and the dimensions used to build the final feature grid.
VISION_RESOLUTIONS = {
    "240x160": (SIZE, SIZE),
    "480x320": (LARGE_SIZE, SIZE),
    "480x320-fine": (LARGE_SIZE, LARGE_SIZE),
}
DEFAULT_VISION_RESOLUTION = "240x160"
# Frames a state-only model (no vision) is fed: only their count matters.
STATE_ONLY_SIZE = (8, 8)
# Checkpoints trained on labels from targets() (the response to each picture).
LABELS = "response"
# Default lookback for the frame stacks datasets and History build.
MEMORY = (6, 3, 1, 0)
MEMORY_PRESETS = {
    "2f": (1, 0),
    "0.5s": (6, 3, 1, 0),
    "1.0s": (12, 6, 3, 1, 0),
    "2.0s": (24, 12, 6, 3, 1, 0),
}
# Movement is one choice of 9: (dx, dy) in {-1, 0, 1}^2, class (dy + 1) * 3 + (dx + 1).
# Four separate yes/no keys spread their confidence when several directions are
# plausible, so none clears 50% and the agent stands still; one choice always commits.
STILL = 4
# Movement cross-entropy's weight relative to the mean loss of the other keys.
MOVE_WEIGHT = 1.0
AIM_KEY_DIM = 32
# Width of the soft aim target in cells of the standard 15 x 10 grid.
AIM_SIGMA = 0.6
# Frames each GRU clip replays from its stored state before the loss starts.
BURN_IN = 8
# A GRU clip starts every this many frames. With one clip per 16 frames, an epoch
# was ~6x fewer optimizer steps than frame-by-frame training, and models stopped
# long before learning movement. Overlapping clips give each epoch 4x the steps.
CLIP_STRIDE = 4
# How much of the heatmap's gradient reaches the layers the keys share (vision and
# GRU). Its gradients there are 10-15x the keys'; at full strength they dominate
# Adam's per-weight step sizes and the keys stop learning (constant output). At
# 0.01 the keys learn as if the aim head were absent, and aim still improves.
AIM_SHARED_GRAD = 0.01
FORMAT = 8
# Keep the legacy seeing-loss setting readable in saved runs. Training accepts zero.
SEE_WEIGHT = 0.0
# Optionally upweight clips just before a configured progress event.
PROGRESS_SECONDS = 3.0
PROGRESS_WEIGHT = 0
WIDTH_PRESETS = {
    "small": (32, 64),
    "medium": (48, 96),
    "large": (64, 128),
}

# Scores are resampled in blocks of this many frames (5 s): neighbouring frames are
# nearly identical, so resampling single frames would give falsely narrow ranges.
BOOTSTRAP_BLOCK = 60
BOOTSTRAP_DRAWS = 1000

# Which epoch to save: the best decision score on the valid runs. Picking by the
# training loss chose epochs far too early (5 of 40): loss worsens as the model
# grows confident even while its choices keep improving.
PICK_WEIGHTS = {"move": 1.0, "keys": 1.0, "aim": 0.05}

# The default training budget, in optimizer steps. Steps rather than epochs, so
# more recordings bring more variety per step instead of a longer run: an epoch
# grows with the data, and a fixed epoch count would grow the run with it.
# 7,500 is about what 40 epochs took on the first ~45 minutes of play.
DEFAULT_STEPS = 7500
DEFAULT_LR = 1.5e-3

# Continuing from a checkpoint (--from-model) adjusts a model that already knows
# most of the data, so it gets a shorter budget and a gentler learning rate:
# restarting the cosine schedule at the full rate jolts a trained model and can
# undo what it already does well. Both are starting points, not tuned values.
TUNE_STEPS = 2500
TUNE_LR = 5e-4


def train_defaults(continuing):
    """The step budget and learning rate used when they aren't given."""
    return (TUNE_STEPS, TUNE_LR) if continuing else (DEFAULT_STEPS, DEFAULT_LR)


def best_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_pick(text):
    """'move=1,keys=1,aim=0.05' (any subset) -> full weights dict."""
    weights = dict(PICK_WEIGHTS)
    for part in filter(None, (p.strip() for p in str(text or "").split(","))):
        name, _, value = part.partition("=")
        name = name.strip()
        if name not in weights or not value:
            raise ValueError(f"--pick takes move=, keys= and aim= weights, not {part!r}")
        weights[name] = float(value)
    return weights


def same_ratio(ratios, tolerance=0.01):
    """Stretching to SIZE distorts each picture ratio differently; never mix them."""
    values = list(ratios.values())
    if max(values) / min(values) > 1 + tolerance:
        listed = ", ".join(f"{name} {r:.3f}" for name, r in ratios.items())
        raise ValueError(f"Game pictures have different aspect ratios: {listed}")
    return values[0]


def finish_flag(output):
    """A file that, once it exists, ends training early and saves the best epoch so far."""
    output = Path(output)
    return output.with_name(output.name + ".finish")


def epochs_for(steps, steps_per_epoch):
    """Whole epochs closest to a step budget, so every frame is seen equally often."""
    return max(1, round(steps / max(1, steps_per_epoch)))

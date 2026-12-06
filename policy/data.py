"""Frame encoding, visual history, and PyTorch datasets for imitation learning."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from curation import training_bookmarks
from action_schema import DEFAULT_HUD, FPS, HUD_KEYS
from policy.config import BURN_IN, CLIP_STRIDE, MEMORY, PROGRESS_SECONDS, SEE_CLASSES, SIZE, VISION_STRIDE
from sessions import (
    bookmark_frame_tags, practice_bookmarks, session_schema, session_state,
    read_session, targets,
)


def pixels(image, size=SIZE):
    """A picture as a small uint8 tensor (3 x H x W)."""
    rgb = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)


def stack(frames):
    """Frames from memory offsets, as one float input the network can read."""
    return torch.cat(frames).float() / 255


def stack_u8(frames):
    """Frames from memory offsets, kept as uint8 until transferred to GPU."""
    return torch.cat(frames)


def preload_frames(path, rows, size):
    """Decode & resize all unique frames in parallel across CPU cores."""
    def load_one(name):
        with Image.open(path / name) as image:
            return pixels(image, size)

    names = [r["frame"] for r in rows]
    with ThreadPoolExecutor() as pool:
        return list(pool.map(load_one, names))


def encode_target(target, schema):
    """A (keys, aim) label as tensors; an unlabeled frame gets zeros (masked out)."""
    keys, aim = target if target is not None else ((), (0.0, 0.0))
    return (
        torch.tensor([float(k in keys) for k in schema.actions]),
        torch.tensor(aim, dtype=torch.float32),
    )


def encode_hud(raw_hud, hud_dim=len(HUD_KEYS)):
    if raw_hud and len(raw_hud) == hud_dim:
        vals = raw_hud
    else:
        vals = (DEFAULT_HUD + [0.0] * hud_dim)[:hud_dim]
    return torch.tensor(vals, dtype=torch.float32)


def encode_state_targets(values, count):
    """Oracle target values and which of them this frame defines."""
    values = values if isinstance(values, list) and len(values) == count else [None] * count
    known = torch.tensor([value is not None for value in values], dtype=torch.bool)
    return torch.tensor([0.0 if value is None else float(value) for value in values], dtype=torch.float32), known


def see_grid(size=SIZE):
    """The vision layers' grid (rows, columns): one cell per 16 x 16 input pixels."""
    return size[1] // VISION_STRIDE, size[0] // VISION_STRIDE


def empty_detection_targets(rows, size=SIZE, *, grid=None):
    """Old batch formats include detection slots. Human demonstrations have no object labels."""
    gh, gw = grid if grid is not None else see_grid(size)
    return (torch.zeros(len(rows), len(SEE_CLASSES), gh, gw, dtype=torch.bool),
            torch.zeros(len(rows), dtype=torch.bool))


def progress_rows(rows, events, seconds=PROGRESS_SECONDS):
    """Rows in the few seconds before a progress event.

    An event is logged on the first row after it happened, so the rows before it
    hold the decisions that led there.
    """
    lead = max(1, round(seconds * FPS))
    marked = set()
    for e, row in enumerate(rows):
        if any(event in events for event in row.get("events") or ()):
            marked.update(range(max(0, e - lead), e))
    return marked


class History:
    """The recent frames a live or replayed model remembers."""

    def __init__(self, size=SIZE, memory=MEMORY):
        self.size = tuple(size)
        self.memory = tuple(memory)
        self.frames = deque(maxlen=max(self.memory) + 1)

    def push(self, image):
        self.frames.append(pixels(image, self.size))
        newest = len(self.frames) - 1
        return stack([self.frames[max(0, newest - back)] for back in self.memory])


def is_good_row(row, target):
    return not (row.get("skip") or row.get("bad")) and row.get("teacher", True) and target is not None


def is_bad_row(row):
    return not row.get("skip") and row.get("bad") and row.get("teacher") is False


def _load_ratio_and_frames(path, rows, size):
    with Image.open(path / rows[0]["frame"]) as first:
        ratio = first.width / first.height
    return ratio, preload_frames(path, rows, size)


def practice_rows(bookmarks, count, tag):
    """Union of eligible bookmark spans so overlapping tags receive one extra pass."""
    return {i for b in practice_bookmarks(bookmarks) if tag is None or b["tag"] == tag
            for i in range(max(0, b["start"]), min(count, b["end"] + 1))}


class Examples(Dataset):
    """Single-frame dataset (used when gru_dim == 0, and for validation/test)."""

    def __init__(
        self,
        directory,
        size=SIZE,
        memory=MEMORY,
        include_bad=False,
        coach_weight=1,
        augment=False,
        focus_tag=None,
        progress_weight=0,
        all_practice=False,
        segment=None,
        grid=None,
        state=None,
    ):
        self.path = Path(directory)
        self.size = tuple(size)
        self.memory = tuple(memory)
        self.augment = augment
        if segment is None:
            info, self.rows = read_session(self.path)
            bookmarks = training_bookmarks(self.path, info, self.rows)
        else:
            info, self.rows, bookmarks = segment
        self.schema = session_schema(info)
        self.state = session_state(info)
        if state is not None and state != self.state:
            # Copy the rows before aligning, since segments can share them.
            self.rows = state.align([dict(row) for row in self.rows], self.state)
            self.state = state
        self.original_session = info.get("original_session", self.path.name)
        self.original_fingerprint = info.get("original_fingerprint")
        self.targets = targets(info, self.rows)
        self.bookmarks = bookmarks
        self.tags = bookmark_frame_tags(self.bookmarks, len(self.rows))
        practice = practice_rows(self.bookmarks, len(self.rows), focus_tag) if focus_tag or all_practice else set()
        self.sees, self.logged = empty_detection_targets(self.rows, self.size, grid=grid)
        is_policy = info.get("source") == "policy"
        progress = progress_rows(self.rows, self.schema.progress_events) if progress_weight else set()
        if progress_weight and segment is not None:
            progress = practice_rows([b for b in bookmarks if b.get("event") in self.schema.progress_events], len(self.rows), None)
        self.items = []  # list of (row_index, is_bad)
        self.focus_examples = 0
        self.focus_indices = []
        self.progress_examples = 0
        for i, row in enumerate(self.rows):
            if row.get("skip"):
                continue
            if row.get("bad"):
                if include_bad and row.get("teacher") is False:
                    self.items.append((i, True))
                continue
            if row.get("teacher", True) and self.targets[i] is not None:
                repeat = coach_weight if (is_policy or row.get("edited")) else 1
                self.items.extend([(i, False)] * max(1, int(repeat)))
                if i in practice:
                    self.focus_indices.append(len(self.items))
                    self.items.append((i, False))
                    self.focus_examples += 1
                if i in progress:
                    self.items.extend([(i, False)] * int(progress_weight))
                    self.progress_examples += int(progress_weight)
        if not self.items:
            raise ValueError(
                f"{self.path} has no human-demonstrated frames. "
                "Add a human recording or correct actions in Studio."
            )
        self.ratio, self.frames = _load_ratio_and_frames(self.path, self.rows, self.size)

    def __len__(self):
        return len(self.items)

    def frame(self, index):
        return self.frames[index]

    def __getitem__(self, idx):
        index, is_bad = self.items[idx]
        row = self.rows[index]
        frames = stack_u8([self.frame(max(0, index - back)) for back in self.memory])
        keys, aim = encode_target(self.targets[index], self.schema)
        hud = encode_hud(row.get("state"), len(self.state.inputs))
        oracle, known = encode_state_targets(row.get("state_targets"), len(self.state.targets))
        return (frames, hud, keys, aim, torch.tensor(1.0 if is_bad else 0.0), self.sees[index], self.logged[index],
                oracle, known)


class SequenceExamples(Dataset):
    """Contiguous clip dataset for GRU recurrent training.

    Live play runs the GRU for thousands of steps, so a clip shouldn't start from
    an empty memory. Each run keeps the GRU state after every frame (`states`,
    filled by `fill_states` and rewritten by every training clip). A clip starts
    from the stored state just before it and replays `burn_in` frames with no loss
    so a state saved by slightly older weights can settle. Training runs those
    frames with gradients off, which saves a third of the backward pass; the first
    `burn_in` frames of a run fall in that window, so they are replayed but never
    trained on. Clips at the very start of a run begin empty, like a fresh game.
    """

    def __init__(
        self,
        directory,
        size=SIZE,
        memory=MEMORY,
        seq_len=16,
        include_bad=False,
        coach_weight=1,
        augment=False,
        focus_tag=None,
        gru_dim=128,
        burn_in=BURN_IN,
        progress_weight=0,
        all_practice=False,
        segment=None,
        grid=None,
        state=None,
    ):
        self.path = Path(directory)
        self.size = tuple(size)
        self.memory = tuple(memory)
        self.seq_len = max(2, int(seq_len))
        self.burn_in = max(0, int(burn_in))
        self.run_id = 0  # set by train() so a batch can write states back
        self.include_bad = include_bad
        self.augment = augment
        if segment is None:
            info, self.rows = read_session(self.path)
            bookmarks = training_bookmarks(self.path, info, self.rows)
        else:
            info, self.rows, bookmarks = segment
        self.schema = session_schema(info)
        self.state = session_state(info)
        if state is not None and state != self.state:
            # Copy the rows before aligning, since segments can share them.
            self.rows = state.align([dict(row) for row in self.rows], self.state)
            self.state = state
        self.original_session = info.get("original_session", self.path.name)
        self.original_fingerprint = info.get("original_fingerprint")
        self.targets = targets(info, self.rows)
        self.sees, self.logged = empty_detection_targets(self.rows, self.size, grid=grid)
        is_policy = info.get("source") == "policy"
        n = len(self.rows)
        self.clips = []  # list of start indices
        step = CLIP_STRIDE
        for start in range(0, max(1, n - self.seq_len + 1), step):
            end = min(n, start + self.seq_len)
            has_good = any(
                is_good_row(self.rows[k], self.targets[k])
                for k in range(start, end)
            )
            has_bad = include_bad and any(
                is_bad_row(self.rows[k])
                for k in range(start, end)
            )
            if not (has_good or has_bad):
                continue
            has_coached = any(
                not self.rows[k].get("skip")
                and not self.rows[k].get("bad")
                and (
                    self.rows[k].get("edited")
                    or (is_policy and self.rows[k].get("teacher") is True)
                )
                for k in range(start, end)
            )
            repeat = coach_weight if has_coached else 1
            self.clips.extend([start] * max(1, int(repeat)))
        self.normal_clips = len(self.clips)

        def anchored(wanted):
            """Clip starts whose first `step` frames hold a wanted demonstration, including a run's tail."""
            return [
                start for start in range(0, n, step)
                if any(
                    wanted(i) and is_good_row(self.rows[i], self.targets[i])
                    for i in range(start, min(start + step, n))
                )
            ]

        self.focus_rows = set()
        if focus_tag or all_practice:
            practice = practice_rows(bookmarks, n, focus_tag)
            if focus_tag:
                self.focus_rows = practice
            self.clips.extend(anchored(practice.__contains__))
        self.focus_examples = len(self.clips) - self.normal_clips
        self.focus_indices = range(self.normal_clips, len(self.clips))
        if progress_weight:
            progress = (progress_rows(self.rows, self.schema.progress_events) if segment is None else
                        practice_rows([b for b in bookmarks if b.get("event") in self.schema.progress_events], n, None))
            self.clips.extend(anchored(progress.__contains__) * int(progress_weight))
        self.progress_examples = len(self.clips) - self.normal_clips - self.focus_examples
        if not self.clips:
            raise ValueError(
                f"{self.path} has no human-demonstrated frames. "
                "Add a human recording or correct actions in Studio."
            )
        self.ratio, self.frames = _load_ratio_and_frames(self.path, self.rows, self.size)
        self.states = torch.zeros(len(self.rows), int(gru_dim))

    def __len__(self):
        return len(self.clips)

    def frame(self, index):
        return self.frames[index]

    def __getitem__(self, idx):
        base_start = self.clips[idx]
        focused = bool(self.focus_rows) and idx in self.focus_indices
        n = len(self.rows)
        if self.augment and idx < self.normal_clips and n > self.seq_len:
            shift = int(torch.randint(-self.seq_len // 2, self.seq_len // 2 + 1, (1,)).item())
            start = max(0, min(n - self.seq_len, base_start + shift))
        else:
            start = base_start
        # Every clip has the same length: up to burn_in frames before `start`,
        # then the loss frames. Near the start of a run there is less to replay,
        # so the loss window is longer instead.
        first = max(0, start - self.burn_in)
        lead = start - first
        initial = self.states[first - 1].clone() if first > 0 else torch.zeros(self.states.shape[1])
        frames_list, hud_list, keys_list, aim_list = [], [], [], []
        oracle_list, known_list = [], []
        good_list, bad_list, index_list, rows_seen = [], [], [], []
        for offset in range(self.burn_in + self.seq_len):
            i = min(n - 1, first + offset)
            rows_seen.append(i)
            row = self.rows[i]
            frames_list.append(
                stack_u8([self.frame(max(0, i - back)) for back in self.memory])
            )
            hud_list.append(encode_hud(row.get("state"), len(self.state.inputs)))
            oracle, known = encode_state_targets(row.get("state_targets"), len(self.state.targets))
            oracle_list.append(oracle)
            # Oracle targets describe the game, not the player, so every real frame counts.
            known_list.append(known & (offset >= lead and first + offset < n))
            keys, aim = encode_target(self.targets[i], self.schema)
            keys_list.append(keys)
            aim_list.append(aim)
            is_pad = first + offset >= n
            index_list.append(-1 if is_pad else i)
            if (offset < lead or is_pad or row.get("skip")
                    or self.targets[i] is None or (focused and i not in self.focus_rows)):
                good_list.append(0.0)
                bad_list.append(0.0)
            elif row.get("bad"):
                good_list.append(0.0)
                bad_list.append(
                    1.0 if (self.include_bad and row.get("teacher") is False) else 0.0
                )
            elif row.get("teacher", True):
                good_list.append(1.0)
                bad_list.append(0.0)
            else:
                good_list.append(0.0)
                bad_list.append(0.0)
        return (
            torch.stack(frames_list),
            torch.stack(hud_list),
            torch.stack(keys_list),
            torch.stack(aim_list),
            torch.tensor(good_list, dtype=torch.float32),
            torch.tensor(bad_list, dtype=torch.float32),
            initial,
            torch.tensor(index_list),
            torch.tensor(self.run_id),
            self.sees[rows_seen],
            # Padding past a run's end repeats its last frame; don't score it twice.
            self.logged[rows_seen] & (torch.tensor(index_list) >= 0),
            torch.stack(oracle_list),
            torch.stack(known_list),
        )


@torch.no_grad()
def fill_states(model, dataset, device, chunk_size=64):
    """Run the GRU through a whole training run in order and store its state after each frame."""
    was_training = model.training
    model.eval()
    hidden = None
    rows = dataset.rows
    for start in range(0, len(rows), chunk_size):
        end = min(len(rows), start + chunk_size)
        frames = torch.stack(
            [stack_u8([dataset.frame(max(0, i - back)) for back in model.memory]) for i in range(start, end)]
        ).to(device).float().div_(255.0)
        hud = torch.stack([encode_hud(rows[i].get("state"), model.hud_dim) for i in range(start, end)]).to(device)
        out = model._run(frames.unsqueeze(0), hud=hud.unsqueeze(0), hidden=hidden)
        hidden = out["hidden"]
        dataset.states[start:end] = out["states"][0].float().cpu()
    model.train(was_training)


def jitter_batch(frames):
    """Fast GPU-side brightness/contrast jitter per sample/clip."""
    b = frames.shape[0]
    shape = (b,) + (1,) * (frames.ndim - 1)
    gain = 1.0 + (torch.rand(shape, device=frames.device) * 0.16 - 0.08)
    bias = torch.rand(shape, device=frames.device) * 0.12 - 0.06
    return (frames * gain + bias).clamp_(0.0, 1.0)

"""Training objective, held-out scoring, and block-bootstrap confidence intervals."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from policy.config import BOOTSTRAP_BLOCK, BOOTSTRAP_DRAWS, MOVE_WEIGHT, SEE_CLASSES
from action_schema import require_same_schema

# A non-movement key is a tag's signature when you press it in at least this
# share of that tag's bookmarks.
SIGNATURE_SHARE = 0.5
from policy.data import encode_hud, encode_state_targets, encode_target, is_good_row, stack_u8
from policy.model import heatmap_aim_loss, move_class


class Objective:
    """The loss on demonstrated frames. Training minimizes it and validation picks
    the saved epoch by it, so the epoch is chosen on what training optimizes."""

    def __init__(self, schema, pos_weight, aim_weight, grid, see_weight=0.0, see_pos_weight=None, *,
                 state_weight=0.0):
        # The movement keys hold the 9-way head's decision, not logits, so they're
        # scored by its own cross-entropy instead.
        self.move_columns = schema.movement_columns
        self.columns = [i for i in range(len(schema.actions)) if i not in self.move_columns]
        self.key_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight[self.columns], reduction="mean")
        self.aim_weight = aim_weight
        self.grid = grid
        self.see_weight = float(see_weight)
        self.see_pos_weight = see_pos_weight
        self.state_weight = float(state_weight)

    def demonstrated_parts(self, out, keys, aim, mask):
        """The demonstrated loss split into its weighted terms: keys, move, aim. They sum to it."""
        actual = keys[mask]
        parts = {}
        if self.columns:
            logits = out["keys"].float()[mask][:, self.columns]
            parts["keys"] = self.key_bce(logits, actual[:, self.columns]).mean()
        if self.move_columns:
            taken = move_class(actual, self.move_columns)
            parts["move"] = MOVE_WEIGHT * F.cross_entropy(out["move_logits"].float()[mask], taken)
        if self.aim_weight:
            ce, offset_loss = heatmap_aim_loss(out["aim_logits"][mask], out["aim_offsets"][mask], aim[mask], self.grid)
            # The default aim weight of 4 weighs cross-entropy + offset 1:1 with keys.
            parts["aim"] = 0.25 * self.aim_weight * (ce + offset_loss)
        return parts

    def seeing(self, out, sees, logged):
        """Cross-entropy of the seeing head against the logged object cells, on frames that logged them.

        Every frame counts, demonstrated or not: what is on screen doesn't depend
        on who was playing.
        """
        if self.see_weight <= 0 or not logged.any() or out.get("see_logits") is None:
            return None
        logits = out["see_logits"].float()[logged]
        weight = None if self.see_pos_weight is None else self.see_pos_weight.view(1, -1, 1, 1)
        loss = F.binary_cross_entropy_with_logits(logits, sees[logged].float(), pos_weight=weight)
        return self.see_weight * loss


    def state_targets(self, out, values, known):
        """Smooth L1 toward the recorded oracle values on frames that define them.

        Like seeing, every frame counts whoever was playing: the values describe the game.
        """
        if self.state_weight <= 0 or out.get("state_targets") is None or not known.any():
            return None
        predicted = out["state_targets"].float()[known]
        return self.state_weight * F.smooth_l1_loss(predicted, values.float()[known], beta=0.1)


class LossMeter:
    """Frame-weighted means of the loss terms over an epoch (training) or the valid runs.

    Each term is a batch mean; weighting it by the frames it averaged over makes
    the result the mean over every frame, however the frames were batched. The
    total is the sum of the terms' means, as the objective sums them. Sums stay
    on the device until read, so training doesn't wait on the GPU each step.
    """

    PARTS = ("keys", "move", "aim", "see")

    def __init__(self):
        self.sums = {}
        self.frames = {}

    def add(self, name, value, frames):
        value = value.detach().float() if torch.is_tensor(value) else float(value)
        self.sums[name] = self.sums.get(name, 0.0) + value * frames
        self.frames[name] = self.frames.get(name, 0) + frames

    def add_demonstrated(self, parts, frames):
        for name, value in parts.items():
            self.add(name, value, frames)

    def parts(self):
        """{term: mean} for the terms that saw any frames, in a fixed order."""
        out = {}
        for name in sorted(self.sums, key=lambda n: (self.PARTS.index(n) if n in self.PARTS else len(self.PARTS), n)):
            frames = float(self.frames[name])
            if frames > 0:
                out[name] = float(self.sums[name]) / frames
        return out

    def total(self):
        parts = self.parts()
        return sum(parts.values()) if parts else float("inf")


def loss_text(train=None, valid=None):
    """The epoch line's loss part: "loss train 1.234 (keys 0.5 move 0.3 aim 0.4) valid 1.456 (...)".

    Either side is left out when it's missing or not finite; "" when both are.
    """
    sides = []
    for side, parts in (("train", train), ("valid", valid)):
        if not parts or not all(np.isfinite(v) for v in parts.values()):
            continue
        detail = " ".join(f"{name} {value:.4f}" for name, value in parts.items())
        sides.append(f"{side} {sum(parts.values()):.4f} ({detail})")
    return "loss " + " ".join(sides) if sides else ""


class Score:
    """Key, movement and aim scores over one or more held-out runs, frame by frame."""

    def __init__(self, loss, frames, tagged, events=None, seen=None, loss_parts=None, *, has_movement=True):
        self.loss = loss
        self.has_movement = has_movement
        # term -> frame-weighted mean (keys, move, aim, and see when logged); sums to loss.
        self.loss_parts = loss_parts or {}
        # class -> [cells found, cells marked, cells with the object] on frames
        # with logged positions, or {} when no held-out run logged any.
        self.seen = seen or {}
        # Columns: run, then hits, predicted, demonstrated (all keys), the same for
        # movement, aim error, then the frame's 5-second block within its run.
        self.frames = frames
        self.tagged = tagged
        # tag -> [(key, events you pressed it in, events the model did too,
        #          your press rate outside the tag, the model's)]
        self.events = events or {}

    @staticmethod
    def _metrics(totals, count):
        # Plain floats: numpy numbers in a checkpoint's training record make
        # torch.load(weights_only=True) refuse the whole file.
        hits, pred, demo, m_hits, m_pred, m_demo, aim = (float(x) for x in totals)
        return (
            2 * hits / max(1.0, pred + demo),
            2 * m_hits / max(1.0, m_pred + m_demo),
            100 * aim / (2 * max(1, int(count))),
        )

    @property
    def metrics(self):
        if not len(self.frames):
            return 0.0, 0.0, 0.0
        return self._metrics(self.frames[:, 1:-1].sum(0), len(self.frames))

    f1 = property(lambda self: self.metrics[0])
    aim_pct = property(lambda self: self.metrics[2])

    @property
    def summary(self):
        f1, move_f1, aim_pct = self.metrics
        movement = f" (move {move_f1:.2f})" if self.has_movement else ""
        text = f"key F1 {f1:.2f}{movement} | mean aim error {aim_pct:.1f}%"
        if self.seen:
            parts = [f"{name} {f:.2f}" for name, f in self.see_f1.items()]
            text += " | sees " + " ".join(parts)
        for tag, (count, exact_move, error) in sorted(self.tagged.items()):
            if count:
                movement = f" movement match {100 * exact_move / count:.0f}%," if self.has_movement else ""
                text += f" | [{tag}] {count} frames,{movement} aim error {50 * error / count:.1f}%"
            else:
                text += f" | [{tag}] 0 eligible frames"
            for key, shown, hit, yours, its in self.events.get(tag, ()):
                text += (f" | [{tag}] {key} in {hit}/{shown} events,"
                         f" outside {100 * its:.1f}% (you {100 * yours:.1f}%)")
        return text

    @property
    def see_f1(self):
        """Per class: F1 of the cells the seeing head marks against where the objects are."""
        return {
            name: 2 * found / max(1, marked + actual)
            for name, (found, marked, actual) in self.seen.items()
            if marked or actual
        }

    def intervals(self, level=0.9, seed=0):
        """Ranges for (key F1, move F1, aim error) from a block bootstrap, or None if too few frames."""
        blocks = {}
        for row in self.frames:
            blocks.setdefault((int(row[0]), int(row[-1])), []).append(row[1:-1])
        sums = np.array([np.sum(rows, axis=0) for rows in blocks.values()])
        counts = np.array([len(rows) for rows in blocks.values()])
        if len(sums) < 4:
            return None
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(BOOTSTRAP_DRAWS):
            pick = rng.integers(0, len(sums), len(sums))
            draws.append(self._metrics(sums[pick].sum(0), counts[pick].sum()))
        lo, hi = np.quantile(np.array(draws), [(1 - level) / 2, (1 + level) / 2], axis=0)
        return list(zip(lo.tolist(), hi.tolist()))

    def decision(self, weights):
        """The pick score: weighted movement F1 + other-keys F1 - aim error in percent."""
        if not len(self.frames):
            return float("-inf")
        hits, pred, demo, m_hits, m_pred, m_demo, aim = (float(x) for x in self.frames[:, 1:-1].sum(0))
        other_f1 = 2 * (hits - m_hits) / max(1.0, (pred - m_pred) + (demo - m_demo))
        _, move_f1, aim_pct = self.metrics
        return weights["move"] * move_f1 + weights["keys"] * other_f1 - weights["aim"] * aim_pct

    def report(self):
        f1, move_f1, aim_pct = self.metrics
        ranges = self.intervals()
        if ranges is None:
            return self.summary + " (too few frames for a range)"
        (f_lo, f_hi), (m_lo, m_hi), (a_lo, a_hi) = ranges
        movement = f" (move {move_f1:.2f} [{m_lo:.2f}-{m_hi:.2f}])" if self.has_movement else ""
        text = (f"key F1 {f1:.2f} [{f_lo:.2f}-{f_hi:.2f}]{movement}"
                f" | mean aim error {aim_pct:.1f}% [{a_lo:.1f}-{a_hi:.1f}]  (90% ranges, {len(self.frames)} frames)")
        if self.seen:
            text += " | sees " + " ".join(f"{name} {f:.2f}" for name, f in self.see_f1.items())
        return text


@torch.inference_mode()
def evaluate_session(model, valid_datasets, device, objective=None, chunk_size=64):
    """Score held-out runs in order, each from an empty memory like a fresh game."""
    if isinstance(valid_datasets, Dataset):
        valid_datasets = [valid_datasets]
    model.eval()
    schema = model.schema
    move_columns = list(schema.movement_columns)
    memory = model.memory
    hud_dim = model.hud_dim
    meter = LossMeter()
    frames_out = []
    tagged = {tag: [0, 0, 0.0] for ds in valid_datasets for tags in ds.tags for tag in tags}
    # Per run: which keys the model pressed and you pressed on each scored frame.
    pressed = []
    seen = np.zeros((len(SEE_CLASSES), 3), dtype=np.int64)
    any_logged = False
    for run_index, ds in enumerate(valid_datasets):
        require_same_schema(ds.schema, schema, ds.path)
        rows = ds.rows
        n = len(rows)
        hidden = None
        scored = np.zeros(n, dtype=bool)
        model_keys = np.zeros((n, len(schema.actions)), dtype=bool)
        your_keys = np.zeros((n, len(schema.actions)), dtype=bool)
        pressed.append((ds, scored, model_keys, your_keys))
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            frames = torch.stack(
                [stack_u8([ds.frame(max(0, i - back)) for back in memory]) for i in range(start, end)]
            ).to(device, non_blocking=True).float().div_(255.0)
            hud = torch.stack([encode_hud(rows[i].get("state"), hud_dim) for i in range(start, end)]).to(device)
            out = model._run(frames.unsqueeze(0), hud=hud.unsqueeze(0), hidden=hidden)
            hidden = out["hidden"]
            out = {k: v[0] for k, v in out.items() if k != "hidden" and v is not None}
            if objective is not None and out.get("state_targets") is not None:
                count = getattr(model, "state_target_count", 0)
                pairs = [encode_state_targets(rows[i].get("state_targets"), count) for i in range(start, end)]
                known = torch.stack([k for _, k in pairs]).to(device)
                oracle_loss = objective.state_targets(
                    out, torch.stack([v for v, _ in pairs]).to(device), known)
                if oracle_loss is not None:
                    meter.add("state", oracle_loss, int(known.any(dim=-1).sum()))
            logged = ds.logged[start:end]
            if logged.any() and out.get("see_logits") is not None:
                any_logged = True
                if objective is not None:
                    seeing = objective.seeing(out, ds.sees[start:end].to(device), logged.to(device))
                    if seeing is not None:
                        meter.add("see", seeing, int(logged.sum()))
                marked = (out["see_logits"].float() > 0).cpu()[logged]
                actual = ds.sees[start:end][logged]
                seen[:, 0] += (marked & actual).sum(dim=(0, 2, 3)).numpy()
                seen[:, 1] += marked.sum(dim=(0, 2, 3)).numpy()
                seen[:, 2] += actual.sum(dim=(0, 2, 3)).numpy()
            eligible = [is_good_row(rows[i], ds.targets[i]) for i in range(start, end)]
            if not any(eligible):
                continue
            encoded = [encode_target(ds.targets[i], schema) for i in range(start, end)]
            keys = torch.stack([k for k, _ in encoded]).to(device)
            aim = torch.stack([a for _, a in encoded]).to(device)
            mask = torch.tensor(eligible, device=device)
            if objective is not None:
                meter.add_demonstrated(objective.demonstrated_parts(out, keys, aim, mask), int(mask.sum()))
            chosen = (out["keys"].float() > 0).cpu()
            coords = out["aim"].float().cpu()
            keys, aim = keys.cpu(), aim.cpu()
            for offset, i in enumerate(range(start, end)):
                if not eligible[offset]:
                    continue
                want = keys[offset].bool()
                got = chosen[offset]
                scored[i] = True
                model_keys[i] = got.numpy()
                your_keys[i] = want.numpy()
                got_move, want_move = got[move_columns], want[move_columns]
                error = (coords[offset] - aim[offset]).abs().sum().item()
                frames_out.append([
                    run_index,
                    (got & want).sum().item(), got.sum().item(), want.sum().item(),
                    (got_move & want_move).sum().item(), got_move.sum().item(), want_move.sum().item(),
                    error,
                    i // BOOTSTRAP_BLOCK,
                ])
                for tag in ds.tags[i]:
                    totals = tagged[tag]
                    totals[0] += 1
                    totals[1] += int(bool(move_columns) and torch.equal(got_move, want_move))
                    totals[2] += error
    seen = {name: [int(x) for x in seen[c]] for c, name in enumerate(SEE_CLASSES)} if any_logged else {}
    return Score(meter.total(), np.array(frames_out, dtype=np.float64).reshape(-1, 9), tagged, tag_events(pressed), seen,
                 loss_parts=meter.parts(), has_movement=bool(move_columns))


def tag_events(pressed):
    """Event-level key scores per bookmark tag.

    A tagged moment is one bookmark's stretch of frames. For each tag's signature
    keys, count the moments where you pressed the key and how many of those the
    model pressed it in too, at least once anywhere in the stretch. Outside the
    tag, compare how often each of you presses it, which catches a model that
    only scores well by pressing it all the time.
    """
    if not pressed:
        return {}
    schema = pressed[0][0].schema
    tags = sorted({tag for ds, *_ in pressed for frame in ds.tags for tag in frame})
    events = {}
    for tag in tags:
        moments = []  # (model pressed per key, you pressed per key) for each stretch
        outside = [np.zeros(len(schema.actions)), np.zeros(len(schema.actions)), 0]
        for ds, scored, model_keys, your_keys in pressed:
            inside = np.array([tag in frame for frame in ds.tags], dtype=bool)
            for bookmark in ds.bookmarks:
                if bookmark["tag"] != tag:
                    continue
                start, end = max(0, bookmark["start"]), bookmark["end"] + 1
                if end <= start:
                    continue
                frames = scored[start:end]
                if frames.any():
                    moments.append((model_keys[start:end][frames].any(0), your_keys[start:end][frames].any(0)))
            rest = scored & ~inside
            outside[0] += your_keys[rest].sum(0)
            outside[1] += model_keys[rest].sum(0)
            outside[2] += int(rest.sum())
        if not moments:
            continue
        model_hit = np.array([m for m, _ in moments])
        you_hit = np.array([y for _, y in moments])
        rows = []
        for k, key in enumerate(schema.actions):
            shown = int(you_hit[:, k].sum())
            if key in schema.movement or shown < SIGNATURE_SHARE * len(moments) or not shown:
                continue
            count = max(1, outside[2])
            rows.append((key, shown, int((you_hit[:, k] & model_hit[:, k]).sum()),
                         float(outside[0][k] / count), float(outside[1][k] / count)))
        if rows:
            events[tag] = rows
    return events

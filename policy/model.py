"""Visual-recurrent policy network, inference wrapper, and checkpoint loader."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from policy.config import (
    AIM_KEY_DIM,
    AIM_SHARED_GRAD,
    AIM_SIGMA,
    DEFAULT_VISION_RESOLUTION,
    FORMAT,
    LARGE_SIZE,
    MEMORY_PRESETS,
    SEE_CLASSES,
    SIZE,
    STATE_ONLY_SIZE,
    STILL,
    VISION_RESOLUTIONS,
    VISION_STRIDE,
    WIDTH_PRESETS,
    best_device,
)
from policy.data import History, encode_hud
from action_schema import DEFAULT_SCHEMA, HUD_KEYS, ActionSchema


class SpatialSoftmax(nn.Module):
    """Turn each feature map channel into an expected (x, y) screen coordinate."""

    def __init__(self, height, width):
        super().__init__()
        ys = torch.linspace(0.0, 1.0, height)
        xs = torch.linspace(0.0, 1.0, width)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, 1, -1))
        self.register_buffer("grid_y", grid_y.reshape(1, 1, -1))
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(self, features):
        b, c, h, w = features.shape
        temp = self.log_temp.exp().clamp(0.1, 10.0)
        weights = F.softmax(features.reshape(b, c, h * w) / temp, dim=-1)
        ex = (weights * self.grid_x).sum(dim=-1)
        ey = (weights * self.grid_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)


class Player(nn.Module):
    """CoordConv + Spatial Softmax (with sharp logit head) + Max/Mean Pool + HUD + GRU.

    Movement is one of 9 directions. Aim is a heatmap over the vision grid
    (the GRU state picks among visible features, plus an offset inside the chosen
    cell): a single regressed point would average between two good targets, while
    a heatmap keeps both and aims at the likelier one.

    With `pixels=False` the model never looks at the picture: it reads only the
    integration's recorded state, and scores the same aim grid from memory alone.
    """

    def __init__(self, hud_dim=len(HUD_KEYS), memory=MEMORY_PRESETS["2f"], width="medium", gru_dim=128, *,
                 schema=DEFAULT_SCHEMA, vision_resolution=DEFAULT_VISION_RESOLUTION, state_targets=0, pixels=True):
        super().__init__()
        if vision_resolution not in VISION_RESOLUTIONS:
            raise ValueError(f"Unknown vision resolution {vision_resolution!r}.")
        if not pixels and hud_dim <= 0:
            raise ValueError("A model without vision needs recorded state inputs.")
        self.pixels = bool(pixels)
        self.vision_resolution = vision_resolution
        self.size, (w, h) = VISION_RESOLUTIONS[vision_resolution]
        if not self.pixels:
            # Frames still pace the clips; keep them tiny since nothing reads them.
            self.size = STATE_ONLY_SIZE
        self.schema = schema
        self.move_columns = schema.movement_columns
        self.hud_dim = hud_dim
        self.memory = tuple(memory)
        self.width = width
        self.gru_dim = int(gru_dim)
        c1, c2 = WIDTH_PRESETS[width]
        self.grid = (h // VISION_STRIDE, w // VISION_STRIDE)
        ys = torch.linspace(-1.0, 1.0, h)
        xs = torch.linspace(-1.0, 1.0, w)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coords", torch.stack([grid_x, grid_y]).unsqueeze(0))
        if not self.pixels:
            self._build_state_only(hud_dim, schema, state_targets)
            return
        self.vision = nn.Sequential(
            nn.Conv2d(3 * len(self.memory) + 2, c1, 5, stride=2, padding=2),
            nn.GroupNorm(8, c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, 3, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
            nn.Conv2d(c2, c2, 3, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
            nn.Conv2d(c2, c2, 3, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(),
        )
        self.spatial = SpatialSoftmax(*self.grid)
        # Unbounded 1x1 conv logits so SpatialSoftmax can peak sharply on visually salient regions.
        self.keypoint_conv = nn.Conv2d(c2, 32, 1)
        vision_dim = 32 * 2 + c2 * 2  # 32 (x,y) keypoints + max-pool + mean-pool
        self.hud_net = (
            nn.Sequential(nn.Linear(hud_dim, 64), nn.SiLU()) if hud_dim > 0 else None
        )
        feat_dim = vision_dim + (64 if hud_dim > 0 else 0)
        self.gru = nn.GRU(feat_dim, self.gru_dim, batch_first=True) if self.gru_dim > 0 else None
        head_in = self.gru_dim if self.gru is not None else feat_dim
        self._build_heads(head_in, schema, state_targets)
        # Each aim cell scores as (what the memory is looking for) . (what is there),
        # plus a bottom-up saliency term.
        self.aim_query = nn.Linear(head_in, AIM_KEY_DIM)
        self.aim_keys = nn.Conv2d(c2, AIM_KEY_DIM, 1)
        self.aim_saliency = nn.Conv2d(c2, 1, 1)
        self.aim_offset_map = nn.Conv2d(c2, 2, 1)
        self.aim_offset_ctx = nn.Linear(head_in, 2)
        # Training-only: which grid cells hold each SEE_CLASSES object. Play never
        # reads it; its loss teaches the vision layers to notice those objects.
        self.sees = nn.Conv2d(c2, len(SEE_CLASSES), 1)

    def _build_state_only(self, hud_dim, schema, state_targets):
        self.vision = None
        self.hud_net = nn.Sequential(nn.Linear(hud_dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.gru = nn.GRU(256, self.gru_dim, batch_first=True) if self.gru_dim > 0 else None
        head_in = self.gru_dim if self.gru is not None else 256
        self._build_heads(head_in, schema, state_targets)
        cells = self.grid[0] * self.grid[1]
        self.aim_cells = nn.Linear(head_in, cells)
        self.aim_cell_offsets = nn.Linear(head_in, cells * 2)
        self.sees = None

    def _build_heads(self, head_in, schema, state_targets):
        self.keyboard = nn.Sequential(
            nn.Linear(head_in, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, len(schema.actions)),
        )
        self.movement = nn.Sequential(
            nn.Linear(head_in, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 9),
        ) if self.move_columns else None
        # Which of up, left, down, right each class holds.
        table = torch.zeros(9, 4, dtype=torch.bool)
        for c in range(9):
            dx, dy = c % 3 - 1, c // 3 - 1
            table[c] = torch.tensor([dy < 0, dx < 0, dy > 0, dx > 0])
        self.register_buffer("move_table", table, persistent=False)
        # Training-only: predicts an integration's recorded oracle values (state targets)
        # from memory. Play never reads it; its loss shapes what the memory tracks.
        self.state_target_count = int(state_targets)
        self.state_head = nn.Sequential(
            nn.Linear(head_in, 128), nn.SiLU(), nn.Linear(128, self.state_target_count),
        ) if self.state_target_count else None

    def _encode_steps(self, frames, hud=None):
        if not self.pixels:
            if hud is None:
                hud = encode_hud(None, self.hud_dim).to(frames.device, frames.dtype).expand(frames.shape[0], -1)
            return self.hud_net(hud), None
        coords = self.coords
        if frames.shape[-2:] == coords.shape[-2:]:
            maps = self.vision(torch.cat([frames, coords.expand(frames.shape[0], -1, -1, -1)], dim=1))
        else:
            height, width = frames.shape[-2:]
            if (width, height) != LARGE_SIZE:
                raise ValueError(f"Unsupported input dimensions {(width, height)}.")
            coords = F.interpolate(coords, size=(height, width), mode="bilinear", align_corners=True)
            inputs = torch.cat([frames, coords.expand(frames.shape[0], -1, -1, -1)], dim=1)
            # See the native pixels with the first filters, then match the existing
            # feature map size so the recurrent and action heads can reuse their weights.
            maps = F.avg_pool2d(self.vision[0](inputs), 2)
            for layer in list(self.vision)[1:]:
                maps = layer(maps)
        parts = [
            self.spatial(self.keypoint_conv(maps)),
            maps.amax(dim=(2, 3)),
            maps.mean(dim=(2, 3)),
        ]
        if self.hud_net is not None:
            if getattr(self, "pixels_only", False):
                hud = None
            if hud is None:
                hud = encode_hud(None, self.hud_dim).to(frames.device, frames.dtype).expand(frames.shape[0], -1)
            parts.append(self.hud_net(hud))
        return torch.cat(parts, dim=-1), maps

    def _aim_heatmap(self, ctx, maps):
        """Cell logits [N, H*W] and in-cell offsets [N, H*W, 2]."""
        if maps is None:
            return self.aim_cells(ctx), self.aim_cell_offsets(ctx).reshape(ctx.shape[0], -1, 2).sigmoid()
        query = self.aim_query(ctx)
        keys = self.aim_keys(maps).flatten(2)
        logits = (query.unsqueeze(1) @ keys).squeeze(1) / math.sqrt(keys.shape[1])
        logits = logits + self.aim_saliency(maps).flatten(1)
        offsets = (
            self.aim_offset_map(maps).flatten(2).transpose(1, 2)
            + self.aim_offset_ctx(ctx).unsqueeze(1)
        ).sigmoid()
        return logits, offsets

    def aim_point(self, cells, offsets):
        offset = offsets.gather(-2, cells[..., None, None].expand(*cells.shape, 1, 2)).squeeze(-2)
        gh, gw = self.grid
        return torch.stack(
            [((cells % gw).to(offset.dtype) + offset[..., 0]) / gw,
             ((cells // gw).to(offset.dtype) + offset[..., 1]) / gh],
            dim=-1,
        )

    def _run(self, frames, hud=None, hidden=None, *, include_seeing=True, decode=True):
        """Everything the heads produce. Frames are [B, T, C, H, W] or [B, C, H, W].

        "states" is the GRU output after each step, which for a one-layer GRU is
        the hidden state itself, so training can store it and resume from it.
        """
        seq = frames.ndim == 5
        b, t = (frames.shape[0], frames.shape[1]) if seq else (frames.shape[0], 1)
        flat_f = frames.reshape(b * t, *frames.shape[-3:])
        flat_h = hud.reshape(b * t, -1) if hud is not None else None
        feat, maps = self._encode_steps(flat_f, flat_h)
        feat = feat.reshape(b, t, -1)
        next_hidden = hidden
        if self.gru is not None:
            feat, next_hidden = self.gru(feat, hidden)
        out = {
            "keys": self.keyboard(feat),
            "hidden": next_hidden,
            "states": feat if self.gru is not None else None,
        }
        if self.movement is not None:
            move_logits = self.movement(feat)
            out["move_logits"] = move_logits
        if self.movement is not None and decode:
            # Decide in two steps: move at all, then which way. Taking the single
            # likeliest class would favor standing still, the one class that isn't
            # split eight ways, even when moving somewhere is more likely overall.
            probs = move_logits.float().softmax(dim=-1)
            ways = probs.clone()
            ways[..., STILL] = -1.0
            choice = torch.where(probs[..., STILL] >= 0.5, STILL, ways.argmax(dim=-1))
            # Write the decision into the movement keys as a firm yes/no, so play,
            # replay and scoring read movement as keys.
            held = self.move_table[choice]
            firm = torch.where(held, 20.0, -20.0).to(out["keys"].dtype)
            keys = out["keys"].clone()
            keys[..., self.move_columns] = firm
            out["keys"] = keys
        logits, offsets = self._aim_heatmap(
            scale_grad(feat.reshape(b * t, -1), AIM_SHARED_GRAD),
            scale_grad(maps, AIM_SHARED_GRAD) if maps is not None else None,
        )
        out["aim_logits"] = logits.reshape(b, t, -1)
        out["aim_offsets"] = offsets.reshape(b, t, -1, 2)
        if decode:
            out["aim"] = self.aim_point(logits.argmax(dim=-1), offsets).reshape(b, t, 2)
        if include_seeing and maps is not None:
            out["see_logits"] = self.sees(maps).reshape(b, t, len(SEE_CLASSES), *self.grid)
        if include_seeing and self.state_head is not None:
            out["state_targets"] = self.state_head(feat)
        if not seq:
            for name in ("keys", "states", "move_logits", "aim_logits", "aim_offsets", "aim", "see_logits",
                         "state_targets"):
                if out.get(name) is not None:
                    out[name] = out[name].squeeze(1)
        return out

    def forward(self, frames, hud=None, hidden=None, return_hidden=False):
        out = self._run(frames, hud, hidden, include_seeing=False)
        if return_hidden:
            return out["keys"], out["aim"], out["hidden"]
        return out["keys"], out["aim"]


def move_class(keys, columns):
    """The 9-way movement class of action vectors; opposite keys cancel."""
    up, left, down, right = (keys[..., c] > 0.5 for c in columns)
    dx = right.long() - left.long()
    dy = down.long() - up.long()
    return (dy + 1) * 3 + (dx + 1)


def scale_grad(x, scale):
    """x unchanged going forward; its gradient multiplied by `scale` going back."""
    return x * scale + x.detach() * (1.0 - scale)


def heatmap_aim_loss(logits, offsets, target, grid):
    """Cross-entropy toward a soft blob around the demonstrated aim, plus the in-cell offset.

    logits [N, H*W], offsets [N, H*W, 2], target [N, 2] as fractions of the picture.
    """
    gh, gw = grid
    gx = target[:, 0].clamp(0.0, 1.0 - 1e-6) * gw
    gy = target[:, 1].clamp(0.0, 1.0 - 1e-6) * gh
    xs = torch.arange(gw, device=target.device, dtype=target.dtype) + 0.5
    ys = torch.arange(gh, device=target.device, dtype=target.dtype) + 0.5
    d2 = (xs[None, None, :] - gx[:, None, None]) ** 2 + (ys[None, :, None] - gy[:, None, None]) ** 2
    # Keep the target width in viewport coordinates when refining the grid.
    sigma = AIM_SIGMA * gw / (SIZE[0] // VISION_STRIDE)
    soft = torch.softmax(-d2.flatten(1) / (2 * sigma ** 2), dim=-1)
    ce = -(soft * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
    cx, cy = gx.floor(), gy.floor()
    cell = (cy * gw + cx).long()
    chosen = offsets.gather(1, cell[:, None, None].expand(-1, 1, 2)).squeeze(1)
    offset_loss = F.smooth_l1_loss(chosen.float(), torch.stack([gx - cx, gy - cy], dim=-1), beta=0.05)
    return ce, offset_loss


def _decode_action(logits, aim, threshold, actions):
    t = min(max(float(threshold), 0.01), 0.99)
    cutoff = math.log(t / (1.0 - t))
    keys = [k for k, v in zip(actions, logits[0].cpu()) if v.item() > cutoff]
    return keys, aim[0].cpu().tolist()


class PolicyState:
    """Stateful wrapper for live play & replay (visual history + GRU hidden)."""

    def __init__(self, model):
        self.model = model
        self.reset_memory()

    def reset_memory(self):
        self.history = History(size=self.model.size, memory=self.model.memory)
        self.hidden = None
        self.last = None  # (key logits, aim) from the latest picture, for proposal()

    def _inputs(self, frame, hud):
        frames = self.history.push(frame)
        device = next(self.model.parameters()).device
        hud_t = encode_hud(hud, self.model.hud_dim).unsqueeze(0).to(device)
        return frames.unsqueeze(0).to(device), hud_t

    def _forward(self, frame, hud):
        frames, hud_t = self._inputs(frame, hud)
        logits, aim, self.hidden = self.model(
            frames,
            hud=hud_t,
            hidden=self.hidden,
            return_hidden=True,
        )
        self.last = (logits, aim)
        return logits, aim

    @torch.inference_mode()
    def step(self, frame, hud=None, threshold=0.5):
        logits, aim = self._forward(frame, hud)
        return _decode_action(logits, aim, threshold, self.model.schema.actions)

    @torch.inference_mode()
    def observe_human(self, frame, keys, aim, hud=None):
        """Keep visual & GRU memory synced while the human is coaching.

        The network still runs on every coached picture, so proposal() can say what
        it would have done; nothing it proposes here is sent to the game.
        """
        self._forward(frame, hud)

    def proposal(self, threshold=0.5):
        """What the network itself chose for the latest picture.

        (keys, aim, probs): probs maps each key it decides on its own to its
        probability. Movement keys are left out, as movement is one 9-way choice
        that is written into the key logits as a firm yes or no.
        """
        if self.last is None:
            return None
        logits, aim = self.last
        keys, aim = _decode_action(logits, aim, threshold, self.model.schema.actions)
        values = torch.sigmoid(logits[0].float()).cpu().tolist()
        probs = {k: p for c, (k, p) in enumerate(zip(self.model.schema.actions, values)) if c not in self.model.move_columns}
        return keys, aim, probs

    @torch.inference_mode()
    def sample(self, frame, hud=None, threshold=0.5, *, generator=None):
        """Draw live inputs from the learned movement, button and aim distributions."""
        frames, hud_t = self._inputs(frame, hud)
        out = self.model._run(frames, hud_t, self.hidden, include_seeing=False, decode=False)
        self.hidden = out["hidden"]
        self.last = None
        t = min(max(float(threshold), 0.01), 0.99)
        cutoff = math.log(t / (1.0 - t))
        button_probs = (out["keys"][0].float().cpu() - cutoff).sigmoid()
        held = torch.bernoulli(button_probs, generator=generator).bool()
        movement = self.model.move_columns
        if movement:
            move = torch.multinomial(out["move_logits"][0].float().cpu().softmax(0), 1, generator=generator).item()
            held[list(movement)] = self.model.move_table[move].cpu()
        aim_cell = torch.multinomial(out["aim_logits"][0].float().cpu().softmax(0), 1, generator=generator)
        aim = self.model.aim_point(aim_cell, out["aim_offsets"].float().cpu())[0].tolist()
        keys = [key for key, pressed in zip(self.model.schema.actions, held.tolist()) if pressed]
        probs = {key: p for i, (key, p) in enumerate(zip(self.model.schema.actions, button_probs.tolist()))
                 if i not in movement}
        return keys, aim, probs


@torch.inference_mode()
def action(model, frames, threshold=0.5, hud=None):
    device = next(model.parameters()).device
    hud_t = encode_hud(hud, model.hud_dim).unsqueeze(0).to(device)
    key_logits, aim = model(frames.unsqueeze(0).to(device), hud=hud_t)
    return _decode_action(key_logits, aim, threshold, model.schema.actions)


def checkpoint_schema(state):
    fmt = state.get("format")
    if fmt not in (7, FORMAT) or state.get("aim_head") != "heatmap":
        raise ValueError(f"Unsupported model format {fmt}. Train a new model.")
    schema = DEFAULT_SCHEMA if fmt == 7 else ActionSchema.from_dict(state.get("action_schema"))
    move_head = "nine" if schema.movement else "none"
    if state.get("keys") != list(schema.actions) or state.get("move_head") != move_head:
        raise ValueError("The checkpoint heads do not match its action schema.")
    if any(k in state for k in ("progression_policy", "reward_policy")) or any(
        entry.get("see_frames", 0) and entry.get("see_weight", 0) for entry in state.get("training_history", [])
    ):
        raise ValueError("Choose a demonstration-only checkpoint.")
    if state.get("hud_keys") != state.get("state_inputs", list(HUD_KEYS)):
        raise ValueError("This checkpoint needs a different HUD layout. Train a new model.")
    return schema


def checkpoint_state(state):
    """The numeric state inputs and oracle targets a checkpoint was trained with."""
    from sessions import StateSpec

    return StateSpec(state.get("state_inputs", ()), state.get("state_targets", ()))


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    try:
        schema = checkpoint_schema(state)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    size = tuple(state.get("size", SIZE))
    pixels = state.get("pixels", True)
    resolution = state.get("vision_resolution", f"{size[0]}x{size[1]}" if len(size) == 2 else None)
    expected = VISION_RESOLUTIONS[resolution][0] if pixels and resolution in VISION_RESOLUTIONS else STATE_ONLY_SIZE
    if resolution not in VISION_RESOLUTIONS or expected != size:
        raise ValueError(f"Unsupported vision resolution {resolution!r} for input size {size} in {path}.")
    model = Player(
        hud_dim=len(state["hud_keys"]),
        memory=tuple(state["memory"]),
        width=state["width"],
        gru_dim=int(state["gru_dim"]),
        schema=schema,
        vision_resolution=resolution,
        state_targets=len(state.get("state_targets", ())),
        pixels=pixels,
    )
    # Every weight must match exactly. A loose load leaves unmatched layers at their
    # random starting values and the model plays badly without saying why.
    result = model.load_state_dict(state["weights"], strict=False)
    # Models from before the seeing head lack it. Play never uses it, and training
    # from such a model starts it fresh, so only those weights may be missing.
    missing = [k for k in result.missing_keys if not k.startswith("sees.")]
    if missing or result.unexpected_keys:
        problems = []
        if missing:
            problems.append("missing " + ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""))
        if result.unexpected_keys:
            problems.append("unexpected " + ", ".join(result.unexpected_keys[:6])
                            + (" ..." if len(result.unexpected_keys) > 6 else ""))
        raise ValueError(
            f"{path} doesn't match the network this code builds for it "
            f"({'; '.join(problems)}). Train a new model."
        )
    model.pixels_only = state.get("pixels_only", False)
    model.state_spec = checkpoint_state(state)
    model.adapter_data = state.get("adapters", {})
    model.ratio = state["ratio"]
    model.revision = int(state.get("revision", 1))
    model.training_history = state.get("training_history") or [{
        "revision": model.revision,
        "sessions": state.get("sessions", []),
        "parent": state.get("parent"),
    }]
    model.to(best_device())
    return model.eval()

"""Training loop, batch stepping, and checkpoint saving."""

from datetime import datetime, timezone
import json
import math
from pathlib import Path, PureWindowsPath
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, WeightedRandomSampler

from action_schema import FPS, HUD_KEYS, require_same_schema
from clean_data import human_clips
from policy.config import (
    AIM_SHARED_GRAD,
    CLIP_STRIDE,
    DEFAULT_VISION_RESOLUTION,
    train_defaults,
    FORMAT,
    LABELS,
    MEMORY_PRESETS,
    PICK_WEIGHTS,
    PROGRESS_SECONDS,
    PROGRESS_WEIGHT,
    SEE_CLASSES,
    SEE_WEIGHT,
    SIZE,
    best_device,
    epochs_for,
    finish_flag,
    parse_pick,
    same_ratio,
)
from policy.data import (
    Examples,
    SequenceExamples,
    fill_states,
    is_good_row,
    jitter_batch,
)
from policy.eval import LossMeter, Objective, evaluate_session, loss_text
from policy.model import Player, load_model, move_class
from training_events import encode_training_event
from sessions import read_session, recording_fingerprint, recording_schema, recording_state, session_schema


def _init_model(start, output, memory_preset, width, gru_dim, schema, vision_resolution, state, state_only=False):
    revision = 1
    training_history = []
    if start:
        model = load_model(start)
        require_same_schema(model.schema, schema, start)
        if bool(model.state_spec) != bool(state):
            raise ValueError(f"{start} was trained {'with' if model.state_spec else 'without'} state values, "
                             "unlike these recordings.")
        if missing := model.state_spec.missing(state):
            print(f"These recordings lack {len(missing)} of the state values {start} reads "
                  f"(e.g. {', '.join(missing[:3])}); they read as 0 or train nothing.", flush=True)
        if vision_resolution is not None and vision_resolution != model.vision_resolution:
            raise ValueError(f"The starting checkpoint uses {model.vision_resolution} vision resolution.")
        if state_only == model.pixels:
            raise ValueError(f"{start} {'reads' if model.pixels else 'ignores'} the picture; "
                             f"{'drop' if model.pixels else 'pass'} --state-only to continue it.")
        return model, model.memory, model.width, model.gru_dim, model.revision + 1, list(model.training_history)
    memory = MEMORY_PRESETS.get(memory_preset, MEMORY_PRESETS["2f"])
    if output.exists():
        try:
            prev = torch.load(output, map_location="cpu", weights_only=True)
            revision = int(prev.get("revision", 1)) + 1
        except Exception:
            revision = 2
    model = Player(hud_dim=len(state.inputs), memory=memory, width=width, gru_dim=gru_dim, schema=schema,
                   vision_resolution=vision_resolution or DEFAULT_VISION_RESOLUTION,
                   state_targets=len(state.targets), pixels=not state_only)
    return model, memory, width, gru_dim, revision, training_history


def _legacy_recording(path):
    directory = Path(path)
    name = directory.name
    if "\\" in str(path) and not directory.is_dir():
        name = PureWindowsPath(path).name
    try:
        info, rows = read_session(directory)
    except (OSError, ValueError):
        # Recover names from old headers even when the frame files are gone.
        try:
            info = json.loads((directory / "session.json").read_text())
        except (OSError, ValueError):
            info = {}
        rows = ()
    if not isinstance(info, dict):
        return name, None
    original = info.get("original_session")
    fingerprint = recording_fingerprint(directory, info, rows) if rows else None
    return original if isinstance(original, str) and original else name, fingerprint


def _lineage_recordings(history, role, legacy):
    """Collect source names and fingerprints, recovering older entries when possible."""
    names_key = f"{role}_recordings"
    fingerprints_key = f"{role}_fingerprints"
    paths_key = "sessions" if role == "training" else "validation_runs"
    names, fingerprints, legacy_paths = set(), set(), set()
    for entry in history:
        names.update(entry.get(names_key, ()))
        fingerprints.update(entry.get(fingerprints_key, ()))
        if names_key in entry and fingerprints_key in entry:
            continue
        paths = entry.get(paths_key)
        if paths is None and paths_key == "validation_runs":
            paths = (entry.get("validation") or "").split(", ")
        legacy_paths.update(filter(None, paths or ()))
    for path in legacy_paths:
        if path not in legacy:
            legacy[path] = _legacy_recording(path)
        name, fingerprint = legacy[path]
        names.add(name)
        if fingerprint:
            fingerprints.add(fingerprint)
    return names, fingerprints


def _recording_ids(datasets):
    return (
        {d.original_session for d in datasets},
        {d.original_fingerprint for d in datasets if d.original_fingerprint},
    )


def _matched_recordings(datasets, names, fingerprints):
    return {
        d.original_session for d in datasets
        if d.original_session in names or d.original_fingerprint in fingerprints
    }


def _check_evaluation_lineage(history, validation, test):
    legacy = {}
    trained, trained_fingerprints = _lineage_recordings(history, "training", legacy)
    shared = _matched_recordings(validation, trained, trained_fingerprints)
    if shared:
        recordings = ", ".join(sorted(shared))
        raise ValueError(
            f"Choose separate --valid recordings. The starting checkpoint already trained on {recordings}."
        )
    if test:
        validated, validated_fingerprints = _lineage_recordings(history, "validation", legacy)
        shared = _matched_recordings(
            test, trained | validated, trained_fingerprints | validated_fingerprints,
        )
        if shared:
            recordings = ", ".join(sorted(shared))
            raise ValueError(
                "Choose separate --test recordings. "
                f"The starting checkpoint already used {recordings} for training or validation."
            )


def _build_datasets(paths, validation, test, *, schema, memory, use_seq, seq_len, coach_weight, augment, focus_tag,
                    gru_dim, device, progress_weight, all_practice=False, steps_per_epoch=None,
                    synthetic_demo=False, focus_share=None, size=SIZE, grid=None, state=None):
    def segments(selected):
        for path in selected:
            clips = human_clips(path, synthetic_demo=synthetic_demo)
            for _, segment in clips:
                require_same_schema(session_schema(segment[0]), schema, path)
                yield path, segment

    if use_seq:
        datasets = [
            SequenceExamples(
                p, segment=segment, size=size, grid=grid, state=state, memory=memory, seq_len=seq_len,
                include_bad=False,
                coach_weight=coach_weight, augment=augment, focus_tag=focus_tag, gru_dim=gru_dim,
                progress_weight=progress_weight, all_practice=all_practice,
            )
            for p, segment in segments(paths)
        ]
        for run_id, d in enumerate(datasets):
            d.run_id = run_id
        batch_size = 12 if device.type == "cuda" else 8
        good_keys = [
            d.targets[i][0]
            for d in datasets
            for i, r in enumerate(d.rows)
            if is_good_row(r, d.targets[i])
        ]
    else:
        datasets = [
            Examples(
                p, segment=segment, size=size, grid=grid, state=state, memory=memory, include_bad=False,
                coach_weight=coach_weight, augment=augment, focus_tag=focus_tag,
                progress_weight=progress_weight, all_practice=all_practice,
            )
            for p, segment in segments(paths)
        ]
        batch_size = 32
        good_keys = [d.targets[i][0] for d in datasets for i, is_bad in d.items if not is_bad]
    if not datasets:
        raise ValueError("The selected training runs contain no contiguous human demonstrations.")
    combined = ConcatDataset(datasets)
    # Sample shuffled permutations of the weighted data for a fixed update and validation cadence.
    examples_per_epoch = steps_per_epoch * batch_size if steps_per_epoch else len(combined)
    if focus_share is None:
        sampler = RandomSampler(combined, num_samples=steps_per_epoch * batch_size if steps_per_epoch else None)
    else:
        focus = torch.zeros(len(combined), dtype=torch.bool)
        start = 0
        for dataset in datasets:
            focus[[start + i for i in dataset.focus_indices]] = True
            start += len(dataset)
        focused = int(focus.sum())
        ordinary = len(focus) - focused
        if (focus_share and not focused) or not ordinary:
            raise ValueError("--focus-share needs both matching bookmark clips and ordinary clips.")
        weights = torch.full((len(focus),), (1 - focus_share) / ordinary, dtype=torch.float64)
        if focused:
            weights[focus] = focus_share / focused
        sampler = WeightedRandomSampler(weights, examples_per_epoch, replacement=True)
    loader = DataLoader(combined, batch_size=batch_size, sampler=sampler)
    def evaluation(selected):
        return [Examples(p, segment=seg, size=size, grid=grid, state=state, memory=memory)
                for p, seg in segments(selected)]

    held_out, test_sets = evaluation(validation), evaluation(test)
    if not held_out or (test and not test_sets):
        raise ValueError("Each selected evaluation split needs human demonstrations.")
    trained, trained_fingerprints = _recording_ids(datasets)
    validated, validated_fingerprints = _recording_ids(held_out)
    if (_matched_recordings(held_out, trained, trained_fingerprints)
            or _matched_recordings(test_sets, trained | validated, trained_fingerprints | validated_fingerprints)):
        raise ValueError("Keep all clips from one original recording in the same split.")
    return datasets, loader, good_keys, held_out, test_sets


def _see_pos_weight(datasets, device):
    """How much more a cell with an object counts than an empty one, per class.

    A small object fills one cell of 150, so unweighted the head could just say "nothing
    anywhere". The square root of the empty:full ratio, like the keys' weights.
    """
    full = torch.zeros(len(SEE_CLASSES))
    cells = 0
    for d in datasets:
        logged = d.sees[d.logged]
        full += logged.sum(dim=(0, 2, 3)).float()
        cells += logged.shape[0] * logged.shape[2] * logged.shape[3]
    return ((cells - full) / full.clamp(min=1)).sqrt().clamp(1, 30).to(device)


def _build_objective(schema, good_keys, aim_weight, grid, device, see_weight=0.0, see_pos_weight=None,
                     state_weight=0.0):
    positive = torch.tensor([sum(k in keys for keys in good_keys) for k in schema.actions])
    pos_weight = ((len(good_keys) - positive) / positive.clamp(min=1)).sqrt().clamp(1, 10).to(device)
    return Objective(schema, pos_weight, aim_weight, grid, see_weight, see_pos_weight, state_weight=state_weight)


def _bad_action_loss(out, keys, bad_mask, objective):
    bad_keys = keys[bad_mask]
    bad_logits = out["keys"].float()[bad_mask][:, objective.columns]
    idle_bad = bad_keys.sum(dim=-1) == 0
    active_bad = ~idle_bad
    loss = torch.tensor(0.0, device=keys.device)
    if objective.columns and idle_bad.any():
        loss = loss + 0.15 * F.softplus(-bad_logits[idle_bad].max(dim=-1).values).mean()
    ak = bad_keys[:, objective.columns][active_bad]
    if active_bad.any() and ak.sum() > 0:
        al = bad_logits[active_bad]
        loss = loss + 0.08 * (F.softplus(al) * ak).sum() / ak.sum().clamp(min=1)
    # Make the direction the model took (or standing still) less likely.
    if not objective.move_columns:
        return loss
    taken = move_class(bad_keys, objective.move_columns)
    p = out["move_logits"].float()[bad_mask].softmax(dim=-1)
    p_taken = p.gather(1, taken[:, None]).squeeze(1)
    return loss + 0.08 * -torch.log1p(-p_taken.clamp(max=1 - 1e-4)).mean()


def _train_step(model, batch, datasets, objective, optimizer, *, use_seq, burn_in, augment, device, use_cuda_amp,
                meter=None):
    """One optimizer step. `meter` collects the step's loss terms, weighted by frames as on the valid runs."""
    if use_seq:
        frames_u8, hud, keys, aim, good_m, bad_m, initial, frame_index, run_ids, sees, logged, oracle, known = batch
        frames = frames_u8.to(device, non_blocking=True).float().div_(255.0)
        if augment:
            frames = jitter_batch(frames)
        hud = hud.to(device, non_blocking=True)
        keys = keys.to(device, non_blocking=True)
        aim = aim.to(device, non_blocking=True)
        good_mask = good_m.to(device, non_blocking=True) > 0.5
        bad_mask = bad_m.to(device, non_blocking=True) > 0.5
        hidden = initial.to(device, non_blocking=True).unsqueeze(0).contiguous()
        warm_states = None
        # Clips near the start have less history. End the shared warm-up before
        # the earliest loss-bearing frame so short clips still train.
        early_targets = ((good_m[:, :burn_in] > 0) | (bad_m[:, :burn_in] > 0) | logged[:, :burn_in]
                         | known[:, :burn_in].any(dim=-1))
        early_frames = early_targets.any(dim=0).nonzero()
        cut = int(early_frames[0, 0]) if early_frames.numel() else burn_in
        if cut:
            # Burn-in only settles the memory, so it needs no gradients. It gets its
            # own autocast block: autocast caches each weight's bf16 copy, and copies
            # made under no_grad, reused by the pass below, would carry no gradient,
            # leaving the conv and linear layers untrained.
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
                warm = model._run(frames[:, :cut], hud=hud[:, :cut], hidden=hidden)
            hidden, warm_states = warm["hidden"].float(), warm["states"]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            out = model._run(frames[:, cut:], hud=hud[:, cut:], hidden=hidden)
        keys, aim = keys[:, cut:], aim[:, cut:]
        good_mask, bad_mask = good_mask[:, cut:], bad_mask[:, cut:]
        sees, logged = sees[:, cut:], logged[:, cut:]
        oracle, known = oracle[:, cut:], known[:, cut:]
        # Keep each run's stored memory fresh for the clips that follow.
        states = out["states"].detach()
        if warm_states is not None:
            states = torch.cat([warm_states, states], dim=1)
        states = states.float().cpu()
        for b in range(states.shape[0]):
            real = frame_index[b] >= 0
            datasets[int(run_ids[b])].states[frame_index[b][real]] = states[b][real]
    else:
        frames_u8, hud, keys, aim, is_bad, sees, logged, oracle, known = batch
        frames = frames_u8.to(device, non_blocking=True).float().div_(255.0)
        if augment:
            frames = jitter_batch(frames)
        hud = hud.to(device, non_blocking=True)
        keys = keys.to(device, non_blocking=True)
        aim = aim.to(device, non_blocking=True)
        bad_mask = is_bad.to(device, non_blocking=True) > 0.5
        good_mask = ~bad_mask
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            out = model._run(frames, hud=hud)

    loss = torch.tensor(0.0, device=device)
    if good_mask.any():
        parts = objective.demonstrated_parts(out, keys, aim, good_mask)
        loss = loss + sum(parts.values())
        if meter is not None:
            meter.add_demonstrated(parts, good_mask.sum())
    # Not in the logged loss: the valid runs have no bad-action frames to compare it with.
    if bad_mask.any() and good_mask.any():
        loss = loss + _bad_action_loss(out, keys, bad_mask, objective)
    logged = logged.to(device, non_blocking=True)
    seeing = objective.seeing(out, sees.to(device, non_blocking=True), logged)
    if seeing is not None:
        loss = loss + seeing
        if meter is not None:
            meter.add("see", seeing, logged.sum())
    oracle_loss = objective.state_targets(out, oracle.to(device, non_blocking=True), known.to(device, non_blocking=True))
    if oracle_loss is not None:
        loss = loss + oracle_loss
        if meter is not None:
            meter.add("state", oracle_loss, known.any(dim=-1).sum())
    if not loss.requires_grad:
        return
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    optimizer.step()


def _finite(value):
    """A plain float, or None for inf/nan (the record must stay loadable and JSON-safe)."""
    value = float(value)
    return value if math.isfinite(value) else None


def _epoch_metrics(epoch, score, train_parts=None, *, pick=None, best=False, seconds=None):
    f1, move, aim = score.metrics
    tags = []
    for tag, (count, exact_move, error) in sorted(score.tagged.items()):
        tags.append({
            "tag": tag,
            "frames": count,
            "move": _finite(100 * exact_move / count) if count and score.has_movement else None,
            "aim": _finite(50 * error / count) if count else None,
            "keys": [
                {"key": key, "hit": hit, "of": shown, "outside": 100 * actual, "yours": 100 * yours}
                for key, shown, hit, yours, actual in score.events.get(tag, ())
            ],
        })
    valid_parts = score.loss_parts
    return {
        "epoch": epoch, "f1": _finite(f1), "move": _finite(move) if score.has_movement else None, "aim": _finite(aim),
        "pick": _finite(pick) if pick is not None else None, "best": best, "secs": seconds,
        "tags": tags, "sees": score.see_f1 or None,
        "train_loss": _finite(sum(train_parts.values())) if train_parts else None,
        "valid_loss": _finite(score.loss),
        "train_loss_parts": {name: _finite(value) for name, value in train_parts.items()} if train_parts else None,
        "valid_loss_parts": {name: _finite(value) for name, value in valid_parts.items()} if valid_parts else None,
    }


def _score_metrics(score):
    bounds = score.intervals() or [(None, None)] * 3
    return {
        "frames": len(score.frames),
        **{
            name: {"v": _finite(value), "lo": lo, "hi": hi}
            for name, value, (lo, hi) in zip(("f1", "move", "aim"), score.metrics, bounds)
            if name != "move" or score.has_movement
        },
    }


def _save_checkpoint(output, revision, payload):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        history = output.parent / ".history"
        history.mkdir(parents=True, exist_ok=True)
        prev_rev = max(1, revision - 1)
        backup = history / f"{output.stem}.r{prev_rev}{output.suffix}"
        n = 2
        while backup.exists():
            backup = history / f"{output.stem}.r{prev_rev}-{n}{output.suffix}"
            n += 1
        backup.write_bytes(output.read_bytes())
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("wb") as file:
        torch.save(payload, file)
    tmp.replace(output)


def train(
    paths,
    validation,
    output,
    epochs=None,
    start=None,
    coach_weight=4,
    overwrite=False,
    memory_preset="2f",
    width="medium",
    gru_dim=128,
    seq_len=16,
    lr=None,
    aim_weight=4.0,
    augment=True,
    focus_tag=None,
    test=(),
    seed=17,
    pick=None,
    steps=None,
    see_weight=SEE_WEIGHT,
    progress_weight=PROGRESS_WEIGHT,
    all_practice=False,
    steps_per_epoch=None,
    synthetic_demo=False,
    focus_share=None,
    structured_metrics=False,
    vision_resolution=None,
    state_weight=1.0,
    state_only=False,
):
    """Train for `steps` optimizer steps (rounded to whole epochs), or exactly `epochs` if given.

    Unset `steps` and `lr` come from train_defaults(): shorter and gentler when
    continuing from `start`. `see_weight=0` is accepted for compatibility with
    older commands. `progress_weight` is how many extra passes the seconds before a
    progress event get each epoch (0 turns it off).
    """
    if see_weight:
        raise ValueError("Object-coordinate supervision has been removed. Use --see-weight 0.")
    progress_weight = max(0, int(progress_weight))
    default_steps, default_lr = train_defaults(start is not None)
    lr = default_lr if lr is None else lr
    if epochs is not None:
        steps = None
    elif steps is None:
        steps = default_steps
    pick_weights = parse_pick(pick) if not isinstance(pick, dict) else {**PICK_WEIGHTS, **pick}
    if not aim_weight:
        pick_weights["aim"] = 0
    validation = [validation] if isinstance(validation, (str, Path)) else list(validation)
    test = [test] if isinstance(test, (str, Path)) else list(test or ())
    paths = list(paths)
    if not paths:
        raise ValueError("Pass at least one training recording.")
    if not validation:
        raise ValueError("Pass at least one --valid run.")
    train_set = {Path(p).resolve() for p in paths}
    valid_set = {Path(p).resolve() for p in validation}
    test_set = {Path(p).resolve() for p in test}
    if valid_set & train_set:
        raise ValueError("Use separate recordings for --valid.")
    if test_set & (train_set | valid_set):
        raise ValueError("Use separate recordings for --test: it must not be trained on or used to pick the epoch.")
    schema = recording_schema([*paths, *validation, *test])
    state = recording_state([*paths, *validation, *test])
    if state_only and not state.inputs:
        raise ValueError("--state-only needs recordings that log state inputs.")
    move_head = "nine" if schema.movement else "none"
    if not schema.movement:
        pick_weights["move"] = 0
    output = Path(output)
    same_target = start is not None and Path(start).resolve() == output.resolve()
    if output.exists() and not (same_target or overwrite):
        raise ValueError(
            f"{output} already exists. Pass --from-model {output} to train a new "
            "revision in place, or --overwrite to replace it."
        )
    finish = finish_flag(output)
    finish.unlink(missing_ok=True)  # left over from an earlier run
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    seed = int(seed)
    torch.manual_seed(seed)
    device = best_device()
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, memory, width, gru_dim, revision, training_history = _init_model(
        start, output, memory_preset, width, gru_dim, schema, vision_resolution, state, state_only
    )
    if start:
        # A continued model keeps the state layout it was built with; recordings align to it by name.
        state = model.state_spec
    model.pixels_only = not state.inputs
    model.to(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # pick the fastest conv algorithm per shape
    use_seq = gru_dim > 0
    if focus_share is not None and (not 0 <= focus_share < 1 or (focus_share and not focus_tag)):
        raise ValueError("--focus-share must be in [0, 1). A positive share expects --focus-tag.")
    if focus_tag and all_practice:
        raise ValueError("Choose a single practice tag or all practice bookmarks.")
    if focus_tag:
        focus_tag = " ".join(focus_tag.lower().split())
    datasets, loader, good_keys, held_out, test_sets = _build_datasets(
        paths, validation, test,
        schema=schema, memory=memory, use_seq=use_seq, seq_len=seq_len, coach_weight=coach_weight,
        augment=augment, focus_tag=focus_tag, gru_dim=gru_dim, device=device,
        progress_weight=progress_weight, all_practice=all_practice, steps_per_epoch=steps_per_epoch,
        synthetic_demo=synthetic_demo, focus_share=focus_share, size=model.size, grid=model.grid,
        state=state,
    )
    training_recordings, training_fingerprints = _recording_ids(datasets)
    validation_recordings, validation_fingerprints = _recording_ids(held_out)
    _check_evaluation_lineage(training_history, held_out, test_sets)
    if focus_tag or all_practice:
        extras = sum(d.focus_examples for d in datasets)
        print(f"Practice sampling [{focus_tag or 'all practice bookmarks'}] adds {extras} training examples per epoch.", flush=True)
    progress_examples = sum(d.progress_examples for d in datasets)
    if progress_weight:
        print("Curated human progress clips add "
              f"{progress_examples} training examples per epoch.", flush=True)
    logged_frames = sum(int(d.logged.sum()) for d in datasets)
    total_frames = sum(len(d.rows) for d in datasets)
    if see_weight and logged_frames:
        print(f"Seeing: {logged_frames} of {total_frames} training frames log where things are "
              f"(weight {see_weight:g}).", flush=True)
    elif see_weight:
        print("Seeing: no training run logs where things are (record with the current game), "
              "so the vision layers learn from your keys and aim alone.", flush=True)
    ratios = {str(d.path): d.ratio for d in [*datasets, *held_out, *test_sets]}
    if start:
        ratios[f"{start} (checkpoint)"] = model.ratio
    ratio = same_ratio(ratios)
    if epochs is None:
        epochs = epochs_for(steps, len(loader))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )
    objective = _build_objective(
        schema, good_keys, aim_weight, model.grid, device,
        see_weight=see_weight if logged_frames else 0.0,
        see_pos_weight=_see_pos_weight(datasets, device) if logged_frames else None,
        state_weight=state_weight if state.targets else 0.0,
    )
    clip_frames = datasets[0].seq_len if use_seq else 1
    burn_in = datasets[0].burn_in if use_seq else 0
    recall_desc = (f"GRU({gru_dim})x{clip_frames}+{burn_in} burn-in, a clip every {CLIP_STRIDE} frames"
                   if use_seq else "no-GRU")
    lookback = next((name for name, offsets in MEMORY_PRESETS.items() if offsets == memory), str(memory))
    output.parent.mkdir(parents=True, exist_ok=True)

    def metric_event(kind, text, **fields):
        if structured_metrics:
            text = encode_training_event(kind, text, **fields)
        print(text, flush=True)

    input_w, input_h = model.size
    grid_h, grid_w = model.grid
    metric_event(
        "plan",
        f"Training on {device.type} | {width} | {input_w}×{input_h} input, {grid_w}×{grid_h} aim grid "
        f"| {recall_desc} | lookback {lookback} "
        f"| lr={lr:g} | {len(loader)} steps per epoch, {len(loader) * epochs} in all "
        f"({epochs} epochs{f' for a {steps}-step budget' if steps else ''})",
        epochs=epochs, steps_per_epoch=len(loader), gru_dim=gru_dim, action_schema=schema.to_dict(),
    )
    if state:
        print(f"State: {len(state.inputs)} recorded inputs, {len(state.targets)} oracle targets "
              f"(weight {objective.state_weight:g}).", flush=True)
    if use_seq:
        for d in datasets:
            fill_states(model, d, device)
    score = before = evaluate_session(model, held_out, device, objective)
    before_loss = loss_text(valid=score.loss_parts)
    metric_event("epoch", "Before learning | " + score.summary + (f" | {before_loss}" if before_loss else ""),
                 metrics=_epoch_metrics(0, score))
    # Per epoch: the mean training loss over its steps and the valid loss after it,
    # with their terms, so a widening gap (overfitting) shows.
    loss_history = []
    best_pick = float("-inf")
    saved_epoch = 0
    saved_score = score
    best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    use_cuda_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    total_batches = max(1, len(loader))
    epochs_run = 0
    steps_taken = 0
    finishing = False
    for epoch in range(epochs):
        if finish.exists():
            finishing = True
            break
        t0 = time.monotonic()
        last_ping = t0
        model.train()
        meter = LossMeter()
        for step_idx, batch in enumerate(loader, 1):
            _train_step(
                model, batch, datasets, objective, optimizer,
                use_seq=use_seq, burn_in=burn_in, augment=augment,
                device=device, use_cuda_amp=use_cuda_amp, meter=meter,
            )
            steps_taken += 1
            if step_idx % 5 == 0 and finish.exists():
                # The rest of this epoch can't be scored, so its partial learning is dropped.
                finishing = True
                break
            now = time.monotonic()
            if now - last_ping >= 5.0 and step_idx < total_batches:
                pct = int(100 * step_idx / total_batches)
                metric_event("progress", f"  Epoch {epoch + 1:2} ... {step_idx}/{total_batches} ({pct}%)",
                             epoch=epoch + 1, step=step_idx, total=total_batches, pct=pct)
                last_ping = now
        if finishing:
            break
        epochs_run += 1
        scheduler.step()
        score = evaluate_session(model, held_out, device, objective)
        mark = ""
        train_parts = meter.parts()
        loss_history.append({
            "epoch": epoch + 1,
            "train_loss": _finite(meter.total()),
            "valid_loss": _finite(score.loss),
            "train_loss_parts": {k: _finite(v) for k, v in train_parts.items()},
            "valid_loss_parts": {k: _finite(v) for k, v in score.loss_parts.items()},
        })
        losses = loss_text(train_parts, score.loss_parts)
        pick_score = score.decision(pick_weights)
        if pick_score > best_pick:
            best_pick = pick_score
            saved_epoch = epoch + 1
            saved_score = score
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " ★"
        seconds = time.monotonic() - t0
        metric_event("epoch", f"Epoch {epoch + 1:2} | {score.summary}{f' | {losses}' if losses else ''} "
                     f"| pick {pick_score:.3f}{mark} ({seconds:.1f}s)",
                     metrics=_epoch_metrics(epoch + 1, score, train_parts, pick=pick_score,
                                            best=bool(mark), seconds=seconds))
    finish.unlink(missing_ok=True)
    if finishing:
        if not epochs_run:
            raise RuntimeError("Finished before the first epoch ended, so there is nothing to save.")
        print(f"Finishing early after {epochs_run} of {epochs} epochs, as asked.", flush=True)
    sessions = list(dict.fromkeys(str(d.path) for d in datasets))
    weights_text = ", ".join(f"{k}={v:g}" for k, v in pick_weights.items())
    saved_report = saved_score.report()
    metric_event("saved", f"Saved epoch {saved_epoch} (best pick score {best_pick:.3f}; {weights_text}) on valid | "
                 f"{saved_report}", epoch=saved_epoch, scores=_score_metrics(saved_score) if structured_metrics else None)
    test_score = None
    test_report = None
    if test_sets:
        model.load_state_dict(best_weights)
        test_score = evaluate_session(model, test_sets, device, objective)
        test_report = test_score.report()
        metric_event("test", f"Test (never used to pick the epoch) | {test_report}",
                     scores=_score_metrics(test_score) if structured_metrics else None)
    else:
        print("The valid score picked this epoch, so it runs high. Pass --test <run> "
              "for a score that didn't.", flush=True)
    training_history.append({
        "revision": revision,
        "parent": str(start) if start else None,
        "started_at": started_at,
        "duration_seconds": round(time.monotonic() - started, 2),
        "device": str(device),
        "sessions": sessions,
        "training_recordings": sorted(training_recordings),
        "training_fingerprints": sorted(training_fingerprints),
        "validation": ", ".join(str(v) for v in validation),
        "validation_runs": [str(v) for v in validation],
        "validation_recordings": sorted(validation_recordings),
        "validation_fingerprints": sorted(validation_fingerprints),
        "test_runs": [str(v) for v in test],
        "examples_per_epoch": len(loader.sampler),
        "steps_per_epoch": len(loader),
        "validation_frames": len(saved_score.frames),
        "epochs": epochs,
        "batch_size": loader.batch_size,
        "seq_len": clip_frames,
        "burn_in": burn_in,
        "clip_stride": CLIP_STRIDE if use_seq else None,
        "steps": steps_taken,
        "step_budget": steps,
        "epochs_run": epochs_run,
        "finished_early": finishing,
        "aim_head": "heatmap",
        "move_head": move_head,
        "aim_shared_grad": AIM_SHARED_GRAD,
        "optimizer": type(optimizer).__name__,
        "lr": lr,
        "weight_decay": optimizer.defaults["weight_decay"],
        "scheduler": type(scheduler).__name__,
        "min_lr": scheduler.eta_min,
        "seed": seed,
        "augment": augment,
        "coach_weight": coach_weight,
        "aim_weight": aim_weight,
        "labels": LABELS,
        "focus_tag": focus_tag,
        "focus_share": focus_share,
        "all_practice": all_practice,
        "focus_examples": sum(d.focus_examples for d in datasets),
        "see_weight": see_weight,
        "state_weight": objective.state_weight,
        "see_frames": logged_frames,
        "see_f1": saved_score.see_f1 or None,
        "test_see_f1": (test_score.see_f1 or None) if test_score else None,
        "progress_weight": progress_weight,
        "progress_seconds": PROGRESS_SECONDS,
        "progress_examples": progress_examples,
        "saved_epoch": saved_epoch,
        "selection": "decision score on valid",
        "pick_weights": pick_weights,
        "pick_score": best_pick,
        "validation_loss": saved_score.loss,
        "validation_loss_parts": dict(saved_score.loss_parts),
        "train_loss": next((e["train_loss"] for e in loss_history if e["epoch"] == saved_epoch), None),
        "initial_validation_loss": _finite(before.loss),
        # One entry per finished epoch: {epoch, train_loss, valid_loss, train_loss_parts, valid_loss_parts}.
        "loss_history": loss_history,
        "key_f1": saved_score.f1,
        "aim_error_pct": saved_score.aim_pct,
        "validation_summary": saved_score.summary,
        "validation_report": saved_report,
        "test_frames": len(test_score.frames) if test_score else 0,
        "test_key_f1": test_score.f1 if test_score else None,
        "test_aim_error_pct": test_score.aim_pct if test_score else None,
        "test_report": test_report,
    })
    _save_checkpoint(
        output,
        revision,
        {
            "format": FORMAT,
            "aim_head": "heatmap",
            "move_head": move_head,
            "action_schema": schema.to_dict(),
            "revision": revision,
            "size": list(model.size),
            "vision_resolution": model.vision_resolution,
            "keys": list(schema.actions),
            "pixels_only": not state.inputs,
            "pixels": model.pixels,
            "hud_keys": list(state.inputs),
            **({"state_inputs": list(state.inputs), "state_targets": list(state.targets)} if state else {}),
            "memory": list(memory),
            "width": width,
            "gru_dim": gru_dim,
            "fps": FPS,
            "ratio": ratio,
            "labels": LABELS,
            "weights": best_weights,
            **({"adapters": model.adapter_data} if getattr(model, "adapter_data", None) else {}),
            "parent": str(start) if start else None,
            "sessions": sessions,
            "training_history": training_history,
        },
    )
    print(f"Saved {output} (r{revision})", flush=True)

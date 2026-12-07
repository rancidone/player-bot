"""Register commands for the Slime adapter."""

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from project_settings import ROOT
from training_options import positive


def add_commands(subparsers):
    for name, help_text in (
        ("record", "record a live demonstration"),
        ("play", "play live with a trained model"),
        ("capture", "record an input replay"),
        ("resimulate", "play back recorded inputs"),
        ("branch", "let models take over a recorded run"),
        ("bench", "compare live episodes from the same starting state"),
        ("score", "score recorded live episodes"),
    ):
        subparsers.add_parser(name, help=help_text).set_defaults(external_command=_run_live)

    capture = subparsers.add_parser("import-slime", help="import a local Slime recording")
    capture.add_argument("capture", type=Path)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--capture-controls", action="store_true", help="preserve the capture's full action vocabulary")
    capture.set_defaults(adapter_command=_import_recording, foreground=True)

    fit = subparsers.add_parser("train-choices", aliases=["train-whims"], help="fit a choice model from measured outcomes")
    fit.add_argument("outcomes", type=Path, help="JSON Lines with decision, chosen_id (or null), and numeric reward")
    fit.add_argument("--from-model", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--epochs", type=positive, default=100)
    fit.add_argument("--seed", type=int, default=0)
    fit.set_defaults(adapter_command=_train_choices)

    sample = subparsers.add_parser("sample-choice", aliases=["sample-whim"], help="sample from recorded decision metadata")
    sample.add_argument("run", type=Path, help="imported Slime recording")
    sample.add_argument("--frame", type=int, required=True, help="zero-based frame index in the recording")
    sample.add_argument("--model", type=Path, required=True)
    sample.set_defaults(adapter_command=_sample_choice, foreground=True)


def _game_checkout(explicit=None):
    return Path(explicit or os.environ.get("PLAYER_BOT_SLIME_GAME", ROOT.parent / "slimepocalypse")).expanduser().resolve()


def _trainer(game):
    return game / "tools" / "run_player_bot.py"


def live_available():
    game = _game_checkout()
    return (game / "project.godot").is_file() and _trainer(game).is_file()


def _format_action_label(name):
    text = str(name).replace("_", " ").replace("-", " ").strip()
    if not text:
        return str(name)
    if text.lower().startswith("ui "):
        return "UI " + text[3:]
    return text[0].upper() + text[1:]


def action_labels():
    """Display labels for hashed control IDs, loaded from the local game checkout when available."""
    game = _game_checkout()
    schema_file = game / "tools" / "player_bridge" / "schema.py"
    if not schema_file.is_file():
        return {}
    try:
        spec = importlib.util.spec_from_file_location("_slime_local_schema", schema_file)
        if spec is None or spec.loader is None:
            return {}
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        keys = getattr(module, "KEYS", ())
        if not keys:
            return {}
        from . import capture_bindings

        return {action_id: _format_action_label(raw) for raw, action_id in capture_bindings(keys).items()}
    except Exception:
        return {}


def _run_live(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--game")
    options, remainder = parser.parse_known_args(argv[1:])
    game = _game_checkout(options.game)
    trainer = _trainer(game)
    if not (game / "project.godot").is_file() or not trainer.is_file():
        raise RuntimeError("Point --game or PLAYER_BOT_SLIME_GAME at a Slime checkout with trainer tools.")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    with subprocess.Popen(
        [sys.executable, str(trainer), argv[0], *remainder],
        env=env,
    ) as process:
        try:
            return process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
            raise


def _import_recording(args):
    from . import import_recording

    count = import_recording(args.capture, args.out, capture_controls=args.capture_controls)
    print(f"Imported {count} Slime frames to {args.out}.")


def _train_choices(args):
    from .choices import train_choices

    count = train_choices(args.outcomes, args.from_model, args.out, epochs=args.epochs, seed=args.seed)
    print(f"Saved {args.out} from {count} measured choice outcomes.")


def _sample_choice(args):
    from action_schema import require_same_schema
    from policy.model import checkpoint_schema
    from sessions import read_session, session_schema

    from .choices import _read_checkpoint, choice_head, sample_choice

    info, rows = read_session(args.run)
    checkpoint = _read_checkpoint(args.model)
    require_same_schema(session_schema(info), checkpoint_schema(checkpoint), args.run)
    head = choice_head(checkpoint.get("adapters", {}))
    if head is None:
        raise ValueError(f"{args.model} has no trained Slime choice model. Use train-choices.")
    if not 0 <= args.frame < len(rows):
        raise ValueError(f"Frame must be between 0 and {len(rows) - 1}.")
    print(json.dumps(sample_choice(head, rows[args.frame].get("decision"))))

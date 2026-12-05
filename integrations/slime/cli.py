"""Register commands for the Slime adapter."""

import json
import os
import shutil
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

    fit = subparsers.add_parser("train-whims", help="fit a Slime choice model from measured outcomes")
    fit.add_argument("outcomes", type=Path, help="JSON Lines with menu, chosen_id (or null), and numeric reward")
    fit.add_argument("--from-model", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--epochs", type=positive, default=100)
    fit.add_argument("--seed", type=int, default=0)
    fit.set_defaults(adapter_command=_train_whims)

    sample = subparsers.add_parser("sample-whim", help="sample a model choice from recorded Slime decision metadata")
    sample.add_argument("run", type=Path, help="imported Slime recording")
    sample.add_argument("--frame", type=int, required=True, help="zero-based frame index in the recording")
    sample.add_argument("--model", type=Path, required=True)
    sample.set_defaults(adapter_command=_sample_whim, foreground=True)


def _runner_path():
    return Path(os.environ.get("PLAYER_BOT_SLIME_RUNNER", ROOT.parent / "slime-player")).expanduser().resolve()


def live_available():
    runner = _runner_path()
    return (runner / "player.py").is_file() and (runner / "integrations/slimepocalypse/player_bot.py").is_file()


def _run_live(argv):
    runner = _runner_path()
    if not live_available():
        raise RuntimeError("Live Slime commands need a compatible local runner. Set PLAYER_BOT_SLIME_RUNNER to its checkout.")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Live Slime commands need uv on PATH.")
    env = {**os.environ, "PLAYER_BOT_ROOT": str(ROOT), "PLAYER_BOT_PYTHON": sys.executable}
    env.pop("VIRTUAL_ENV", None)
    with subprocess.Popen(
        [uv, "run", "--locked", "--project", str(runner), "python", str(runner / "player.py"), "--worker", *argv],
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


def _train_whims(args):
    from .whims import train_whims

    count = train_whims(args.outcomes, args.from_model, args.out, epochs=args.epochs, seed=args.seed)
    print(f"Saved {args.out} from {count} measured choice outcomes.")


def _sample_whim(args):
    from action_schema import require_same_schema
    from policy.model import checkpoint_schema
    from sessions import read_session, session_schema

    from .whims import _read_checkpoint, choice_head, sample_whim

    info, rows = read_session(args.run)
    checkpoint = _read_checkpoint(args.model)
    require_same_schema(session_schema(info), checkpoint_schema(checkpoint), args.run)
    head = choice_head(checkpoint.get("adapters", {}))
    if head is None:
        raise ValueError(f"{args.model} has no trained Slime choice model. Use train-whims.")
    if not 0 <= args.frame < len(rows):
        raise ValueError(f"Frame must be between 0 and {len(rows) - 1}.")
    print(json.dumps(sample_whim(head, rows[args.frame].get("menu"))))

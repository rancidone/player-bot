"""Command-line interface for training and evaluating visual imitation policies."""

import argparse
import signal
import sys
from pathlib import Path

from project_settings import ROOT, RUNS_DIR
from training_options import add_training_options, positive, training_kwargs


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    lesson = sub.add_parser("lesson", help="train and watch a toy visual player")
    lesson.add_argument("--integration", choices=("targets", "panel"), default="targets")
    lesson.add_argument("--out", type=Path, default=RUNS_DIR / "first-lesson")

    slime = sub.add_parser("import-slime", help="import a local Slime recording")
    slime.add_argument("capture", type=Path)
    slime.add_argument("--out", type=Path, required=True)

    watch = sub.add_parser("replay", help="export a recording with action overlays")
    watch.add_argument("run", type=Path)
    watch.add_argument("--out", type=Path, required=True)
    watch.add_argument("--model", type=Path, help="also overlay this model's guesses")

    curate = sub.add_parser("curate", help="export the effective training bookmarks as JSON Lines")
    curate.add_argument("runs", nargs="*", type=Path, help="recordings to export (default: all local runs)")

    fit = sub.add_parser("train", help="learn to imitate one or more runs")
    fit.add_argument("runs", nargs="+", type=Path)
    fit.add_argument("--valid", required=True, type=Path, nargs="+",
                     help="held-out whole run(s) that pick which epoch to save")
    fit.add_argument("--test", type=Path, nargs="+", default=[],
                     help="held-out run(s) scored once at the end and never used to pick the epoch")
    fit.add_argument("--out", required=True, type=Path)
    fit.add_argument("--from-model", type=Path, help="continue learning from an earlier checkpoint")
    fit.add_argument("--allow-holdout", action="store_true",
                     help="train on runs held out from this model (or the one it continues) anyway")
    add_training_options(fit)
    fit.add_argument("--synthetic-demo", action="store_true", help="accept generated lesson recordings")
    follow = sub.add_parser("watch", help="stream the output of a Studio or CLI job")
    follow.add_argument("job_id", nargs="?", type=positive, help="job number (defaults to the latest job)")
    follow.add_argument("--list", action="store_true", help="list active and recent jobs")

    studio = sub.add_parser("ui", help="open the local web UI for recording review and training")
    studio.add_argument("--port", type=positive, default=8765)
    studio.add_argument("--no-open", action="store_true", help="do not auto-open the browser")

    return parser, sub


def dispatch(args):
    if args.command == "ui":
        from studio.server import serve

        serve(port=args.port, open_browser=not args.no_open)
    elif args.command == "watch":
        from jobs import follow

        return follow(args.job_id, list_jobs=args.list)
    elif args.command == "curate":
        import json

        from curation import training_bookmarks
        from sessions import read_session

        runs = args.runs or sorted(path.parent for path in RUNS_DIR.glob("*/session.json"))
        for run in runs:
            info, rows = read_session(run)
            run_label = run if args.runs else run.relative_to(ROOT)
            for bookmark in training_bookmarks(run, info, rows):
                record = {"run": str(run_label), "source": "legacy", "use": "practice", **bookmark}
                print(json.dumps(record, ensure_ascii=False))
    elif args.command == "lesson":
        from policy.train import train
        from replay import replay
        from integrations.lesson import RECORDERS

        evaluation = args.out
        teacher = evaluation.with_name(f"{evaluation.name}-train")
        validation = evaluation.with_name(f"{evaluation.name}-validation")
        for directory in (teacher, validation, evaluation):
            if directory.exists():
                raise ValueError(f"Choose a new lesson output name. {directory} already exists.")
        teacher.parent.mkdir(parents=True, exist_ok=True)
        print(f"Generating {args.integration} recordings in {evaluation.parent}")
        record = RECORDERS[args.integration]
        record(teacher, seed=13, count=480)
        record(validation, seed=27, count=120)
        record(evaluation, seed=41, count=120)
        model = evaluation / "practice.pt"
        train([teacher], validation, model, epochs=8, test=[evaluation],
              synthetic_demo=True, structured_metrics=True)
        replay(evaluation, evaluation / "compare.mp4", model)
    elif args.command == "train":
        if not args.allow_holdout:
            from sessions import check_holdout

            check_holdout(args.runs, args.out, args.from_model)
        from policy.train import train

        train(args.runs, args.valid, args.out, args.epochs, args.from_model, test=args.test,
              synthetic_demo=args.synthetic_demo, structured_metrics=True, **training_kwargs(args))
    elif args.command == "import-slime":
        from integrations.slime import import_recording

        count = import_recording(args.capture, args.out)
        print(f"Imported {count} Slime frames to {args.out}.")
    elif args.command == "replay":
        from replay import replay

        replay(args.run, args.out, args.model)
    return 0


def main(argv=None, *, worker=False):
    argv = sys.argv[1:] if argv is None else argv
    parser, sub = build_parser()

    # Let the worker report command errors through the same stream as progress.
    if (
        not worker and argv and argv[0] in sub.choices and argv[0] not in {"ui", "watch", "curate", "import-slime"}
        and argv[1:] not in (["-h"], ["--help"])
    ):
        from jobs import run_cli

        return run_cli(argv)

    return dispatch(parser.parse_args(argv))


def stop_worker(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    try:
        worker = sys.argv[1:2] == ["--worker"]
        if worker:
            signal.signal(signal.SIGTERM, stop_worker)
        sys.exit(main(sys.argv[2:] if worker else None, worker=worker))
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        sys.exit(130)

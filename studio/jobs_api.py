"""Translate Studio API job requests into validated CLI argv and control jobs."""

import torch

from action_schema import require_same_schema
from integrations import live_integrations
from policy.model import checkpoint_schema
from sessions import check_holdout, read_session_info, recording_schema
from studio.analytics import cmd_arg
from studio.catalog import ROOT, existing_model, existing_run, normalize_model_out, safe_name
from training_options import training_flags


def build_train_argv(body):
    runs = body.get("runs") or []
    valid = body.get("valid")
    out = normalize_model_out(body.get("out"))
    valid = [valid] if isinstance(valid, str) else list(valid or [])
    test = body.get("test") or []
    if not runs or not valid:
        raise ValueError("Pick at least one Train run and one Valid run.")
    runs, valid, test = ([existing_run(run) for run in paths] for paths in (runs, valid, test))
    recordings = [ROOT / run for run in (*runs, *valid, *test)]
    schema = recording_schema(recordings)
    argv = ["train", *runs, "--valid", *valid, "--out", str(out)]
    if test:
        argv += ["--test", *test]
    if body.get("pick"):
        from policy.config import parse_pick
        parse_pick(body["pick"])
    start = existing_model(body["from_model"]) if body.get("from_model") else None
    if start:
        state = torch.load(ROOT / start, map_location="cpu", weights_only=True)
        require_same_schema(checkpoint_schema(state), schema, start)
        argv += ["--from-model", start]
    if body.get("allow_holdout"):
        argv += ["--allow-holdout"]
    else:
        check_holdout([ROOT / run for run in runs], out, ROOT / start if start else None)
    argv += training_flags(body, studio=True)
    if all(read_session_info(run).get("source") == "practice" for run in recordings):
        argv.append("--synthetic-demo")
    return argv


def build_live_argv(action, body):
    runners = live_integrations()
    if not runners:
        raise ValueError("Configure a local live runner first.")
    argv = [action]
    if action == "record":
        mode = body.get("mode", "manual")
        if mode not in ("manual", "single", "replay"):
            raise ValueError("Choose a recording mode.")
        if mode != "single":
            argv.append(f"--{mode}")
        integration = body.get("integration") or runners[0]
        if integration not in runners:
            raise ValueError("Choose an available live integration.")
    else:
        model = existing_model(body.get("model"))
        schema = checkpoint_schema(torch.load(ROOT / model, map_location="cpu", weights_only=True))
        if schema.id not in runners:
            raise ValueError("Choose a checkpoint with an available live runner.")
        integration = schema.id
        threshold = float(body.get("threshold", 0.5))
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one.")
        argv += ["--model", model, "--threshold", str(threshold)]
    if action == "bench":
        episodes = int(body.get("episodes", 3))
        if not 1 <= episodes <= 20:
            raise ValueError("Choose 1 to 20 episodes.")
        argv += ["--episodes", str(episodes)]
    elif name := str(body.get("out") or "").strip():
        out = f"runs/{safe_name(name.removeprefix('runs/'))}"
        if (ROOT / out).exists():
            raise ValueError("Choose a new run name.")
        argv += ["--out", out]
    seconds = int(body.get("seconds", 60 if action == "bench" else 600))
    if seconds < 1:
        raise ValueError("Duration must be at least one second.")
    window = body.get("window", "large")
    if window not in ("fullscreen", "large", "medium", "small"):
        raise ValueError("Choose a window size.")
    argv += ["--seconds", str(seconds), "--window", window]
    argv += [f"--{flag}" for flag in ("fresh", "video") if body.get(flag)]
    if integration != runners[0]:
        argv += ["--integration", integration]
    return argv


JOB_BUILDERS = {
    "train": build_train_argv,
    "record": lambda body: build_live_argv("record", body),
    "play": lambda body: build_live_argv("play", body),
    "bench": lambda body: build_live_argv("bench", body),
}


def finish_training(store, job_id):
    """Ask a running training job to stop now and save its best epoch so far."""
    job = next((j for j in store.recent() if j["id"] == job_id), None)
    if job is None or job["exit_code"] is not None:
        raise ValueError("That job has already finished.")
    if job["kind"] != "train":
        raise ValueError("Only training jobs can finish early.")
    out = cmd_arg(job["command"], "--out")
    if not out:
        raise ValueError("That training job has no --out model.")
    from policy.config import finish_flag

    flag = store.directory(job_id) / finish_flag(out)
    flag.touch()

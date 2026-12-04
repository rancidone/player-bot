"""Translate Studio API job requests into validated CLI argv and control jobs."""

import torch

from action_schema import require_same_schema
from policy.model import checkpoint_schema
from sessions import check_holdout, read_session_info, recording_schema
from studio.analytics import cmd_arg
from studio.catalog import ROOT, existing_model, existing_run, normalize_model_out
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


JOB_BUILDERS = {"train": build_train_argv}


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
